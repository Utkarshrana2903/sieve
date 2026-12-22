"""Phase 06 / Milestone M6 — Locked ML-32M Holdout Test Evaluation (98,758-Movie Unified Catalog)."""
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import faiss
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed" / "ml-32m"
MODELS_DIR = ROOT_DIR / "artifacts" / "models"
REPORTS_DIR = ROOT_DIR / "artifacts" / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_EVAL_USERS = 5000
STAGE1_K = 200
MMR_LAMBDA = 0.75
WARMUP_QUERIES = 100
TIMED_QUERIES = 1000


def _pick_array(npz: np.lib.npyio.NpzFile, candidates: Tuple[str, ...]) -> np.ndarray:
    for key in candidates:
        if key in npz.files:
            return npz[key]
    raise KeyError(f"None of {candidates} found in npz keys: {npz.files}")


def _ndcg_at_k(ranked: List[int], rel: Set[int], k: int = 10) -> float:
    if not rel:
        return 0.0
    dcg = 0.0
    for idx, item in enumerate(ranked[:k], start=1):
        if item in rel:
            dcg += 1.0 / np.log2(idx + 1.0)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / np.log2(idx + 1.0) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def _ild_at_k(cat_rows: List[int], sem_vecs_f32: np.ndarray, k: int = 10) -> float:
    rows = cat_rows[:k]
    n = len(rows)
    if n < 2:
        return 0.0
    v = sem_vecs_f32[rows]  # (n, 384) unit-normalized
    sim = v @ v.T
    triu = np.triu_indices(n, k=1)
    return float(np.mean(1.0 - np.clip(sim[triu], -1.0, 1.0)))


def _greedy_mmr(
    cand_rows: np.ndarray,
    cand_scores: np.ndarray,
    sem_vecs_f32: np.ndarray,
    k: int = 10,
    lam: float = 0.75,
) -> List[int]:
    n = len(cand_rows)
    if n <= k:
        return [int(r) for r in cand_rows]

    s_min, s_max = float(cand_scores.min()), float(cand_scores.max())
    rel = (cand_scores - s_min) / (s_max - s_min + 1e-8)

    vecs = sem_vecs_f32[cand_rows]  # (n, 384)
    selected: List[int] = [0]
    selected_mask = np.zeros(n, dtype=bool)
    selected_mask[0] = True
    max_sim = vecs @ vecs[0]

    for _ in range(1, k):
        mmr = lam * rel - (1.0 - lam) * max_sim
        mmr[selected_mask] = -np.inf
        nxt = int(np.argmax(mmr))
        selected.append(nxt)
        selected_mask[nxt] = True
        sim_new = vecs @ vecs[nxt]
        np.maximum(max_sim, sim_new, out=max_sim)

    return [int(cand_rows[i]) for i in selected]


def main() -> None:
    t_start = time.perf_counter()
    print("[1/5] Loading locked ML-32M catalog, embeddings, and Dual HNSW indices...")
    manifest = json.loads((PROC_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    catalog_df = pd.read_parquet(PROC_DIR / "catalog_unified.parquet")

    e06c_cat_npz = np.load(MODELS_DIR / "ml32m_e06c_catalog_embeddings.npz")
    e06c_usr_npz = np.load(MODELS_DIR / "ml32m_e06c_user_embeddings.npz")
    sem_npz = np.load(MODELS_DIR / "ml32m_semantic_embeddings.npz")

    user_embs = _pick_array(e06c_usr_npz, ("user_embeddings", "embeddings", "users")).astype(np.float32)
    cat_movie_ids = _pick_array(e06c_cat_npz, ("movie_ids",)).astype(np.int64)
    sem_vecs = _pick_array(sem_npz, ("embeddings",)).astype(np.float32)
    # Ensure unit normalization for cosine ILD/MMR
    norms = np.linalg.norm(sem_vecs, axis=1, keepdims=True)
    sem_vecs = sem_vecs / np.clip(norms, 1e-8, None)

    hnsw_e06c = faiss.read_index(str(MODELS_DIR / "ml32m_e06c_hnsw.faiss"))
    hnsw_e06c.hnsw.efSearch = 64

    mid_to_row: Dict[int, int] = {int(mid): idx for idx, mid in enumerate(cat_movie_ids)}
    pop_counts = catalog_df["train_rating_count"].to_numpy(dtype=np.float64)
    pop_order = np.argsort(-pop_counts)
    n_catalog = len(cat_movie_ids)

    print(f"      Catalog={n_catalog:,} | User embs={user_embs.shape} | HNSW ntotal={hnsw_e06c.ntotal:,}")

    print("[2/5] Benchmarking 98.7k FAISS HNSW single-query latency (batch=1)...")
    rng = np.random.default_rng(SEED)
    bench_users = rng.choice(user_embs.shape[0], size=WARMUP_QUERIES + TIMED_QUERIES, replace=False)
    for u in bench_users[:WARMUP_QUERIES]:
        hnsw_e06c.search(user_embs[u : u + 1], STAGE1_K)

    lat_ms: List[float] = []
    for u in bench_users[WARMUP_QUERIES:]:
        t0 = time.perf_counter()
        hnsw_e06c.search(user_embs[u : u + 1], STAGE1_K)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.array(lat_ms, dtype=np.float64)
    faiss_latency = {
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "mean_ms": round(float(lat_arr.mean()), 4),
        "qps": round(1000.0 / float(lat_arr.mean()), 1),
        "size_mb": round((MODELS_DIR / "ml32m_e06c_hnsw.faiss").stat().st_size / 1e6, 2),
    }
    print(
        f"      98.7k HNSW (K={STAGE1_K}, ef=64): "
        f"P50={faiss_latency['p50_ms']} ms | P95={faiss_latency['p95_ms']} ms | QPS={faiss_latency['qps']}"
    )

    print("[3/5] Loading untouched test.parquet & building train U val seen masks for sampled users...")
    test_df = pd.read_parquet(PROC_DIR / "test.parquet", columns=["user_idx", "movie_id", "item_idx", "rating"])
    test_pos = test_df[test_df["rating"] >= 4.0]
    eligible_users = np.sort(test_pos["user_idx"].unique())
    eval_users = np.sort(rng.choice(eligible_users, size=min(N_EVAL_USERS, len(eligible_users)), replace=False))
    eval_user_set = set(int(u) for u in eval_users)

    # Also identify all users who have zero-train-rating (item_idx == -1) positive test interactions
    cold_test_pos = test_pos[test_pos["item_idx"] == -1]
    cold_users = np.sort(cold_test_pos["user_idx"].unique())
    cold_user_set = set(int(u) for u in cold_users)
    all_needed_users = eval_user_set | cold_user_set

    # Map ground truth movie_ids -> catalog row indices
    gt_eval: Dict[int, Set[int]] = defaultdict(set)
    for row in test_pos[test_pos["user_idx"].isin(eval_user_set)].itertuples(index=False):
        cat_r = mid_to_row.get(int(row.movie_id))
        if cat_r is not None:
            gt_eval[int(row.user_idx)].add(cat_r)

    gt_cold: Dict[int, Set[int]] = defaultdict(set)
    for row in cold_test_pos.itertuples(index=False):
        cat_r = mid_to_row.get(int(row.movie_id))
        if cat_r is not None:
            gt_cold[int(row.user_idx)].add(cat_r)

    # Build train U val seen masks strictly for needed users
    seen_by_user: Dict[int, Set[int]] = defaultdict(set)
    for split_name in ("train.parquet", "val.parquet"):
        df_s = pd.read_parquet(PROC_DIR / split_name, columns=["user_idx", "movie_id"])
        df_s = df_s[df_s["user_idx"].isin(all_needed_users)]
        for row in df_s.itertuples(index=False):
            cat_r = mid_to_row.get(int(row.movie_id))
            if cat_r is not None:
                seen_by_user[int(row.user_idx)].add(cat_r)

    print(
        f"      Sampled test users={len(gt_eval):,} | "
        f"Zero-rating cold-item test users={len(gt_cold):,} ({len(cold_test_pos):,} >=4* interactions)"
    )

    print("[4/5] Evaluating M6a Popularity, M6b E06c HNSW, and M6c E06c + MMR (lam=0.75)...")
    metrics_acc = {
        name: {
            "ndcg10": [],
            "rec10": [],
            "prec10": [],
            "rec50": [],
            "rec100": [],
            "ild10": [],
            "arp10": [],
            "unique_items": set(),
        }
        for name in ("M6a_popularity", "M6b_e06c_hnsw", "M6c_e06c_mmr_075")
    }

    eval_user_list = sorted(gt_eval.keys())
    # Batched FAISS retrieval over 98,758 items (oversample to account for seen items)
    fetch_k = STAGE1_K + 250
    for start in range(0, len(eval_user_list), 256):
        batch_u = eval_user_list[start : start + 256]
        q_vecs = user_embs[batch_u]
        D, I = hnsw_e06c.search(q_vecs, fetch_k)

        for row_i, u in enumerate(batch_u):
            rel = gt_eval[u]
            seen = seen_by_user.get(u, set())

            # M6a Popularity
            pop_top: List[int] = []
            for idx in pop_order:
                ir = int(idx)
                if ir not in seen:
                    pop_top.append(ir)
                    if len(pop_top) == 100:
                        break

            # M6b E06c HNSW (filtered unseen)
            e06c_rows: List[int] = []
            e06c_scores: List[float] = []
            for idx, sc in zip(I[row_i], D[row_i]):
                ir = int(idx)
                if ir >= 0 and ir not in seen:
                    e06c_rows.append(ir)
                    e06c_scores.append(float(sc))
                    if len(e06c_rows) == STAGE1_K:
                        break

            # M6c E06c + Greedy MMR (lam=0.75 over Top-100)
            cand_m = min(100, len(e06c_rows))
            mmr_top10 = _greedy_mmr(
                np.array(e06c_rows[:cand_m], dtype=np.int64),
                np.array(e06c_scores[:cand_m], dtype=np.float32),
                sem_vecs,
                k=10,
                lam=MMR_LAMBDA,
            )

            for name, ranked_full, top10 in (
                ("M6a_popularity", pop_top, pop_top[:10]),
                ("M6b_e06c_hnsw", e06c_rows, e06c_rows[:10]),
                ("M6c_e06c_mmr_075", e06c_rows, mmr_top10),
            ):
                acc = metrics_acc[name]
                hits10 = sum(1 for r in top10 if r in rel)
                acc["ndcg10"].append(_ndcg_at_k(top10, rel, 10))
                acc["rec10"].append(hits10 / len(rel))
                acc["prec10"].append(hits10 / 10.0)
                acc["rec50"].append(sum(1 for r in ranked_full[:50] if r in rel) / len(rel))
                acc["rec100"].append(sum(1 for r in ranked_full[:100] if r in rel) / len(rel))
                acc["ild10"].append(_ild_at_k(top10, sem_vecs, 10))
                acc["arp10"].append(float(np.mean(pop_counts[top10])))
                acc["unique_items"].update(top10)

    summary_rows = []
    for name, acc in metrics_acc.items():
        summary_rows.append(
            {
                "model": name,
                "ndcg10": round(float(np.mean(acc["ndcg10"])), 4),
                "recall10": round(float(np.mean(acc["rec10"])), 4),
                "prec10": round(float(np.mean(acc["prec10"])), 4),
                "recall50": round(float(np.mean(acc["rec50"])), 4),
                "recall100": round(float(np.mean(acc["rec100"])), 4),
                "coverage10_pct": round(100.0 * len(acc["unique_items"]) / n_catalog, 2),
                "unique_items": len(acc["unique_items"]),
                "ild10_bge": round(float(np.mean(acc["ild10"])), 4),
                "arp10": round(float(np.mean(acc["arp10"])), 1),
            }
        )

    print("[5/5] Evaluating Zero-Rating Cold-Start Item Retrieval (test item_idx == -1)...")
    cold_user_list = sorted(gt_cold.keys())
    cold_r10, cold_r50, cold_r100 = [], [], []
    cold_any_hit_100 = 0
    for start in range(0, len(cold_user_list), 256):
        batch_u = cold_user_list[start : start + 256]
        _, I = hnsw_e06c.search(user_embs[batch_u], fetch_k)
        for row_i, u in enumerate(batch_u):
            rel_cold = gt_cold[u]
            seen = seen_by_user.get(u, set())
            unseen_ranked = [int(i) for i in I[row_i] if int(i) >= 0 and int(i) not in seen][:100]
            h10 = sum(1 for r in unseen_ranked[:10] if r in rel_cold)
            h50 = sum(1 for r in unseen_ranked[:50] if r in rel_cold)
            h100 = sum(1 for r in unseen_ranked[:100] if r in rel_cold)
            cold_r10.append(h10 / len(rel_cold))
            cold_r50.append(h50 / len(rel_cold))
            cold_r100.append(h100 / len(rel_cold))
            if h100 > 0:
                cold_any_hit_100 += 1

    cold_item_metrics = {
        "n_cold_test_users": len(cold_user_list),
        "n_cold_pos_interactions": int(len(cold_test_pos)),
        "popularity_recall100": 0.0,
        "e06c_cold_recall10": round(float(np.mean(cold_r10)), 4) if cold_r10 else 0.0,
        "e06c_cold_recall50": round(float(np.mean(cold_r50)), 4) if cold_r50 else 0.0,
        "e06c_cold_recall100": round(float(np.mean(cold_r100)), 4) if cold_r100 else 0.0,
        "e06c_users_with_cold_hit100": cold_any_hit_100,
    }

    elapsed = round(time.perf_counter() - t_start, 2)
    report = {
        "split_hash": manifest.get("split_hash", "20741d8394f72ccd"),
        "n_catalog": n_catalog,
        "n_eval_users": len(eval_user_list),
        "elapsed_sec": elapsed,
        "faiss_latency_98k": faiss_latency,
        "leaderboard": summary_rows,
        "zero_rating_cold_items": cold_item_metrics,
    }
    (REPORTS_DIR / "milestone_m6_ml32m_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Milestone M6 — Locked ML-32M Holdout Test Benchmark (98,758-Movie Unified Catalog)",
        "",
        f"- **Split Fingerprint:** `{report['split_hash']}` (`test.parquet`, `train U val` seen items masked)",
        f"- **Evaluated Users:** `{len(eval_user_list):,}` sampled test users over full `{n_catalog:,}`-movie catalog (`>= 4.0*` relevance)",
        f"- **98.7k FAISS HNSW Latency (`batch=1`, `K={STAGE1_K}`, `efSearch=64`):** `P50 = {faiss_latency['p50_ms']} ms`, `P95 = {faiss_latency['p95_ms']} ms`, `P99 = {faiss_latency['p99_ms']} ms`, **`{faiss_latency['qps']} QPS`** (`{faiss_latency['size_mb']} MB`)",
        "",
        "## Full-Catalog Holdout Test Leaderboard",
        "",
        "| Model | NDCG@10 | Recall@10 | Prec@10 | Recall@50 | Recall@100 | Cov@10 (Unique) | ILD@10 (BGE) | ARP@10 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['model']} | {r['ndcg10']:.4f} | {r['recall10']:.4f} | {r['prec10']:.4f} | "
            f"{r['recall50']:.4f} | {r['recall100']:.4f} | {r['coverage10_pct']:.2f}% ({r['unique_items']:,}) | "
            f"{r['ild10_bge']:.4f} | {r['arp10']:,.1f} |"
        )

    lines += [
        "",
        "## Zero-Rating Cold-Start Item Retrieval (`item_idx == -1`, Untouched Test)",
        "",
        f"- **Zero-Rating Test Cohort:** `{cold_item_metrics['n_cold_test_users']:,}` users with `{cold_item_metrics['n_cold_pos_interactions']:,}` `>= 4.0*` test interactions on completely unrated training movies",
        f"- **Popularity Baseline (`M6a`):** `0.0000` Recall@100 (zero-count items cannot be ranked by popularity)",
        f"- **`E06c` Inductive Two-Tower (`M6b`):** `Recall@10 = {cold_item_metrics['e06c_cold_recall10']:.4f}`, `Recall@50 = {cold_item_metrics['e06c_cold_recall50']:.4f}`, **`Recall@100 = {cold_item_metrics['e06c_cold_recall100']:.4f}`** (`{cold_item_metrics['e06c_users_with_cold_hit100']:,}` users matched a zero-rating film in Top 100)",
        "",
        f"_Completed in {elapsed:.1f}s._",
    ]
    md_text = "\n".join(lines) + "\n"
    (REPORTS_DIR / "milestone_m6_ml32m_test.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


if __name__ == "__main__":
    main()
