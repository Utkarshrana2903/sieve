import argparse
import json
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import yaml

from ml.evaluation.metrics import evaluate_top_k
from ml.experiments.tracker import log_metrics_and_artifacts, start_sieve_run
from ml.models.baselines.tfidf_content import TFIDFContentRecommender
from ml.models.neural.faiss_index import (
    FAISSRetriever,
    benchmark_single_query_latency,
    compute_ann_recall_parity,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = ROOT_DIR / "ml" / "config" / "base_ml1m.yaml"
REPORT_DIR = ROOT_DIR / "artifacts" / "reports"
MODEL_DIR = ROOT_DIR / "artifacts" / "models"


def build_seen_map(df: pd.DataFrame) -> Dict[int, Set[int]]:
    mapped = df[df["item_idx"] >= 0]
    return mapped.groupby("user_idx")["item_idx"].apply(set).to_dict()


def build_ground_truth(df: pd.DataFrame, threshold: float) -> Dict[int, Set[int]]:
    pos = df[(df["item_idx"] >= 0) & (df["rating"] >= threshold)]
    return pos.groupby("user_idx")["item_idx"].apply(set).to_dict()


def compute_recall_at_k(recs: Dict[int, List[int]], gt: Dict[int, Set[int]], k: int) -> float:
    scores = [
        sum(1 for i in recs.get(u, [])[:k] if i in rel) / len(rel)
        for u, rel in gt.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def run_phase3_part5(split: str = "val", config_path: Path = DEFAULT_CONFIG) -> None:
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proc_dir = ROOT_DIR / cfg["dataset"]["processed_dir"]
    manifest = json.loads((proc_dir / "split_manifest.json").read_text(encoding="utf-8"))
    k_rank = int(cfg["evaluation"]["top_k"])
    primary_t = float(cfg["evaluation"]["relevance_threshold"])
    seed = int(cfg["project"]["seed"])

    emb_path = MODEL_DIR / "phase3_part4_two_tower_embeddings.npz"
    if not emb_path.exists():
        raise FileNotFoundError(
            f"Missing {emb_path}. Run phase3_part4_two_tower --split val first."
        )

    emb_data = np.load(emb_path, allow_pickle=False)
    user_embs = emb_data["user_embeddings"].astype(np.float32)
    item_embs = emb_data["item_embeddings"].astype(np.float32)
    emb_split_hash = str(emb_data["split_hash"])
    source_model = str(emb_data["model_name"])
    assert emb_split_hash == manifest["split_hash"], (
        f"split_hash mismatch: {emb_split_hash} != {manifest['split_hash']}"
    )

    train_df = pd.read_parquet(proc_dir / "train.parquet")
    val_df = pd.read_parquet(proc_dir / "val.parquet")
    eval_df = val_df if split == "val" else pd.read_parquet(proc_dir / "test.parquet")
    movies_df = pd.read_parquet(proc_dir / "movies.parquet")

    n_train_items = int(manifest["n_train_items"])
    train_item_counts = train_df["item_idx"].value_counts().to_dict()
    seen_by_user = (
        build_seen_map(train_df)
        if split == "val"
        else build_seen_map(pd.concat([train_df, val_df], ignore_index=True))
    )
    gt_primary = build_ground_truth(eval_df, primary_t)
    eval_users = sorted(gt_primary.keys())

    shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t)
    shared_tfidf.fit(train_df, movies_df, n_train_items=n_train_items)
    shared_item_vecs = shared_tfidf.train_item_vectors_

    # --- Part A: Real ML-1M E06b Embeddings (3,667 items, d=64) ---
    print(
        f"\n=== Sieve — Phase 03, Part 5: FAISS Indexing & Latency Benchmark "
        f"(source={source_model}, split={split}, split_hash={manifest['split_hash']}) ==="
    )

    flat_ml1m = FAISSRetriever(index_type="flat_ip").build(item_embs)
    ivf_ml1m = FAISSRetriever(index_type="ivf_flat", nlist=64, nprobe=8).build(item_embs)
    hnsw_ml1m = FAISSRetriever(
        index_type="hnsw_flat", hnsw_m=32, ef_construction=100, ef_search=64
    ).build(item_embs)

    # Save production HNSW index for Phase 05 inference service
    hnsw_index_path = MODEL_DIR / "phase3_part5_e06b_hnsw.faiss"
    hnsw_ml1m.save(hnsw_index_path)

    # Ground-truth exact Top-100 across 1,000 sampled users for ANN recall parity
    rng = np.random.default_rng(seed)
    parity_users = user_embs[rng.choice(user_embs.shape[0], size=1000, replace=False)]
    _, exact_top100_ml1m = flat_ml1m.search(parity_users, k=100)

    ml1m_configs = [
        ("IndexFlatIP (Exact)", flat_ml1m, None, None),
        ("IndexIVFFlat (nlist=64, nprobe=1)", ivf_ml1m, 1, None),
        ("IndexIVFFlat (nlist=64, nprobe=4)", ivf_ml1m, 4, None),
        ("IndexIVFFlat (nlist=64, nprobe=8)", ivf_ml1m, 8, None),
        ("IndexIVFFlat (nlist=64, nprobe=16)", ivf_ml1m, 16, None),
        ("IndexHNSWFlat (M=32, efSearch=32)", hnsw_ml1m, None, 32),
        ("IndexHNSWFlat (M=32, efSearch=64)", hnsw_ml1m, None, 64),
        ("IndexHNSWFlat (M=32, efSearch=128)", hnsw_ml1m, None, 128),
    ]

    ml1m_rows: List[dict] = []
    for label, retriever, nprobe, ef_search in ml1m_configs:
        retriever.set_search_params(nprobe=nprobe, ef_search=ef_search)
        _, ann_ids = retriever.search(parity_users, k=100)
        parity_r100 = compute_ann_recall_parity(ann_ids, exact_top100_ml1m)
        lat = benchmark_single_query_latency(
            retriever, user_embs, k=100, n_warmup=100, n_timed=1000, seed=seed
        )

        # End-to-end validation retrieval quality (Recall@100 and NDCG@10)
        recs_100 = retriever.recommend_for_users(
            user_embs, eval_users, seen_by_user=seen_by_user, k=100
        )
        recs_10 = {u: items[:k_rank] for u, items in recs_100.items()}
        val_r100 = compute_recall_at_k(recs_100, gt_primary, k=100)
        val_metrics = evaluate_top_k(
            recommendations=recs_10,
            ground_truth=gt_primary,
            train_item_counts=train_item_counts,
            catalog_size=n_train_items,
            k=k_rank,
            item_vectors=shared_item_vecs,
        )
        size_mb = round(retriever.serialized_size_mb(), 3)

        row = {
            "index": label,
            "index_type": retriever.index_type,
            "size_mb": size_mb,
            "build_ms": round(retriever.build_ms_, 2),
            "parity_recall_at_100": round(parity_r100, 4),
            "val_recall_at_100": round(val_r100, 4),
            "val_ndcg_at_10": round(val_metrics[f"ndcg_at_{k_rank}"], 4),
            **lat,
        }
        ml1m_rows.append(row)

        with start_sieve_run(
            run_name=f"FAISS_ml1m_{label.replace(' ', '_')}_{split}",
            params={
                "benchmark": "ml1m_3667",
                "source_model": source_model,
                "index_label": label,
                "index_type": retriever.index_type,
                "split": split,
                "split_hash": manifest["split_hash"],
            },
            experiment_name=cfg["project"]["experiment_name"],
            tags={"phase": "phase_03_part_05", "benchmark": "faiss_ml1m", "split": split},
        ):
            log_metrics_and_artifacts(
                {
                    "size_mb": size_mb,
                    "build_ms": row["build_ms"],
                    "parity_recall_at_100": row["parity_recall_at_100"],
                    "val_recall_at_100": row["val_recall_at_100"],
                    "val_ndcg_at_10": row["val_ndcg_at_10"],
                    "p50_ms": lat["p50_ms"],
                    "p95_ms": lat["p95_ms"],
                    "p99_ms": lat["p99_ms"],
                    "qps": lat["qps"],
                }
            )

    # --- Part B: 100K-Item Scaling Stress Test (ML-32M Regime: 100,000 x 64) ---
    rng_100k = np.random.default_rng(seed)
    raw_items_100k = rng_100k.standard_normal((100_000, 64), dtype=np.float32)
    items_100k = raw_items_100k / np.linalg.norm(raw_items_100k, axis=1, keepdims=True)
    raw_queries_100k = rng_100k.standard_normal((1000, 64), dtype=np.float32)
    queries_100k = raw_queries_100k / np.linalg.norm(raw_queries_100k, axis=1, keepdims=True)

    flat_100k = FAISSRetriever(index_type="flat_ip").build(items_100k)
    ivf_100k = FAISSRetriever(index_type="ivf_flat", nlist=256, nprobe=8).build(items_100k)
    hnsw_100k = FAISSRetriever(
        index_type="hnsw_flat", hnsw_m=32, ef_construction=100, ef_search=64
    ).build(items_100k)

    _, exact_top100_100k = flat_100k.search(queries_100k[:200], k=100)

    scale_configs = [
        ("IndexFlatIP (Exact, 100K)", flat_100k, None, None),
        ("IndexIVFFlat (nlist=256, nprobe=4)", ivf_100k, 4, None),
        ("IndexIVFFlat (nlist=256, nprobe=8)", ivf_100k, 8, None),
        ("IndexIVFFlat (nlist=256, nprobe=16)", ivf_100k, 16, None),
        ("IndexHNSWFlat (M=32, efSearch=64)", hnsw_100k, None, 64),
        ("IndexHNSWFlat (M=32, efSearch=128)", hnsw_100k, None, 128),
    ]

    scale_rows: List[dict] = []
    flat_100k_p50 = None
    for label, retriever, nprobe, ef_search in scale_configs:
        retriever.set_search_params(nprobe=nprobe, ef_search=ef_search)
        _, ann_ids = retriever.search(queries_100k[:200], k=100)
        parity_r100 = compute_ann_recall_parity(ann_ids, exact_top100_100k)
        lat = benchmark_single_query_latency(
            retriever, queries_100k, k=100, n_warmup=100, n_timed=1000, seed=seed
        )
        if flat_100k_p50 is None:
            flat_100k_p50 = lat["p50_ms"]
        speedup = round(flat_100k_p50 / max(lat["p50_ms"], 1e-9), 2)
        size_mb = round(retriever.serialized_size_mb(), 2)

        scale_rows.append(
            {
                "index": label,
                "size_mb": size_mb,
                "build_ms": round(retriever.build_ms_, 1),
                "parity_recall_at_100": round(parity_r100, 4),
                "speedup_vs_flat": speedup,
                **lat,
            }
        )

    # --- Format Markdown & JSON Reports ---
    def _ml1m_table() -> str:
        lines = [
            f"\n### Table A — MovieLens 1M FAISS Retrieval Benchmark (|I|={n_train_items}, d=64, batch=1, 1000 queries after 100 warm-up)",
            "| Index | Size (MB) | Parity R@100 | Val R@100 | Val NDCG@10 | P50 (ms) | P95 (ms) | P99 (ms) | QPS |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in ml1m_rows:
            lines.append(
                f"| `{r['index']}` | {r['size_mb']:.2f} | {r['parity_recall_at_100']*100:.2f}% | "
                f"{r['val_recall_at_100']:.4f} | {r['val_ndcg_at_10']:.4f} | "
                f"{r['p50_ms']:.4f} | {r['p95_ms']:.4f} | {r['p99_ms']:.4f} | {r['qps']:.0f} |"
            )
        return "\n".join(lines)

    def _scale_table() -> str:
        lines = [
            "\n### Table B — 100K-Item Scaling Stress Test (|I|=100,000, d=64, ML-32M Regime, batch=1)",
            "| Index | Size (MB) | Build (ms) | Parity R@100 | P50 (ms) | P95 (ms) | P99 (ms) | QPS | Speedup |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in scale_rows:
            lines.append(
                f"| `{r['index']}` | {r['size_mb']:.2f} | {r['build_ms']:.1f} | "
                f"{r['parity_recall_at_100']*100:.2f}% | {r['p50_ms']:.4f} | "
                f"{r['p95_ms']:.4f} | {r['p99_ms']:.4f} | {r['qps']:.0f} | {r['speedup_vs_flat']:.2f}x |"
            )
        return "\n".join(lines)

    ta_md = _ml1m_table()
    tb_md = _scale_table()
    print(ta_md)
    print(tb_md)
    print(f"\n[saved production HNSW index] {hnsw_index_path}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / f"phase3_part5_faiss_{split}.json"
    md_path = REPORT_DIR / f"phase3_part5_faiss_{split}.md"
    json_path.write_text(
        json.dumps(
            {
                "split": split,
                "split_hash": manifest["split_hash"],
                "source_model": source_model,
                "ml1m_results": ml1m_rows,
                "scale_100k_results": scale_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    md_path.write_text(
        f"# Sieve — Phase 03, Part 5: FAISS Vector Indexing & Latency Benchmark ({split})\n{ta_md}\n{tb_md}\n",
        encoding="utf-8",
    )
    print(f"[saved] {json_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run_phase3_part5(split=args.split)