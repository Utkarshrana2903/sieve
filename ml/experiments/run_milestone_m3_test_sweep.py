import json
import time
from pathlib import Path
from typing import Dict, List, Set

import numpy as np
import pandas as pd
import yaml

from ml.evaluation.metrics import evaluate_top_k
from ml.experiments.tracker import log_metrics_and_artifacts, start_sieve_run
from ml.models.baselines.tfidf_content import TFIDFContentRecommender
from ml.models.neural.bpr_torch import TorchBPRMFRecommender
from ml.models.neural.faiss_index import (
    FAISSRetriever,
    benchmark_single_query_latency,
    compute_ann_recall_parity,
)
from ml.models.neural.ncf import NCFRecommender
from ml.models.neural.two_tower import TwoTowerRecommender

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
        sum(1 for item in recs.get(u, [])[:k] if item in rel) / len(rel)
        for u, rel in gt.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def run_milestone_m3(config_path: Path = DEFAULT_CONFIG) -> None:
    split = "test"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proc_dir = ROOT_DIR / cfg["dataset"]["processed_dir"]
    manifest = json.loads((proc_dir / "split_manifest.json").read_text(encoding="utf-8"))
    k = int(cfg["evaluation"]["top_k"])
    thresholds = [float(t) for t in cfg["evaluation"].get("sensitivity_thresholds", [4.0, 5.0])]
    primary_t = float(cfg["evaluation"]["relevance_threshold"])
    seed = int(cfg["project"]["seed"])

    train_df = pd.read_parquet(proc_dir / "train.parquet")
    val_df = pd.read_parquet(proc_dir / "val.parquet")
    test_df = pd.read_parquet(proc_dir / "test.parquet")
    movies_df = pd.read_parquet(proc_dir / "movies.parquet")

    n_train_users = int(manifest["n_train_users"])
    n_train_items = int(manifest["n_train_items"])
    train_item_counts = train_df["item_idx"].value_counts().to_dict()

    # Early stopping uses val only; test evaluation masks train U val seen items
    train_seen = build_seen_map(train_df)
    val_gt_primary = build_ground_truth(val_df, primary_t)
    test_seen_by_user = build_seen_map(pd.concat([train_df, val_df], ignore_index=True))

    gt_by_thresh = {t: build_ground_truth(test_df, t) for t in thresholds}
    test_users = sorted(set().union(*[gt.keys() for gt in gt_by_thresh.values()]))

    # Shared TF-IDF vectors so ILD@10 is 100% comparable with Milestone M2
    shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t)
    shared_tfidf.fit(train_df, movies_df, n_train_items=n_train_items)
    shared_item_vecs = shared_tfidf.train_item_vectors_

    locked_models = [
        (
            "T3_torch_bpr_cosine_d128",
            "M3_T3",
            TorchBPRMFRecommender(
                n_factors=128,
                optimizer_type="adamw",
                lr=2e-3,
                min_lr=1e-4,
                weight_decay=1e-3,
                use_cosine_lr=True,
                n_epochs=50,
                batch_size=2048,
                relevance_threshold=primary_t,
                eval_every=5,
                patience=3,
                seed=seed,
            ),
            {"model_family": "torch_bpr_mf", "n_factors": 128, "lr": 2e-3, "weight_decay": 1e-3, "use_cosine_lr": True},
        ),
        (
            "T4_neumf_bpr_tuned",
            "M3_T4",
            NCFRecommender(
                arch="neumf",
                loss_type="bpr",
                gmf_factors=64,
                mlp_factors=32,
                mlp_layers=(64, 32, 16),
                dropout=0.3,
                lr=1e-3,
                min_lr=1e-4,
                weight_decay=1e-3,
                use_cosine_lr=True,
                n_epochs=30,
                batch_size=2048,
                relevance_threshold=primary_t,
                eval_every=5,
                patience=3,
                seed=seed,
            ),
            {"model_family": "neumf", "loss_type": "bpr", "gmf_factors": 64, "mlp_factors": 32, "dropout": 0.3, "weight_decay": 1e-3},
        ),
        (
            "E06b_two_tower_logq_d64",
            "M3_E06b",
            TwoTowerRecommender(
                embed_dim=64,
                hidden_dims=(128,),
                dropout=0.2,
                temperature=0.2,
                use_log_q=True,
                use_content=True,
                lr=2e-3,
                min_lr=1e-4,
                weight_decay=1e-4,
                use_cosine_lr=True,
                n_epochs=40,
                batch_size=1024,
                relevance_threshold=primary_t,
                eval_every=5,
                patience=3,
                seed=seed,
            ),
            {"model_family": "two_tower", "embed_dim": 64, "temperature": 0.2, "use_log_q": True, "use_content": True},
        ),
    ]

    summary_rows: List[dict] = []
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device_name = str(locked_models[0][2].device)

    print(
        f"\n=== Sieve — Milestone M3: Locked Phase 03 Holdout Test Sweep "
        f"(split=test, device={device_name}, split_hash={manifest['split_hash']}) ==="
    )

    e06b_model = None

    for run_name, exp_id, model, model_params in locked_models:
        t0 = time.perf_counter()
        if isinstance(model, TwoTowerRecommender):
            model.fit(
                train_df,
                n_users=n_train_users,
                n_items=n_train_items,
                movies_df=movies_df,
                val_ground_truth=val_gt_primary,
                seen_by_user=train_seen,
                eval_k=k,
            )
            e06b_model = model
        else:
            model.fit(
                train_df,
                n_users=n_train_users,
                n_items=n_train_items,
                val_ground_truth=val_gt_primary,
                seen_by_user=train_seen,
                eval_k=k,
            )
        fit_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        recs_100 = model.recommend_for_users(test_users, seen_by_user=test_seen_by_user, k=100)
        infer_total_ms = (time.perf_counter() - t1) * 1000.0
        ms_per_user = infer_total_ms / max(len(test_users), 1)
        recs_10 = {u: items[:k] for u, items in recs_100.items()}

        all_metrics: Dict[str, float] = {
            "best_epoch": float(model.best_epoch_),
            "final_train_loss": round(model.history_[-1][1], 4),
            "fit_ms": round(fit_ms, 2),
            "infer_total_ms": round(infer_total_ms, 2),
            "infer_ms_per_user": round(ms_per_user, 4),
        }

        per_threshold_results: Dict[str, Dict[str, float]] = {}
        for t in thresholds:
            res = evaluate_top_k(
                recommendations=recs_10,
                ground_truth=gt_by_thresh[t],
                train_item_counts=train_item_counts,
                catalog_size=n_train_items,
                k=k,
                item_vectors=shared_item_vecs,
            )
            res["recall_at_50"] = round(compute_recall_at_k(recs_100, gt_by_thresh[t], k=50), 4)
            res["recall_at_100"] = round(compute_recall_at_k(recs_100, gt_by_thresh[t], k=100), 4)
            per_threshold_results[f"ge_{int(t)}"] = res

            prefix = "" if t == primary_t else f"s{int(t)}_"
            for mk, mv in res.items():
                all_metrics[f"{prefix}{mk}"] = mv

        params = {
            "experiment_id": exp_id,
            "model_name": run_name,
            "split": split,
            "split_hash": manifest["split_hash"],
            "device": str(model.device),
            "top_k": k,
            "seed": seed,
            **model_params,
        }
        with start_sieve_run(
            run_name=f"{run_name}_test",
            params=params,
            experiment_name=cfg["project"]["experiment_name"],
            tags={"phase": "milestone_m3", "experiment_id": exp_id, "split": split},
        ):
            log_metrics_and_artifacts(all_metrics)

        summary_rows.append(
            {
                "model": run_name,
                "split": split,
                "device": str(model.device),
                "best_epoch": model.best_epoch_,
                "fit_ms": all_metrics["fit_ms"],
                "infer_ms_per_user": all_metrics["infer_ms_per_user"],
                "ge_4": per_threshold_results["ge_4"],
                "ge_5": per_threshold_results["ge_5"],
            }
        )

    # --- Evaluate E06b via Production FAISS HNSW (M=32, efSearch=64) on Test ---
    assert e06b_model is not None
    u_vecs, i_vecs = e06b_model.export_embeddings()

    emb_out = MODEL_DIR / "milestone_m3_e06b_embeddings.npz"
    np.savez_compressed(
        emb_out,
        user_embeddings=u_vecs,
        item_embeddings=i_vecs,
        model_name=np.array("E06b_two_tower_logq_d64"),
        split_hash=np.array(manifest["split_hash"]),
    )

    flat_idx = FAISSRetriever(index_type="flat_ip").build(i_vecs)
    hnsw_idx = FAISSRetriever(index_type="hnsw_flat", hnsw_m=32, ef_construction=100, ef_search=64).build(i_vecs)
    hnsw_out = MODEL_DIR / "milestone_m3_e06b_hnsw.faiss"
    hnsw_idx.save(hnsw_out)

    rng = np.random.default_rng(seed)
    sample_q = u_vecs[rng.choice(u_vecs.shape[0], size=1000, replace=False)]
    _, exact_ids = flat_idx.search(sample_q, k=100)
    _, hnsw_ids = hnsw_idx.search(sample_q, k=100)
    parity_r100 = compute_ann_recall_parity(hnsw_ids, exact_ids)
    lat = benchmark_single_query_latency(hnsw_idx, u_vecs, k=100, n_warmup=100, n_timed=1000, seed=seed)

    faiss_recs_100 = hnsw_idx.recommend_for_users(u_vecs, test_users, seen_by_user=test_seen_by_user, k=100)
    faiss_recs_10 = {u: items[:k] for u, items in faiss_recs_100.items()}

    faiss_thresh_results: Dict[str, Dict[str, float]] = {}
    faiss_metrics: Dict[str, float] = {
        "best_epoch": float(e06b_model.best_epoch_),
        "parity_recall_at_100": round(parity_r100, 4),
        "p50_ms": lat["p50_ms"],
        "p95_ms": lat["p95_ms"],
        "p99_ms": lat["p99_ms"],
        "qps": lat["qps"],
        "infer_ms_per_user": lat["p50_ms"],
    }
    for t in thresholds:
        res = evaluate_top_k(
            recommendations=faiss_recs_10,
            ground_truth=gt_by_thresh[t],
            train_item_counts=train_item_counts,
            catalog_size=n_train_items,
            k=k,
            item_vectors=shared_item_vecs,
        )
        res["recall_at_50"] = round(compute_recall_at_k(faiss_recs_100, gt_by_thresh[t], k=50), 4)
        res["recall_at_100"] = round(compute_recall_at_k(faiss_recs_100, gt_by_thresh[t], k=100), 4)
        faiss_thresh_results[f"ge_{int(t)}"] = res
        prefix = "" if t == primary_t else f"s{int(t)}_"
        for mk, mv in res.items():
            faiss_metrics[f"{prefix}{mk}"] = mv

    with start_sieve_run(
        run_name="E06b_faiss_hnsw_ef64_test",
        params={
            "experiment_id": "M3_FAISS",
            "model_name": "E06b_faiss_hnsw_ef64",
            "index_type": "hnsw_flat",
            "hnsw_m": 32,
            "ef_search": 64,
            "split": split,
            "split_hash": manifest["split_hash"],
            "seed": seed,
        },
        experiment_name=cfg["project"]["experiment_name"],
        tags={"phase": "milestone_m3", "experiment_id": "M3_FAISS", "split": split},
    ):
        log_metrics_and_artifacts(faiss_metrics)

    summary_rows.append(
        {
            "model": "E06b_faiss_hnsw_ef64",
            "split": split,
            "device": "cpu (faiss-hnsw)",
            "best_epoch": e06b_model.best_epoch_,
            "fit_ms": round(hnsw_idx.build_ms_, 2),
            "infer_ms_per_user": lat["p50_ms"],
            "parity_recall_at_100": round(parity_r100, 4),
            "p50_ms": lat["p50_ms"],
            "p95_ms": lat["p95_ms"],
            "qps": lat["qps"],
            "ge_4": faiss_thresh_results["ge_4"],
            "ge_5": faiss_thresh_results["ge_5"],
        }
    )

    def _format_table(thresh_key: str, label: str) -> str:
        lines = [
            f"\n### {label} (split=test, K={k}, full catalog={n_train_items})",
            "| Model | Ep | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | R@50 | R@100 | Cov@10 | ILD@10 | ARP | ms/user |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in summary_rows:
            m = r[thresh_key]
            lines.append(
                f"| `{r['model']}` | {r['best_epoch']} | "
                f"{m[f'precision_at_{k}']:.4f} | {m[f'recall_at_{k}']:.4f} | "
                f"{m[f'ndcg_at_{k}']:.4f} | {m[f'map_at_{k}']:.4f} | "
                f"{m['recall_at_50']:.4f} | {m['recall_at_100']:.4f} | "
                f"{m[f'coverage_at_{k}']*100:.2f}% | {m[f'ild_at_{k}']:.4f} | {m[f'arp_at_{k}']:.1f} | {r['infer_ms_per_user']:.4f} |"
            )
        return "\n".join(lines)

    t4_md = _format_table("ge_4", "Milestone M3 Locked Test Leaderboard — Primary Relevance (Rating >= 4.0)")
    t5_md = _format_table("ge_5", "Milestone M3 Locked Test Sensitivity — Strict Favorites (Rating >= 5.0)")

    print(t4_md)
    print(t5_md)
    print(
        f"\n[FAISS HNSW Test Telemetry] Parity R@100={parity_r100*100:.2f}% | "
        f"P50={lat['p50_ms']:.4f} ms | P95={lat['p95_ms']:.4f} ms | QPS={lat['qps']:.0f}"
    )
    print("[Milestone M2 Classical Test #1 — E04b NumPy BPR-MF] Recall@10=0.0664 | NDCG@10=0.0757 | Cov@10=24.16% | ARP=1729.1")

    json_path = REPORT_DIR / "milestone_m3_phase3_test.json"
    md_path = REPORT_DIR / "milestone_m3_phase3_test.md"
    json_path.write_text(
        json.dumps({"split": split, "split_hash": manifest["split_hash"], "results": summary_rows}, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(
        f"# Sieve — Milestone M3: Phase 03 Locked Holdout Test Leaderboard (`split = test`)\n{t4_md}\n{t5_md}\n",
        encoding="utf-8",
    )
    print(f"\n[saved artifacts] {emb_out} & {hnsw_out}")
    print(f"[saved report]    {json_path}")
    print(f"[saved report]    {md_path}")


if __name__ == "__main__":
    run_milestone_m3()