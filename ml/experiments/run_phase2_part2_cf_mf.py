import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import yaml

from ml.evaluation.metrics import evaluate_top_k, mae, rmse
from ml.experiments.tracker import log_metrics_and_artifacts, start_sieve_run
from ml.models.baselines.biased_mf import BiasedMFRecommender
from ml.models.baselines.item_knn import ItemKNNRecommender
from ml.models.baselines.tfidf_content import TFIDFContentRecommender

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = ROOT_DIR / "ml" / "config" / "base_ml1m.yaml"
REPORT_DIR = ROOT_DIR / "artifacts" / "reports"


def build_seen_map(df: pd.DataFrame) -> Dict[int, Set[int]]:
    mapped = df[df["item_idx"] >= 0]
    return mapped.groupby("user_idx")["item_idx"].apply(set).to_dict()


def build_ground_truth(df: pd.DataFrame, threshold: float) -> Dict[int, Set[int]]:
    pos = df[(df["item_idx"] >= 0) & (df["rating"] >= threshold)]
    return pos.groupby("user_idx")["item_idx"].apply(set).to_dict()


def run_phase2_part2(split: str = "val", config_path: Path = DEFAULT_CONFIG) -> None:
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proc_dir = ROOT_DIR / cfg["dataset"]["processed_dir"]
    manifest = json.loads((proc_dir / "split_manifest.json").read_text(encoding="utf-8"))
    k = int(cfg["evaluation"]["top_k"])
    thresholds = [float(t) for t in cfg["evaluation"].get("sensitivity_thresholds", [4.0, 5.0])]
    primary_t = float(cfg["evaluation"]["relevance_threshold"])
    seed = int(cfg["project"]["seed"])

    train_df = pd.read_parquet(proc_dir / "train.parquet")
    val_df = pd.read_parquet(proc_dir / "val.parquet")
    eval_df = val_df if split == "val" else pd.read_parquet(proc_dir / "test.parquet")
    movies_df = pd.read_parquet(proc_dir / "movies.parquet")

    n_train_users = int(manifest["n_train_users"])
    n_train_items = int(manifest["n_train_items"])
    train_item_counts = train_df["item_idx"].value_counts().to_dict()

    if split == "val":
        seen_by_user = build_seen_map(train_df)
    else:
        seen_by_user = build_seen_map(pd.concat([train_df, val_df], ignore_index=True))

    gt_by_thresh = {t: build_ground_truth(eval_df, t) for t in thresholds}
    eval_users = sorted(set().union(*[gt.keys() for gt in gt_by_thresh.values()]))

    # Shared TF-IDF vectors so ILD@10 is 100% comparable with Part 1 (E01/E02)
    shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t)
    shared_tfidf.fit(train_df, movies_df, n_train_items=n_train_items)
    shared_item_vecs = shared_tfidf.train_item_vectors_

    # Explicit evaluation targets (all rows in eval_df; models handle cold items cleanly)
    eval_u = eval_df["user_idx"].to_numpy()
    eval_i = eval_df["item_idx"].to_numpy()
    eval_r = eval_df["rating"].to_numpy()

    models = [
        (
            "E03a_item_knn_k50_b25",
            "E03",
            ItemKNNRecommender(top_k_neighbors=50, shrinkage=25.0),
            {"model_family": "item_knn", "top_k_neighbors": 50, "shrinkage": 25.0},
        ),
        (
            "E03b_biased_mf_d64_reg005",
            "E03",
            BiasedMFRecommender(n_factors=64, lr=0.005, reg=0.05, n_epochs=25, batch_size=1024, patience=3, seed=seed),
            {"model_family": "biased_mf", "n_factors": 64, "lr": 0.005, "reg": 0.05, "batch_size": 1024, "seed": seed},
        ),
        (
            "E03c_biased_mf_d64_reg010",
            "E03",
            BiasedMFRecommender(n_factors=64, lr=0.005, reg=0.10, n_epochs=25, batch_size=1024, patience=3, seed=seed),
            {"model_family": "biased_mf", "n_factors": 64, "lr": 0.005, "reg": 0.10, "batch_size": 1024, "seed": seed},
        ),
    ]

    summary_rows: List[dict] = []
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Sieve — Phase 02, Part 2: Item-KNN & Biased MF (split={split}, split_hash={manifest['split_hash']}) ===")

    for run_name, exp_id, model, model_params in models:
        t0 = time.perf_counter()
        if isinstance(model, ItemKNNRecommender):
            model.fit(train_df, n_users=n_train_users, n_items=n_train_items)
            best_epoch = 0
        else:
            # Always early-stop on val_df (never on test)
            model.fit(train_df, n_users=n_train_users, n_items=n_train_items, val_df=val_df)
            best_epoch = model.best_epoch_
        fit_ms = (time.perf_counter() - t0) * 1000.0

        # Axis A — Explicit Rating Prediction (RMSE / MAE)
        preds = model.predict_ratings(eval_u, eval_i)
        eval_rmse = rmse(eval_r, preds)
        eval_mae = mae(eval_r, preds)

        # Axis B & C — Full-Catalog Top-10 Ranking
        t1 = time.perf_counter()
        recs = model.recommend_for_users(eval_users, seen_by_user=seen_by_user, k=k)
        infer_total_ms = (time.perf_counter() - t1) * 1000.0
        ms_per_user = infer_total_ms / max(len(eval_users), 1)

        all_metrics: Dict[str, float] = {
            "rmse": eval_rmse,
            "mae": eval_mae,
            "fit_ms": round(fit_ms, 2),
            "infer_total_ms": round(infer_total_ms, 2),
            "infer_ms_per_user": round(ms_per_user, 4),
        }
        if best_epoch > 0:
            all_metrics["best_epoch"] = float(best_epoch)

        per_threshold_results: Dict[str, Dict[str, float]] = {}
        for t in thresholds:
            res = evaluate_top_k(
                recommendations=recs,
                ground_truth=gt_by_thresh[t],
                train_item_counts=train_item_counts,
                catalog_size=n_train_items,
                k=k,
                item_vectors=shared_item_vecs,
            )
            per_threshold_results[f"ge_{int(t)}"] = res
            prefix = "" if t == primary_t else f"s{int(t)}_"
            for mk, mv in res.items():
                all_metrics[f"{prefix}{mk}"] = mv

        params = {
            "experiment_id": exp_id,
            "model_name": run_name,
            "split": split,
            "split_hash": manifest["split_hash"],
            "top_k": k,
            **model_params,
        }
        with start_sieve_run(
            run_name=f"{run_name}_{split}",
            params=params,
            experiment_name=cfg["project"]["experiment_name"],
            tags={"phase": "phase_02_part_02", "experiment_id": exp_id, "split": split},
        ):
            log_metrics_and_artifacts(all_metrics)

        summary_rows.append(
            {
                "model": run_name,
                "split": split,
                "best_epoch": best_epoch,
                "rmse": eval_rmse,
                "mae": eval_mae,
                "fit_ms": all_metrics["fit_ms"],
                "infer_ms_per_user": all_metrics["infer_ms_per_user"],
                "ge_4": per_threshold_results["ge_4"],
                "ge_5": per_threshold_results["ge_5"],
            }
        )

    # Print Axis A (Explicit Prediction) table
    axis_a_lines = [
        f"\n### Axis A — Explicit Rating Prediction (split={split}, n_ratings={len(eval_df)})",
        "| Model | RMSE | MAE | Best Epoch | Fit (s) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in summary_rows:
        ep = str(r["best_epoch"]) if r["best_epoch"] > 0 else "—"
        axis_a_lines.append(
            f"| `{r['model']}` | {r['rmse']:.4f} | {r['mae']:.4f} | {ep} | {r['fit_ms']/1000:.2f}s |"
        )
    axis_a_md = "\n".join(axis_a_lines)

    def _format_rank_table(thresh_key: str, label: str) -> str:
        lines = [
            f"\n### {label} (split={split}, K={k}, full catalog={n_train_items})",
            "| Model | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | Novelty | ARP | ms/user |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in summary_rows:
            m = r[thresh_key]
            lines.append(
                f"| `{r['model']}` | {m[f'precision_at_{k}']:.4f} | {m[f'recall_at_{k}']:.4f} | "
                f"{m[f'ndcg_at_{k}']:.4f} | {m[f'map_at_{k}']:.4f} | {m[f'coverage_at_{k}']*100:.2f}% | "
                f"{m[f'ild_at_{k}']:.4f} | {m[f'novelty_at_{k}']:.3f} | {m[f'arp_at_{k}']:.1f} | "
                f"{r['infer_ms_per_user']:.4f} |"
            )
        return "\n".join(lines)

    t4_md = _format_rank_table("ge_4", "Axis B/C — Primary Relevance Threshold (Rating >= 4.0)")
    t5_md = _format_rank_table("ge_5", "Axis B/C — Sensitivity Relevance Threshold (Rating >= 5.0)")

    print(axis_a_md)
    print(t4_md)
    print(t5_md)
    print("\n[Ref from Part 1] E01a_pop_count (val, >=4.0): Recall@10=0.0488 | NDCG@10=0.0566 | Cov@10=3.25% | ARP=2311.3")

    json_path = REPORT_DIR / f"phase2_part2_cf_mf_{split}.json"
    md_path = REPORT_DIR / f"phase2_part2_cf_mf_{split}.md"
    json_path.write_text(
        json.dumps({"split": split, "split_hash": manifest["split_hash"], "results": summary_rows}, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(f"# Sieve — Phase 02, Part 2: Item-KNN & Biased MF ({split})\n{axis_a_md}\n{t4_md}\n{t5_md}\n", encoding="utf-8")
    print(f"\n[saved] {json_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run_phase2_part2(split=args.split)