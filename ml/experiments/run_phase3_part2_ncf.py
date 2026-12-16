import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import yaml

from ml.evaluation.metrics import evaluate_top_k
from ml.experiments.tracker import log_metrics_and_artifacts, start_sieve_run
from ml.models.baselines.tfidf_content import TFIDFContentRecommender
from ml.models.neural.ncf import NCFRecommender

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = ROOT_DIR / "ml" / "config" / "base_ml1m.yaml"
REPORT_DIR = ROOT_DIR / "artifacts" / "reports"


def build_seen_map(df: pd.DataFrame) -> Dict[int, Set[int]]:
    mapped = df[df["item_idx"] >= 0]
    return mapped.groupby("user_idx")["item_idx"].apply(set).to_dict()


def build_ground_truth(df: pd.DataFrame, threshold: float) -> Dict[int, Set[int]]:
    pos = df[(df["item_idx"] >= 0) & (df["rating"] >= threshold)]
    return pos.groupby("user_idx")["item_idx"].apply(set).to_dict()


def run_phase3_part2(split: str = "val", config_path: Path = DEFAULT_CONFIG) -> None:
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

    train_seen = build_seen_map(train_df)
    val_gt_primary = build_ground_truth(val_df, primary_t)

    if split == "val":
        seen_by_user = train_seen
    else:
        seen_by_user = build_seen_map(pd.concat([train_df, val_df], ignore_index=True))

    gt_by_thresh = {t: build_ground_truth(eval_df, t) for t in thresholds}
    eval_users = sorted(set().union(*[gt.keys() for gt in gt_by_thresh.values()]))

    # Shared TF-IDF vectors so ILD@10 is 100% comparable with earlier phases
    shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t)
    shared_tfidf.fit(train_df, movies_df, n_train_items=n_train_items)
    shared_item_vecs = shared_tfidf.train_item_vectors_

    models = [
        (
            "E05a_gmf_bce_d64",
            "E05a",
            NCFRecommender(
                arch="gmf",
                loss_type="bce",
                gmf_factors=64,
                num_negatives=4,
                lr=2e-3,
                weight_decay=1e-4,
                n_epochs=20,
                batch_size=4096,
                relevance_threshold=primary_t,
                eval_every=5,
                patience=3,
                seed=seed,
            ),
            {"model_family": "gmf", "loss_type": "bce", "gmf_factors": 64, "num_negatives": 4, "lr": 2e-3, "weight_decay": 1e-4},
        ),
        (
            "E05b_mlp_bce_d32",
            "E05b",
            NCFRecommender(
                arch="mlp",
                loss_type="bce",
                mlp_factors=32,
                mlp_layers=(64, 32, 16),
                dropout=0.2,
                num_negatives=4,
                lr=2e-3,
                weight_decay=1e-4,
                n_epochs=20,
                batch_size=4096,
                relevance_threshold=primary_t,
                eval_every=5,
                patience=3,
                seed=seed,
            ),
            {"model_family": "mlp", "loss_type": "bce", "mlp_factors": 32, "mlp_layers": "64-32-16", "dropout": 0.2, "num_negatives": 4, "lr": 2e-3},
        ),
        (
            "E05c_neumf_bce_d32",
            "E05c",
            NCFRecommender(
                arch="neumf",
                loss_type="bce",
                gmf_factors=32,
                mlp_factors=32,
                mlp_layers=(64, 32, 16),
                dropout=0.2,
                num_negatives=4,
                lr=2e-3,
                weight_decay=1e-4,
                n_epochs=20,
                batch_size=4096,
                relevance_threshold=primary_t,
                eval_every=5,
                patience=3,
                seed=seed,
            ),
            {"model_family": "neumf", "loss_type": "bce", "gmf_factors": 32, "mlp_factors": 32, "mlp_layers": "64-32-16", "dropout": 0.2, "num_negatives": 4},
        ),
        (
            "E05d_neumf_bpr_d32",
            "E05d",
            NCFRecommender(
                arch="neumf",
                loss_type="bpr",
                gmf_factors=32,
                mlp_factors=32,
                mlp_layers=(64, 32, 16),
                dropout=0.2,
                lr=2e-3,
                weight_decay=1e-4,
                n_epochs=20,
                batch_size=2048,
                relevance_threshold=primary_t,
                eval_every=5,
                patience=3,
                seed=seed,
            ),
            {"model_family": "neumf", "loss_type": "bpr", "gmf_factors": 32, "mlp_factors": 32, "mlp_layers": "64-32-16", "dropout": 0.2},
        ),
    ]

    summary_rows: List[dict] = []
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    device_name = str(models[0][2].device)

    print(
        f"\n=== Sieve — Phase 03, Part 2: Neural Collaborative Filtering (E05: GMF, MLP, NeuMF) "
        f"(split={split}, device={device_name}, split_hash={manifest['split_hash']}) ==="
    )

    for run_name, exp_id, model, model_params in models:
        t0 = time.perf_counter()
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
        recs = model.recommend_for_users(eval_users, seen_by_user=seen_by_user, k=k)
        infer_total_ms = (time.perf_counter() - t1) * 1000.0
        ms_per_user = infer_total_ms / max(len(eval_users), 1)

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
            "device": str(model.device),
            "top_k": k,
            "seed": seed,
            **model_params,
        }
        with start_sieve_run(
            run_name=f"{run_name}_{split}",
            params=params,
            experiment_name=cfg["project"]["experiment_name"],
            tags={"phase": "phase_03_part_02", "experiment_id": exp_id, "split": split},
        ):
            log_metrics_and_artifacts(all_metrics)

        summary_rows.append(
            {
                "model": run_name,
                "split": split,
                "device": str(model.device),
                "best_epoch": model.best_epoch_,
                "final_train_loss": all_metrics["final_train_loss"],
                "fit_ms": all_metrics["fit_ms"],
                "infer_ms_per_user": all_metrics["infer_ms_per_user"],
                "ge_4": per_threshold_results["ge_4"],
                "ge_5": per_threshold_results["ge_5"],
            }
        )

    def _format_rank_table(thresh_key: str, label: str) -> str:
        lines = [
            f"\n### {label} (split={split}, K={k}, full catalog={n_train_items})",
            "| Model | Ep | Fit (s) | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | ARP | ms/user |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in summary_rows:
            m = r[thresh_key]
            lines.append(
                f"| `{r['model']}` | {r['best_epoch']} | {r['fit_ms']/1000:.2f}s | "
                f"{m[f'precision_at_{k}']:.4f} | {m[f'recall_at_{k}']:.4f} | "
                f"{m[f'ndcg_at_{k}']:.4f} | {m[f'map_at_{k}']:.4f} | {m[f'coverage_at_{k}']*100:.2f}% | "
                f"{m[f'ild_at_{k}']:.4f} | {m[f'arp_at_{k}']:.1f} | {r['infer_ms_per_user']:.4f} |"
            )
        return "\n".join(lines)

    t4_md = _format_rank_table("ge_4", "Axis B/C — Primary Relevance Threshold (Rating >= 4.0)")
    t5_md = _format_rank_table("ge_5", "Axis B/C — Sensitivity Relevance Threshold (Rating >= 5.0)")

    print(t4_md)
    print(t5_md)
    print("\n[Linear MF Bar — Phase 03 Part 1 E04_torch_bpr (val, >=4.0)] Recall@10=0.0944 | NDCG@10=0.0857 | Cov@10=40.55% | ARP=1314.5 | 0.1148 ms/user")

    json_path = REPORT_DIR / f"phase3_part2_ncf_{split}.json"
    md_path = REPORT_DIR / f"phase3_part2_ncf_{split}.md"
    json_path.write_text(
        json.dumps({"split": split, "split_hash": manifest["split_hash"], "results": summary_rows}, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(f"# Sieve — Phase 03, Part 2: Neural Collaborative Filtering ({split})\n{t4_md}\n{t5_md}\n", encoding="utf-8")
    print(f"\n[saved] {json_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run_phase3_part2(split=args.split)