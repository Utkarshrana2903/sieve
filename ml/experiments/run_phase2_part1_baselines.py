import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd
import yaml

from ml.evaluation.metrics import evaluate_top_k
from ml.experiments.tracker import log_metrics_and_artifacts, start_sieve_run
from ml.models.baselines.popularity import PopularityRecommender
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


def run_week4(split: str = "val", config_path: Path = DEFAULT_CONFIG) -> None:
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proc_dir = ROOT_DIR / cfg["dataset"]["processed_dir"]
    manifest = json.loads((proc_dir / "split_manifest.json").read_text(encoding="utf-8"))
    k = int(cfg["evaluation"]["top_k"])
    thresholds = [float(t) for t in cfg["evaluation"].get("sensitivity_thresholds", [4.0, 5.0])]
    primary_t = float(cfg["evaluation"]["relevance_threshold"])

    train_df = pd.read_parquet(proc_dir / "train.parquet")
    val_df = pd.read_parquet(proc_dir / "val.parquet")
    eval_df = val_df if split == "val" else pd.read_parquet(proc_dir / "test.parquet")
    movies_df = pd.read_parquet(proc_dir / "movies.parquet")

    n_train_items = int(manifest["n_train_items"])
    train_item_counts = train_df["item_idx"].value_counts().to_dict()

    # Mask train for val; mask train U val for test (chronologically prior interactions)
    if split == "val":
        seen_by_user = build_seen_map(train_df)
    else:
        seen_by_user = build_seen_map(pd.concat([train_df, val_df], ignore_index=True))

    gt_by_thresh = {t: build_ground_truth(eval_df, t) for t in thresholds}
    eval_users = sorted(set().union(*[gt.keys() for gt in gt_by_thresh.values()]))

    # Fit shared TF-IDF item vectors once for consistent ILD@10 across all models
    shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t)
    shared_tfidf.fit(train_df, movies_df, n_train_items=n_train_items)
    shared_item_vecs = shared_tfidf.train_item_vectors_

    models = [
        ("E01a_pop_count", "E01", PopularityRecommender(mode="count"), {"mode": "count"}),
        (
            "E01b_pop_bayesian_m50",
            "E01",
            PopularityRecommender(mode="bayesian", bayesian_m=50.0),
            {"mode": "bayesian", "bayesian_m": 50.0},
        ),
        (
            "E02a_tfidf_positive",
            "E02",
            TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t),
            {"weighting": "positive", "genre_w": 1.0, "decade_w": 0.35, "title_w": 0.25},
        ),
        (
            "E02b_tfidf_centered",
            "E02",
            TFIDFContentRecommender(weighting="centered", relevance_threshold=primary_t),
            {"weighting": "centered", "genre_w": 1.0, "decade_w": 0.35, "title_w": 0.25},
        ),
    ]

    summary_rows: List[dict] = []
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n=== Sieve â€” Phase 02, Part 1 Baselines (split={split}, split_hash={manifest['split_hash']}) ===")

    for run_name, exp_id, model, model_params in models:
        t0 = time.perf_counter()
        if isinstance(model, PopularityRecommender):
            model.fit(train_df, n_items=n_train_items)
        else:
            model.fit(train_df, movies_df, n_train_items=n_train_items)
        fit_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        recs = model.recommend_for_users(eval_users, seen_by_user=seen_by_user, k=k)
        infer_total_ms = (time.perf_counter() - t1) * 1000.0
        ms_per_user = infer_total_ms / max(len(eval_users), 1)

        all_metrics: Dict[str, float] = {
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
            "top_k": k,
            **model_params,
        }
        with start_sieve_run(
            run_name=f"{run_name}_{split}",
            params=params,
            experiment_name=cfg["project"]["experiment_name"],
            tags={"phase": "phase_02_part_01", "experiment_id": exp_id, "split": split},
        ):
            log_metrics_and_artifacts(all_metrics)

        row = {
            "model": run_name,
            "split": split,
            "fit_ms": all_metrics["fit_ms"],
            "infer_ms_per_user": all_metrics["infer_ms_per_user"],
            "ge_4": per_threshold_results["ge_4"],
            "ge_5": per_threshold_results["ge_5"],
        }
        summary_rows.append(row)

    # Print clean comparison tables (Primary >= 4.0 and Sensitivity >= 5.0)
    def _format_table(thresh_key: str, label: str) -> str:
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

    t4_md = _format_table("ge_4", "Primary Relevance Threshold (Rating >= 4.0)")
    t5_md = _format_table("ge_5", "Sensitivity Relevance Threshold (Rating >= 5.0)")
    print(t4_md)
    print(t5_md)

    # FR-08 Similar Movies sanity check (including 1 zero-rating cold-start movie)
    cold_movies = movies_df[movies_df["item_idx"] == -1].head(1)
    cold_id = int(cold_movies.iloc[0]["movie_id"])
    cold_title = str(cold_movies.iloc[0]["title"])
    cold_genres = str(cold_movies.iloc[0]["genres"])

    print("\n--- FR-08 Similar Movies Sanity Check (TF-IDF Cosine) ---")
    for seed_id, tag in [(1, "Head Movie"), (cold_id, "Zero-Rating Cold-Start Movie")]:
        seed_row = movies_df[movies_df["movie_id"] == seed_id].iloc[0]
        print(f"\n[{tag}] {seed_row['title']} ({seed_row['genres']})")
        for mid, title, genres, sim in shared_tfidf.get_similar_movies(seed_id, k=5):
            print(f"  sim={sim:.3f} | {title} ({genres})")

    # Save reproducible JSON & Markdown reports
    json_path = REPORT_DIR / f"phase2_part1_baselines_{split}.json"
    md_path = REPORT_DIR / f"phase2_part1_baselines_{split}.md"
    json_path.write_text(
        json.dumps(
            {
                "split": split,
                "split_hash": manifest["split_hash"],
                "results": summary_rows,
                "cold_start_demo_movie": {"movie_id": cold_id, "title": cold_title, "genres": cold_genres},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    md_path.write_text(f"# Sieve â€” Part 1 Baselines ({split})\n{t4_md}\n{t5_md}\n", encoding="utf-8")
    print(f"\n[saved] {json_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run_week4(split=args.split)
