import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import yaml

from ml.evaluation.metrics import evaluate_top_k
from ml.experiments.tracker import log_metrics_and_artifacts, start_sieve_run
from ml.models.baselines.tfidf_content import TFIDFContentRecommender
from ml.models.hybrid.profiles import (
    InductiveCFFoldInScorer,
    SmoothedContentScorer,
    build_popularity_prior,
    build_truncated_histories,
    _top_k_from_scores,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = ROOT_DIR / "ml" / "config" / "base_ml1m.yaml"
REPORT_DIR = ROOT_DIR / "artifacts" / "reports"
MODEL_DIR = ROOT_DIR / "artifacts" / "models"


def build_ground_truth(df: pd.DataFrame, threshold: float) -> Dict[int, Set[int]]:
    pos = df[(df["item_idx"] >= 0) & (df["rating"] >= threshold)]
    return pos.groupby("user_idx")["item_idx"].apply(set).to_dict()


def _load_e06b_item_embeddings(expected_split_hash: str) -> np.ndarray:
    candidates = [
        MODEL_DIR / "milestone_m3_e06b_embeddings.npz",
        MODEL_DIR / "phase3_part4_two_tower_embeddings.npz",
    ]
    for path in candidates:
        if path.exists():
            data = np.load(path, allow_pickle=False)
            assert str(data["split_hash"]) == expected_split_hash, (
                f"split_hash mismatch in {path}: {data['split_hash']} != {expected_split_hash}"
            )
            print(f"[loaded frozen E06b item embeddings] {path} shape={data['item_embeddings'].shape}")
            return data["item_embeddings"].astype(np.float32)
    raise FileNotFoundError(
        "Missing E06b embeddings (.npz). Run Phase 03 Part 4 or Milestone M3 first."
    )


def run_phase4_part1(split: str = "val", config_path: Path = DEFAULT_CONFIG) -> None:
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proc_dir = ROOT_DIR / cfg["dataset"]["processed_dir"]
    manifest = json.loads((proc_dir / "split_manifest.json").read_text(encoding="utf-8"))
    k = int(cfg["evaluation"]["top_k"])
    primary_t = float(cfg["evaluation"]["relevance_threshold"])
    seed = int(cfg["project"]["seed"])

    train_df = pd.read_parquet(proc_dir / "train.parquet")
    val_df = pd.read_parquet(proc_dir / "val.parquet")
    eval_df = val_df if split == "val" else pd.read_parquet(proc_dir / "test.parquet")
    movies_df = pd.read_parquet(proc_dir / "movies.parquet")

    n_train_items = int(manifest["n_train_items"])
    global_mean = float(train_df["rating"].mean())
    train_item_counts = train_df["item_idx"].value_counts().to_dict()
    _, pop_prior = build_popularity_prior(train_df, n_train_items)

    gt_primary = build_ground_truth(eval_df, primary_t)
    gt_strict = build_ground_truth(eval_df, 5.0)
    eval_users = sorted(set(gt_primary.keys()) | set(gt_strict.keys()))

    # Fit shared TF-IDF content matrix strictly on train/movies
    shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t)
    shared_tfidf.fit(train_df, movies_df, n_train_items=n_train_items)
    shared_item_vecs = shared_tfidf.train_item_vectors_

    # Load frozen E06b item embeddings (trained strictly on train.parquet)
    e06b_item_vecs = _load_e06b_item_embeddings(manifest["split_hash"])

    smoothed_tfidf = SmoothedContentScorer(
        item_vectors=shared_item_vecs,
        global_mean=global_mean,
        popularity_prior=pop_prior,
        m0=5.0,
        prior_gamma=0.0,
    )
    quality_content = SmoothedContentScorer(
        item_vectors=shared_item_vecs,
        global_mean=global_mean,
        popularity_prior=pop_prior,
        m0=5.0,
        prior_gamma=0.35,
    )
    inductive_cf = InductiveCFFoldInScorer(
        item_embeddings=e06b_item_vecs,
        global_mean=global_mean,
        popularity_prior=pop_prior,
        m0=5.0,
    )

    regimes: List[Tuple[str, Optional[int]]] = [
        ("n=0", 0),
        ("n=1", 1),
        ("n=2", 2),
        ("n=5", 5),
        ("n=10", 10),
        ("n=16+ (full)", None),
    ]

    print(
        f"\n=== Sieve — Phase 04, Part 1: Content-Aware Profiles & Cold-Start Truncation "
        f"(split={split}, split_hash={manifest['split_hash']}) ==="
    )

    all_rows: List[dict] = []
    pop_scores_matrix = np.broadcast_to(pop_prior[None, :], (len(eval_users), n_train_items))

    for regime_label, max_n in regimes:
        histories, seen_by_user = build_truncated_histories(train_df, max_n=max_n)

        # On test split with full history, also mask val items to match M2/M3 protocol
        if split == "test" and max_n is None:
            val_mapped = val_df[val_df["item_idx"] >= 0]
            for u, items in val_mapped.groupby("user_idx")["item_idx"].apply(set).items():
                seen_by_user.setdefault(int(u), set()).update(items)

        model_specs = [
            ("Popularity (E01a)", "pop"),
            ("Smoothed TF-IDF (g=0.0)", "smoothed_tfidf"),
            ("Quality Content (g=0.35)", "quality_content"),
            ("Inductive CF Fold-In (E06b)", "inductive_cf"),
        ]

        for model_label, model_key in model_specs:
            t0 = time.perf_counter()
            if model_key == "pop":
                recs = _top_k_from_scores(pop_scores_matrix, eval_users, seen_by_user, k=k)
            elif model_key == "smoothed_tfidf":
                recs = smoothed_tfidf.recommend_for_users(eval_users, histories, seen_by_user, k=k)
            elif model_key == "quality_content":
                recs = quality_content.recommend_for_users(eval_users, histories, seen_by_user, k=k)
            else:
                recs = inductive_cf.recommend_for_users(eval_users, histories, seen_by_user, k=k)
            ms_per_user = ((time.perf_counter() - t0) * 1000.0) / max(len(eval_users), 1)

            res4 = evaluate_top_k(
                recommendations=recs,
                ground_truth=gt_primary,
                train_item_counts=train_item_counts,
                catalog_size=n_train_items,
                k=k,
                item_vectors=shared_item_vecs,
            )
            res5 = evaluate_top_k(
                recommendations=recs,
                ground_truth=gt_strict,
                train_item_counts=train_item_counts,
                catalog_size=n_train_items,
                k=k,
                item_vectors=shared_item_vecs,
            )

            row = {
                "regime": regime_label,
                "max_n": -1 if max_n is None else max_n,
                "model": model_label,
                "model_key": model_key,
                "ms_per_user": round(ms_per_user, 4),
                "ge_4": res4,
                "ge_5": res5,
            }
            all_rows.append(row)

            with start_sieve_run(
                run_name=f"P4P1_{model_key}_{regime_label.replace(' ', '_')}_{split}",
                params={
                    "phase": "phase_04_part_01",
                    "model": model_label,
                    "regime": regime_label,
                    "max_n": -1 if max_n is None else max_n,
                    "split": split,
                    "split_hash": manifest["split_hash"],
                    "seed": seed,
                },
                experiment_name=cfg["project"]["experiment_name"],
                tags={"phase": "phase_04_part_01", "model": model_key, "regime": regime_label, "split": split},
            ):
                log_metrics_and_artifacts(
                    {
                        "ndcg_at_10": res4["ndcg_at_10"],
                        "recall_at_10": res4["recall_at_10"],
                        "coverage_at_10": res4["coverage_at_10"],
                        "ild_at_10": res4["ild_at_10"],
                        "arp_at_10": res4["arp_at_10"],
                        "s5_ndcg_at_10": res5["ndcg_at_10"],
                        "ms_per_user": row["ms_per_user"],
                    }
                )

    # --- Format Summary Tables ---
    def _format_ndcg_pivot(thresh_key: str, title: str) -> str:
        model_names = [
            "Popularity (E01a)",
            "Smoothed TF-IDF (g=0.0)",
            "Quality Content (g=0.35)",
            "Inductive CF Fold-In (E06b)",
        ]
        lookup = {(r["model"], r["regime"]): r[thresh_key]["ndcg_at_10"] for r in all_rows}
        lines = [
            f"\n### {title}",
            "| Model | n=0 | n=1 | n=2 | n=5 | n=10 | n=16+ (full) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for m in model_names:
            vals = " | ".join(f"{lookup[(m, reg)]:.4f}" for reg, _ in regimes)
            lines.append(f"| `{m}` | {vals} |")
        return "\n".join(lines)

    def _format_detail_table() -> str:
        lines = [
            f"\n### Detailed Metrics Across Regimes (Primary >= 4.0★, split={split})",
            "| Regime | Model | Recall@10 | NDCG@10 | Cov@10 | ILD@10 | ARP | ms/user |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in all_rows:
            m = r["ge_4"]
            lines.append(
                f"| {r['regime']} | `{r['model']}` | {m['recall_at_10']:.4f} | {m['ndcg_at_10']:.4f} | "
                f"{m['coverage_at_10']*100:.2f}% | {m['ild_at_10']:.4f} | {m['arp_at_10']:.1f} | {r['ms_per_user']:.4f} |"
            )
        return "\n".join(lines)

    pivot4 = _format_ndcg_pivot("ge_4", f"NDCG@10 Cold-Start Curve — Primary Relevance (>= 4.0★, split={split})")
    pivot5 = _format_ndcg_pivot("ge_5", f"NDCG@10 Cold-Start Curve — Strict Favorites (>= 5.0★, split={split})")
    detail = _format_detail_table()

    print(pivot4)
    print(pivot5)
    print(detail)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / f"phase4_part1_cold_start_{split}.json"
    md_path = REPORT_DIR / f"phase4_part1_cold_start_{split}.md"
    json_path.write_text(
        json.dumps({"split": split, "split_hash": manifest["split_hash"], "results": all_rows}, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(
        f"# Sieve — Phase 04, Part 1: Cold-Start Truncation Benchmark ({split})\n{pivot4}\n{pivot5}\n{detail}\n",
        encoding="utf-8",
    )
    print(f"\n[saved] {json_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run_phase4_part1(split=args.split)