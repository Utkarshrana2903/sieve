import argparse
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


def compute_recall_at_k(
    recs: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    k: int,
) -> float:
    scores: List[float] = []
    for u, rel_items in ground_truth.items():
        if not rel_items:
            continue
        top_k = recs.get(u, [])[:k]
        hits = sum(1 for item in top_k if item in rel_items)
        scores.append(hits / len(rel_items))
    return float(np.mean(scores)) if scores else 0.0


def run_phase3_part4(split: str = "val", config_path: Path = DEFAULT_CONFIG) -> None:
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

    # Shared TF-IDF vectors so ILD@10 is directly comparable across all phases
    shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t)
    shared_tfidf.fit(train_df, movies_df, n_train_items=n_train_items)
    shared_item_vecs = shared_tfidf.train_item_vectors_

    experiments = [
        (
            "E06a_two_tower_infonce_d64",
            "E06a",
            TwoTowerRecommender(
                embed_dim=64,
                hidden_dims=(128,),
                dropout=0.2,
                temperature=0.2,
                use_log_q=False,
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
            {"model_family": "two_tower", "embed_dim": 64, "temperature": 0.2, "use_log_q": False, "use_content": True, "batch_size": 1024},
        ),
        (
            "E06b_two_tower_logq_d64",
            "E06b",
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
            {"model_family": "two_tower", "embed_dim": 64, "temperature": 0.2, "use_log_q": True, "use_content": True, "batch_size": 1024},
        ),
    ]

    summary_rows: List[dict] = []
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    device_name = str(experiments[0][2].device)

    best_ndcg = -1.0
    best_model_name = ""
    best_embeddings = None

    print(
        f"\n=== Sieve — Phase 03, Part 4: Two-Tower Neural Retrieval (E06) "
        f"(split={split}, device={device_name}, split_hash={manifest['split_hash']}) ==="
    )

    for run_name, exp_id, model, model_params in experiments:
        t0 = time.perf_counter()
        model.fit(
            train_df,
            n_users=n_train_users,
            n_items=n_train_items,
            movies_df=movies_df,
            val_ground_truth=val_gt_primary,
            seen_by_user=train_seen,
            eval_k=k,
        )
        fit_ms = (time.perf_counter() - t0) * 1000.0

        # Retrieve top 100 candidates once to evaluate Stage-1 Recall@50/100 and Top-10 ranking
        t1 = time.perf_counter()
        recs_100 = model.recommend_for_users(eval_users, seen_by_user=seen_by_user, k=100)
        infer_total_ms = (time.perf_counter() - t1) * 1000.0
        ms_per_user = infer_total_ms / max(len(eval_users), 1)

        recs_10 = {u: items[:k] for u, items in recs_100.items()}

        all_metrics: Dict[str, float] = {
            "best_epoch": float(model.best_epoch_),
            "final_infonce_loss": round(model.history_[-1][1], 4),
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

        if per_threshold_results["ge_4"][f"ndcg_at_{k}"] > best_ndcg:
            best_ndcg = per_threshold_results["ge_4"][f"ndcg_at_{k}"]
            best_model_name = run_name
            best_embeddings = model.export_embeddings()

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
            tags={"phase": "phase_03_part_04", "experiment_id": exp_id, "split": split},
        ):
            log_metrics_and_artifacts(all_metrics)

        summary_rows.append(
            {
                "model": run_name,
                "split": split,
                "device": str(model.device),
                "best_epoch": model.best_epoch_,
                "final_infonce_loss": all_metrics["final_infonce_loss"],
                "fit_ms": all_metrics["fit_ms"],
                "infer_ms_per_user": all_metrics["infer_ms_per_user"],
                "ge_4": per_threshold_results["ge_4"],
                "ge_5": per_threshold_results["ge_5"],
            }
        )

    if split == "val" and best_embeddings is not None:
        emb_path = MODEL_DIR / "phase3_part4_two_tower_embeddings.npz"
        u_vecs, i_vecs = best_embeddings
        np.savez_compressed(
            emb_path,
            user_embeddings=u_vecs,
            item_embeddings=i_vecs,
            model_name=np.array(best_model_name),
            split_hash=np.array(manifest["split_hash"]),
        )
        print(f"[saved FAISS-ready embeddings] {emb_path} (winner={best_model_name}, shape={u_vecs.shape}/{i_vecs.shape})")

    def _format_rank_table(thresh_key: str, label: str) -> str:
        lines = [
            f"\n### {label} (split={split}, full catalog={n_train_items})",
            "| Model | Ep | Fit (s) | R@10 | NDCG@10 | R@50 | R@100 | Cov@10 | ILD@10 | ARP | ms/user |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for r in summary_rows:
            m = r[thresh_key]
            lines.append(
                f"| `{r['model']}` | {r['best_epoch']} | {r['fit_ms']/1000:.2f}s | "
                f"{m[f'recall_at_{k}']:.4f} | {m[f'ndcg_at_{k}']:.4f} | "
                f"{m['recall_at_50']:.4f} | {m['recall_at_100']:.4f} | "
                f"{m[f'coverage_at_{k}']*100:.2f}% | {m[f'ild_at_{k}']:.4f} | {m[f'arp_at_{k}']:.1f} | {r['infer_ms_per_user']:.4f} |"
            )
        return "\n".join(lines)

    t4_md = _format_rank_table("ge_4", "Stage-1 Retrieval & Top-10 Ranking — Primary Relevance (Rating >= 4.0)")
    t5_md = _format_rank_table("ge_5", "Stage-1 Retrieval & Top-10 Ranking — Sensitivity (Rating >= 5.0)")

    print(t4_md)
    print(t5_md)
    print("\n[Ref — Part 3 T3_torch_bpr_cosine_d128 (val, >=4.0)] R@10=0.0993 | NDCG@10=0.0880 | Cov@10=42.60% | ARP=1282.7")

    json_path = REPORT_DIR / f"phase3_part4_two_tower_{split}.json"
    md_path = REPORT_DIR / f"phase3_part4_two_tower_{split}.md"
    json_path.write_text(
        json.dumps({"split": split, "split_hash": manifest["split_hash"], "results": summary_rows}, indent=2),
        encoding="utf-8",
    )
    md_path.write_text(f"# Sieve — Phase 03, Part 4: Two-Tower Retrieval ({split})\n{t4_md}\n{t5_md}\n", encoding="utf-8")
    print(f"\n[saved] {json_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run_phase3_part4(split=args.split)