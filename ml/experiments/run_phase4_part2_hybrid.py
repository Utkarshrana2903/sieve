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
from ml.models.hybrid.gating import (
    FixedHybridBlender,
    HeuristicHybridBlender,
    LearnedNeuralGateBlender,
    blend_normalized_scores,
    build_item_genre_matrix,
    extract_user_gate_features,
    zscore_normalize_rows,
)
from ml.models.hybrid.profiles import (
    InductiveCFFoldInScorer,
    SmoothedContentScorer,
    _top_k_from_scores,
    build_popularity_prior,
    build_truncated_histories,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = ROOT_DIR / "ml" / "config" / "base_ml1m.yaml"
REPORT_DIR = ROOT_DIR / "artifacts" / "reports"
MODEL_DIR = ROOT_DIR / "artifacts" / "models"


def build_ground_truth(df: pd.DataFrame, threshold: float) -> Dict[int, Set[int]]:
    pos = df[(df["item_idx"] >= 0) & (df["rating"] >= threshold)]
    return pos.groupby("user_idx")["item_idx"].apply(set).to_dict()


def _load_e06b_item_embeddings(expected_split_hash: str) -> np.ndarray:
    for path in (
        MODEL_DIR / "milestone_m3_e06b_embeddings.npz",
        MODEL_DIR / "phase3_part4_two_tower_embeddings.npz",
    ):
        if path.exists():
            data = np.load(path, allow_pickle=False)
            assert str(data["split_hash"]) == expected_split_hash
            return data["item_embeddings"].astype(np.float32)
    raise FileNotFoundError("Missing E06b embeddings (.npz). Run Milestone M3 first.")


def run_phase4_part2(split: str = "val", config_path: Path = DEFAULT_CONFIG) -> None:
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

    # Base modalities (fit strictly on train.parquet)
    shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t)
    shared_tfidf.fit(train_df, movies_df, n_train_items=n_train_items)
    shared_item_vecs = shared_tfidf.train_item_vectors_
    item_genre_mat = build_item_genre_matrix(movies_df, n_train_items)

    e06b_item_vecs = _load_e06b_item_embeddings(manifest["split_hash"])
    cf_scorer = InductiveCFFoldInScorer(
        item_embeddings=e06b_item_vecs,
        global_mean=global_mean,
        popularity_prior=pop_prior,
        m0=5.0,
    )
    content_scorer = SmoothedContentScorer(
        item_vectors=shared_item_vecs,
        global_mean=global_mean,
        popularity_prior=pop_prior,
        m0=5.0,
        prior_gamma=0.35,
    )

    print(
        f"\n=== Sieve — Phase 04, Part 2: Adaptive Hybrid Weighting (E07) "
        f"(split={split}, split_hash={manifest['split_hash']}) ==="
    )

    # Train E07c Learned Neural Gate strictly on internal train.parquet split
    t_gate = time.perf_counter()
    neural_gate = LearnedNeuralGateBlender(
        hidden_dim=16, lr=5e-3, weight_decay=1e-3, n_epochs=25, batch_size=1024, seed=seed
    )
    neural_gate.fit_on_train_split(
        train_df=train_df,
        cf_scorer=cf_scorer,
        content_scorer=content_scorer,
        item_genre_matrix=item_genre_mat,
        global_mean=global_mean,
        n_items=n_train_items,
        relevance_threshold=primary_t,
    )
    gate_fit_s = time.perf_counter() - t_gate
    gate_ckpt = MODEL_DIR / "phase4_part2_neural_gate.pt"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    neural_gate.save(gate_ckpt)
    print(
        f"[E07c Neural Gate trained strictly on train.parquet] {gate_fit_s:.2f}s | "
        f"loss: {neural_gate.loss_history_[0]:.4f} -> {neural_gate.loss_history_[-1]:.4f} | saved={gate_ckpt}"
    )

    blenders = [
        ("Pure Content (a=0.00)", "pure_content", FixedHybridBlender(alpha=0.00)),
        ("Pure Inductive CF (a=1.00)", "pure_cf", FixedHybridBlender(alpha=1.00)),
        ("E07a Fixed (a=0.25)", "e07a_a025", FixedHybridBlender(alpha=0.25)),
        ("E07a Fixed (a=0.50)", "e07a_a050", FixedHybridBlender(alpha=0.50)),
        ("E07a Fixed (a=0.75)", "e07a_a075", FixedHybridBlender(alpha=0.75)),
        ("E07b Heuristic (c=2)", "e07b_c2", HeuristicHybridBlender(c=2.0)),
        ("E07b Heuristic (c=5)", "e07b_c5", HeuristicHybridBlender(c=5.0)),
        ("E07b Heuristic (c=10)", "e07b_c10", HeuristicHybridBlender(c=10.0)),
        ("E07c Neural Gate (6-sig)", "e07c_gate", neural_gate),
    ]

    regimes: List[Tuple[str, Optional[int]]] = [
        ("n=0", 0),
        ("n=1", 1),
        ("n=2", 2),
        ("n=5", 5),
        ("n=10", 10),
        ("n=16+ (full)", None),
    ]

    all_rows: List[dict] = []
    gate_alpha_diag: List[dict] = []

    for regime_label, max_n in regimes:
        histories, seen_by_user = build_truncated_histories(train_df, max_n=max_n)
        if split == "test" and max_n is None:
            val_mapped = val_df[val_df["item_idx"] >= 0]
            for u, items in val_mapped.groupby("user_idx")["item_idx"].apply(set).items():
                seen_by_user.setdefault(int(u), set()).update(items)

        # Precompute per-user z-scored CF and Content matrices ONCE per regime
        cf_z = zscore_normalize_rows(cf_scorer.score_users(eval_users, histories))
        ct_z = zscore_normalize_rows(content_scorer.score_users(eval_users, histories))
        u_feats = extract_user_gate_features(
            user_indices=eval_users,
            histories=histories,
            cf_z_scores=cf_z,
            content_z_scores=ct_z,
            item_genre_matrix=item_genre_mat,
            global_mean=global_mean,
        )

        for model_label, model_key, blender in blenders:
            t0 = time.perf_counter()
            if isinstance(blender, LearnedNeuralGateBlender):
                alphas = blender.predict_alphas(eval_users, histories, user_features=u_feats)
                gate_alpha_diag.append(
                    {
                        "regime": regime_label,
                        "mean_alpha": round(float(np.mean(alphas)), 4),
                        "std_alpha": round(float(np.std(alphas)), 4),
                        "p10_alpha": round(float(np.percentile(alphas, 10)), 4),
                        "p90_alpha": round(float(np.percentile(alphas, 90)), 4),
                    }
                )
            else:
                alphas = blender.predict_alphas(eval_users, histories)

            blended_scores = blend_normalized_scores(cf_z, ct_z, alphas)
            recs = _top_k_from_scores(blended_scores, eval_users, seen_by_user, k=k)
            blend_ms_per_user = ((time.perf_counter() - t0) * 1000.0) / max(len(eval_users), 1)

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

            all_rows.append(
                {
                    "regime": regime_label,
                    "max_n": -1 if max_n is None else max_n,
                    "model": model_label,
                    "model_key": model_key,
                    "mean_alpha": round(float(np.mean(alphas)), 4),
                    "blend_ms_per_user": round(blend_ms_per_user, 4),
                    "ge_4": res4,
                    "ge_5": res5,
                }
            )

    # Log macro-summary per model to MLflow (keeps tracking clean & readable)
    model_names = [m[0] for m in blenders]
    model_keys = {m[0]: m[1] for m in blenders}
    lookup4 = {(r["model"], r["regime"]): r["ge_4"] for r in all_rows}
    lookup5 = {(r["model"], r["regime"]): r["ge_5"] for r in all_rows}

    sparse_regs = ["n=1", "n=2", "n=5", "n=10"]
    active_regs = ["n=1", "n=2", "n=5", "n=10", "n=16+ (full)"]

    for m in model_names:
        sparse_avg4 = float(np.mean([lookup4[(m, reg)]["ndcg_at_10"] for reg in sparse_regs]))
        macro_avg4 = float(np.mean([lookup4[(m, reg)]["ndcg_at_10"] for reg in active_regs]))
        macro_avg5 = float(np.mean([lookup5[(m, reg)]["ndcg_at_10"] for reg in active_regs]))
        full4 = lookup4[(m, "n=16+ (full)")]

        with start_sieve_run(
            run_name=f"P4P2_{model_keys[m]}_{split}",
            params={
                "phase": "phase_04_part_02",
                "model": m,
                "split": split,
                "split_hash": manifest["split_hash"],
                "seed": seed,
            },
            experiment_name=cfg["project"]["experiment_name"],
            tags={"phase": "phase_04_part_02", "model": model_keys[m], "split": split},
        ):
            log_metrics_and_artifacts(
                {
                    "sparse_avg_ndcg_at_10": round(sparse_avg4, 4),
                    "macro_avg_ndcg_at_10": round(macro_avg4, 4),
                    "s5_macro_avg_ndcg_at_10": round(macro_avg5, 4),
                    "full_ndcg_at_10": full4["ndcg_at_10"],
                    "full_coverage_at_10": full4["coverage_at_10"],
                    "full_ild_at_10": full4["ild_at_10"],
                    "full_arp_at_10": full4["arp_at_10"],
                }
            )

    def _format_pivot(lookup: dict, title: str) -> str:
        lines = [
            f"\n### {title}",
            "| Model | n=1 | n=2 | n=5 | n=10 | n=16+ | Sparse Avg (1-10) | Macro Avg (1-16+) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for m in model_names:
            vals = [lookup[(m, reg)]["ndcg_at_10"] for reg in active_regs]
            s_avg = float(np.mean(vals[:4]))
            m_avg = float(np.mean(vals))
            cells = " | ".join(f"{v:.4f}" for v in vals)
            lines.append(f"| `{m}` | {cells} | **{s_avg:.4f}** | **{m_avg:.4f}** |")
        return "\n".join(lines)

    def _format_beyond_rel() -> str:
        lines = [
            f"\n### Beyond-Relevance Snapshot at Key Regimes (Primary >= 4.0★, split={split})",
            "| Model | n=2 (Cov / ILD / ARP) | n=10 (Cov / ILD / ARP) | n=16+ (Cov / ILD / ARP) |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for m in model_names:
            r2 = lookup4[(m, "n=2")]
            r10 = lookup4[(m, "n=10")]
            rf = lookup4[(m, "n=16+ (full)")]
            lines.append(
                f"| `{m}` | "
                f"{r2['coverage_at_10']*100:.1f}% / {r2['ild_at_10']:.3f} / {r2['arp_at_10']:.0f} | "
                f"{r10['coverage_at_10']*100:.1f}% / {r10['ild_at_10']:.3f} / {r10['arp_at_10']:.0f} | "
                f"{rf['coverage_at_10']*100:.1f}% / {rf['ild_at_10']:.3f} / {rf['arp_at_10']:.0f} |"
            )
        return "\n".join(lines)

    def _format_gate_diag() -> str:
        lines = [
            "\n### E07c Learned Neural Gate — Predicted alpha_u Distribution by Regime",
            "| Regime | Mean alpha_u | Std alpha_u | P10 alpha_u | P90 alpha_u |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for d in gate_alpha_diag:
            lines.append(
                f"| {d['regime']} | {d['mean_alpha']:.4f} | {d['std_alpha']:.4f} | "
                f"{d['p10_alpha']:.4f} | {d['p90_alpha']:.4f} |"
            )
        return "\n".join(lines)

    p4_md = _format_pivot(lookup4, f"Adaptive Hybrid NDCG@10 — Primary Relevance (>= 4.0★, split={split})")
    p5_md = _format_pivot(lookup5, f"Adaptive Hybrid NDCG@10 — Strict Favorites (>= 5.0★, split={split})")
    br_md = _format_beyond_rel()
    gd_md = _format_gate_diag()

    print(p4_md)
    print(p5_md)
    print(br_md)
    print(gd_md)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / f"phase4_part2_hybrid_{split}.json"
    md_path = REPORT_DIR / f"phase4_part2_hybrid_{split}.md"
    json_path.write_text(
        json.dumps(
            {
                "split": split,
                "split_hash": manifest["split_hash"],
                "gate_loss_history": neural_gate.loss_history_,
                "gate_alpha_diagnostics": gate_alpha_diag,
                "results": all_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    md_path.write_text(
        f"# Sieve — Phase 04, Part 2: Adaptive Hybrid Weighting Benchmark ({split})\n"
        f"{p4_md}\n{p5_md}\n{br_md}\n{gd_md}\n",
        encoding="utf-8",
    )
    print(f"\n[saved] {json_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run_phase4_part2(split=args.split)