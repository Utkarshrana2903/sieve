import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

from ml.evaluation.metrics import evaluate_top_k
from ml.experiments.tracker import log_metrics_and_artifacts, start_sieve_run
from ml.models.baselines.tfidf_content import TFIDFContentRecommender
from ml.models.hybrid.gating import (
    LearnedNeuralGateBlender,
    NeuralGateMLP,
    blend_normalized_scores,
    build_item_genre_matrix,
    extract_user_gate_features,
    zscore_normalize_rows,
)
from ml.models.hybrid.mmr import MMRReranker
from ml.models.hybrid.profiles import (
    InductiveCFFoldInScorer,
    SmoothedContentScorer,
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


def _load_or_train_neural_gate(
    train_df: pd.DataFrame,
    cf_scorer: InductiveCFFoldInScorer,
    content_scorer: SmoothedContentScorer,
    item_genre_mat: np.ndarray,
    global_mean: float,
    n_items: int,
    primary_t: float,
    seed: int,
) -> LearnedNeuralGateBlender:
    ckpt_path = MODEL_DIR / "phase4_part2_neural_gate.pt"
    gate = LearnedNeuralGateBlender(hidden_dim=16, seed=seed)
    if ckpt_path.exists():
        payload = torch.load(str(ckpt_path), map_location=gate.device, weights_only=False)
        gate.hidden_dim = int(payload["hidden_dim"])
        gate.model_ = NeuralGateMLP(in_dim=6, hidden_dim=gate.hidden_dim).to(gate.device)
        gate.model_.load_state_dict(payload["state_dict"])
        gate.model_.eval()
        gate.feat_mean_ = np.asarray(payload["feat_mean"], dtype=np.float32)
        gate.feat_std_ = np.asarray(payload["feat_std"], dtype=np.float32)
        gate.loss_history_ = list(payload.get("loss_history", []))
        print(f"[loaded frozen E07c neural gate] {ckpt_path}")
        return gate

    print("[training E07c neural gate strictly on train.parquet]")
    gate.fit_on_train_split(
        train_df=train_df,
        cf_scorer=cf_scorer,
        content_scorer=content_scorer,
        item_genre_matrix=item_genre_mat,
        global_mean=global_mean,
        n_items=n_items,
        relevance_threshold=primary_t,
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    gate.save(ckpt_path)
    return gate


def run_phase4_part3(split: str = "val", config_path: Path = DEFAULT_CONFIG) -> None:
    if split not in ("val", "test"):
        raise ValueError("split must be 'val' or 'test'")

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proc_dir = ROOT_DIR / cfg["dataset"]["processed_dir"]
    manifest = json.loads((proc_dir / "split_manifest.json").read_text(encoding="utf-8"))
    k = int(cfg["evaluation"]["top_k"])
    primary_t = float(cfg["evaluation"]["relevance_threshold"])
    seed = int(cfg["project"]["seed"])
    candidate_m = 100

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

    # Fit shared TF-IDF matrix strictly on train/movies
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
    neural_gate = _load_or_train_neural_gate(
        train_df, cf_scorer, content_scorer, item_genre_mat, global_mean, n_train_items, primary_t, seed
    )
    reranker = MMRReranker(item_vectors=shared_item_vecs)

    lambdas = [1.00, 0.85, 0.75, 0.65, 0.50]
    regimes: List[Tuple[str, Optional[int]]] = [
        ("n=1", 1),
        ("n=2", 2),
        ("n=5", 5),
        ("n=10", 10),
        ("n=16+ (full)", None),
    ]

    print(
        f"\n=== Sieve — Phase 04, Part 3: Diversity-Aware MMR Reranking (E08) "
        f"(split={split}, M={candidate_m}, split_hash={manifest['split_hash']}) ==="
    )

    all_rows: List[dict] = []

    for regime_label, max_n in regimes:
        histories, seen_by_user = build_truncated_histories(train_df, max_n=max_n)
        if split == "test" and max_n is None:
            val_mapped = val_df[val_df["item_idx"] >= 0]
            for u, items in val_mapped.groupby("user_idx")["item_idx"].apply(set).items():
                seen_by_user.setdefault(int(u), set()).update(items)

        # Compute E07c blended relevance matrix ONCE per regime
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
        alphas = neural_gate.predict_alphas(eval_users, histories, user_features=u_feats)
        e07c_scores = blend_normalized_scores(cf_z, ct_z, alphas)

        for lam in lambdas:
            t0 = time.perf_counter()
            recs = reranker.rerank_from_score_matrix(
                scores=e07c_scores,
                user_indices=eval_users,
                seen_by_user=seen_by_user,
                k=k,
                candidate_m=candidate_m,
                lam=lam,
            )
            rerank_ms_per_user = ((time.perf_counter() - t0) * 1000.0) / max(len(eval_users), 1)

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
                    "lambda": lam,
                    "model": f"E08_mmr_lam{int(round(lam * 100)):03d}",
                    "rerank_ms_per_user": round(rerank_ms_per_user, 4),
                    "ge_4": res4,
                    "ge_5": res5,
                }
            )

    # Log macro summary per lambda to SQLite MLflow
    lookup4 = {(r["lambda"], r["regime"]): r for r in all_rows}
    sparse_regs = ["n=1", "n=2", "n=5", "n=10"]
    active_regs = [reg for reg, _ in regimes]

    for lam in lambdas:
        full_r = lookup4[(lam, "n=16+ (full)")]
        sparse_ndcg = float(np.mean([lookup4[(lam, reg)]["ge_4"]["ndcg_at_10"] for reg in sparse_regs]))
        macro_ndcg = float(np.mean([lookup4[(lam, reg)]["ge_4"]["ndcg_at_10"] for reg in active_regs]))
        macro_ild = float(np.mean([lookup4[(lam, reg)]["ge_4"]["ild_at_10"] for reg in active_regs]))

        with start_sieve_run(
            run_name=f"P4P3_E08_mmr_lam{int(round(lam * 100)):03d}_{split}",
            params={
                "phase": "phase_04_part_03",
                "lambda": lam,
                "candidate_m": candidate_m,
                "split": split,
                "split_hash": manifest["split_hash"],
                "seed": seed,
            },
            experiment_name=cfg["project"]["experiment_name"],
            tags={"phase": "phase_04_part_03", "lambda": str(lam), "split": split},
        ):
            log_metrics_and_artifacts(
                {
                    "full_ndcg_at_10": full_r["ge_4"]["ndcg_at_10"],
                    "full_recall_at_10": full_r["ge_4"]["recall_at_10"],
                    "full_ild_at_10": full_r["ge_4"]["ild_at_10"],
                    "full_coverage_at_10": full_r["ge_4"]["coverage_at_10"],
                    "full_arp_at_10": full_r["ge_4"]["arp_at_10"],
                    "full_s5_ndcg_at_10": full_r["ge_5"]["ndcg_at_10"],
                    "sparse_avg_ndcg_at_10": round(sparse_ndcg, 4),
                    "macro_avg_ndcg_at_10": round(macro_ndcg, 4),
                    "macro_avg_ild_at_10": round(macro_ild, 4),
                    "rerank_ms_per_user": full_r["rerank_ms_per_user"],
                }
            )

    # --- Format Reports ---
    base_full = lookup4[(1.00, "n=16+ (full)")]["ge_4"]
    base_ndcg = base_full["ndcg_at_10"]
    base_ild = base_full["ild_at_10"]

    def _format_pareto_full() -> str:
        lines = [
            f"\n### Table A — Relevance vs. Diversity Pareto Frontier (Full History n=16+, Primary >= 4.0★, split={split})",
            "| Model (lambda) | NDCG@10 (d%) | Recall@10 | 5★ NDCG@10 | ILD@10 (d%) | Cov@10 | ARP | ms/user |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for lam in lambdas:
            r = lookup4[(lam, "n=16+ (full)")]
            m4, m5 = r["ge_4"], r["ge_5"]
            d_ndcg = ((m4["ndcg_at_10"] - base_ndcg) / max(base_ndcg, 1e-9)) * 100.0
            d_ild = ((m4["ild_at_10"] - base_ild) / max(base_ild, 1e-9)) * 100.0
            lines.append(
                f"| `{r['model']}` (`{lam:.2f}`) | {m4['ndcg_at_10']:.4f} ({d_ndcg:+.1f}%) | "
                f"{m4['recall_at_10']:.4f} | {m5['ndcg_at_10']:.4f} | "
                f"{m4['ild_at_10']:.4f} ({d_ild:+.1f}%) | {m4['coverage_at_10']*100:.2f}% | "
                f"{m4['arp_at_10']:.1f} | {r['rerank_ms_per_user']:.4f} |"
            )
        return "\n".join(lines)

    def _format_regime_matrix() -> str:
        lines = [
            f"\n### Table B — Cold-to-Warm NDCG@10 & ILD@10 Across Regimes (Primary >= 4.0★, split={split})",
            "| Model (lambda) | n=2 (NDCG / ILD / Cov) | n=10 (NDCG / ILD / Cov) | Sparse Avg NDCG | Macro Avg NDCG | Macro Avg ILD |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        for lam in lambdas:
            r2 = lookup4[(lam, "n=2")]["ge_4"]
            r10 = lookup4[(lam, "n=10")]["ge_4"]
            s_ndcg = float(np.mean([lookup4[(lam, reg)]["ge_4"]["ndcg_at_10"] for reg in sparse_regs]))
            m_ndcg = float(np.mean([lookup4[(lam, reg)]["ge_4"]["ndcg_at_10"] for reg in active_regs]))
            m_ild = float(np.mean([lookup4[(lam, reg)]["ge_4"]["ild_at_10"] for reg in active_regs]))
            lines.append(
                f"| `E08_mmr_lam{int(round(lam * 100)):03d}` | "
                f"{r2['ndcg_at_10']:.4f} / {r2['ild_at_10']:.3f} / {r2['coverage_at_10']*100:.1f}% | "
                f"{r10['ndcg_at_10']:.4f} / {r10['ild_at_10']:.3f} / {r10['coverage_at_10']*100:.1f}% | "
                f"**{s_ndcg:.4f}** | **{m_ndcg:.4f}** | **{m_ild:.4f}** |"
            )
        return "\n".join(lines)

    ta_md = _format_pareto_full()
    tb_md = _format_regime_matrix()
    print(ta_md)
    print(tb_md)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / f"phase4_part3_mmr_{split}.json"
    md_path = REPORT_DIR / f"phase4_part3_mmr_{split}.md"
    json_path.write_text(
        json.dumps(
            {
                "split": split,
                "split_hash": manifest["split_hash"],
                "candidate_m": candidate_m,
                "lambdas": lambdas,
                "results": all_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    md_path.write_text(
        f"# Sieve — Phase 04, Part 3: Diversity-Aware MMR Reranking ({split})\n{ta_md}\n{tb_md}\n",
        encoding="utf-8",
    )
    print(f"\n[saved] {json_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    run_phase4_part3(split=args.split)