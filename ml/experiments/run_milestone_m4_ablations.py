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
    FixedHybridBlender,
    HeuristicHybridBlender,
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


def build_test_histories_and_masks(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    max_n: Optional[int],
) -> Tuple[Dict[int, List[Tuple[int, float]]], Dict[int, Set[int]]]:
    """
    Leak-free Milestone M4 history & seen-item masking contract:
    - Truncated cold-start budgets (max_n in {0, 1, 2, 5, 10}): expose & mask ONLY the
      earliest max_n chronological training interactions.
    - Full history (max_n is None): expose all training interactions and mask train U val
      seen items (100% identical to Milestones M2 and M3).
    """
    histories, seen_by_user = build_truncated_histories(train_df, max_n=max_n)
    if max_n is None:
        val_mapped = val_df[val_df["item_idx"] >= 0]
        for u, items in val_mapped.groupby("user_idx")["item_idx"].apply(set).items():
            seen_by_user.setdefault(int(u), set()).update(items)
    return histories, seen_by_user


def _load_frozen_e06b_item_embeddings(expected_split_hash: str) -> np.ndarray:
    for path in (
        MODEL_DIR / "milestone_m3_e06b_embeddings.npz",
        MODEL_DIR / "phase3_part4_two_tower_embeddings.npz",
    ):
        if path.exists():
            data = np.load(path, allow_pickle=False)
            assert str(data["split_hash"]) == expected_split_hash, (
                f"split_hash mismatch in {path}: {data['split_hash']} != {expected_split_hash}"
            )
            print(f"[loaded frozen E06b item embeddings] {path}")
            return data["item_embeddings"].astype(np.float32)
    raise FileNotFoundError("Missing frozen E06b embeddings (.npz). Run Milestone M3 first.")


def _load_frozen_neural_gate(seed: int) -> LearnedNeuralGateBlender:
    ckpt_path = MODEL_DIR / "phase4_part2_neural_gate.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Missing frozen E07c checkpoint {ckpt_path}. Run phase4_part2_hybrid --split val first."
        )
    gate = LearnedNeuralGateBlender(hidden_dim=16, seed=seed)
    payload = torch.load(str(ckpt_path), map_location=gate.device, weights_only=False)
    gate.hidden_dim = int(payload["hidden_dim"])
    gate.model_ = NeuralGateMLP(in_dim=6, hidden_dim=gate.hidden_dim).to(gate.device)
    gate.model_.load_state_dict(payload["state_dict"])
    gate.model_.eval()
    gate.feat_mean_ = np.asarray(payload["feat_mean"], dtype=np.float32)
    gate.feat_std_ = np.asarray(payload["feat_std"], dtype=np.float32)
    gate.loss_history_ = list(payload.get("loss_history", []))
    print(f"[loaded frozen E07c neural gate]     {ckpt_path}")
    return gate


def run_milestone_m4(config_path: Path = DEFAULT_CONFIG) -> None:
    split = "test"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    proc_dir = ROOT_DIR / cfg["dataset"]["processed_dir"]
    manifest = json.loads((proc_dir / "split_manifest.json").read_text(encoding="utf-8"))
    k = int(cfg["evaluation"]["top_k"])
    primary_t = float(cfg["evaluation"]["relevance_threshold"])
    seed = int(cfg["project"]["seed"])

    # Locked hyperparameters from Validation (Parts 1-3)
    locked_m0 = 5.0
    locked_gamma = 0.35
    locked_fixed_alpha = 0.75
    locked_heur_c = 2.0
    locked_mmr_m = 100
    locked_mmr_lam = 0.75

    train_df = pd.read_parquet(proc_dir / "train.parquet")
    val_df = pd.read_parquet(proc_dir / "val.parquet")
    test_df = pd.read_parquet(proc_dir / "test.parquet")
    movies_df = pd.read_parquet(proc_dir / "movies.parquet")

    n_train_items = int(manifest["n_train_items"])
    global_mean = float(train_df["rating"].mean())
    train_item_counts = train_df["item_idx"].value_counts().to_dict()
    _, pop_prior = build_popularity_prior(train_df, n_train_items)

    gt_primary = build_ground_truth(test_df, primary_t)
    gt_strict = build_ground_truth(test_df, 5.0)
    test_users = sorted(set(gt_primary.keys()) | set(gt_strict.keys()))

    # Fit shared TF-IDF matrix strictly on train/movies (same ILD geometry as M2/M3)
    shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=primary_t)
    shared_tfidf.fit(train_df, movies_df, n_train_items=n_train_items)
    shared_item_vecs = shared_tfidf.train_item_vectors_
    item_genre_mat = build_item_genre_matrix(movies_df, n_train_items)

    e06b_item_vecs = _load_frozen_e06b_item_embeddings(manifest["split_hash"])
    neural_gate = _load_frozen_neural_gate(seed=seed)

    cf_scorer = InductiveCFFoldInScorer(
        item_embeddings=e06b_item_vecs,
        global_mean=global_mean,
        popularity_prior=pop_prior,
        m0=locked_m0,
    )
    content_scorer = SmoothedContentScorer(
        item_vectors=shared_item_vecs,
        global_mean=global_mean,
        popularity_prior=pop_prior,
        m0=locked_m0,
        prior_gamma=locked_gamma,
    )
    fixed_blender = FixedHybridBlender(alpha=locked_fixed_alpha)
    heur_blender = HeuristicHybridBlender(c=locked_heur_c)
    mmr_reranker = MMRReranker(item_vectors=shared_item_vecs)

    ablation_specs = [
        ("A0_popularity_e01a", "A0"),
        ("A0b_quality_content_g035", "A0b"),
        ("A1_pure_inductive_cf_e06b", "A1"),
        ("A2_fixed_hybrid_a075", "A2"),
        ("A3_heuristic_adaptive_c2", "A3"),
        ("A4_learned_neural_gate_e07c", "A4"),
        ("A5_full_sieve_e07c_mmr_lam075", "A5"),
    ]

    regimes: List[Tuple[str, Optional[int]]] = [
        ("n=0", 0),
        ("n=1", 1),
        ("n=2", 2),
        ("n=5", 5),
        ("n=10", 10),
        ("n=16+ (full)", None),
    ]

    print(
        f"\n=== Sieve — Milestone M4: Locked A1-A5 Controlled Ablations "
        f"(split=test, split_hash={manifest['split_hash']}, users={len(test_users)}) ==="
    )

    pop_scores_mat = np.broadcast_to(pop_prior[None, :], (len(test_users), n_train_items))
    all_rows: List[dict] = []

    for regime_label, max_n in regimes:
        histories, seen_by_user = build_test_histories_and_masks(train_df, val_df, max_n=max_n)

        t_cf = time.perf_counter()
        cf_raw = cf_scorer.score_users(test_users, histories)
        cf_z = zscore_normalize_rows(cf_raw)
        cf_ms_u = ((time.perf_counter() - t_cf) * 1000.0) / max(len(test_users), 1)

        t_ct = time.perf_counter()
        ct_raw = content_scorer.score_users(test_users, histories)
        ct_z = zscore_normalize_rows(ct_raw)
        ct_ms_u = ((time.perf_counter() - t_ct) * 1000.0) / max(len(test_users), 1)

        t_feat = time.perf_counter()
        u_feats = extract_user_gate_features(
            user_indices=test_users,
            histories=histories,
            cf_z_scores=cf_z,
            content_z_scores=ct_z,
            item_genre_matrix=item_genre_mat,
            global_mean=global_mean,
            m0=locked_m0,
        )
        feat_ms_u = ((time.perf_counter() - t_feat) * 1000.0) / max(len(test_users), 1)

        # Precompute E07c blended scores once for A4 and A5
        t_gate = time.perf_counter()
        gate_alphas = neural_gate.predict_alphas(test_users, histories, user_features=u_feats)
        e07c_scores = blend_normalized_scores(cf_z, ct_z, gate_alphas)
        gate_ms_u = ((time.perf_counter() - t_gate) * 1000.0) / max(len(test_users), 1)

        for model_name, ab_id in ablation_specs:
            t0 = time.perf_counter()
            if ab_id == "A0":
                recs = _top_k_from_scores(pop_scores_mat, test_users, seen_by_user, k=k)
                extra_ms_u = ((time.perf_counter() - t0) * 1000.0) / max(len(test_users), 1)
                total_ms_u = extra_ms_u
            elif ab_id == "A0b":
                recs = _top_k_from_scores(ct_z, test_users, seen_by_user, k=k)
                extra_ms_u = ((time.perf_counter() - t0) * 1000.0) / max(len(test_users), 1)
                total_ms_u = ct_ms_u + extra_ms_u
            elif ab_id == "A1":
                recs = _top_k_from_scores(cf_z, test_users, seen_by_user, k=k)
                extra_ms_u = ((time.perf_counter() - t0) * 1000.0) / max(len(test_users), 1)
                total_ms_u = cf_ms_u + extra_ms_u
            elif ab_id == "A2":
                a2 = fixed_blender.predict_alphas(test_users, histories)
                s2 = blend_normalized_scores(cf_z, ct_z, a2)
                recs = _top_k_from_scores(s2, test_users, seen_by_user, k=k)
                extra_ms_u = ((time.perf_counter() - t0) * 1000.0) / max(len(test_users), 1)
                total_ms_u = cf_ms_u + ct_ms_u + extra_ms_u
            elif ab_id == "A3":
                a3 = heur_blender.predict_alphas(test_users, histories)
                s3 = blend_normalized_scores(cf_z, ct_z, a3)
                recs = _top_k_from_scores(s3, test_users, seen_by_user, k=k)
                extra_ms_u = ((time.perf_counter() - t0) * 1000.0) / max(len(test_users), 1)
                total_ms_u = cf_ms_u + ct_ms_u + extra_ms_u
            elif ab_id == "A4":
                recs = _top_k_from_scores(e07c_scores, test_users, seen_by_user, k=k)
                extra_ms_u = ((time.perf_counter() - t0) * 1000.0) / max(len(test_users), 1)
                total_ms_u = cf_ms_u + ct_ms_u + feat_ms_u + gate_ms_u + extra_ms_u
            else:  # A5: Full Sieve Pipeline (E07c + MMR lam=0.75)
                recs = mmr_reranker.rerank_from_score_matrix(
                    scores=e07c_scores,
                    user_indices=test_users,
                    seen_by_user=seen_by_user,
                    k=k,
                    candidate_m=locked_mmr_m,
                    lam=locked_mmr_lam,
                )
                extra_ms_u = ((time.perf_counter() - t0) * 1000.0) / max(len(test_users), 1)
                total_ms_u = cf_ms_u + ct_ms_u + feat_ms_u + gate_ms_u + extra_ms_u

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
                    "ablation_id": ab_id,
                    "model": model_name,
                    "regime": regime_label,
                    "max_n": -1 if max_n is None else max_n,
                    "total_ms_per_user": round(total_ms_u, 4),
                    "ge_4": res4,
                    "ge_5": res5,
                }
            )

    # Log locked Milestone M4 summary per ablation to local SQLite MLflow
    lookup = {(r["ablation_id"], r["regime"]): r for r in all_rows}
    sparse_regs = ["n=1", "n=2", "n=5", "n=10"]
    active_regs = ["n=1", "n=2", "n=5", "n=10", "n=16+ (full)"]

    for model_name, ab_id in ablation_specs:
        full_r = lookup[(ab_id, "n=16+ (full)")]
        s4_ndcg = float(np.mean([lookup[(ab_id, reg)]["ge_4"]["ndcg_at_10"] for reg in sparse_regs]))
        m4_ndcg = float(np.mean([lookup[(ab_id, reg)]["ge_4"]["ndcg_at_10"] for reg in active_regs]))
        m4_ild = float(np.mean([lookup[(ab_id, reg)]["ge_4"]["ild_at_10"] for reg in active_regs]))
        s5_ndcg = float(np.mean([lookup[(ab_id, reg)]["ge_5"]["ndcg_at_10"] for reg in sparse_regs]))
        m5_ndcg = float(np.mean([lookup[(ab_id, reg)]["ge_5"]["ndcg_at_10"] for reg in active_regs]))

        with start_sieve_run(
            run_name=f"M4_{model_name}_test",
            params={
                "phase": "milestone_m4",
                "ablation_id": ab_id,
                "model_name": model_name,
                "split": split,
                "split_hash": manifest["split_hash"],
                "m0": locked_m0,
                "prior_gamma": locked_gamma,
                "fixed_alpha": locked_fixed_alpha,
                "heur_c": locked_heur_c,
                "mmr_m": locked_mmr_m,
                "mmr_lam": locked_mmr_lam,
                "seed": seed,
            },
            experiment_name=cfg["project"]["experiment_name"],
            tags={"phase": "milestone_m4", "ablation_id": ab_id, "split": split},
        ):
            log_metrics_and_artifacts(
                {
                    "sparse_avg_ndcg_at_10": round(s4_ndcg, 4),
                    "macro_avg_ndcg_at_10": round(m4_ndcg, 4),
                    "macro_avg_ild_at_10": round(m4_ild, 4),
                    "s5_sparse_avg_ndcg_at_10": round(s5_ndcg, 4),
                    "s5_macro_avg_ndcg_at_10": round(m5_ndcg, 4),
                    "full_ndcg_at_10": full_r["ge_4"]["ndcg_at_10"],
                    "full_recall_at_10": full_r["ge_4"]["recall_at_10"],
                    "full_precision_at_10": full_r["ge_4"]["precision_at_10"],
                    "full_map_at_10": full_r["ge_4"]["map_at_10"],
                    "full_coverage_at_10": full_r["ge_4"]["coverage_at_10"],
                    "full_ild_at_10": full_r["ge_4"]["ild_at_10"],
                    "full_arp_at_10": full_r["ge_4"]["arp_at_10"],
                    "full_s5_ndcg_at_10": full_r["ge_5"]["ndcg_at_10"],
                    "full_s5_recall_at_10": full_r["ge_5"]["recall_at_10"],
                    "full_ms_per_user": full_r["total_ms_per_user"],
                }
            )

    # --- Format Console & Markdown Reports ---
    def _table_a_ndcg_ladder(thresh_key: str, title: str) -> str:
        lines = [
            f"\n### {title}",
            "| Ablation | n=0 | n=1 | n=2 | n=5 | n=10 | n=16+ | Sparse Avg (1-10) | Macro Avg (1-16+) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for model_name, ab_id in ablation_specs:
            n0 = lookup[(ab_id, "n=0")][thresh_key]["ndcg_at_10"]
            vals = [lookup[(ab_id, reg)][thresh_key]["ndcg_at_10"] for reg in active_regs]
            s_avg = float(np.mean(vals[:4]))
            m_avg = float(np.mean(vals))
            cells = " | ".join(f"{v:.4f}" for v in vals)
            lines.append(f"| `{model_name}` | {n0:.4f} | {cells} | **{s_avg:.4f}** | **{m_avg:.4f}** |")
        return "\n".join(lines)

    def _table_b_full_4axis() -> str:
        lines = [
            f"\n### Table B — Full-History (n=16+) 4-Axis Test Leaderboard (Primary >= 4.0★, split=test, train U val masked)",
            "| Ablation | Recall@10 | Prec@10 | NDCG@10 | MAP@10 | 5★ NDCG@10 | Cov@10 | ILD@10 | ARP | ms/user |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for model_name, ab_id in ablation_specs:
            r = lookup[(ab_id, "n=16+ (full)")]
            m4, m5 = r["ge_4"], r["ge_5"]
            lines.append(
                f"| `{model_name}` | {m4['recall_at_10']:.4f} | {m4['precision_at_10']:.4f} | "
                f"{m4['ndcg_at_10']:.4f} | {m4['map_at_10']:.4f} | {m5['ndcg_at_10']:.4f} | "
                f"{m4['coverage_at_10']*100:.2f}% | {m4['ild_at_10']:.4f} | {m4['arp_at_10']:.1f} | "
                f"{r['total_ms_per_user']:.4f} |"
            )
        return "\n".join(lines)

    def _table_c_beyond_rel() -> str:
        lines = [
            f"\n### Table C — Beyond-Relevance Trade-Offs Across Cold-to-Warm Regimes (Primary >= 4.0★, split=test)",
            "| Ablation | n=2 (Cov / ILD / ARP) | n=10 (Cov / ILD / ARP) | n=16+ (Cov / ILD / ARP) | Macro Avg ILD |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for model_name, ab_id in ablation_specs:
            r2 = lookup[(ab_id, "n=2")]["ge_4"]
            r10 = lookup[(ab_id, "n=10")]["ge_4"]
            rf = lookup[(ab_id, "n=16+ (full)")]["ge_4"]
            m_ild = float(np.mean([lookup[(ab_id, reg)]["ge_4"]["ild_at_10"] for reg in active_regs]))
            lines.append(
                f"| `{model_name}` | "
                f"{r2['coverage_at_10']*100:.1f}% / {r2['ild_at_10']:.3f} / {r2['arp_at_10']:.0f} | "
                f"{r10['coverage_at_10']*100:.1f}% / {r10['ild_at_10']:.3f} / {r10['arp_at_10']:.0f} | "
                f"{rf['coverage_at_10']*100:.1f}% / {rf['ild_at_10']:.3f} / {rf['arp_at_10']:.0f} | **{m_ild:.4f}** |"
            )
        return "\n".join(lines)

    t4_md = _table_a_ndcg_ladder("ge_4", "Table A1 — Milestone M4 Cold-to-Warm NDCG@10 Ladder (Primary >= 4.0★, split=test)")
    t5_md = _table_a_ndcg_ladder("ge_5", "Table A2 — Milestone M4 Cold-to-Warm NDCG@10 Ladder (Strict >= 5.0★, split=test)")
    tb_md = _table_b_full_4axis()
    tc_md = _table_c_beyond_rel()

    print(t4_md)
    print(t5_md)
    print(tb_md)
    print(tc_md)
    print(
        "\n[Milestone M3 Reference — Full Trained E06b + FAISS HNSW (n=16+, split=test)] "
        "NDCG@10=0.0806 | Recall@10=0.0805 | Cov@10=32.37% | ILD@10=0.6501 | ARP=1257.0"
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORT_DIR / "milestone_m4_ablations_test.json"
    md_path = REPORT_DIR / "milestone_m4_ablations_test.md"
    json_path.write_text(
        json.dumps(
            {
                "split": split,
                "split_hash": manifest["split_hash"],
                "locked_hyperparams": {
                    "m0": locked_m0,
                    "prior_gamma": locked_gamma,
                    "fixed_alpha": locked_fixed_alpha,
                    "heur_c": locked_heur_c,
                    "mmr_m": locked_mmr_m,
                    "mmr_lam": locked_mmr_lam,
                },
                "results": all_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    md_path.write_text(
        f"# Sieve — Milestone M4: Locked A1–A5 Controlled Ablations (`split = test`)\n"
        f"{t4_md}\n{t5_md}\n{tb_md}\n{tc_md}\n",
        encoding="utf-8",
    )
    print(f"\n[saved] {json_path}")
    print(f"[saved] {md_path}")


if __name__ == "__main__":
    run_milestone_m4()