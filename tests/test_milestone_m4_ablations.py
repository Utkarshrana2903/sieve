import numpy as np
import pandas as pd

from ml.experiments.run_milestone_m4_ablations import build_test_histories_and_masks
from ml.models.hybrid.gating import (
    FixedHybridBlender,
    HeuristicHybridBlender,
    blend_normalized_scores,
    zscore_normalize_rows,
)
from ml.models.hybrid.mmr import MMRReranker
from ml.models.hybrid.profiles import InductiveCFFoldInScorer, SmoothedContentScorer


def test_m4_masking_separates_cold_start_truncation_from_full_history():
    train_df = pd.DataFrame(
        [
            (0, 10, 5.0, 100),
            (0, 11, 4.0, 200),
            (0, 12, 5.0, 300),
        ],
        columns=["user_idx", "item_idx", "rating", "timestamp"],
    )
    val_df = pd.DataFrame([(0, 20, 5.0, 400)], columns=["user_idx", "item_idx", "rating", "timestamp"])

    # Truncated regime (n=2): only earliest 2 train items visible & masked (no val leakage)
    h2, seen2 = build_test_histories_and_masks(train_df, val_df, max_n=2)
    assert [i for i, _ in h2[0]] == [10, 11]
    assert seen2[0] == {10, 11}
    assert 20 not in seen2[0]

    # Full history (n=16+): train visible, train U val masked (matching M2/M3)
    hf, seenf = build_test_histories_and_masks(train_df, val_df, max_n=None)
    assert [i for i, _ in hf[0]] == [10, 11, 12]
    assert seenf[0] == {10, 11, 12, 20}


def test_m4_end_to_end_ablation_pipeline_masks_seen_and_diversifies():
    rng = np.random.default_rng(42)
    n_items = 25
    item_embs = rng.standard_normal((n_items, 8)).astype(np.float32)
    item_tfidf = np.abs(rng.standard_normal((n_items, 6))).astype(np.float32)
    pop_prior = np.linspace(0.1, 1.0, n_items, dtype=np.float32)

    cf = InductiveCFFoldInScorer(item_embs, global_mean=3.5, popularity_prior=pop_prior, m0=5.0)
    ct = SmoothedContentScorer(item_tfidf, global_mean=3.5, popularity_prior=pop_prior, m0=5.0, prior_gamma=0.35)
    mmr = MMRReranker(item_tfidf)

    histories = {0: [(0, 5.0), (1, 4.0)], 1: [(2, 5.0), (3, 5.0), (4, 3.0)]}
    seen = {0: {0, 1}, 1: {2, 3, 4}}

    cf_z = zscore_normalize_rows(cf.score_users([0, 1], histories))
    ct_z = zscore_normalize_rows(ct.score_users([0, 1], histories))

    a2 = FixedHybridBlender(alpha=0.75).predict_alphas([0, 1], histories)
    a3 = HeuristicHybridBlender(c=2.0).predict_alphas([0, 1], histories)
    assert a3[1] > a3[0]

    blended = blend_normalized_scores(cf_z, ct_z, a2)
    recs = mmr.rerank_from_score_matrix(blended, [0, 1], seen_by_user=seen, k=5, candidate_m=15, lam=0.75)

    for u in (0, 1):
        assert len(recs[u]) == 5
        assert set(recs[u]).isdisjoint(seen[u])