import numpy as np
import pandas as pd

from ml.models.hybrid.profiles import (
    InductiveCFFoldInScorer,
    SmoothedContentScorer,
    build_truncated_histories,
    compute_bayesian_weights,
)


def test_bayesian_shrunk_centering_matches_worked_maya_example():
    # Maya (n_u = 2): two 5.0* ratings, global_mean = 3.6171, m0 = 5.0
    # mu_tilde = (10.0 + 5 * 3.6171) / 7 = 4.012214 -> w = +0.987786
    w = compute_bayesian_weights([5.0, 5.0], global_mean=3.6171, m0=5.0)
    assert np.allclose(w, [0.987786, 0.987786], atol=1e-4)

    item_vecs = np.array(
        [
            [0.8, 0.6],  # Inception
            [0.6, 0.8],  # The Matrix
            [0.7071, 0.7071],  # Similar Sci-Fi
            [0.0, 1.0],
        ],
        dtype=np.float32,
    )
    pop_prior = np.array([0.9, 0.8, 0.5, 1.0], dtype=np.float32)
    scorer = SmoothedContentScorer(item_vecs, global_mean=3.6171, popularity_prior=pop_prior, m0=5.0, prior_gamma=0.0)
    profile, ok = scorer.build_user_profile([(0, 5.0), (1, 5.0)])
    assert ok is True
    assert np.allclose(profile, [0.70710677, 0.70710677], atol=1e-4)


def test_cold_start_truncation_respects_chronology_and_zero_leakage():
    df = pd.DataFrame(
        [
            (0, 30, 5.0, 300),
            (0, 10, 4.0, 100),
            (0, 20, 5.0, 200),
            (0, 40, 2.0, 400),
        ],
        columns=["user_idx", "item_idx", "rating", "timestamp"],
    )
    hist0, seen0 = build_truncated_histories(df, max_n=0)
    assert hist0 == {} and seen0 == {}

    hist2, seen2 = build_truncated_histories(df, max_n=2)
    assert hist2[0] == [(10, 4.0), (20, 5.0)]
    assert seen2[0] == {10, 20}
    assert 30 not in seen2[0] and 40 not in seen2[0]

    hist_full, seen_full = build_truncated_histories(df, max_n=None)
    assert [i for i, _ in hist_full[0]] == [10, 20, 30, 40]
    assert seen_full[0] == {10, 20, 30, 40}


def test_smoothed_content_and_inductive_cf_fold_in_fallback_and_masking():
    # 4 items: {0, 1} in Cluster A, {2, 3} in Cluster B; item 3 is most popular
    item_embs = np.array(
        [
            [1.0, 0.0],
            [0.98, 0.2],
            [0.0, 1.0],
            [0.1, 0.99],
        ],
        dtype=np.float32,
    )
    pop_prior = np.array([0.2, 0.3, 0.5, 1.0], dtype=np.float32)

    cf = InductiveCFFoldInScorer(item_embs, global_mean=3.5, popularity_prior=pop_prior, m0=5.0)
    content = SmoothedContentScorer(item_embs, global_mean=3.5, popularity_prior=pop_prior, m0=5.0, prior_gamma=0.2)

    # n_u = 0 -> both models must fall back cleanly to popularity (item 3 at Rank #1)
    cf_recs_0 = cf.recommend_for_users([0], histories={}, seen_by_user={}, k=2)
    ct_recs_0 = content.recommend_for_users([0], histories={}, seen_by_user={}, k=2)
    assert cf_recs_0[0][0] == 3
    assert ct_recs_0[0][0] == 3

    # n_u = 1 (liked item 0 at 5*) -> unit fold-in vector & unseen Cluster-A item 1 beats popular item 3
    vec, ok = cf.build_fold_in_vector([(0, 5.0)])
    assert ok is True
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-5

    cf_recs_1 = cf.recommend_for_users([0], histories={0: [(0, 5.0)]}, seen_by_user={0: {0}}, k=2)
    ct_recs_1 = content.recommend_for_users([0], histories={0: [(0, 5.0)]}, seen_by_user={0: {0}}, k=2)
    assert 0 not in cf_recs_1[0] and 0 not in ct_recs_1[0]
    assert cf_recs_1[0][0] == 1
    assert ct_recs_1[0][0] == 1