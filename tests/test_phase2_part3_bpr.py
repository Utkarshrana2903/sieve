import numpy as np
import pandas as pd

from ml.models.baselines.bpr_mf import BPRMFRecommender


def _synthetic_ratings() -> pd.DataFrame:
    rows = []
    for u in range(4):
        rows.extend([(u, 0, 5.0), (u, 1, 5.0), (u, 2, 1.0), (u, 3, 2.0)])
    for u in range(4, 8):
        rows.extend([(u, 0, 1.0), (u, 1, 2.0), (u, 2, 5.0), (u, 3, 5.0)])
    # User 8 liked item 0 and disliked item 2 -> unseen item 1 should beat item 3
    rows.extend([(8, 0, 5.0), (8, 2, 1.0)])
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating"])


def test_bpr_negative_sampling_excludes_all_seen_items():
    model = BPRMFRecommender(n_factors=4, seed=42)
    model.n_users_ = 2
    model.n_items_ = 5
    seen_list = [{0, 1, 2}, {3, 4}]
    u_pos = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    rng = np.random.default_rng(42)

    negs = model._sample_negatives(u_pos, seen_list, rng)
    for u, neg in zip(u_pos, negs):
        assert int(neg) not in seen_list[int(u)]


def test_bpr_mf_convergence_reproducibility_and_ranking():
    df = _synthetic_ratings()
    m1 = BPRMFRecommender(n_factors=4, lr=0.1, reg=0.005, n_epochs=60, batch_size=8, seed=42)
    m1.fit(df, n_users=9, n_items=4)

    m2 = BPRMFRecommender(n_factors=4, lr=0.1, reg=0.005, n_epochs=60, batch_size=8, seed=42)
    m2.fit(df, n_users=9, n_items=4)

    # Deterministic reproduction under identical seed
    assert np.allclose(m1.P_, m2.P_)
    assert np.allclose(m1.Q_, m2.Q_)
    assert np.allclose(m1.item_bias_, m2.item_bias_)

    # Pairwise BPR loss drops cleanly
    assert m1.history_[-1][1] < m1.history_[0][1]

    # Seen items {0, 2} must be masked and unseen cluster-A item 1 must rank #1 for user 8
    recs = m1.recommend_for_users([8], seen_by_user={8: {0, 2}}, k=2)
    assert set(recs[8]).isdisjoint({0, 2})
    assert recs[8][0] == 1