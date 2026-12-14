import numpy as np
import pandas as pd

from ml.evaluation.metrics import rmse
from ml.models.baselines.biased_mf import BiasedMFRecommender
from ml.models.baselines.item_knn import ItemKNNRecommender


def _synthetic_ratings() -> pd.DataFrame:
    # Two clear taste clusters: users 0-2 like items 0-1 (dislike 2-3); users 3-5 like items 2-3 (dislike 0-1)
    rows = []
    for u in range(3):
        rows.extend([(u, 0, 5.0), (u, 1, 5.0), (u, 2, 1.0), (u, 3, 2.0)])
    for u in range(3, 6):
        rows.extend([(u, 0, 1.0), (u, 1, 2.0), (u, 2, 5.0), (u, 3, 5.0)])
    # User 6 only rated item 0 (5.0) and item 2 (1.0) -> unseen item 1 should rank above item 3
    rows.extend([(6, 0, 5.0), (6, 2, 1.0)])
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating"])


def test_item_knn_similarity_shrinkage_and_masking():
    df = _synthetic_ratings()
    m_no_shrink = ItemKNNRecommender(top_k_neighbors=3, shrinkage=0.0).fit(df, n_users=7, n_items=4)
    m_shrunk = ItemKNNRecommender(top_k_neighbors=3, shrinkage=25.0).fit(df, n_users=7, n_items=4)

    # Diagonal must be strictly 0
    assert np.allclose(m_no_shrink.sim_topk_.diagonal(), 0.0)

    # Shrinkage must reduce similarity magnitude on small co-rating counts
    assert abs(m_shrunk.sim_topk_[0, 1]) < abs(m_no_shrink.sim_topk_[0, 1])

    # Explicit prediction stays in [1, 5] and handles cold-start item_idx = -1
    preds = m_shrunk.predict_ratings(np.array([6, 6, 6]), np.array([1, 3, -1]))
    assert np.all((preds >= 1.0) & (preds <= 5.0))
    assert preds[0] > preds[1]  # Item 1 (same cluster as item 0) beats item 3

    # Top-K ranking must mask seen items {0, 2} and rank item 1 #1 for user 6
    recs = m_shrunk.recommend_for_users([6], seen_by_user={6: {0, 2}}, k=2)
    assert set(recs[6]).isdisjoint({0, 2})
    assert recs[6][0] == 1


def test_biased_mf_convergence_reproducibility_and_masking():
    df = _synthetic_ratings()
    m1 = BiasedMFRecommender(n_factors=4, lr=0.05, reg=0.01, n_epochs=40, batch_size=8, seed=42)
    m1.fit(df, n_users=7, n_items=4)

    m2 = BiasedMFRecommender(n_factors=4, lr=0.05, reg=0.01, n_epochs=40, batch_size=8, seed=42)
    m2.fit(df, n_users=7, n_items=4)

    # Deterministic reproduction with same seed
    assert np.allclose(m1.P_, m2.P_)
    assert np.allclose(m1.Q_, m2.Q_)

    # Training RMSE drops cleanly and beats constant global mean baseline
    start_rmse = m1.history_[0][1]
    end_rmse = m1.history_[-1][1]
    assert end_rmse < start_rmse

    preds = m1.predict_ratings(df["user_idx"].to_numpy(), df["item_idx"].to_numpy())
    global_mean_rmse = rmse(df["rating"].to_numpy(), np.full(len(df), df["rating"].mean()))
    assert rmse(df["rating"].to_numpy(), preds) < global_mean_rmse

    # Cold-start item_idx = -1 falls back cleanly without error
    cold_pred = m1.predict_ratings(np.array([0]), np.array([-1]))
    assert 1.0 <= cold_pred[0] <= 5.0

    # Seen-item masking in Top-K
    recs = m1.recommend_for_users([6], seen_by_user={6: {0, 2}}, k=2)
    assert set(recs[6]).isdisjoint({0, 2})
    assert recs[6][0] == 1