import numpy as np
import pandas as pd
import torch

from ml.models.neural.two_tower import (
    TwoTowerModel,
    TwoTowerRecommender,
    build_item_content_features,
)


def _synthetic_ratings() -> pd.DataFrame:
    rows = []
    for u in range(4):
        rows.extend([(u, 0, 5.0), (u, 1, 5.0)])
    for u in range(4, 8):
        rows.extend([(u, 2, 5.0), (u, 3, 5.0)])
    rows.extend([(8, 0, 5.0), (8, 2, 1.0)])
    return pd.DataFrame(rows, columns=["user_idx", "item_idx", "rating"])


def _synthetic_movies() -> pd.DataFrame:
    return pd.DataFrame(
        [
            (0, "Sci-Fi One (1999)", "Sci-Fi|Action"),
            (1, "Sci-Fi Two (1998)", "Sci-Fi|Thriller"),
            (2, "RomCom One (1985)", "Comedy|Romance"),
            (3, "RomCom Two (1988)", "Comedy|Drama"),
        ],
        columns=["item_idx", "title", "genres"],
    )


def test_in_batch_infonce_matches_worked_theory_example():
    # From Phase 03, Part 4 Theory worked example (B = 2, tau = 0.2):
    # u1=[1, 0], v1=[0.8, 0.6]; u2=[0, 1], v2=[-0.6, 0.8] -> loss = 0.1571
    u = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    v = torch.tensor([[0.8, 0.6], [-0.6, 0.8]], dtype=torch.float32)

    loss = TwoTowerModel.in_batch_infonce_loss(u, v, temperature=0.2, item_log_probs=None)
    assert abs(loss.item() - 0.157087) < 1e-4

    # Log-Q correction with skewed item probabilities should change the loss
    log_q = torch.log(torch.tensor([0.8, 0.2], dtype=torch.float32))
    loss_logq = TwoTowerModel.in_batch_infonce_loss(u, v, temperature=0.2, item_log_probs=log_q)
    assert abs(loss_logq.item() - loss.item()) > 1e-3


def test_two_tower_embeddings_are_unit_normalized_and_content_aware():
    movies = _synthetic_movies()
    feats = build_item_content_features(movies, n_items=4)
    assert feats.shape[0] == 4
    assert feats.shape[1] >= 7  # 5 distinct genres + 2 decades (1980s, 1990s)
    assert np.all(feats.sum(axis=1) >= 2.0)

    df = _synthetic_ratings()
    rec = TwoTowerRecommender(
        embed_dim=8,
        hidden_dims=(16,),
        dropout=0.0,
        n_epochs=5,
        batch_size=8,
        seed=42,
        prefer_cuda=False,
    ).fit(df, n_users=9, n_items=4, movies_df=movies)

    u_vecs, i_vecs = rec.export_embeddings()
    assert u_vecs.shape == (9, 8)
    assert i_vecs.shape == (4, 8)
    assert np.allclose(np.linalg.norm(u_vecs, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(i_vecs, axis=1), 1.0, atol=1e-5)


def test_two_tower_convergence_reproducibility_and_masking():
    df = _synthetic_ratings()
    movies = _synthetic_movies()

    for use_log_q in (False, True):
        m1 = TwoTowerRecommender(
            embed_dim=8,
            hidden_dims=(16,),
            dropout=0.0,
            temperature=0.2,
            use_log_q=use_log_q,
            use_content=True,
            lr=0.02,
            n_epochs=60,
            batch_size=8,
            seed=42,
            prefer_cuda=False,
        ).fit(df, n_users=9, n_items=4, movies_df=movies)

        m2 = TwoTowerRecommender(
            embed_dim=8,
            hidden_dims=(16,),
            dropout=0.0,
            temperature=0.2,
            use_log_q=use_log_q,
            use_content=True,
            lr=0.02,
            n_epochs=60,
            batch_size=8,
            seed=42,
            prefer_cuda=False,
        ).fit(df, n_users=9, n_items=4, movies_df=movies)

        u1, i1 = m1.export_embeddings()
        u2, i2 = m2.export_embeddings()
        assert np.allclose(u1, u2, atol=1e-5)
        assert np.allclose(i1, i2, atol=1e-5)
        assert m1.history_[-1][1] < m1.history_[0][1]

        recs = m1.recommend_for_users([8], seen_by_user={8: {0, 2}}, k=2)
        assert set(recs[8]).isdisjoint({0, 2})
        assert recs[8][0] == 1