import numpy as np
import pandas as pd
import pytest

from ml.models.baselines.popularity import PopularityRecommender
from ml.models.baselines.tfidf_content import TFIDFContentRecommender


def _toy_data():
    train_df = pd.DataFrame(
        {
            "user_idx": [0, 0, 1, 1, 2],
            "item_idx": [0, 1, 0, 2, 0],
            "rating": [5.0, 2.0, 4.0, 5.0, 4.0],
        }
    )
    movies_df = pd.DataFrame(
        {
            "movie_id": [101, 102, 103, 104],
            "title": ["Space Quest (1999)", "Quiet Drama (1998)", "Star Quest (1997)", "Cold SciFi (1999)"],
            "genres": ["Sci-Fi|Action", "Drama", "Sci-Fi|Action", "Sci-Fi|Action"],
            "item_idx": [0, 1, 2, -1],  # movie 104 is a zero-rating cold-start item
            "release_year": [1999.0, 1998.0, 1997.0, 1999.0],
        }
    )
    return train_df, movies_df


def test_popularity_masks_seen_and_damps_flukes():
    train_df, _ = _toy_data()
    pop_count = PopularityRecommender(mode="count").fit(train_df, n_items=3)
    # Item 0 has 3 ratings, items 1 and 2 have 1 each. Masking item 0 must exclude it.
    recs = pop_count.recommend_for_user(seen_items={0}, k=2)
    assert 0 not in recs
    assert len(recs) == 2

    # Bayesian damping pulls 1-rating 5.0★ item (idx 2) closer to global mean than raw 5.0
    pop_bayes = PopularityRecommender(mode="bayesian", bayesian_m=10.0).fit(train_df, n_items=3)
    assert pop_bayes.item_scores_[2] < 5.0
    assert pop_bayes.item_scores_[2] > pop_bayes.item_scores_[1]


def test_tfidf_normalization_cold_start_and_masking():
    train_df, movies_df = _toy_data()
    model = TFIDFContentRecommender(weighting="positive").fit(train_df, movies_df, n_train_items=3)

    # All catalog vectors must be unit-length (L2 = 1.0)
    norms = np.linalg.norm(model.catalog_vectors_, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    # FR-08 must work on the zero-rating cold-start movie (movie_id=104) and exclude itself
    sim = model.get_similar_movies(movie_id=104, k=2)
    sim_ids = [row[0] for row in sim]
    assert 104 not in sim_ids
    assert set(sim_ids) == {101, 103}  # Both Sci-Fi|Action movies beat Drama (102)

    # User 0 liked item 0 (Sci-Fi|Action) and disliked item 1 (Drama) -> unseen item 2 must be #1
    recs = model.recommend_for_users([0], seen_by_user={0: {0, 1}}, k=1)
    assert recs[0] == [2]