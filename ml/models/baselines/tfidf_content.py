import re
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def _clean_title(title: str) -> str:
    # Strip trailing release year e.g. "Toy Story (1995)" -> "Toy Story"
    return re.sub(r"\(\d{4}\)\s*$", "", str(title)).strip().lower()


def _decade_token(year: float) -> str:
    if pd.isna(year):
        return "decade_unknown"
    decade = int(year // 10) * 10
    return f"decade_{decade}s"


class TFIDFContentRecommender:
    """E02 — Content-based TF-IDF recommender for Top-N ranking and FR-08 Similar Movies."""

    def __init__(
        self,
        weighting: str = "positive",
        relevance_threshold: float = 4.0,
        genre_weight: float = 1.0,
        decade_weight: float = 0.35,
        title_weight: float = 0.25,
    ) -> None:
        if weighting not in ("positive", "centered"):
            raise ValueError(f"Unsupported profile weighting: {weighting}")
        self.weighting = weighting
        self.relevance_threshold = float(relevance_threshold)
        self.genre_weight = float(genre_weight)
        self.decade_weight = float(decade_weight)
        self.title_weight = float(title_weight)

        self.movies_df_: pd.DataFrame = pd.DataFrame()
        self.catalog_vectors_: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.train_item_vectors_: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.movie_id_to_row_: Dict[int, int] = {}
        self.user_profiles_: Dict[int, np.ndarray] = {}

    def fit(self, train_df: pd.DataFrame, movies_df: pd.DataFrame, n_train_items: int) -> "TFIDFContentRecommender":
        movies = movies_df.reset_index(drop=True).copy()
        self.movies_df_ = movies
        self.movie_id_to_row_ = {int(mid): idx for idx, mid in enumerate(movies["movie_id"])}

        # 1. Build weighted TF-IDF blocks across all 3,883 catalog movies
        genre_docs = movies["genres"].fillna("").str.replace("|", " ", regex=False)
        decade_docs = movies["release_year"].apply(_decade_token)
        title_docs = movies["title"].apply(_clean_title)

        vec_genre = TfidfVectorizer(token_pattern=r"(?u)\b[\w\-']+\b", lowercase=True)
        vec_decade = TfidfVectorizer(token_pattern=r"(?u)\b[\w_]+\b", lowercase=True)
        vec_title = TfidfVectorizer(
            stop_words="english",
            min_df=2,
            max_features=2000,
            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        )

        x_genre = vec_genre.fit_transform(genre_docs) * self.genre_weight
        x_decade = vec_decade.fit_transform(decade_docs) * self.decade_weight
        x_title = vec_title.fit_transform(title_docs) * self.title_weight

        combined = hstack([x_genre, x_decade, x_title]).tocsr()
        combined = normalize(combined, norm="l2", axis=1)
        self.catalog_vectors_ = combined.toarray().astype(np.float32)

        # 2. Align item vectors strictly to train item_idx (0 .. n_train_items - 1)
        dim = self.catalog_vectors_.shape[1]
        train_vecs = np.zeros((n_train_items, dim), dtype=np.float32)
        mapped = movies[movies["item_idx"] >= 0]
        train_vecs[mapped["item_idx"].to_numpy(dtype=np.int64)] = self.catalog_vectors_[
            mapped.index.to_numpy(dtype=np.int64)
        ]
        self.train_item_vectors_ = train_vecs

        # 3. Build per-user L2-normalized taste profiles strictly from train interactions
        self.user_profiles_ = {}
        for user_idx, grp in train_df.groupby("user_idx", sort=False):
            items = grp["item_idx"].to_numpy(dtype=np.int64)
            ratings = grp["rating"].to_numpy(dtype=np.float32)

            if self.weighting == "positive":
                mask = ratings >= self.relevance_threshold
                if mask.any():
                    sel_items = items[mask]
                    weights = np.ones(len(sel_items), dtype=np.float32)
                else:
                    # Fallback if a user never gave >= 4 stars in train
                    sel_items = items
                    weights = ratings
            else:
                # Rating-centered: pulls toward > mean likes, pushes away from < mean dislikes
                centered = ratings - float(np.mean(ratings))
                if np.allclose(centered, 0.0):
                    sel_items = items
                    weights = np.ones(len(items), dtype=np.float32)
                else:
                    sel_items = items
                    weights = centered

            profile = (weights[:, None] * train_vecs[sel_items]).sum(axis=0)
            norm = float(np.linalg.norm(profile))
            if norm > 1e-12:
                profile = profile / norm
            self.user_profiles_[int(user_idx)] = profile.astype(np.float32)

        return self

    def get_similar_movies(self, movie_id: int, k: int = 5) -> List[Tuple[int, str, str, float]]:
        """FR-08: Item-to-item similar movies across the full 3,883-movie catalog (incl. cold-start)."""
        if movie_id not in self.movie_id_to_row_:
            raise KeyError(f"Unknown movie_id: {movie_id}")
        row = self.movie_id_to_row_[movie_id]
        seed_vec = self.catalog_vectors_[row]
        sims = self.catalog_vectors_ @ seed_vec
        sims[row] = -np.inf

        top_rows = np.argpartition(-sims, k)[:k]
        top_rows = top_rows[np.argsort(-sims[top_rows])]
        results = []
        for r in top_rows:
            m = self.movies_df_.iloc[int(r)]
            results.append((int(m["movie_id"]), str(m["title"]), str(m["genres"]), float(sims[int(r)])))
        return results

    def recommend_for_users(
        self,
        user_indices: List[int],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
        batch_size: int = 512,
    ) -> Dict[int, List[int]]:
        """Vectorized full-catalog Top-K scoring over all train-mapped items."""
        dim = self.train_item_vectors_.shape[1]
        item_matrix_t = self.train_item_vectors_.T  # (D, n_train_items)
        recs: Dict[int, List[int]] = {}

        for start in range(0, len(user_indices), batch_size):
            batch_users = user_indices[start : start + batch_size]
            u_mat = np.vstack([
                self.user_profiles_.get(u, np.zeros(dim, dtype=np.float32))
                for u in batch_users
            ])
            scores = u_mat @ item_matrix_t  # (B, n_train_items)

            for row_i, u in enumerate(batch_users):
                row_scores = scores[row_i]
                seen = seen_by_user.get(u, set())
                if seen:
                    row_scores[list(seen)] = -np.inf
                top_idx = np.argpartition(-row_scores, k)[:k]
                top_idx = top_idx[np.argsort(-row_scores[top_idx])]
                recs[u] = [int(i) for i in top_idx]

        return recs