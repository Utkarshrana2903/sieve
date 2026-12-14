from typing import Dict, List, Set

import numpy as np
import pandas as pd


class PopularityRecommender:
    """E01 — Non-personalized popularity baseline (fit strictly on train)."""

    def __init__(self, mode: str = "count", bayesian_m: float = 50.0) -> None:
        if mode not in ("count", "bayesian"):
            raise ValueError(f"Unsupported popularity mode: {mode}")
        self.mode = mode
        self.bayesian_m = float(bayesian_m)
        self.ranked_items_: np.ndarray = np.array([], dtype=np.int64)
        self.item_scores_: Dict[int, float] = {}
        self.global_mean_: float = 0.0

    def fit(self, train_df: pd.DataFrame, n_items: int) -> "PopularityRecommender":
        self.global_mean_ = float(train_df["rating"].mean())
        stats = train_df.groupby("item_idx")["rating"].agg(["count", "mean"])

        scores = np.full(n_items, -np.inf, dtype=np.float64)
        counts = stats["count"].to_numpy(dtype=np.float64)
        means = stats["mean"].to_numpy(dtype=np.float64)
        idx = stats.index.to_numpy(dtype=np.int64)

        if self.mode == "count":
            vals = counts
        else:
            m = self.bayesian_m
            vals = (counts * means + m * self.global_mean_) / (counts + m)

        scores[idx] = vals
        # Deterministic tie-breaking by item_idx
        self.ranked_items_ = np.lexsort((np.arange(n_items), -scores))
        self.item_scores_ = {int(i): float(scores[i]) for i in idx}
        return self

    def recommend_for_user(self, seen_items: Set[int], k: int = 10) -> List[int]:
        recs: List[int] = []
        for item_idx in self.ranked_items_:
            item_int = int(item_idx)
            if item_int not in seen_items:
                recs.append(item_int)
                if len(recs) == k:
                    break
        return recs

    def recommend_for_users(
        self,
        user_indices: List[int],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
    ) -> Dict[int, List[int]]:
        return {
            u: self.recommend_for_user(seen_by_user.get(u, set()), k=k)
            for u in user_indices
        }