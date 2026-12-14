from typing import Dict, List, Set

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class ItemKNNRecommender:
    """Memory-based Item-Item CF with Adjusted Cosine Similarity and significance shrinkage."""

    def __init__(self, top_k_neighbors: int = 50, shrinkage: float = 25.0) -> None:
        self.top_k_neighbors = int(top_k_neighbors)
        self.shrinkage = float(shrinkage)

        self.n_users_: int = 0
        self.n_items_: int = 0
        self.global_mean_: float = 0.0
        self.user_means_: np.ndarray = np.array([], dtype=np.float32)
        self.r_centered_: csr_matrix = csr_matrix((0, 0), dtype=np.float32)
        self.r_pos_rank_: csr_matrix = csr_matrix((0, 0), dtype=np.float32)
        self.sim_topk_: csr_matrix = csr_matrix((0, 0), dtype=np.float32)
        self.sim_pos_topk_: csr_matrix = csr_matrix((0, 0), dtype=np.float32)

    def fit(self, train_df: pd.DataFrame, n_users: int, n_items: int) -> "ItemKNNRecommender":
        self.n_users_ = int(n_users)
        self.n_items_ = int(n_items)
        self.global_mean_ = float(train_df["rating"].mean())

        # Compute per-user training mean strictly on train (zero leakage)
        user_means = np.full(self.n_users_, self.global_mean_, dtype=np.float32)
        u_stats = train_df.groupby("user_idx")["rating"].mean()
        user_means[u_stats.index.to_numpy(dtype=np.int64)] = u_stats.to_numpy(dtype=np.float32)
        self.user_means_ = user_means

        u_idx = train_df["user_idx"].to_numpy(dtype=np.int64)
        i_idx = train_df["item_idx"].to_numpy(dtype=np.int64)
        ratings = train_df["rating"].to_numpy(dtype=np.float32)
        centered = ratings - user_means[u_idx]

        # Sparse user-item matrices: centered (for explicit) and positive-centered (for Top-N)
        r_centered = csr_matrix((centered, (u_idx, i_idx)), shape=(self.n_users_, self.n_items_), dtype=np.float32)
        pos_weights = np.maximum(centered, 0.0)
        r_pos = csr_matrix((pos_weights, (u_idx, i_idx)), shape=(self.n_users_, self.n_items_), dtype=np.float32)
        binary = csr_matrix(
            (np.ones(len(u_idx), dtype=np.float32), (u_idx, i_idx)),
            shape=(self.n_users_, self.n_items_),
            dtype=np.float32,
        )

        self.r_centered_ = r_centered
        self.r_pos_rank_ = r_pos

        # Vectorized Adjusted Cosine over centered columns + exact co-rating shrinkage
        dot = (r_centered.T @ r_centered).toarray().astype(np.float32)
        norms = np.sqrt(np.asarray(r_centered.power(2).sum(axis=0)).ravel()).astype(np.float32)
        denom = np.outer(norms, norms)
        sim = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 1e-12)

        co_counts = (binary.T @ binary).toarray().astype(np.float32)
        if self.shrinkage > 0.0:
            sim *= co_counts / (co_counts + self.shrinkage)

        np.fill_diagonal(sim, 0.0)

        # Prune each item row to its Top-K neighbors by |sim| (explicit) and positive sim (ranking)
        k = min(self.top_k_neighbors, max(self.n_items_ - 1, 1))
        self.sim_topk_ = self._prune_topk(sim, k=k, positive_only=False)
        self.sim_pos_topk_ = self._prune_topk(sim, k=k, positive_only=True)
        return self

    @staticmethod
    def _prune_topk(sim: np.ndarray, k: int, positive_only: bool) -> csr_matrix:
        n = sim.shape[0]
        rows, cols, vals = [], [], []
        for i in range(n):
            row = sim[i]
            if positive_only:
                valid = np.where(row > 0.0)[0]
                if len(valid) == 0:
                    continue
                if len(valid) > k:
                    top_local = np.argpartition(-row[valid], k)[:k]
                    sel = valid[top_local]
                else:
                    sel = valid
            else:
                abs_row = np.abs(row)
                valid = np.where(abs_row > 0.0)[0]
                if len(valid) == 0:
                    continue
                if len(valid) > k:
                    top_local = np.argpartition(-abs_row[valid], k)[:k]
                    sel = valid[top_local]
                else:
                    sel = valid
            rows.append(np.full(len(sel), i, dtype=np.int32))
            cols.append(sel.astype(np.int32))
            vals.append(row[sel].astype(np.float32))

        if not rows:
            return csr_matrix((n, n), dtype=np.float32)
        return csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n, n),
            dtype=np.float32,
        )

    def predict_ratings(self, user_indices: np.ndarray, item_indices: np.ndarray) -> np.ndarray:
        """Axis A: Explicit rating prediction for (user_idx, item_idx) pairs."""
        u_arr = np.asarray(user_indices, dtype=np.int64)
        i_arr = np.asarray(item_indices, dtype=np.int64)
        preds = np.full(len(u_arr), self.global_mean_, dtype=np.float64)

        valid_u = (u_arr >= 0) & (u_arr < self.n_users_)
        preds[valid_u] = self.user_means_[u_arr[valid_u]]

        valid_both = valid_u & (i_arr >= 0) & (i_arr < self.n_items_)
        if not np.any(valid_both):
            return np.clip(preds, 1.0, 5.0)

        sim_t = self.sim_topk_.T.tocsr()
        abs_sim_t = np.abs(sim_t)

        # Group by unique users in batches to compute sparse dot products cleanly
        valid_positions = np.where(valid_both)[0]
        v_users = u_arr[valid_positions]
        v_items = i_arr[valid_positions]

        # Build lookup from user -> positions
        order = np.argsort(v_users, kind="mergesort")
        v_users_s = v_users[order]
        v_items_s = v_items[order]
        pos_s = valid_positions[order]

        unique_u, starts, counts = np.unique(v_users_s, return_index=True, return_counts=True)
        batch_size = 512
        for b_start in range(0, len(unique_u), batch_size):
            b_u = unique_u[b_start : b_start + batch_size]
            r_sub = self.r_centered_[b_u]
            # Indicator of which items user rated in train (1.0 where observed)
            obs_sub = r_sub.copy()
            obs_sub.data = np.ones_like(obs_sub.data)

            num_mat = (r_sub @ sim_t).toarray()
            den_mat = (obs_sub @ abs_sim_t).toarray()

            for local_idx in range(len(b_u)):
                g_idx = b_start + local_idx
                s = starts[g_idx]
                e = s + counts[g_idx]
                items_for_u = v_items_s[s:e]
                nums = num_mat[local_idx, items_for_u]
                dens = den_mat[local_idx, items_for_u]
                has_nbrs = dens > 1e-12
                adj = np.zeros_like(nums, dtype=np.float64)
                adj[has_nbrs] = nums[has_nbrs] / dens[has_nbrs]
                preds[pos_s[s:e]] = self.user_means_[b_u[local_idx]] + adj

        return np.clip(preds, 1.0, 5.0)

    def recommend_for_users(
        self,
        user_indices: List[int],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
        batch_size: int = 512,
    ) -> Dict[int, List[int]]:
        """Axis B/C: Full-catalog Top-K ranking over unseen train-mapped items."""
        sim_pos_t = self.sim_pos_topk_.T.tocsr()
        recs: Dict[int, List[int]] = {}

        for start in range(0, len(user_indices), batch_size):
            batch_users = user_indices[start : start + batch_size]
            scores = (self.r_pos_rank_[batch_users] @ sim_pos_t).toarray()

            for row_i, u in enumerate(batch_users):
                row_scores = scores[row_i]
                seen = seen_by_user.get(u, set())
                if seen:
                    row_scores[list(seen)] = -np.inf
                top_idx = np.argpartition(-row_scores, k)[:k]
                top_idx = top_idx[np.argsort(-row_scores[top_idx])]
                recs[u] = [int(i) for i in top_idx]

        return recs