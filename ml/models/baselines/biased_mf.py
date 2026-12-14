from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from ml.evaluation.metrics import rmse


class BiasedMFRecommender:
    """E03 — Biased Matrix Factorization (FunkSVD) trained via regularized mini-batch SGD."""

    def __init__(
        self,
        n_factors: int = 64,
        lr: float = 0.005,
        reg: float = 0.05,
        n_epochs: int = 25,
        batch_size: int = 1024,
        patience: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_factors = int(n_factors)
        self.lr = float(lr)
        self.reg = float(reg)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.seed = int(seed)

        self.n_users_: int = 0
        self.n_items_: int = 0
        self.global_mean_: float = 0.0
        self.user_bias_: np.ndarray = np.array([], dtype=np.float32)
        self.item_bias_: np.ndarray = np.array([], dtype=np.float32)
        self.P_: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.Q_: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.best_epoch_: int = 0
        self.history_: List[Tuple[int, float, Optional[float]]] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_items: int,
        val_df: Optional[pd.DataFrame] = None,
    ) -> "BiasedMFRecommender":
        rng = np.random.default_rng(self.seed)
        self.n_users_ = int(n_users)
        self.n_items_ = int(n_items)
        self.global_mean_ = float(train_df["rating"].mean())

        self.user_bias_ = np.zeros(self.n_users_, dtype=np.float32)
        self.item_bias_ = np.zeros(self.n_items_, dtype=np.float32)
        self.P_ = rng.normal(0.0, 0.05, size=(self.n_users_, self.n_factors)).astype(np.float32)
        self.Q_ = rng.normal(0.0, 0.05, size=(self.n_items_, self.n_factors)).astype(np.float32)

        u_all = train_df["user_idx"].to_numpy(dtype=np.int64)
        i_all = train_df["item_idx"].to_numpy(dtype=np.int64)
        r_all = train_df["rating"].to_numpy(dtype=np.float32)
        n_samples = len(r_all)

        val_u = val_df["user_idx"].to_numpy(dtype=np.int64) if val_df is not None else None
        val_i = val_df["item_idx"].to_numpy(dtype=np.int64) if val_df is not None else None
        val_r = val_df["rating"].to_numpy(dtype=np.float32) if val_df is not None else None

        best_val_rmse = float("inf")
        best_state = None
        stale_epochs = 0
        self.history_ = []

        for epoch in range(1, self.n_epochs + 1):
            perm = rng.permutation(n_samples)
            sq_err_sum = 0.0

            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                u_b = u_all[idx]
                i_b = i_all[idx]
                r_b = r_all[idx]

                bu = self.user_bias_[u_b]
                bi = self.item_bias_[i_b]
                pu = self.P_[u_b]
                qi = self.Q_[i_b]

                pred = self.global_mean_ + bu + bi + np.sum(pu * qi, axis=1)
                err = r_b - pred
                sq_err_sum += float(np.sum(err * err))

                # Per-sample regularized SGD updates accumulated safely over duplicate indices
                d_bu = self.lr * (err - self.reg * bu)
                d_bi = self.lr * (err - self.reg * bi)
                d_pu = self.lr * (err[:, None] * qi - self.reg * pu)
                d_qi = self.lr * (err[:, None] * pu - self.reg * qi)

                np.add.at(self.user_bias_, u_b, d_bu)
                np.add.at(self.item_bias_, i_b, d_bi)
                np.add.at(self.P_, u_b, d_pu)
                np.add.at(self.Q_, i_b, d_qi)

            train_rmse = float(np.sqrt(sq_err_sum / max(n_samples, 1)))
            val_rmse_val: Optional[float] = None

            if val_df is not None and val_u is not None and val_i is not None and val_r is not None:
                val_preds = self.predict_ratings(val_u, val_i)
                val_rmse_val = rmse(val_r, val_preds)

                if val_rmse_val < best_val_rmse - 1e-4:
                    best_val_rmse = val_rmse_val
                    self.best_epoch_ = epoch
                    best_state = (
                        self.user_bias_.copy(),
                        self.item_bias_.copy(),
                        self.P_.copy(),
                        self.Q_.copy(),
                    )
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        self.history_.append((epoch, train_rmse, val_rmse_val))
                        break
            else:
                self.best_epoch_ = epoch

            self.history_.append((epoch, train_rmse, val_rmse_val))

        if best_state is not None:
            self.user_bias_, self.item_bias_, self.P_, self.Q_ = best_state

        return self

    def predict_ratings(self, user_indices: np.ndarray, item_indices: np.ndarray) -> np.ndarray:
        """Axis A: Explicit rating prediction with clean cold-item fallback (mu + b_u)."""
        u_arr = np.asarray(user_indices, dtype=np.int64)
        i_arr = np.asarray(item_indices, dtype=np.int64)
        preds = np.full(len(u_arr), self.global_mean_, dtype=np.float64)

        valid_u = (u_arr >= 0) & (u_arr < self.n_users_)
        preds[valid_u] += self.user_bias_[u_arr[valid_u]]

        valid_i = (i_arr >= 0) & (i_arr < self.n_items_)
        preds[valid_i] += self.item_bias_[i_arr[valid_i]]

        valid_both = valid_u & valid_i
        if np.any(valid_both):
            dots = np.sum(self.P_[u_arr[valid_both]] * self.Q_[i_arr[valid_both]], axis=1)
            preds[valid_both] += dots

        return np.clip(preds, 1.0, 5.0)

    def recommend_for_users(
        self,
        user_indices: List[int],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
        batch_size: int = 512,
    ) -> Dict[int, List[int]]:
        """Axis B/C: Full-catalog Top-K ranking by predicted rating score."""
        q_t = self.Q_.T  # (d, n_items)
        recs: Dict[int, List[int]] = {}

        for start in range(0, len(user_indices), batch_size):
            batch_users = user_indices[start : start + batch_size]
            u_arr = np.asarray(batch_users, dtype=np.int64)
            scores = (
                self.global_mean_
                + self.user_bias_[u_arr, None]
                + self.item_bias_[None, :]
                + (self.P_[u_arr] @ q_t)
            )

            for row_i, u in enumerate(batch_users):
                row_scores = scores[row_i]
                seen = seen_by_user.get(u, set())
                if seen:
                    row_scores[list(seen)] = -np.inf
                top_idx = np.argpartition(-row_scores, k)[:k]
                top_idx = top_idx[np.argsort(-row_scores[top_idx])]
                recs[u] = [int(i) for i in top_idx]

        return recs