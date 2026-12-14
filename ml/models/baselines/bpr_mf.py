from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


def _fast_ndcg_at_k(recs: Dict[int, List[int]], ground_truth: Dict[int, Set[int]], k: int = 10) -> float:
    """Lightweight NDCG@K helper for validation early stopping during training."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    scores: List[float] = []
    for u, rel_items in ground_truth.items():
        if not rel_items:
            continue
        ranked = recs.get(u, [])[:k]
        hits = np.fromiter((1.0 if item in rel_items else 0.0 for item in ranked), dtype=np.float64)
        dcg = float(np.sum(hits * discounts[: len(hits)]))
        n_ideal = min(len(rel_items), k)
        idcg = float(np.sum(discounts[:n_ideal]))
        scores.append(dcg / idcg if idcg > 0.0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


class BPRMFRecommender:
    """E04 — Matrix Factorization trained with Bayesian Personalized Ranking (BPR-Opt)."""

    def __init__(
        self,
        n_factors: int = 64,
        lr: float = 0.02,
        reg: float = 0.01,
        n_epochs: int = 30,
        batch_size: int = 1024,
        relevance_threshold: float = 4.0,
        eval_every: int = 5,
        patience: int = 3,
        seed: int = 42,
    ) -> None:
        self.n_factors = int(n_factors)
        self.lr = float(lr)
        self.reg = float(reg)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.relevance_threshold = float(relevance_threshold)
        self.eval_every = int(eval_every)
        self.patience = int(patience)
        self.seed = int(seed)

        self.n_users_: int = 0
        self.n_items_: int = 0
        self.item_bias_: np.ndarray = np.array([], dtype=np.float32)
        self.P_: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.Q_: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.best_epoch_: int = 0
        self.history_: List[Tuple[int, float, Optional[float]]] = []

    def _sample_negatives(
        self,
        u_pos: np.ndarray,
        seen_list: List[Set[int]],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Uniformly sample one unobserved negative item per positive (u, i+) pair."""
        n = len(u_pos)
        negs = rng.integers(0, self.n_items_, size=n, dtype=np.int64)
        for idx in range(n):
            seen = seen_list[int(u_pos[idx])]
            if seen and len(seen) < self.n_items_:
                cand = int(negs[idx])
                while cand in seen:
                    cand = int(rng.integers(0, self.n_items_))
                negs[idx] = cand
        return negs

    def fit(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_items: int,
        val_ground_truth: Optional[Dict[int, Set[int]]] = None,
        seen_by_user: Optional[Dict[int, Set[int]]] = None,
        eval_k: int = 10,
    ) -> "BPRMFRecommender":
        rng = np.random.default_rng(self.seed)
        self.n_users_ = int(n_users)
        self.n_items_ = int(n_items)

        # No global mean or user bias: both cancel out in pairwise (x_ui+ - x_ui-)
        self.item_bias_ = np.zeros(self.n_items_, dtype=np.float32)
        self.P_ = rng.normal(0.0, 0.05, size=(self.n_users_, self.n_factors)).astype(np.float32)
        self.Q_ = rng.normal(0.0, 0.05, size=(self.n_items_, self.n_factors)).astype(np.float32)

        # Exclude ALL train-observed items (including 1-3 star ratings) from negative sampling
        seen_list: List[Set[int]] = [set() for _ in range(self.n_users_)]
        for u, i in zip(
            train_df["user_idx"].to_numpy(dtype=np.int64),
            train_df["item_idx"].to_numpy(dtype=np.int64),
        ):
            if 0 <= u < self.n_users_ and 0 <= i < self.n_items_:
                seen_list[int(u)].add(int(i))

        pos_df = train_df[train_df["rating"] >= self.relevance_threshold]
        u_all = pos_df["user_idx"].to_numpy(dtype=np.int64)
        i_pos_all = pos_df["item_idx"].to_numpy(dtype=np.int64)
        n_pos = len(u_all)

        val_users = sorted(val_ground_truth.keys()) if val_ground_truth else []
        eval_seen = seen_by_user if seen_by_user is not None else {u: seen_list[u] for u in val_users}

        best_val_ndcg = -1.0
        best_state = None
        stale_checks = 0
        self.history_ = []

        for epoch in range(1, self.n_epochs + 1):
            perm = rng.permutation(n_pos)
            u_epoch = u_all[perm]
            i_pos_epoch = i_pos_all[perm]
            i_neg_epoch = self._sample_negatives(u_epoch, seen_list, rng)

            loss_sum = 0.0
            for start in range(0, n_pos, self.batch_size):
                u_b = u_epoch[start : start + self.batch_size]
                ip_b = i_pos_epoch[start : start + self.batch_size]
                in_b = i_neg_epoch[start : start + self.batch_size]

                pu = self.P_[u_b]
                qi_p = self.Q_[ip_b]
                qi_n = self.Q_[in_b]
                bi_p = self.item_bias_[ip_b]
                bi_n = self.item_bias_[in_b]

                # Pairwise margin: x_{u i+ i-} = (b_{i+} - b_{i-}) + p_u . (q_{i+} - q_{i-})
                x_uij = (bi_p - bi_n) + np.sum(pu * (qi_p - qi_n), axis=1)
                loss_sum += float(np.sum(np.logaddexp(0.0, -x_uij)))

                # Gradient push weight g = 1 - sigmoid(x_uij) = sigmoid(-x_uij)
                g = (1.0 / (1.0 + np.exp(np.clip(x_uij, -30.0, 30.0)))).astype(np.float32)

                d_pu = self.lr * (g[:, None] * (qi_p - qi_n) - self.reg * pu)
                d_qi_p = self.lr * (g[:, None] * pu - self.reg * qi_p)
                d_qi_n = self.lr * (-g[:, None] * pu - self.reg * qi_n)
                d_bi_p = self.lr * (g - self.reg * bi_p)
                d_bi_n = self.lr * (-g - self.reg * bi_n)

                np.add.at(self.P_, u_b, d_pu)
                np.add.at(self.Q_, ip_b, d_qi_p)
                np.add.at(self.Q_, in_b, d_qi_n)
                np.add.at(self.item_bias_, ip_b, d_bi_p)
                np.add.at(self.item_bias_, in_b, d_bi_n)

            mean_loss = loss_sum / max(n_pos, 1)
            val_ndcg: Optional[float] = None

            if val_ground_truth and (epoch % self.eval_every == 0 or epoch == self.n_epochs):
                val_recs = self.recommend_for_users(val_users, seen_by_user=eval_seen, k=eval_k)
                val_ndcg = _fast_ndcg_at_k(val_recs, val_ground_truth, k=eval_k)

                if val_ndcg > best_val_ndcg + 1e-4:
                    best_val_ndcg = val_ndcg
                    self.best_epoch_ = epoch
                    best_state = (self.item_bias_.copy(), self.P_.copy(), self.Q_.copy())
                    stale_checks = 0
                else:
                    stale_checks += 1
                    if stale_checks >= self.patience:
                        self.history_.append((epoch, mean_loss, val_ndcg))
                        break
            elif not val_ground_truth:
                self.best_epoch_ = epoch

            self.history_.append((epoch, mean_loss, val_ndcg))

        if best_state is not None:
            self.item_bias_, self.P_, self.Q_ = best_state

        return self

    def recommend_for_users(
        self,
        user_indices: List[int],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
        batch_size: int = 512,
    ) -> Dict[int, List[int]]:
        """Axis B/C: Full-catalog Top-K ranking by BPR affinity score (b_i + p_u . q_i)."""
        q_t = self.Q_.T  # (d, n_items)
        recs: Dict[int, List[int]] = {}

        for start in range(0, len(user_indices), batch_size):
            batch_users = user_indices[start : start + batch_size]
            u_arr = np.asarray(batch_users, dtype=np.int64)
            scores = self.item_bias_[None, :] + (self.P_[u_arr] @ q_t)

            for row_i, u in enumerate(batch_users):
                row_scores = scores[row_i]
                seen = seen_by_user.get(u, set())
                if seen:
                    row_scores[list(seen)] = -np.inf
                top_idx = np.argpartition(-row_scores, k)[:k]
                top_idx = top_idx[np.argsort(-row_scores[top_idx])]
                recs[u] = [int(i) for i in top_idx]

        return recs