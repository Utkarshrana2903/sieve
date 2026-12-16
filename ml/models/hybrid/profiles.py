from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy import sparse


def compute_bayesian_weights(
    ratings: Sequence[float],
    global_mean: float,
    m0: float = 5.0,
) -> np.ndarray:
    """Bayesian-shrunk rating centering: w_uj = r_uj - (n_u * mean_u + m0 * mu_global) / (n_u + m0)."""
    r = np.asarray(ratings, dtype=np.float32)
    n_u = len(r)
    if n_u == 0:
        return np.array([], dtype=np.float32)
    mu_tilde = (float(r.sum()) + float(m0) * float(global_mean)) / (n_u + float(m0))
    return (r - mu_tilde).astype(np.float32)


def build_truncated_histories(
    train_df: pd.DataFrame,
    max_n: Optional[int],
) -> Tuple[Dict[int, List[Tuple[int, float]]], Dict[int, Set[int]]]:
    """
    Build leak-free chronological prefix histories H_u(n_u) and matching seen-item masks.
    - max_n = 0: empty history & empty seen set for all users (pure cold-start).
    - max_n > 0: earliest max_n chronological training interactions per user.
    - max_n = None: full training history (16+ interactions on ML-1M).
    """
    mapped = train_df[train_df["item_idx"] >= 0]
    if max_n == 0:
        return {}, {}

    sort_cols = ["user_idx", "timestamp", "item_idx"] if "timestamp" in mapped.columns else ["user_idx", "item_idx"]
    ordered = mapped.sort_values(sort_cols, kind="mergesort")

    if max_n is not None:
        ordered = ordered.groupby("user_idx", sort=False).head(int(max_n))

    histories: Dict[int, List[Tuple[int, float]]] = {}
    seen_by_user: Dict[int, Set[int]] = {}

    for u, i, r in zip(
        ordered["user_idx"].to_numpy(dtype=np.int64),
        ordered["item_idx"].to_numpy(dtype=np.int64),
        ordered["rating"].to_numpy(dtype=np.float32),
    ):
        u_int, i_int, r_flt = int(u), int(i), float(r)
        if u_int not in histories:
            histories[u_int] = []
            seen_by_user[u_int] = set()
        histories[u_int].append((i_int, r_flt))
        seen_by_user[u_int].add(i_int)

    return histories, seen_by_user


def build_popularity_prior(train_df: pd.DataFrame, n_items: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return raw train interaction counts and normalized log-support prior q_i in [0, 1]."""
    mapped = train_df[(train_df["item_idx"] >= 0) & (train_df["item_idx"] < n_items)]
    counts = np.bincount(mapped["item_idx"].to_numpy(dtype=np.int64), minlength=n_items).astype(np.float32)
    log_counts = np.log1p(counts)
    max_log = float(log_counts.max()) if log_counts.size > 0 else 1.0
    prior = (log_counts / max(max_log, 1e-8)).astype(np.float32)
    return counts, prior


def _minmax_normalize_rows(scores: np.ndarray) -> np.ndarray:
    """Per-user min-max normalization into [0, 1] for scale-safe blending."""
    row_min = scores.min(axis=1, keepdims=True)
    row_max = scores.max(axis=1, keepdims=True)
    denom = np.where((row_max - row_min) > 1e-8, row_max - row_min, 1.0)
    return ((scores - row_min) / denom).astype(np.float32)


def _top_k_from_scores(
    scores: np.ndarray,
    user_indices: List[int],
    seen_by_user: Dict[int, Set[int]],
    k: int,
) -> Dict[int, List[int]]:
    n_items = scores.shape[1]
    eff_k = min(int(k), n_items)
    recs: Dict[int, List[int]] = {}
    for row_i, u in enumerate(user_indices):
        row = scores[row_i].copy()
        seen = seen_by_user.get(u, set())
        if seen:
            row[list(seen)] = -np.inf
        top_idx = np.argpartition(-row, eff_k - 1)[:eff_k]
        top_idx = top_idx[np.argsort(-row[top_idx])]
        recs[u] = [int(i) for i in top_idx]
    return recs


class SmoothedContentScorer:
    """Phase 04, Part 1 — Bayesian-shrunk TF-IDF user profile with optional train-only quality prior."""

    def __init__(
        self,
        item_vectors,
        global_mean: float,
        popularity_prior: np.ndarray,
        m0: float = 5.0,
        prior_gamma: float = 0.0,
    ) -> None:
        self.item_vectors = (
            item_vectors.toarray().astype(np.float32)
            if sparse.issparse(item_vectors)
            else np.asarray(item_vectors, dtype=np.float32)
        )
        self.n_items, self.vocab_dim = self.item_vectors.shape
        self.global_mean = float(global_mean)
        self.popularity_prior = np.asarray(popularity_prior, dtype=np.float32)
        self.m0 = float(m0)
        self.prior_gamma = float(prior_gamma)

    def build_user_profile(self, history: List[Tuple[int, float]]) -> Tuple[np.ndarray, bool]:
        """Build L2-normalized Bayesian-shrunk TF-IDF user vector. Returns (vec, has_signal)."""
        if not history:
            return np.zeros(self.vocab_dim, dtype=np.float32), False

        item_ids = np.array([i for i, _ in history], dtype=np.int64)
        ratings = [r for _, r in history]
        weights = compute_bayesian_weights(ratings, self.global_mean, m0=self.m0)

        profile = weights @ self.item_vectors[item_ids]
        norm = float(np.linalg.norm(profile))
        if norm < 1e-8:
            # Fallback to positive-only average if centered weights cancel exactly
            pos_mask = np.asarray(ratings, dtype=np.float32) >= 4.0
            if np.any(pos_mask):
                profile = self.item_vectors[item_ids[pos_mask]].mean(axis=0)
                norm = float(np.linalg.norm(profile))
        if norm < 1e-8:
            return np.zeros(self.vocab_dim, dtype=np.float32), False

        return (profile / norm).astype(np.float32), True

    def score_users(
        self,
        user_indices: List[int],
        histories: Dict[int, List[Tuple[int, float]]],
        batch_size: int = 512,
    ) -> np.ndarray:
        """Return (len(user_indices), n_items) content scores with clean popularity fallback."""
        n_u = len(user_indices)
        all_scores = np.empty((n_u, self.n_items), dtype=np.float32)
        v_t = self.item_vectors.T

        for start in range(0, n_u, batch_size):
            batch_u = user_indices[start : start + batch_size]
            bsz = len(batch_u)
            u_mat = np.zeros((bsz, self.vocab_dim), dtype=np.float32)
            has_sig = np.zeros(bsz, dtype=bool)

            for idx, u in enumerate(batch_u):
                vec, ok = self.build_user_profile(histories.get(u, []))
                u_mat[idx] = vec
                has_sig[idx] = ok

            cos_scores = u_mat @ v_t  # (B, n_items)
            if self.prior_gamma > 0.0:
                norm_cos = _minmax_normalize_rows(cos_scores)
                blended = (1.0 - self.prior_gamma) * norm_cos + self.prior_gamma * self.popularity_prior[None, :]
            else:
                blended = cos_scores

            # Zero-history / zero-signal fallback to train-only popularity prior
            if not np.all(has_sig):
                blended[~has_sig] = self.popularity_prior[None, :]

            all_scores[start : start + bsz] = blended

        return all_scores

    def recommend_for_users(
        self,
        user_indices: List[int],
        histories: Dict[int, List[Tuple[int, float]]],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
    ) -> Dict[int, List[int]]:
        scores = self.score_users(user_indices, histories)
        return _top_k_from_scores(scores, user_indices, seen_by_user, k=k)


class InductiveCFFoldInScorer:
    """Phase 04, Part 1 — Leak-free inductive CF fold-in from frozen E06b Item Tower embeddings."""

    def __init__(
        self,
        item_embeddings: np.ndarray,
        global_mean: float,
        popularity_prior: np.ndarray,
        m0: float = 5.0,
    ) -> None:
        raw = np.asarray(item_embeddings, dtype=np.float32)
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        self.item_embeddings = (raw / np.where(norms > 1e-8, norms, 1.0)).astype(np.float32)
        self.n_items, self.embed_dim = self.item_embeddings.shape
        self.global_mean = float(global_mean)
        self.popularity_prior = np.asarray(popularity_prior, dtype=np.float32)
        self.m0 = float(m0)

    def build_fold_in_vector(self, history: List[Tuple[int, float]]) -> Tuple[np.ndarray, bool]:
        """Synthesize L2-normalized user vector inductively from frozen E06b item embeddings."""
        if not history:
            return np.zeros(self.embed_dim, dtype=np.float32), False

        item_ids = np.array([i for i, _ in history], dtype=np.int64)
        ratings = [r for _, r in history]
        weights = compute_bayesian_weights(ratings, self.global_mean, m0=self.m0)
        pos_weights = np.maximum(weights, 0.0)

        if float(pos_weights.sum()) < 1e-8:
            # If user only rated <= mean so far, use highest-rated items >= 3.5 as soft fallback
            r_arr = np.asarray(ratings, dtype=np.float32)
            soft_mask = r_arr >= 3.5
            if not np.any(soft_mask):
                return np.zeros(self.embed_dim, dtype=np.float32), False
            vec = self.item_embeddings[item_ids[soft_mask]].mean(axis=0)
        else:
            vec = pos_weights @ self.item_embeddings[item_ids]

        norm = float(np.linalg.norm(vec))
        if norm < 1e-8:
            return np.zeros(self.embed_dim, dtype=np.float32), False
        return (vec / norm).astype(np.float32), True

    def score_users(
        self,
        user_indices: List[int],
        histories: Dict[int, List[Tuple[int, float]]],
        batch_size: int = 512,
    ) -> np.ndarray:
        """Return (len(user_indices), n_items) cosine scores with clean n_u=0 popularity fallback."""
        n_u = len(user_indices)
        all_scores = np.empty((n_u, self.n_items), dtype=np.float32)
        v_t = self.item_embeddings.T

        for start in range(0, n_u, batch_size):
            batch_u = user_indices[start : start + batch_size]
            bsz = len(batch_u)
            u_mat = np.zeros((bsz, self.embed_dim), dtype=np.float32)
            has_sig = np.zeros(bsz, dtype=bool)

            for idx, u in enumerate(batch_u):
                vec, ok = self.build_fold_in_vector(histories.get(u, []))
                u_mat[idx] = vec
                has_sig[idx] = ok

            scores = u_mat @ v_t
            if not np.all(has_sig):
                scores[~has_sig] = self.popularity_prior[None, :]

            all_scores[start : start + bsz] = scores

        return all_scores

    def recommend_for_users(
        self,
        user_indices: List[int],
        histories: Dict[int, List[Tuple[int, float]]],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
    ) -> Dict[int, List[int]]:
        scores = self.score_users(user_indices, histories)
        return _top_k_from_scores(scores, user_indices, seen_by_user, k=k)