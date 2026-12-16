import random
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from ml.models.hybrid.profiles import (
    InductiveCFFoldInScorer,
    SmoothedContentScorer,
    build_truncated_histories,
    compute_bayesian_weights,
)


def zscore_normalize_rows(scores: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Per-user z-score standardization across items so CF and Content sit on an identical scale."""
    arr = np.asarray(scores, dtype=np.float32)
    mean = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, keepdims=True)
    denom = np.where(std > eps, std, 1.0)
    return ((arr - mean) / denom).astype(np.float32)


def build_item_genre_matrix(movies_df: pd.DataFrame, n_items: int) -> np.ndarray:
    """Build (n_items, n_genres) binary matrix from movies.parquet for genre entropy features."""
    mapped = movies_df[(movies_df["item_idx"] >= 0) & (movies_df["item_idx"] < n_items)]
    genre_set: Set[str] = set()
    for g_str in mapped["genres"].dropna().astype(str):
        for g in g_str.split("|"):
            g_clean = g.strip()
            if g_clean and g_clean != "(no genres listed)":
                genre_set.add(g_clean)

    genres = sorted(genre_set)
    g2idx = {g: idx for idx, g in enumerate(genres)}
    mat = np.zeros((n_items, max(len(genres), 1)), dtype=np.float32)

    for i_idx, g_str in zip(mapped["item_idx"].to_numpy(dtype=np.int64), mapped["genres"].fillna("").astype(str)):
        for g in g_str.split("|"):
            g_clean = g.strip()
            if g_clean in g2idx:
                mat[int(i_idx), g2idx[g_clean]] = 1.0
    return mat


def _top_k_mean_per_row(z_scores: np.ndarray, top_k: int = 10) -> np.ndarray:
    """Mean of the top-k z-scores per row (measures signal peakiness above the catalog mean)."""
    k = min(int(top_k), z_scores.shape[1])
    part = np.partition(z_scores, z_scores.shape[1] - k, axis=1)[:, -k:]
    return part.mean(axis=1).astype(np.float32)


def extract_user_gate_features(
    user_indices: Sequence[int],
    histories: Dict[int, List[Tuple[int, float]]],
    cf_z_scores: np.ndarray,
    content_z_scores: np.ndarray,
    item_genre_matrix: np.ndarray,
    global_mean: float,
    m0: float = 5.0,
    peak_k: int = 10,
) -> np.ndarray:
    """
    Extract 6 leak-free user-history quality & confidence signals strictly from H_u(n_u):
      [log(1 + n_u), pos_frac_u, std(r_u), genre_entropy_u, cf_peak_u, content_peak_u]
    """
    n_u_total = len(user_indices)
    feats = np.zeros((n_u_total, 6), dtype=np.float32)

    cf_peaks = _top_k_mean_per_row(cf_z_scores, top_k=peak_k)
    ct_peaks = _top_k_mean_per_row(content_z_scores, top_k=peak_k)
    n_genres = item_genre_matrix.shape[1]
    max_entropy = float(np.log(max(n_genres, 2)))

    for row_idx, u in enumerate(user_indices):
        hist = histories.get(u, [])
        n_hist = len(hist)
        feats[row_idx, 0] = float(np.log1p(n_hist))

        if n_hist > 0:
            item_ids = np.array([i for i, _ in hist], dtype=np.int64)
            ratings = np.array([r for _, r in hist], dtype=np.float32)
            weights = compute_bayesian_weights(ratings, global_mean=global_mean, m0=m0)
            feats[row_idx, 1] = float(np.mean(weights > 0.0))
            feats[row_idx, 2] = float(np.std(ratings)) if n_hist > 1 else 0.0

            g_counts = item_genre_matrix[item_ids].sum(axis=0)
            g_sum = float(g_counts.sum())
            if g_sum > 0.0:
                probs = g_counts[g_counts > 0.0] / g_sum
                entropy = float(-np.sum(probs * np.log(probs)))
                feats[row_idx, 3] = entropy / max_entropy

        feats[row_idx, 4] = cf_peaks[row_idx]
        feats[row_idx, 5] = ct_peaks[row_idx]

    return feats


def blend_normalized_scores(
    cf_z_scores: np.ndarray,
    content_z_scores: np.ndarray,
    alphas: np.ndarray,
) -> np.ndarray:
    """S_hybrid(u, i) = alpha_u * z_CF(u, i) + (1 - alpha_u) * z_Content(u, i)."""
    a = np.asarray(alphas, dtype=np.float32).reshape(-1, 1)
    return (a * cf_z_scores + (1.0 - a) * content_z_scores).astype(np.float32)


class FixedHybridBlender:
    """E07a — Fixed global hybrid weighting (constant alpha across all users)."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = float(alpha)

    def predict_alphas(
        self,
        user_indices: Sequence[int],
        histories: Dict[int, List[Tuple[int, float]]],
        **kwargs,
    ) -> np.ndarray:
        return np.full(len(user_indices), self.alpha, dtype=np.float32)


class HeuristicHybridBlender:
    """E07b — Interaction-count saturation curve: alpha_u = n_u / (n_u + c)."""

    def __init__(self, c: float = 5.0) -> None:
        if c <= 0.0:
            raise ValueError("Half-weight parameter c must be positive.")
        self.c = float(c)

    def predict_alphas(
        self,
        user_indices: Sequence[int],
        histories: Dict[int, List[Tuple[int, float]]],
        **kwargs,
    ) -> np.ndarray:
        counts = np.array([len(histories.get(u, [])) for u in user_indices], dtype=np.float32)
        return (counts / (counts + self.c)).astype(np.float32)


class NeuralGateMLP(nn.Module):
    """Compact 6 -> 16 -> 1 PyTorch MLP mapping user-history quality signals to alpha_u in (0, 1)."""

    def __init__(self, in_dim: int = 6, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize near alpha = 0.5 so both CF and Content receive clean initial gradients
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


class LearnedNeuralGateBlender:
    """
    E07c — Leak-free Learned Neural Gating Network trained strictly on an internal 80/20
    chronological split of train.parquet across mixed cold-to-warm truncation budgets.
    """

    def __init__(
        self,
        hidden_dim: int = 16,
        lr: float = 5e-3,
        weight_decay: float = 1e-3,
        n_epochs: int = 25,
        batch_size: int = 1024,
        seed: int = 42,
        device: Optional[str] = None,
    ) -> None:
        self.hidden_dim = int(hidden_dim)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

        self.model_: Optional[NeuralGateMLP] = None
        self.feat_mean_: Optional[np.ndarray] = None
        self.feat_std_: Optional[np.ndarray] = None
        self.loss_history_: List[float] = []

    def _set_seed(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def fit_from_triplets(
        self,
        features: np.ndarray,
        cf_pos: np.ndarray,
        cf_neg: np.ndarray,
        ct_pos: np.ndarray,
        ct_neg: np.ndarray,
    ) -> "LearnedNeuralGateBlender":
        """Train gate MLP via pairwise BPR loss on pre-extracted (x_u, z_cf, z_ct) triplets."""
        self._set_seed()
        feats = np.asarray(features, dtype=np.float32)
        self.feat_mean_ = feats.mean(axis=0, keepdims=True).astype(np.float32)
        std = feats.std(axis=0, keepdims=True).astype(np.float32)
        self.feat_std_ = np.where(std > 1e-6, std, 1.0).astype(np.float32)
        feats_norm = (feats - self.feat_mean_) / self.feat_std_

        x_t = torch.from_numpy(feats_norm).to(self.device)
        d_cf_t = torch.from_numpy((cf_pos - cf_neg).astype(np.float32)).to(self.device)
        d_ct_t = torch.from_numpy((ct_pos - ct_neg).astype(np.float32)).to(self.device)

        self.model_ = NeuralGateMLP(in_dim=feats.shape[1], hidden_dim=self.hidden_dim).to(self.device)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        n_samples = x_t.shape[0]
        self.loss_history_ = []
        self.model_.train()

        for _ in range(self.n_epochs):
            perm = torch.randperm(n_samples, device=self.device)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                alpha = self.model_(x_t[idx])
                margin = alpha * d_cf_t[idx] + (1.0 - alpha) * d_ct_t[idx]
                loss = F.softplus(-margin).mean()

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += float(loss.item())
                n_batches += 1
            self.loss_history_.append(epoch_loss / max(n_batches, 1))

        self.model_.eval()
        return self

    def fit_on_train_split(
        self,
        train_df: pd.DataFrame,
        cf_scorer: InductiveCFFoldInScorer,
        content_scorer: SmoothedContentScorer,
        item_genre_matrix: np.ndarray,
        global_mean: float,
        n_items: int,
        relevance_threshold: float = 4.0,
        budgets: Sequence[Optional[int]] = (1, 2, 5, 10, None),
        neg_per_pos: int = 2,
        max_pos_per_user: int = 8,
    ) -> "LearnedNeuralGateBlender":
        """
        Leak-free training strictly inside train.parquet:
        Splits each user's chronological train history into earliest 80% (prefix pool)
        and latest 20% (internal target positives), then trains g_theta across mixed budgets.
        """
        rng = np.random.default_rng(self.seed)
        mapped = train_df[(train_df["item_idx"] >= 0) & (train_df["item_idx"] < n_items)]
        sort_cols = ["user_idx", "timestamp", "item_idx"] if "timestamp" in mapped.columns else ["user_idx", "item_idx"]
        ordered = mapped.sort_values(sort_cols, kind="mergesort")

        # Internal 80/20 chronological split per user inside train.parquet
        prefix_rows = []
        target_pos_by_user: Dict[int, List[int]] = {}
        all_seen_by_user: Dict[int, Set[int]] = {}

        for u, grp in ordered.groupby("user_idx", sort=False):
            u_int = int(u)
            n_g = len(grp)
            cut = max(1, int(n_g * 0.8))
            prefix_rows.append(grp.iloc[:cut])
            all_seen_by_user[u_int] = set(grp["item_idx"].to_numpy(dtype=np.int64).tolist())

            tail = grp.iloc[cut:]
            pos_items = tail[tail["rating"] >= relevance_threshold]["item_idx"].to_numpy(dtype=np.int64).tolist()
            if pos_items:
                if len(pos_items) > max_pos_per_user:
                    pos_items = rng.choice(pos_items, size=max_pos_per_user, replace=False).tolist()
                target_pos_by_user[u_int] = pos_items

        prefix_df = pd.concat(prefix_rows, ignore_index=True)
        train_users = sorted(target_pos_by_user.keys())

        feat_chunks, cf_p_chunks, cf_n_chunks, ct_p_chunks, ct_n_chunks = [], [], [], [], []

        for max_n in budgets:
            histories, _ = build_truncated_histories(prefix_df, max_n=max_n)
            cf_z = zscore_normalize_rows(cf_scorer.score_users(train_users, histories))
            ct_z = zscore_normalize_rows(content_scorer.score_users(train_users, histories))
            u_feats = extract_user_gate_features(
                user_indices=train_users,
                histories=histories,
                cf_z_scores=cf_z,
                content_z_scores=ct_z,
                item_genre_matrix=item_genre_matrix,
                global_mean=global_mean,
            )

            for row_idx, u in enumerate(train_users):
                seen = all_seen_by_user[u]
                pos_list = target_pos_by_user[u]
                for i_pos in pos_list:
                    for _ in range(neg_per_pos):
                        i_neg = int(rng.integers(0, n_items))
                        while i_neg in seen:
                            i_neg = int(rng.integers(0, n_items))
                        feat_chunks.append(u_feats[row_idx])
                        cf_p_chunks.append(cf_z[row_idx, i_pos])
                        cf_n_chunks.append(cf_z[row_idx, i_neg])
                        ct_p_chunks.append(ct_z[row_idx, i_pos])
                        ct_n_chunks.append(ct_z[row_idx, i_neg])

        return self.fit_from_triplets(
            features=np.asarray(feat_chunks, dtype=np.float32),
            cf_pos=np.asarray(cf_p_chunks, dtype=np.float32),
            cf_neg=np.asarray(cf_n_chunks, dtype=np.float32),
            ct_pos=np.asarray(ct_p_chunks, dtype=np.float32),
            ct_neg=np.asarray(ct_n_chunks, dtype=np.float32),
        )

    @torch.no_grad()
    def predict_alphas(
        self,
        user_indices: Sequence[int],
        histories: Dict[int, List[Tuple[int, float]]],
        user_features: np.ndarray,
    ) -> np.ndarray:
        assert self.model_ is not None and self.feat_mean_ is not None and self.feat_std_ is not None
        self.model_.eval()
        feats_norm = (np.asarray(user_features, dtype=np.float32) - self.feat_mean_) / self.feat_std_
        x_t = torch.from_numpy(feats_norm).to(self.device)
        alphas = self.model_(x_t).cpu().numpy().astype(np.float32)

        # Enforce exact alpha = 0.0 when n_u = 0 (pure cold-start)
        for idx, u in enumerate(user_indices):
            if len(histories.get(u, [])) == 0:
                alphas[idx] = 0.0
        return alphas

    def save(self, path) -> None:
        assert self.model_ is not None
        torch.save(
            {
                "state_dict": self.model_.state_dict(),
                "hidden_dim": self.hidden_dim,
                "feat_mean": self.feat_mean_,
                "feat_std": self.feat_std_,
                "loss_history": self.loss_history_,
            },
            str(path),
        )