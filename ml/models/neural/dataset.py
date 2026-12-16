import random
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def set_seed(seed: int = 42) -> None:
    """Deterministic seeding across Python, NumPy, and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_train_seen_list(train_df: pd.DataFrame, n_users: int, n_items: int) -> List[Set[int]]:
    """Build per-user sets of ALL train-observed items (including 1-3 star ratings)."""
    seen_list: List[Set[int]] = [set() for _ in range(n_users)]
    u_arr = train_df["user_idx"].to_numpy(dtype=np.int64)
    i_arr = train_df["item_idx"].to_numpy(dtype=np.int64)
    for u, i in zip(u_arr, i_arr):
        if 0 <= u < n_users and 0 <= i < n_items:
            seen_list[int(u)].add(int(i))
    return seen_list


class BPRTripletDataset(Dataset):
    """Dynamic per-epoch negative-sampling Dataset for pairwise BPR triplets (u, i+, i-)."""

    def __init__(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_items: int,
        relevance_threshold: float = 4.0,
        seed: int = 42,
    ) -> None:
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.rng = np.random.default_rng(seed)
        self.seen_list = build_train_seen_list(train_df, self.n_users, self.n_items)

        pos_df = train_df[
            (train_df["item_idx"] >= 0)
            & (train_df["item_idx"] < self.n_items)
            & (train_df["rating"] >= relevance_threshold)
        ]
        self.users = pos_df["user_idx"].to_numpy(dtype=np.int64)
        self.pos_items = pos_df["item_idx"].to_numpy(dtype=np.int64)
        self.neg_items = np.zeros(len(self.users), dtype=np.int64)
        self.resample_negatives()

    def resample_negatives(self) -> None:
        """Draw fresh uniform unseen negatives for every positive (u, i+) pair."""
        n = len(self.users)
        negs = self.rng.integers(0, self.n_items, size=n, dtype=np.int64)
        for idx in range(n):
            seen = self.seen_list[int(self.users[idx])]
            if seen and len(seen) < self.n_items:
                cand = int(negs[idx])
                while cand in seen:
                    cand = int(self.rng.integers(0, self.n_items))
                negs[idx] = cand
        self.neg_items = negs

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int) -> Tuple[int, int, int]:
        return int(self.users[idx]), int(self.pos_items[idx]), int(self.neg_items[idx])


def fast_ndcg_at_k(
    recs: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    k: int = 10,
) -> float:
    """Lightweight NDCG@K helper for validation early stopping."""
    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    scores: List[float] = []
    for u, rel_items in ground_truth.items():
        if not rel_items:
            continue
        ranked = recs.get(u, [])[:k]
        hits = np.fromiter((1.0 if item in rel_items else 0.0 for item in ranked), dtype=np.float64)
        dcg = float(np.sum(hits * discounts[: len(hits)]))
        idcg = float(np.sum(discounts[: min(len(rel_items), k)]))
        scores.append(dcg / idcg if idcg > 0.0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0

class NCFPointwiseDataset(Dataset):
    """Dynamic per-epoch negative-sampling Dataset for pointwise BCE NCF training (u, i, y)."""

    def __init__(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_items: int,
        num_negatives: int = 4,
        relevance_threshold: float = 4.0,
        seed: int = 42,
    ) -> None:
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.num_negatives = int(num_negatives)
        self.rng = np.random.default_rng(seed)
        self.seen_list = build_train_seen_list(train_df, self.n_users, self.n_items)

        pos_df = train_df[
            (train_df["item_idx"] >= 0)
            & (train_df["item_idx"] < self.n_items)
            & (train_df["rating"] >= relevance_threshold)
        ]
        self.pos_users = pos_df["user_idx"].to_numpy(dtype=np.int64)
        self.pos_items = pos_df["item_idx"].to_numpy(dtype=np.int64)

        self.users: np.ndarray = np.array([], dtype=np.int64)
        self.items: np.ndarray = np.array([], dtype=np.int64)
        self.labels: np.ndarray = np.array([], dtype=np.float32)
        self.resample_negatives()

    def resample_negatives(self) -> None:
        """Draw M fresh unseen negative items per positive (u, i+) interaction."""
        n_pos = len(self.pos_users)
        m = self.num_negatives
        total = n_pos * (1 + m)

        users = np.empty(total, dtype=np.int64)
        items = np.empty(total, dtype=np.int64)
        labels = np.zeros(total, dtype=np.float32)

        users[:n_pos] = self.pos_users
        items[:n_pos] = self.pos_items
        labels[:n_pos] = 1.0

        if m > 0 and n_pos > 0:
            neg_users = np.repeat(self.pos_users, m)
            neg_items = self.rng.integers(0, self.n_items, size=n_pos * m, dtype=np.int64)
            for idx in range(len(neg_users)):
                seen = self.seen_list[int(neg_users[idx])]
                if seen and len(seen) < self.n_items:
                    cand = int(neg_items[idx])
                    while cand in seen:
                        cand = int(self.rng.integers(0, self.n_items))
                    neg_items[idx] = cand
            users[n_pos:] = neg_users
            items[n_pos:] = neg_items

        self.users = users
        self.items = items
        self.labels = labels

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int) -> Tuple[int, int, float]:
        return int(self.users[idx]), int(self.items[idx]), float(self.labels[idx])

class PositivePairDataset(Dataset):
    """Positive interaction Dataset (u, i+) for Two-Tower in-batch InfoNCE training."""

    def __init__(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_items: int,
        relevance_threshold: float = 4.0,
    ) -> None:
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.seen_list = build_train_seen_list(train_df, self.n_users, self.n_items)

        pos_df = train_df[
            (train_df["item_idx"] >= 0)
            & (train_df["item_idx"] < self.n_items)
            & (train_df["rating"] >= relevance_threshold)
        ]
        self.users = pos_df["user_idx"].to_numpy(dtype=np.int64)
        self.items = pos_df["item_idx"].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, idx: int) -> Tuple[int, int]:
        return int(self.users[idx]), int(self.items[idx])