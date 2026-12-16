import copy
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ml.models.neural.dataset import BPRTripletDataset, fast_ndcg_at_k, get_device, set_seed


class TorchBPRMF(nn.Module):
    """PyTorch Matrix Factorization module for pairwise BPR ranking."""

    def __init__(self, n_users: int, n_items: int, n_factors: int = 64) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(n_users, n_factors)
        self.item_emb = nn.Embedding(n_items, n_factors)
        self.item_bias = nn.Embedding(n_items, 1)

        nn.init.normal_(self.user_emb.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.item_bias.weight)

    def score_pairs(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        p_u = self.user_emb(users)
        q_i = self.item_emb(items)
        b_i = self.item_bias(items).squeeze(-1)
        return (p_u * q_i).sum(dim=1) + b_i

    def forward(
        self,
        users: torch.Tensor,
        pos_items: torch.Tensor,
        neg_items: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x_pos = self.score_pairs(users, pos_items)
        x_neg = self.score_pairs(users, neg_items)
        return x_pos, x_neg

    @staticmethod
    def bpr_loss(x_pos: torch.Tensor, x_neg: torch.Tensor) -> torch.Tensor:
        """Numerically stable pairwise BPR loss: mean(ln(1 + exp(-(x_pos - x_neg))))."""
        return F.softplus(-(x_pos - x_neg)).mean()


class TorchBPRMFRecommender:
    """Phase 03, Parts 1 & 3 — PyTorch BPR-MF engine with AdamW/SGD, Cosine LR & val early stopping."""

    def __init__(
        self,
        n_factors: int = 64,
        optimizer_type: str = "adamw",
        lr: float = 2e-3,
        min_lr: float = 1e-4,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        use_cosine_lr: bool = False,
        n_epochs: int = 30,
        batch_size: int = 2048,
        relevance_threshold: float = 4.0,
        eval_every: int = 5,
        patience: int = 3,
        seed: int = 42,
        prefer_cuda: bool = True,
    ) -> None:
        if optimizer_type not in ("adamw", "sgd"):
            raise ValueError("optimizer_type must be 'adamw' or 'sgd'")

        self.n_factors = int(n_factors)
        self.optimizer_type = optimizer_type
        self.lr = float(lr)
        self.min_lr = float(min_lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.use_cosine_lr = bool(use_cosine_lr)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.relevance_threshold = float(relevance_threshold)
        self.eval_every = int(eval_every)
        self.patience = int(patience)
        self.seed = int(seed)
        self.device = get_device(prefer_cuda=prefer_cuda)

        self.n_users_: int = 0
        self.n_items_: int = 0
        self.model_: Optional[TorchBPRMF] = None
        self.best_epoch_: int = 0
        self.history_: List[Tuple[int, float, Optional[float]]] = []

    def _build_optimizer(self) -> torch.optim.Optimizer:
        assert self.model_ is not None
        if self.optimizer_type == "sgd":
            return torch.optim.SGD(
                self.model_.parameters(),
                lr=self.lr,
                momentum=self.momentum,
                weight_decay=self.weight_decay,
            )
        return torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_items: int,
        val_ground_truth: Optional[Dict[int, Set[int]]] = None,
        seen_by_user: Optional[Dict[int, Set[int]]] = None,
        eval_k: int = 10,
    ) -> "TorchBPRMFRecommender":
        set_seed(self.seed)
        self.n_users_ = int(n_users)
        self.n_items_ = int(n_items)

        dataset = BPRTripletDataset(
            train_df=train_df,
            n_users=self.n_users_,
            n_items=self.n_items_,
            relevance_threshold=self.relevance_threshold,
            seed=self.seed,
        )
        gen = torch.Generator()
        gen.manual_seed(self.seed)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            generator=gen,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

        self.model_ = TorchBPRMF(self.n_users_, self.n_items_, self.n_factors).to(self.device)
        optimizer = self._build_optimizer()
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.n_epochs, eta_min=self.min_lr
            )
            if self.use_cosine_lr
            else None
        )

        val_users = sorted(val_ground_truth.keys()) if val_ground_truth else []
        eval_seen = (
            seen_by_user
            if seen_by_user is not None
            else {u: dataset.seen_list[u] for u in val_users}
        )

        best_val_ndcg = -1.0
        best_state = None
        stale_checks = 0
        self.history_ = []

        for epoch in range(1, self.n_epochs + 1):
            if epoch > 1:
                dataset.resample_negatives()

            self.model_.train()
            total_loss = 0.0
            total_samples = 0

            for u_b, ip_b, in_b in loader:
                u_b = u_b.to(self.device, dtype=torch.long, non_blocking=True)
                ip_b = ip_b.to(self.device, dtype=torch.long, non_blocking=True)
                in_b = in_b.to(self.device, dtype=torch.long, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                x_pos, x_neg = self.model_(u_b, ip_b, in_b)
                loss = TorchBPRMF.bpr_loss(x_pos, x_neg)
                loss.backward()
                optimizer.step()

                bs = u_b.size(0)
                total_loss += float(loss.item()) * bs
                total_samples += bs

            if scheduler is not None:
                scheduler.step()

            mean_loss = total_loss / max(total_samples, 1)
            val_ndcg: Optional[float] = None

            if val_ground_truth and (epoch % self.eval_every == 0 or epoch == self.n_epochs):
                val_recs = self.recommend_for_users(val_users, seen_by_user=eval_seen, k=eval_k)
                val_ndcg = fast_ndcg_at_k(val_recs, val_ground_truth, k=eval_k)

                if val_ndcg > best_val_ndcg + 1e-4:
                    best_val_ndcg = val_ndcg
                    self.best_epoch_ = epoch
                    best_state = copy.deepcopy(self.model_.state_dict())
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
            self.model_.load_state_dict(best_state)

        return self

    @torch.no_grad()
    def recommend_for_users(
        self,
        user_indices: List[int],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
        batch_size: int = 512,
    ) -> Dict[int, List[int]]:
        """Full-catalog Top-K ranking under model.eval() + torch.no_grad()."""
        assert self.model_ is not None, "Call fit() before recommend_for_users()."
        self.model_.eval()

        q_t = self.model_.item_emb.weight.T  # (d, n_items)
        item_bias = self.model_.item_bias.weight.squeeze(-1)  # (n_items,)
        recs: Dict[int, List[int]] = {}

        for start in range(0, len(user_indices), batch_size):
            batch_users = user_indices[start : start + batch_size]
            u_tensor = torch.tensor(batch_users, dtype=torch.long, device=self.device)
            p_u = self.model_.user_emb(u_tensor)  # (B, d)
            scores = (p_u @ q_t + item_bias.unsqueeze(0)).cpu().numpy()

            for row_i, u in enumerate(batch_users):
                row_scores = scores[row_i]
                seen = seen_by_user.get(u, set())
                if seen:
                    row_scores[list(seen)] = -np.inf
                top_idx = np.argpartition(-row_scores, k)[:k]
                top_idx = top_idx[np.argsort(-row_scores[top_idx])]
                recs[u] = [int(i) for i in top_idx]

        return recs