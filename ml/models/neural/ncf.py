import copy
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ml.models.neural.dataset import (
    BPRTripletDataset,
    NCFPointwiseDataset,
    fast_ndcg_at_k,
    get_device,
    set_seed,
)


def _build_mlp_funnel(in_dim: int, layers: Sequence[int], dropout: float) -> Tuple[nn.Sequential, int]:
    blocks: List[nn.Module] = []
    curr_dim = in_dim
    for out_dim in layers:
        blocks.append(nn.Linear(curr_dim, out_dim))
        blocks.append(nn.ReLU())
        if dropout > 0.0:
            blocks.append(nn.Dropout(dropout))
        curr_dim = out_dim
    return nn.Sequential(*blocks), curr_dim


class GMF(nn.Module):
    """E05a — Generalized Matrix Factorization with learned dimension weights h."""

    def __init__(self, n_users: int, n_items: int, n_factors: int = 64) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(n_users, n_factors)
        self.item_emb = nn.Embedding(n_items, n_factors)
        self.predict_layer = nn.Linear(n_factors, 1)

        nn.init.normal_(self.user_emb.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.01)
        nn.init.xavier_uniform_(self.predict_layer.weight)
        nn.init.zeros_(self.predict_layer.bias)

    def forward_features(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        return self.user_emb(users) * self.item_emb(items)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        return self.predict_layer(self.forward_features(users, items)).squeeze(-1)

    def score_all_items_for_users(self, users: torch.Tensor) -> torch.Tensor:
        # Fast matrix-multiply equivalent of h^T (p_u * q_i) + b
        weighted_u = self.user_emb(users) * self.predict_layer.weight  # (B, d)
        return weighted_u @ self.item_emb.weight.T + self.predict_layer.bias


class MLPModel(nn.Module):
    """E05b — Pure Multi-Layer Perceptron collaborative filtering branch."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        n_factors: int = 32,
        mlp_layers: Sequence[int] = (64, 32, 16),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.user_emb = nn.Embedding(n_users, n_factors)
        self.item_emb = nn.Embedding(n_items, n_factors)
        self.mlp, out_dim = _build_mlp_funnel(2 * n_factors, mlp_layers, dropout)
        self.predict_layer = nn.Linear(out_dim, 1)

        nn.init.normal_(self.user_emb.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.item_emb.weight, mean=0.0, std=0.01)
        for mod in self.mlp:
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.xavier_uniform_(self.predict_layer.weight)
        nn.init.zeros_(self.predict_layer.bias)

    def forward_features(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        z_0 = torch.cat([self.user_emb(users), self.item_emb(items)], dim=-1)
        return self.mlp(z_0)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        return self.predict_layer(self.forward_features(users, items)).squeeze(-1)

    def score_all_items_for_users(self, users: torch.Tensor) -> torch.Tensor:
        bsz = users.size(0)
        n_items = self.item_emb.num_embeddings
        dim = self.user_emb.embedding_dim

        p_u = self.user_emb(users).unsqueeze(1).expand(bsz, n_items, dim)
        q_i = self.item_emb.weight.unsqueeze(0).expand(bsz, n_items, dim)
        z_0 = torch.cat([p_u, q_i], dim=-1).reshape(bsz * n_items, 2 * dim)
        phi = self.mlp(z_0)
        return self.predict_layer(phi).view(bsz, n_items)


class NeuMF(nn.Module):
    """E05c/d — Neural Matrix Factorization fusing parallel GMF and MLP branches."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        gmf_factors: int = 32,
        mlp_factors: int = 32,
        mlp_layers: Sequence[int] = (64, 32, 16),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.gmf_user_emb = nn.Embedding(n_users, gmf_factors)
        self.gmf_item_emb = nn.Embedding(n_items, gmf_factors)

        self.mlp_user_emb = nn.Embedding(n_users, mlp_factors)
        self.mlp_item_emb = nn.Embedding(n_items, mlp_factors)
        self.mlp, mlp_out_dim = _build_mlp_funnel(2 * mlp_factors, mlp_layers, dropout)

        self.predict_layer = nn.Linear(gmf_factors + mlp_out_dim, 1)

        for emb in (self.gmf_user_emb, self.gmf_item_emb, self.mlp_user_emb, self.mlp_item_emb):
            nn.init.normal_(emb.weight, mean=0.0, std=0.01)
        for mod in self.mlp:
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
        nn.init.xavier_uniform_(self.predict_layer.weight)
        nn.init.zeros_(self.predict_layer.bias)

    def forward_features(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        phi_gmf = self.gmf_user_emb(users) * self.gmf_item_emb(items)
        z_0 = torch.cat([self.mlp_user_emb(users), self.mlp_item_emb(items)], dim=-1)
        phi_mlp = self.mlp(z_0)
        return torch.cat([phi_gmf, phi_mlp], dim=-1)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        return self.predict_layer(self.forward_features(users, items)).squeeze(-1)

    def score_all_items_for_users(self, users: torch.Tensor) -> torch.Tensor:
        bsz = users.size(0)
        n_items = self.gmf_item_emb.num_embeddings
        d_m = self.mlp_user_emb.embedding_dim

        phi_gmf = self.gmf_user_emb(users).unsqueeze(1) * self.gmf_item_emb.weight.unsqueeze(0)

        p_m = self.mlp_user_emb(users).unsqueeze(1).expand(bsz, n_items, d_m)
        q_m = self.mlp_item_emb.weight.unsqueeze(0).expand(bsz, n_items, d_m)
        z_0 = torch.cat([p_m, q_m], dim=-1).reshape(bsz * n_items, 2 * d_m)
        phi_mlp = self.mlp(z_0).view(bsz, n_items, -1)

        fused = torch.cat([phi_gmf, phi_mlp], dim=-1)
        return self.predict_layer(fused).squeeze(-1)


class NCFRecommender:
    """Phase 03, Parts 2 & 3 — Unified NCF trainer/evaluator supporting BCE/BPR & Cosine LR."""

    def __init__(
        self,
        arch: str = "neumf",
        loss_type: str = "bce",
        gmf_factors: int = 32,
        mlp_factors: int = 32,
        mlp_layers: Sequence[int] = (64, 32, 16),
        dropout: float = 0.2,
        num_negatives: int = 4,
        lr: float = 2e-3,
        min_lr: float = 1e-4,
        weight_decay: float = 1e-4,
        use_cosine_lr: bool = False,
        n_epochs: int = 20,
        batch_size: int = 4096,
        relevance_threshold: float = 4.0,
        eval_every: int = 5,
        patience: int = 3,
        seed: int = 42,
        prefer_cuda: bool = True,
    ) -> None:
        if arch not in ("gmf", "mlp", "neumf"):
            raise ValueError("arch must be 'gmf', 'mlp', or 'neumf'")
        if loss_type not in ("bce", "bpr"):
            raise ValueError("loss_type must be 'bce' or 'bpr'")

        self.arch = arch
        self.loss_type = loss_type
        self.gmf_factors = int(gmf_factors)
        self.mlp_factors = int(mlp_factors)
        self.mlp_layers = tuple(int(x) for x in mlp_layers)
        self.dropout = float(dropout)
        self.num_negatives = int(num_negatives)
        self.lr = float(lr)
        self.min_lr = float(min_lr)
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
        self.model_: Optional[nn.Module] = None
        self.best_epoch_: int = 0
        self.history_: List[Tuple[int, float, Optional[float]]] = []

    def _build_model(self) -> nn.Module:
        if self.arch == "gmf":
            return GMF(self.n_users_, self.n_items_, n_factors=self.gmf_factors)
        if self.arch == "mlp":
            return MLPModel(
                self.n_users_,
                self.n_items_,
                n_factors=self.mlp_factors,
                mlp_layers=self.mlp_layers,
                dropout=self.dropout,
            )
        return NeuMF(
            self.n_users_,
            self.n_items_,
            gmf_factors=self.gmf_factors,
            mlp_factors=self.mlp_factors,
            mlp_layers=self.mlp_layers,
            dropout=self.dropout,
        )

    def fit(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_items: int,
        val_ground_truth: Optional[Dict[int, Set[int]]] = None,
        seen_by_user: Optional[Dict[int, Set[int]]] = None,
        eval_k: int = 10,
    ) -> "NCFRecommender":
        set_seed(self.seed)
        self.n_users_ = int(n_users)
        self.n_items_ = int(n_items)

        if self.loss_type == "bce":
            dataset = NCFPointwiseDataset(
                train_df=train_df,
                n_users=self.n_users_,
                n_items=self.n_items_,
                num_negatives=self.num_negatives,
                relevance_threshold=self.relevance_threshold,
                seed=self.seed,
            )
        else:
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

        self.model_ = self._build_model().to(self.device)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.n_epochs, eta_min=self.min_lr
            )
            if self.use_cosine_lr
            else None
        )
        bce_criterion = nn.BCEWithLogitsLoss()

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

            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                if self.loss_type == "bce":
                    u_b, i_b, y_b = batch
                    u_b = u_b.to(self.device, dtype=torch.long, non_blocking=True)
                    i_b = i_b.to(self.device, dtype=torch.long, non_blocking=True)
                    y_b = y_b.to(self.device, dtype=torch.float32, non_blocking=True)

                    logits = self.model_(u_b, i_b)
                    loss = bce_criterion(logits, y_b)
                    bs = u_b.size(0)
                else:
                    u_b, ip_b, in_b = batch
                    u_b = u_b.to(self.device, dtype=torch.long, non_blocking=True)
                    ip_b = ip_b.to(self.device, dtype=torch.long, non_blocking=True)
                    in_b = in_b.to(self.device, dtype=torch.long, non_blocking=True)

                    x_pos = self.model_(u_b, ip_b)
                    x_neg = self.model_(u_b, in_b)
                    loss = F.softplus(-(x_pos - x_neg)).mean()
                    bs = u_b.size(0)

                loss.backward()
                optimizer.step()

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
        batch_size: Optional[int] = None,
    ) -> Dict[int, List[int]]:
        """Full-catalog Top-K ranking under model.eval() + torch.no_grad()."""
        assert self.model_ is not None, "Call fit() before recommend_for_users()."
        self.model_.eval()

        # Keep user chunks compact for MLP/NeuMF so (B * n_items) stays comfortably inside 4 GB VRAM
        user_bs = batch_size if batch_size is not None else (512 if self.arch == "gmf" else 64)
        recs: Dict[int, List[int]] = {}

        for start in range(0, len(user_indices), user_bs):
            batch_users = user_indices[start : start + user_bs]
            u_tensor = torch.tensor(batch_users, dtype=torch.long, device=self.device)
            scores = self.model_.score_all_items_for_users(u_tensor).cpu().numpy()

            for row_i, u in enumerate(batch_users):
                row_scores = scores[row_i]
                seen = seen_by_user.get(u, set())
                if seen:
                    row_scores[list(seen)] = -np.inf
                top_idx = np.argpartition(-row_scores, k)[:k]
                top_idx = top_idx[np.argsort(-row_scores[top_idx])]
                recs[u] = [int(i) for i in top_idx]

        return recs