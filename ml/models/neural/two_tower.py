import copy
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ml.models.neural.dataset import PositivePairDataset, fast_ndcg_at_k, get_device, set_seed

_YEAR_RE = re.compile(r"\((\d{4})\)")


def build_item_content_features(movies_df: Optional[pd.DataFrame], n_items: int) -> np.ndarray:
    """Build dense float32 item metadata matrix (multi-hot genres + release decade) aligned to item_idx."""
    if movies_df is None or len(movies_df) == 0:
        return np.zeros((n_items, 0), dtype=np.float32)

    active = movies_df[(movies_df["item_idx"] >= 0) & (movies_df["item_idx"] < n_items)]
    if len(active) == 0:
        return np.zeros((n_items, 0), dtype=np.float32)

    genre_set: Set[str] = set()
    decade_set: Set[str] = set()
    parsed: List[Tuple[int, List[str], str]] = []

    for row in active.itertuples(index=False):
        idx = int(getattr(row, "item_idx"))
        raw_genres = str(getattr(row, "genres", "") or "")
        genres = [g.strip() for g in raw_genres.split("|") if g.strip() and g.strip() != "(no genres listed)"]
        title = str(getattr(row, "title", "") or "")
        match = _YEAR_RE.search(title)
        decade = f"dec_{(int(match.group(1)) // 10) * 10}s" if match else "dec_unknown"

        genre_set.update(genres)
        decade_set.add(decade)
        parsed.append((idx, genres, decade))

    vocab = sorted(genre_set) + sorted(decade_set)
    feat_to_col = {tok: col for col, tok in enumerate(vocab)}
    mat = np.zeros((n_items, len(vocab)), dtype=np.float32)

    for idx, genres, decade in parsed:
        for g in genres:
            mat[idx, feat_to_col[g]] = 1.0
        mat[idx, feat_to_col[decade]] = 1.0

    return mat


def _build_tower_mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int, dropout: float) -> nn.Sequential:
    layers: List[nn.Module] = []
    curr_dim = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(curr_dim, h))
        layers.append(nn.ReLU())
        if dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        curr_dim = h
    layers.append(nn.Linear(curr_dim, out_dim))
    return nn.Sequential(*layers)


class TwoTowerModel(nn.Module):
    """E06 — Dual-Encoder Two-Tower retrieval model with L2-normalized cosine geometry."""

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embed_dim: int = 64,
        hidden_dims: Sequence[int] = (128,),
        dropout: float = 0.2,
        item_content_features: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.n_users = int(n_users)
        self.n_items = int(n_items)
        self.embed_dim = int(embed_dim)

        self.user_id_emb = nn.Embedding(self.n_users, self.embed_dim)
        self.item_id_emb = nn.Embedding(self.n_items, self.embed_dim)

        if item_content_features is not None and item_content_features.shape[1] > 0:
            feat_tensor = torch.tensor(item_content_features, dtype=torch.float32)
            self.content_dim = int(feat_tensor.shape[1])
        else:
            feat_tensor = torch.zeros((self.n_items, 0), dtype=torch.float32)
            self.content_dim = 0
        self.register_buffer("item_content_features", feat_tensor)

        self.user_tower = _build_tower_mlp(self.embed_dim, hidden_dims, self.embed_dim, dropout)
        self.item_tower = _build_tower_mlp(
            self.embed_dim + self.content_dim, hidden_dims, self.embed_dim, dropout
        )

        nn.init.normal_(self.user_id_emb.weight, mean=0.0, std=0.01)
        nn.init.normal_(self.item_id_emb.weight, mean=0.0, std=0.01)
        for tower in (self.user_tower, self.item_tower):
            for mod in tower:
                if isinstance(mod, nn.Linear):
                    nn.init.xavier_uniform_(mod.weight)
                    nn.init.zeros_(mod.bias)

    def encode_users(self, users: torch.Tensor) -> torch.Tensor:
        raw = self.user_tower(self.user_id_emb(users))
        return F.normalize(raw, p=2, dim=-1)

    def encode_items(self, items: torch.Tensor) -> torch.Tensor:
        id_vec = self.item_id_emb(items)
        if self.content_dim > 0:
            content_vec = self.item_content_features[items]
            inp = torch.cat([id_vec, content_vec], dim=-1)
        else:
            inp = id_vec
        raw = self.item_tower(inp)
        return F.normalize(raw, p=2, dim=-1)

    def encode_all_items(self) -> torch.Tensor:
        all_ids = torch.arange(self.n_items, dtype=torch.long, device=self.item_id_emb.weight.device)
        return self.encode_items(all_ids)

    def forward(self, users: torch.Tensor, items: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encode_users(users), self.encode_items(items)

    @staticmethod
    def in_batch_infonce_loss(
        u_vec: torch.Tensor,
        v_vec: torch.Tensor,
        temperature: float = 0.2,
        item_log_probs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """In-batch softmax (InfoNCE) loss with optional Log-Q popularity correction."""
        logits = (u_vec @ v_vec.T) / float(temperature)
        if item_log_probs is not None:
            logits = logits - item_log_probs.unsqueeze(0)
        targets = torch.arange(u_vec.size(0), dtype=torch.long, device=u_vec.device)
        return F.cross_entropy(logits, targets)


class TwoTowerRecommender:
    """Phase 03, Part 4 — Two-Tower Stage-1 Retriever with InfoNCE & optional Log-Q correction."""

    def __init__(
        self,
        embed_dim: int = 64,
        hidden_dims: Sequence[int] = (128,),
        dropout: float = 0.2,
        temperature: float = 0.2,
        use_log_q: bool = False,
        use_content: bool = True,
        lr: float = 2e-3,
        min_lr: float = 1e-4,
        weight_decay: float = 1e-4,
        use_cosine_lr: bool = True,
        n_epochs: int = 40,
        batch_size: int = 1024,
        relevance_threshold: float = 4.0,
        eval_every: int = 5,
        patience: int = 3,
        seed: int = 42,
        prefer_cuda: bool = True,
    ) -> None:
        self.embed_dim = int(embed_dim)
        self.hidden_dims = tuple(int(h) for h in hidden_dims)
        self.dropout = float(dropout)
        self.temperature = float(temperature)
        self.use_log_q = bool(use_log_q)
        self.use_content = bool(use_content)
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
        self.model_: Optional[TwoTowerModel] = None
        self.item_log_probs_: Optional[torch.Tensor] = None
        self.best_epoch_: int = 0
        self.history_: List[Tuple[int, float, Optional[float]]] = []

    def fit(
        self,
        train_df: pd.DataFrame,
        n_users: int,
        n_items: int,
        movies_df: Optional[pd.DataFrame] = None,
        val_ground_truth: Optional[Dict[int, Set[int]]] = None,
        seen_by_user: Optional[Dict[int, Set[int]]] = None,
        eval_k: int = 10,
    ) -> "TwoTowerRecommender":
        set_seed(self.seed)
        self.n_users_ = int(n_users)
        self.n_items_ = int(n_items)

        dataset = PositivePairDataset(
            train_df=train_df,
            n_users=self.n_users_,
            n_items=self.n_items_,
            relevance_threshold=self.relevance_threshold,
        )

        # Compute item sampling probabilities p(i) strictly from positive training interactions
        counts = np.bincount(dataset.items, minlength=self.n_items_).astype(np.float64)
        total_pos = max(float(counts.sum()), 1.0)
        probs = np.clip(counts / total_pos, 1e-12, 1.0)
        self.item_log_probs_ = torch.tensor(np.log(probs), dtype=torch.float32, device=self.device)

        content_feats = (
            build_item_content_features(movies_df, self.n_items_) if self.use_content else None
        )

        gen = torch.Generator()
        gen.manual_seed(self.seed)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=(len(dataset) > self.batch_size),
            generator=gen,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

        self.model_ = TwoTowerModel(
            n_users=self.n_users_,
            n_items=self.n_items_,
            embed_dim=self.embed_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            item_content_features=content_feats,
        ).to(self.device)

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
            self.model_.train()
            total_loss = 0.0
            total_samples = 0

            for u_b, i_b in loader:
                u_b = u_b.to(self.device, dtype=torch.long, non_blocking=True)
                i_b = i_b.to(self.device, dtype=torch.long, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                u_vec, v_vec = self.model_(u_b, i_b)
                log_q = self.item_log_probs_[i_b] if self.use_log_q else None
                loss = TwoTowerModel.in_batch_infonce_loss(
                    u_vec, v_vec, temperature=self.temperature, item_log_probs=log_q
                )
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
    def export_embeddings(self, batch_size: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
        """Export L2-normalized float32 (user_embeddings, item_embeddings) for FAISS indexing."""
        assert self.model_ is not None, "Call fit() before export_embeddings()."
        self.model_.eval()

        item_vecs = self.model_.encode_all_items().cpu().numpy().astype(np.float32)

        user_chunks: List[np.ndarray] = []
        for start in range(0, self.n_users_, batch_size):
            end = min(start + batch_size, self.n_users_)
            u_ids = torch.arange(start, end, dtype=torch.long, device=self.device)
            u_vecs = self.model_.encode_users(u_ids).cpu().numpy().astype(np.float32)
            user_chunks.append(u_vecs)
        user_vecs = np.vstack(user_chunks) if user_chunks else np.zeros((0, self.embed_dim), dtype=np.float32)
        return user_vecs, item_vecs

    @torch.no_grad()
    def recommend_for_users(
        self,
        user_indices: List[int],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
        batch_size: int = 512,
    ) -> Dict[int, List[int]]:
        """Precompute all item tower vectors once, then retrieve Top-K via cosine inner product."""
        assert self.model_ is not None, "Call fit() before recommend_for_users()."
        self.model_.eval()

        v_t = self.model_.encode_all_items().T  # (d, n_items)
        recs: Dict[int, List[int]] = {}
        eff_k = min(int(k), self.n_items_)

        for start in range(0, len(user_indices), batch_size):
            batch_users = user_indices[start : start + batch_size]
            u_tensor = torch.tensor(batch_users, dtype=torch.long, device=self.device)
            u_vecs = self.model_.encode_users(u_tensor)  # (B, d)
            scores = (u_vecs @ v_t).cpu().numpy()

            for row_i, u in enumerate(batch_users):
                row_scores = scores[row_i]
                seen = seen_by_user.get(u, set())
                if seen:
                    row_scores[list(seen)] = -np.inf
                top_idx = np.argpartition(-row_scores, eff_k - 1)[:eff_k]
                top_idx = top_idx[np.argsort(-row_scores[top_idx])]
                recs[u] = [int(i) for i in top_idx]

        return recs