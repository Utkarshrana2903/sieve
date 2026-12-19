from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class InductiveTwoTowerConfig:
    n_users: int
    n_items: int
    content_dim: int = 384
    embed_dim: int = 64
    hidden_dim: int = 256
    dropout: float = 0.10
    item_id_dropout: float = 0.30
    temperature: float = 0.15
    use_logq: bool = True
    align_weight: float = 0.05

    def to_dict(self) -> dict:
        return asdict(self)


class InductiveTwoTowerModel(nn.Module):
    """
    Inductive Two-Tower (E06c) with Item-ID Dropout.
      - Warm movies (item_idx >= 0): Norm(f_content(x_i) + e_i)
      - Cold / brand-new movies (item_idx == -1): Norm(f_content(x_i))
    Dropping e_i on 30% of training steps forces f_content to project unseen film
    metadata directly into the collaborative vector space.
    """

    def __init__(self, cfg: InductiveTwoTowerConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.user_emb = nn.Embedding(cfg.n_users, cfg.embed_dim)
        self.user_mlp = nn.Sequential(
            nn.LayerNorm(cfg.embed_dim),
            nn.Linear(cfg.embed_dim, cfg.embed_dim * 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.embed_dim * 2, cfg.embed_dim),
        )

        self.content_proj = nn.Sequential(
            nn.Linear(cfg.content_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.embed_dim),
            nn.LayerNorm(cfg.embed_dim),
        )

        self.item_id_emb = nn.Embedding(cfg.n_items, cfg.embed_dim)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.user_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.item_id_emb.weight, mean=0.0, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode_users(self, user_indices: torch.Tensor) -> torch.Tensor:
        u = self.user_emb(user_indices)
        u = u + self.user_mlp(u)
        return F.normalize(u, p=2, dim=-1)

    def encode_cold_items(self, content_vecs: torch.Tensor) -> torch.Tensor:
        """Zero-shot item encoding for brand-new / zero-rating releases (no item_idx)."""
        c = self.content_proj(content_vecs)
        return F.normalize(c, p=2, dim=-1)

    def encode_items(
        self,
        item_indices: Optional[torch.Tensor],
        content_vecs: torch.Tensor,
        apply_id_dropout: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c_raw = self.content_proj(content_vecs)
        content_vec = F.normalize(c_raw, p=2, dim=-1)

        if item_indices is None:
            return content_vec, content_vec, content_vec

        valid_mask = item_indices >= 0
        safe_idx = item_indices.clamp(min=0)
        id_raw = self.item_id_emb(safe_idx) * valid_mask.unsqueeze(-1).to(c_raw.dtype)
        full_vec = F.normalize(c_raw + id_raw, p=2, dim=-1)

        if apply_id_dropout and self.training and self.cfg.item_id_dropout > 0.0:
            keep_prob = 1.0 - self.cfg.item_id_dropout
            keep_mask = (
                torch.rand((item_indices.shape[0], 1), device=item_indices.device) < keep_prob
            ).to(c_raw.dtype)
            mixed = c_raw + id_raw * keep_mask
            item_vec = F.normalize(mixed, p=2, dim=-1)
        else:
            item_vec = full_vec

        return item_vec, content_vec, full_vec

    def compute_loss(
        self,
        user_indices: torch.Tensor,
        item_indices: torch.Tensor,
        content_vecs: torch.Tensor,
        log_item_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, float, float]:
        """In-batch InfoNCE with Log-Q correction, duplicate masking, and cold-warm alignment."""
        u_vec = self.encode_users(user_indices)
        v_vec, content_vec, full_vec = self.encode_items(
            item_indices, content_vecs, apply_id_dropout=True
        )

        # Compute similarity logits in float32 for strict FP16 AMP numerical stability
        logits = (u_vec.float() @ v_vec.float().T) / self.cfg.temperature

        if self.cfg.use_logq and log_item_probs is not None:
            batch_logq = log_item_probs[item_indices].float()
            logits = logits - batch_logq.unsqueeze(0)

        batch_size = item_indices.shape[0]
        dup_mask = item_indices.unsqueeze(1) == item_indices.unsqueeze(0)
        dup_mask.fill_diagonal_(False)
        logits = logits.masked_fill(dup_mask, -1e9)

        targets = torch.arange(batch_size, device=logits.device)
        infonce_loss = F.cross_entropy(logits, targets)

        if self.cfg.align_weight > 0.0:
            align_loss = (1.0 - (content_vec.float() * full_vec.float().detach()).sum(dim=-1)).mean()
            total_loss = infonce_loss + self.cfg.align_weight * align_loss
        else:
            align_loss = torch.zeros((), device=logits.device)
            total_loss = infonce_loss

        return total_loss, float(infonce_loss.detach().item()), float(align_loss.detach().item())

    @torch.no_grad()
    def export_all_catalog_vectors(
        self,
        item_indices: np.ndarray,
        semantic_embeddings: np.ndarray,
        device: torch.device,
        batch_size: int = 4096,
    ) -> np.ndarray:
        """Project every catalog movie (warm ML-32M + cold/new TMDB releases) into 64-d unit space."""
        self.eval()
        n_total = len(item_indices)
        out = np.empty((n_total, self.cfg.embed_dim), dtype=np.float32)

        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            idx_t = torch.from_numpy(item_indices[start:end].astype(np.int64)).to(device)
            sem_t = torch.from_numpy(semantic_embeddings[start:end].astype(np.float32)).to(device)
            vec, _, _ = self.encode_items(idx_t, sem_t, apply_id_dropout=False)
            out[start:end] = vec.cpu().numpy()

        return out

    @torch.no_grad()
    def export_all_user_vectors(
        self,
        device: torch.device,
        batch_size: int = 8192,
    ) -> np.ndarray:
        """Export all trained user vectors (n_users, embed_dim) as L2-normalized float32."""
        self.eval()
        out = np.empty((self.cfg.n_users, self.cfg.embed_dim), dtype=np.float32)
        for start in range(0, self.cfg.n_users, batch_size):
            end = min(start + batch_size, self.cfg.n_users)
            u_t = torch.arange(start, end, dtype=torch.long, device=device)
            out[start:end] = self.encode_users(u_t).cpu().numpy()
        return out