from typing import Dict, List, Sequence, Set

import numpy as np
from scipy import sparse


class MMRReranker:
    """Phase 04, Part 3 — Greedy Maximal Marginal Relevance (MMR) diversity reranker."""

    def __init__(self, item_vectors) -> None:
        dense = (
            item_vectors.toarray().astype(np.float32)
            if sparse.issparse(item_vectors)
            else np.asarray(item_vectors, dtype=np.float32)
        )
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        self.item_vectors = (dense / np.where(norms > 1e-8, norms, 1.0)).astype(np.float32)
        self.n_items = self.item_vectors.shape[0]

    @staticmethod
    def _minmax_norm_1d(scores: np.ndarray) -> np.ndarray:
        s = np.asarray(scores, dtype=np.float32)
        s_min = float(s.min())
        s_max = float(s.max())
        if (s_max - s_min) > 1e-8:
            return ((s - s_min) / (s_max - s_min)).astype(np.float32)
        return np.ones_like(s, dtype=np.float32)

    def rerank_single(
        self,
        candidate_ids: Sequence[int],
        candidate_scores: Sequence[float],
        k: int = 10,
        lam: float = 0.75,
        pre_normalized: bool = False,
    ) -> List[int]:
        """
        Greedily select Top-k items from candidate_ids maximizing:
            lam * r_tilde(u, i) - (1 - lam) * max_{j in S} sim(i, j)
        """
        cand_ids = np.asarray(candidate_ids, dtype=np.int64)
        cand_scores = np.asarray(candidate_scores, dtype=np.float32)
        m = len(cand_ids)
        if m == 0:
            return []

        eff_k = min(int(k), m)
        lam = float(lam)

        # Control shortcut: pure relevance (exact tie-stable descending order)
        if lam >= 1.0 - 1e-9:
            order = np.argsort(-cand_scores, kind="mergesort")[:eff_k]
            return [int(cand_ids[idx]) for idx in order]

        rel = cand_scores.copy() if pre_normalized else self._minmax_norm_1d(cand_scores)

        # Pairwise cosine similarity strictly within the Top-M candidate pool
        vecs = self.item_vectors[cand_ids]  # (M, V)
        sim_mat = np.clip(vecs @ vecs.T, 0.0, 1.0)  # (M, M)

        selected_pos: List[int] = []
        selected_mask = np.zeros(m, dtype=bool)
        max_sim = np.zeros(m, dtype=np.float32)

        # Rank #1: highest relevance (S is empty, so redundancy penalty = 0)
        first_pos = int(np.argmax(rel))
        selected_pos.append(first_pos)
        selected_mask[first_pos] = True
        max_sim = sim_mat[first_pos].copy()

        for _ in range(1, eff_k):
            mmr_scores = lam * rel - (1.0 - lam) * max_sim
            mmr_scores[selected_mask] = -np.inf
            next_pos = int(np.argmax(mmr_scores))
            selected_pos.append(next_pos)
            selected_mask[next_pos] = True
            np.maximum(max_sim, sim_mat[next_pos], out=max_sim)

        return [int(cand_ids[pos]) for pos in selected_pos]

    def rerank_from_score_matrix(
        self,
        scores: np.ndarray,
        user_indices: Sequence[int],
        seen_by_user: Dict[int, Set[int]],
        k: int = 10,
        candidate_m: int = 100,
        lam: float = 0.75,
    ) -> Dict[int, List[int]]:
        """Extract unseen Top-M candidates per user and apply greedy MMR reranking to select Top-k."""
        n_items = scores.shape[1]
        eff_m = min(int(candidate_m), n_items)
        recs: Dict[int, List[int]] = {}

        for row_idx, u in enumerate(user_indices):
            row = scores[row_idx].copy()
            seen = seen_by_user.get(u, set())
            if seen:
                row[list(seen)] = -np.inf

            # Pull Top-M unseen candidates sorted descending by relevance
            top_m = np.argpartition(-row, eff_m - 1)[:eff_m]
            top_m = top_m[np.argsort(-row[top_m], kind="mergesort")]
            valid_mask = np.isfinite(row[top_m])
            top_m = top_m[valid_mask]

            recs[int(u)] = self.rerank_single(
                candidate_ids=top_m,
                candidate_scores=row[top_m],
                k=k,
                lam=lam,
            )

        return recs