import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
import pandas as pd

from engine.schemas import (
    EngineHealthResponse,
    RecommendRequest,
    RecommendResponse,
    RecommendedMovieItem,
    SimilarMovieItem,
    SimilarMoviesResponse,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed" / "ml-32m"
MODELS_DIR = ROOT_DIR / "artifacts" / "models"


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return vec.astype(np.float32)
    return (vec / norm).astype(np.float32)


def _greedy_mmr(
    candidate_rows: List[int],
    rel_scores: np.ndarray,
    sem_vecs: np.ndarray,
    k: int,
    mmr_lambda: float,
) -> List[int]:
    """Greedy Maximal Marginal Relevance over candidate indices (returns positions into candidate_rows)."""
    n = len(candidate_rows)
    if n <= k or mmr_lambda >= 0.999:
        return list(np.argsort(-rel_scores)[:k])

    cand_vecs = sem_vecs[candidate_rows].astype(np.float32)
    # Normalize relevance scores to [0, 1] so lambda trades off cleanly against cosine similarity
    r_min, r_max = float(rel_scores.min()), float(rel_scores.max())
    r_norm = (rel_scores - r_min) / (r_max - r_min + 1e-8)

    selected: List[int] = []
    remaining = list(range(n))

    first = int(np.argmax(r_norm))
    selected.append(first)
    remaining.remove(first)
    max_sim = cand_vecs @ cand_vecs[first]

    while len(selected) < k and remaining:
        rem_arr = np.array(remaining, dtype=np.int32)
        mmr_vals = mmr_lambda * r_norm[rem_arr] - (1.0 - mmr_lambda) * max_sim[rem_arr]
        best_local = int(rem_arr[int(np.argmax(mmr_vals))])
        selected.append(best_local)
        remaining.remove(best_local)
        sim_to_new = cand_vecs @ cand_vecs[best_local]
        max_sim = np.maximum(max_sim, sim_to_new)

    return selected


class ML32MRecommendationEngine:
    """Two-stage FAISS HNSW inference runtime over the 98,758-movie ML-32M + TMDB catalog."""

    def __init__(
        self,
        catalog_path: Path = PROC_DIR / "catalog_unified.parquet",
        manifest_path: Path = PROC_DIR / "split_manifest.json",
        e06c_cat_npz: Path = MODELS_DIR / "ml32m_e06c_catalog_embeddings.npz",
        e06c_user_npz: Path = MODELS_DIR / "ml32m_e06c_user_embeddings.npz",
        e06c_faiss_path: Path = MODELS_DIR / "ml32m_e06c_hnsw.faiss",
        sem_npz: Path = MODELS_DIR / "ml32m_semantic_embeddings.npz",
        sem_faiss_path: Path = MODELS_DIR / "ml32m_semantic_hnsw.faiss",
        default_mmr_lambda: float = 0.75,
        stage1_k: int = 200,
    ) -> None:
        self.default_mmr_lambda = default_mmr_lambda
        self.stage1_k = stage1_k

        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        self.split_hash: str = manifest.get("split_hash", "unknown")

        df = pd.read_parquet(catalog_path)
        self.movie_ids: np.ndarray = df["movie_id"].to_numpy(dtype=np.int64)
        self.item_indices: np.ndarray = df["item_idx"].to_numpy(dtype=np.int32)
        self.titles: List[str] = df["title"].fillna("Unknown Movie").astype(str).tolist()
        self.genres: List[str] = df["genres"].fillna("").astype(str).tolist()
        self.sources: List[str] = (
            df["source"].fillna("ml32m").astype(str).tolist()
            if "source" in df.columns
            else ["ml32m"] * len(df)
        )
        self.movie_id_to_row: Dict[int, int] = {int(mid): idx for idx, mid in enumerate(self.movie_ids)}

        # Compute normalized popularity/quality prior for n=0 cold-start & light Stage-2 tie-breaking
        self.pop_prior = self._build_popularity_prior(df)
        self.top_pop_rows: np.ndarray = np.argsort(-self.pop_prior)

        # Load compact FP16 embeddings (~106 MB total in RAM) + FAISS HNSW indices
        self.e06c_cat_vecs: np.ndarray = np.load(e06c_cat_npz)["embeddings"].astype(np.float16)
        self.e06c_user_vecs: np.ndarray = np.load(e06c_user_npz)["embeddings"].astype(np.float16)
        self.sem_vecs: np.ndarray = np.load(sem_npz)["embeddings"].astype(np.float16)

        self.e06c_index: faiss.Index = faiss.read_index(str(e06c_faiss_path))
        self.sem_index: faiss.Index = faiss.read_index(str(sem_faiss_path))

        self.n_catalog_movies = int(len(self.movie_ids))
        self.n_train_items = int((self.item_indices >= 0).sum())
        self.n_train_users = int(self.e06c_user_vecs.shape[0])

    @staticmethod
    def _build_popularity_prior(df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        score = np.zeros(n, dtype=np.float32)

        for col in ("train_rating_count", "rating_count", "vote_count"):
            if col in df.columns:
                vals = np.log1p(df[col].fillna(0).clip(lower=0).to_numpy(dtype=np.float32))
                if vals.max() > 0:
                    score += 0.65 * (vals / vals.max())
                break

        for col in ("train_avg_rating", "avg_rating", "vote_average"):
            if col in df.columns:
                vals = df[col].fillna(0).clip(lower=0).to_numpy(dtype=np.float32)
                if vals.max() > 0:
                    score += 0.35 * (vals / vals.max())
                break

        if score.max() <= 0:
            score = (df["item_idx"].to_numpy() >= 0).astype(np.float32)
        return score

    def health(self) -> EngineHealthResponse:
        return EngineHealthResponse(
            status="ok",
            service="sieve-engine-ml32m",
            version="2.0.0",
            split_hash=self.split_hash,
            n_train_users=self.n_train_users,
            n_train_items=self.n_train_items,
            n_catalog_movies=self.n_catalog_movies,
            faiss_loaded=self.e06c_index is not None and self.sem_index is not None,
            neural_gate_loaded=True,
        )

    def similar_movies(self, seed_movie_id: int, k: int = 10) -> SimilarMoviesResponse:
        t0 = time.perf_counter()
        if seed_movie_id not in self.movie_id_to_row:
            raise KeyError(f"movie_id {seed_movie_id} not found in ML-32M unified catalog")

        row = self.movie_id_to_row[seed_movie_id]
        seed_title = self.titles[row]
        is_cold = bool(self.item_indices[row] < 0)

        q = self.sem_vecs[row : row + 1].astype(np.float32)
        sims, ids = self.sem_index.search(q, min(k + 5, self.n_catalog_movies))

        items: List[SimilarMovieItem] = []
        for sim, cand_row in zip(sims[0], ids[0]):
            cand_row = int(cand_row)
            if cand_row < 0 or cand_row == row:
                continue
            items.append(
                SimilarMovieItem(
                    movie_id=int(self.movie_ids[cand_row]),
                    rank=len(items) + 1,
                    similarity=round(float(sim), 4),
                    reason=f"Semantically close to {seed_title}",
                )
            )
            if len(items) >= k:
                break

        return SimilarMoviesResponse(
            seed_movie_id=seed_movie_id,
            is_cold_start_seed=is_cold,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            items=items,
        )

    def recommend(self, req: RecommendRequest) -> RecommendResponse:
        t0 = time.perf_counter()
        mmr_lambda = req.mmr_lambda if req.mmr_lambda is not None else self.default_mmr_lambda

        excluded_rows = {
            self.movie_id_to_row[mid]
            for mid in req.exclude_movie_ids
            if mid in self.movie_id_to_row
        }

        rated_pairs: List[Tuple[int, float]] = []
        for r in req.ratings:
            if r.movie_id in self.movie_id_to_row:
                row = self.movie_id_to_row[r.movie_id]
                rated_pairs.append((row, float(r.rating)))
                excluded_rows.add(row)

        use_transductive = (
            req.ml_user_idx is not None
            and 0 <= req.ml_user_idx < self.n_train_users
            and (req.mode == "transductive_e06b" or (req.mode == "auto" and len(rated_pairs) == 0))
        )

        # Route 1: Transductive Veteran ML-32M User (Direct E06c User Tower -> FAISS HNSW)
        if use_transductive:
            u_cf = self.e06c_user_vecs[req.ml_user_idx].astype(np.float32)
            sims, ids = self.e06c_index.search(u_cf[None, :], self.stage1_k + len(excluded_rows))
            cand_rows = [int(r) for r in ids[0] if r >= 0 and int(r) not in excluded_rows][: self.stage1_k]
            cf_scores = (self.e06c_cat_vecs[cand_rows].astype(np.float32) @ u_cf).astype(np.float32)
            sem_scores = np.zeros_like(cf_scores)
            rel_scores = cf_scores

            chosen = _greedy_mmr(cand_rows, rel_scores, self.sem_vecs, req.k, mmr_lambda)
            items = [
                RecommendedMovieItem(
                    movie_id=int(self.movie_ids[cand_rows[p]]),
                    rank=rank + 1,
                    score=round(float(rel_scores[p]), 4),
                    cf_score=round(float(cf_scores[p]), 4),
                    content_score=0.0,
                    badge="Cold-Start Release" if self.item_indices[cand_rows[p]] < 0 else "Collaborative Match",
                    reason="Matched to your ML-32M viewing profile via E06c Two-Tower",
                )
                for rank, p in enumerate(chosen)
            ]
            return RecommendResponse(
                strategy="transductive_e06c_faiss",
                alpha_u=1.0,
                mmr_lambda=mmr_lambda,
                candidate_pool_size=len(cand_rows),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                items=items,
            )

        # Route 2: Zero-History Cold-Start Popularity + MMR
        if len(rated_pairs) == 0:
            cand_rows = [int(r) for r in self.top_pop_rows if int(r) not in excluded_rows][: self.stage1_k]
            rel_scores = self.pop_prior[cand_rows].astype(np.float32)
            chosen = _greedy_mmr(cand_rows, rel_scores, self.sem_vecs, req.k, mmr_lambda)
            items = [
                RecommendedMovieItem(
                    movie_id=int(self.movie_ids[cand_rows[p]]),
                    rank=rank + 1,
                    score=round(float(rel_scores[p]), 4),
                    cf_score=0.0,
                    content_score=round(float(rel_scores[p]), 4),
                    badge="Crowd Favorite",
                    reason="Acclaimed catalog highlight to kick off your taste profile",
                )
                for rank, p in enumerate(chosen)
            ]
            return RecommendResponse(
                strategy="cold_start_popularity",
                alpha_u=0.0,
                mmr_lambda=mmr_lambda,
                candidate_pool_size=len(cand_rows),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                items=items,
            )

        # Route 3: Inductive Two-Stage Adaptive Hybrid Fold-In (supports warm ML-32M + 2024-2026 ratings)
        n_u = len(rated_pairs)
        rows_arr = np.array([p[0] for p in rated_pairs], dtype=np.int32)
        ratings_arr = np.array([p[1] for p in rated_pairs], dtype=np.float32)
        weights = np.maximum(ratings_arr - 2.5, 0.1)
        weights = weights / weights.sum()

        u_cf = _l2_normalize((self.e06c_cat_vecs[rows_arr].astype(np.float32) * weights[:, None]).sum(axis=0))
        u_sem = _l2_normalize((self.sem_vecs[rows_arr].astype(np.float32) * weights[:, None]).sum(axis=0))

        # Stage 1: Merge top-M from 64-d E06c HNSW + top-M from 384-d BGE-small HNSW
        fetch_k = min(self.stage1_k + len(excluded_rows), self.n_catalog_movies)
        _, cf_ids = self.e06c_index.search(u_cf[None, :], fetch_k)
        _, sem_ids = self.sem_index.search(u_sem[None, :], fetch_k)

        merged_set = set()
        cand_rows: List[int] = []
        for r in np.concatenate([cf_ids[0], sem_ids[0]]):
            r_int = int(r)
            if r_int >= 0 and r_int not in excluded_rows and r_int not in merged_set:
                merged_set.add(r_int)
                cand_rows.append(r_int)

        # Stage 2: Smooth adaptive alpha_u + light quality prior + Greedy MMR
        alpha_u = float(0.25 + 0.55 * (1.0 - math.exp(-n_u / 8.0)))
        cf_scores = (self.e06c_cat_vecs[cand_rows].astype(np.float32) @ u_cf).astype(np.float32)
        sem_scores = (self.sem_vecs[cand_rows].astype(np.float32) @ u_sem).astype(np.float32)
        pop_scores = self.pop_prior[cand_rows].astype(np.float32)
        rel_scores = 0.90 * (alpha_u * cf_scores + (1.0 - alpha_u) * sem_scores) + 0.10 * pop_scores

        chosen = _greedy_mmr(cand_rows, rel_scores, self.sem_vecs, req.k, mmr_lambda)

        # Identify best anchor movie per recommendation for "Why This?" explanations
        liked_pairs = [(r, score) for r, score in rated_pairs if score >= 3.5] or rated_pairs
        liked_rows = np.array([p[0] for p in liked_pairs], dtype=np.int32)
        liked_vecs = self.sem_vecs[liked_rows].astype(np.float32)

        items = []
        for rank, p in enumerate(chosen):
            c_row = cand_rows[p]
            sims_to_liked = liked_vecs @ self.sem_vecs[c_row].astype(np.float32)
            anchor_idx = int(np.argmax(sims_to_liked))
            anchor_row, anchor_rating = liked_pairs[anchor_idx]
            anchor_title = self.titles[anchor_row]

            if self.item_indices[c_row] < 0:
                badge = "Cold-Start Release"
            elif cf_scores[p] >= sem_scores[p]:
                badge = "Collaborative Match"
            else:
                badge = "Semantic Discovery"

            items.append(
                RecommendedMovieItem(
                    movie_id=int(self.movie_ids[c_row]),
                    rank=rank + 1,
                    score=round(float(rel_scores[p]), 4),
                    cf_score=round(float(cf_scores[p]), 4),
                    content_score=round(float(sem_scores[p]), 4),
                    badge=badge,
                    reason=f"Because you rated {anchor_title} ({anchor_rating:.1f}★)",
                )
            )

        return RecommendResponse(
            strategy="inductive_ml32m_two_stage",
            alpha_u=round(alpha_u, 4),
            mmr_lambda=mmr_lambda,
            candidate_pool_size=len(cand_rows),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            items=items,
        )