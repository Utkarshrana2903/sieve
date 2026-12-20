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
    """Greedy Maximal Marginal Relevance over top-M candidates (returns positions into candidate_rows)."""
    n = len(candidate_rows)
    if n <= k or mmr_lambda >= 0.999:
        return list(np.argsort(-rel_scores)[:k])

    # Narrow to top-M genuinely relevant candidates so min-max scaling isn't flattened by rank-#350 noise
    pool_m = min(n, max(k * 6, 60))
    top_pos = np.argsort(-rel_scores)[:pool_m]
    pool_rows = [candidate_rows[int(p)] for p in top_pos]
    pool_rel = rel_scores[top_pos].astype(np.float32)

    cand_vecs = sem_vecs[pool_rows].astype(np.float32)
    r_min, r_max = float(pool_rel.min()), float(pool_rel.max())
    r_norm = (pool_rel - r_min) / (r_max - r_min + 1e-8)

    # Stretch BGE-small cosine range [0.45, 1.0] -> [0, 1] so unrelated films pay ~0 penalty
    # while near-duplicate sequels (cos ~ 0.85-0.95) pay a clear redundancy penalty.
    def _scaled_sim(raw_sim: np.ndarray) -> np.ndarray:
        return np.clip((raw_sim - 0.45) / 0.55, 0.0, 1.0)

    selected_local: List[int] = []
    remaining = list(range(pool_m))

    first = int(np.argmax(r_norm))
    selected_local.append(first)
    remaining.remove(first)
    max_sim = _scaled_sim(cand_vecs @ cand_vecs[first])

    while len(selected_local) < k and remaining:
        rem_arr = np.array(remaining, dtype=np.int32)
        mmr_vals = mmr_lambda * r_norm[rem_arr] - (1.0 - mmr_lambda) * max_sim[rem_arr]
        best_local = int(rem_arr[int(np.argmax(mmr_vals))])
        selected_local.append(best_local)
        remaining.remove(best_local)
        sim_to_new = _scaled_sim(cand_vecs @ cand_vecs[best_local])
        max_sim = np.maximum(max_sim, sim_to_new)

    return [int(top_pos[idx]) for idx in selected_local]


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

        # Compute normalized popularity/quality prior across BOTH ml32m and tmdb_live releases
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
        ml_score = np.zeros(n, dtype=np.float32)

        ml_count = np.zeros(n, dtype=np.float32)
        for col in ("train_rating_count", "rating_count"):
            if col in df.columns:
                ml_count = df[col].fillna(0).clip(lower=0).to_numpy(dtype=np.float32)
                log_c = np.log1p(ml_count)
                if log_c.max() > 0:
                    ml_score += 0.65 * (log_c / log_c.max())
                break

        for col in ("train_avg_rating", "avg_rating"):
            if col in df.columns:
                ml_avg = df[col].fillna(0).clip(lower=0).to_numpy(dtype=np.float32)
                if ml_avg.max() > 0:
                    support_gate = np.clip(ml_count / 25.0, 0.0, 1.0)
                    ml_score += 0.35 * (ml_avg / ml_avg.max()) * support_gate
                break

        # TMDB prior so zero-train-rating 2024-2026 live releases compete fairly with ML-32M classics
        tmdb_score = np.zeros(n, dtype=np.float32)
        vc = np.zeros(n, dtype=np.float32)
        for col in ("tmdb_vote_count", "vote_count"):
            if col in df.columns:
                vc = df[col].fillna(0).clip(lower=0).to_numpy(dtype=np.float32)
                log_vc = np.log1p(vc)
                if log_vc.max() > 0:
                    tmdb_score += 0.50 * (log_vc / log_vc.max())
                break

        for col in ("tmdb_vote_avg", "vote_average"):
            if col in df.columns:
                va = df[col].fillna(0).clip(lower=0, upper=10.0).to_numpy(dtype=np.float32)
                damped_va = (vc * va + 50.0 * 6.5) / (vc + 50.0)
                quality_gate = np.clip(vc / 50.0, 0.0, 1.0)
                tmdb_score += 0.30 * (damped_va / 10.0) * quality_gate
                break

        for col in ("tmdb_popularity", "popularity"):
            if col in df.columns:
                pop = np.log1p(df[col].fillna(0).clip(lower=0).to_numpy(dtype=np.float32))
                if pop.max() > 0:
                    tmdb_score += 0.20 * (pop / pop.max())
                break

        score = np.where(ml_count > 0, np.maximum(ml_score, 0.90 * tmdb_score), tmdb_score)
        if score.max() <= 0:
            score = (df["item_idx"].to_numpy() >= 0).astype(np.float32)
        return score.astype(np.float32)

    @staticmethod
    def _build_user_profile(vecs: np.ndarray, ratings_arr: np.ndarray) -> np.ndarray:
        """Build L2-normalized user vector with positive attraction (>=3.5*) and dislike repulsion (<=2.5*)."""
        pos_mask = ratings_arr >= 3.5
        neg_mask = ratings_arr <= 2.5

        if pos_mask.any():
            pos_w = ratings_arr[pos_mask] - 2.5
            pos_w = pos_w / pos_w.sum()
            u = (vecs[pos_mask] * pos_w[:, None]).sum(axis=0)
            if neg_mask.any():
                neg_w = 3.0 - ratings_arr[neg_mask]
                neg_w = neg_w / neg_w.sum()
                u_neg = (vecs[neg_mask] * neg_w[:, None]).sum(axis=0)
                u = u - 0.25 * u_neg
            return _l2_normalize(u)

        # Fallback if user has only neutral (3.0*) or dislike ratings
        neutral_mask = ratings_arr > 2.5
        if neutral_mask.any():
            u = vecs[neutral_mask].mean(axis=0)
            return _l2_normalize(u)

        # All dislikes: push away from disliked centroid
        neg_w = 3.0 - ratings_arr
        neg_w = neg_w / neg_w.sum()
        u_neg = (vecs * neg_w[:, None]).sum(axis=0)
        return _l2_normalize(-u_neg)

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

        u_cf = self._build_user_profile(self.e06c_cat_vecs[rows_arr].astype(np.float32), ratings_arr)
        u_sem = self._build_user_profile(self.sem_vecs[rows_arr].astype(np.float32), ratings_arr)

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

        # Stage 2: Smooth adaptive alpha_u + fair ML/TMDB quality prior + Greedy MMR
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
