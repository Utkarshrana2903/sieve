import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import faiss
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from engine.config import EngineSettings
from engine.schemas import (
    RecommendedMovieItem,
    RecommendRequest,
    RecommendResponse,
    SimilarMovieItem,
    SimilarMoviesResponse,
)
from ml.models.baselines.tfidf_content import TFIDFContentRecommender
from ml.models.hybrid.gating import (
    LearnedNeuralGateBlender,
    NeuralGateMLP,
    blend_normalized_scores,
    build_item_genre_matrix,
    extract_user_gate_features,
    zscore_normalize_rows,
)
from ml.models.hybrid.mmr import MMRReranker
from ml.models.hybrid.profiles import (
    InductiveCFFoldInScorer,
    SmoothedContentScorer,
    build_popularity_prior,
)


def _build_metadata_doc(title: str, genres: str) -> str:
    g_tokens = " ".join(
        g.strip().lower().replace("-", "_")
        for g in str(genres or "").split("|")
        if g.strip() and g.strip() != "(no genres listed)"
    )
    decade_tok = ""
    t_str = str(title or "").strip()
    if len(t_str) >= 6 and t_str.endswith(")") and t_str[-5:-1].isdigit():
        year = int(t_str[-5:-1])
        decade_tok = f"decade_{(year // 10) * 10}s"
    return f"{g_tokens} {g_tokens} {decade_tok} {t_str.lower()}".strip()


class SieveInferenceRuntime:
    def __init__(self, settings: EngineSettings) -> None:
        self.settings = settings
        proc_dir = Path(settings.processed_dir)
        manifest = json.loads((proc_dir / "split_manifest.json").read_text(encoding="utf-8"))
        self.split_hash: str = str(manifest["split_hash"])

        train_df = pd.read_parquet(proc_dir / "train.parquet")
        movies_df = pd.read_parquet(proc_dir / "movies.parquet")

        id_col = "movie_id" if "movie_id" in movies_df.columns else "movieId"
        self.movie_id_to_item_idx: Dict[int, int] = {}
        self.movie_titles: Dict[int, str] = {}
        self.movie_genres: Dict[int, str] = {}
        self.catalog_movie_ids: List[int] = []
        self.movie_id_to_cat_pos: Dict[int, int] = {}

        # Load frozen E06b Two-Tower embeddings
        emb_data = np.load(settings.embeddings_path, allow_pickle=False)
        self.user_embeddings: np.ndarray = emb_data["user_embeddings"].astype(np.float32)
        self.item_embeddings: np.ndarray = emb_data["item_embeddings"].astype(np.float32)
        self.n_train_users: int = int(self.user_embeddings.shape[0])
        self.n_train_items: int = int(self.item_embeddings.shape[0])

        self.item_idx_to_movie_id = np.zeros(self.n_train_items, dtype=np.int64)
        docs: List[str] = []

        for pos, row in enumerate(movies_df.itertuples(index=False)):
            mid = int(getattr(row, id_col))
            i_idx = int(getattr(row, "item_idx", -1))
            title = str(getattr(row, "title"))
            genres = str(getattr(row, "genres", ""))

            self.catalog_movie_ids.append(mid)
            self.movie_id_to_cat_pos[mid] = pos
            self.movie_titles[mid] = title
            self.movie_genres[mid] = genres
            docs.append(_build_metadata_doc(title, genres))

            if 0 <= i_idx < self.n_train_items:
                self.movie_id_to_item_idx[mid] = i_idx
                self.item_idx_to_movie_id[i_idx] = mid

        # Full-catalog TF-IDF matrix (all 3,883 titles, including 177 cold-start items) for FR-08
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        self.catalog_tfidf: np.ndarray = vec.fit_transform(docs).toarray().astype(np.float32)

        # Train-only TF-IDF & popularity prior (matches Milestone M4 100% identically)
        shared_tfidf = TFIDFContentRecommender(weighting="positive", relevance_threshold=4.0)
        shared_tfidf.fit(train_df, movies_df, n_train_items=self.n_train_items)
        self.train_item_tfidf: np.ndarray = shared_tfidf.train_item_vectors_

        self.global_mean: float = float(train_df["rating"].mean())
        _, self.pop_prior = build_popularity_prior(train_df, self.n_train_items)
        self.item_genre_matrix: np.ndarray = build_item_genre_matrix(movies_df, self.n_train_items)

        # Frozen FAISS HNSW index (Milestone M3)
        self.faiss_index = None
        if Path(settings.faiss_index_path).exists():
            self.faiss_index = faiss.read_index(str(settings.faiss_index_path))
            if hasattr(self.faiss_index, "hnsw"):
                self.faiss_index.hnsw.efSearch = 64

        # Frozen E07c 6-signal Neural Gate (Milestone M4)
        self.neural_gate = LearnedNeuralGateBlender(hidden_dim=16, seed=settings.seed)
        payload = torch.load(
            str(settings.neural_gate_path),
            map_location=self.neural_gate.device,
            weights_only=False,
        )
        self.neural_gate.hidden_dim = int(payload["hidden_dim"])
        self.neural_gate.model_ = NeuralGateMLP(in_dim=6, hidden_dim=self.neural_gate.hidden_dim).to(
            self.neural_gate.device
        )
        self.neural_gate.model_.load_state_dict(payload["state_dict"])
        self.neural_gate.model_.eval()
        self.neural_gate.feat_mean_ = np.asarray(payload["feat_mean"], dtype=np.float32)
        self.neural_gate.feat_std_ = np.asarray(payload["feat_std"], dtype=np.float32)

        # Stage-2 Scorers & MMR Reranker
        self.cf_scorer = InductiveCFFoldInScorer(
            item_embeddings=self.item_embeddings,
            global_mean=self.global_mean,
            popularity_prior=self.pop_prior,
            m0=settings.locked_m0,
        )
        self.content_scorer = SmoothedContentScorer(
            item_vectors=self.train_item_tfidf,
            global_mean=self.global_mean,
            popularity_prior=self.pop_prior,
            m0=settings.locked_m0,
            prior_gamma=settings.locked_prior_gamma,
        )
        self.mmr_reranker = MMRReranker(item_vectors=self.train_item_tfidf)

    def _build_explanation(
        self,
        cand_idx: int,
        final_rank: int,
        pre_mmr_rank: int,
        alpha_u: float,
        cf_z_val: float,
        ct_z_val: float,
        positive_anchors: List[Tuple[int, float]],
        strategy: str,
    ) -> Tuple[str, str]:
        cand_mid = int(self.item_idx_to_movie_id[cand_idx])
        genres_clean = self.movie_genres.get(cand_mid, "").replace("|", " • ")

        if strategy == "cold_start_popularity":
            badge = "MMR Diversity Pick" if pre_mmr_rank > final_rank else "Popular Classic"
            reason = (
                f"Top-rated {genres_clean} classic — rate 8+ movies to unlock personal AI gating"
                if genres_clean
                else "Top-rated catalog classic — rate 8+ movies to unlock personal AI gating"
            )
            return badge, reason

        # Find strongest liked anchor movie via E06b item embedding similarity
        best_anchor_mid: Optional[int] = None
        best_anchor_rating: float = 0.0
        best_sim: float = -1.0
        cand_vec = self.item_embeddings[cand_idx]
        for a_idx, a_rating in positive_anchors:
            sim = float(np.dot(cand_vec, self.item_embeddings[a_idx]))
            if sim > best_sim:
                best_sim = sim
                best_anchor_mid = int(self.item_idx_to_movie_id[a_idx])
                best_anchor_rating = a_rating

        if pre_mmr_rank > final_rank:
            badge = "MMR Diversity Pick"
        elif strategy == "transductive_e06b" or (alpha_u * cf_z_val >= (1.0 - alpha_u) * ct_z_val):
            badge = "Two-Tower Match"
        else:
            badge = "Content-Based"

        if best_anchor_mid is not None:
            anchor_title = self.movie_titles.get(best_anchor_mid, "your favorites")
            reason = f"Matches your {best_anchor_rating:.1f}★ interest in {anchor_title}"
        elif genres_clean:
            reason = f"Strong {genres_clean} alignment with your taste profile"
        else:
            reason = "Selected by Sieve's adaptive hybrid ranker"
        return badge, reason

    def recommend(self, req: RecommendRequest) -> RecommendResponse:
        t0 = time.perf_counter()
        lam = float(req.mmr_lambda) if req.mmr_lambda is not None else self.settings.locked_mmr_lam
        cand_m = max(self.settings.locked_mmr_m, req.k * 2)

        # Map ratings & exclusions into internal item_idx space
        mapped_history: List[Tuple[int, float]] = []
        seen_item_indices: Set[int] = set()
        for r in req.ratings:
            i_idx = self.movie_id_to_item_idx.get(r.movie_id)
            if i_idx is not None:
                mapped_history.append((i_idx, float(r.rating)))
                seen_item_indices.add(i_idx)

        for ex_mid in req.exclude_movie_ids:
            i_idx = self.movie_id_to_item_idx.get(ex_mid)
            if i_idx is not None:
                seen_item_indices.add(i_idx)

        positive_anchors = [(i_idx, rating) for i_idx, rating in mapped_history if rating >= 4.0]
        if not positive_anchors:
            positive_anchors = list(mapped_history)

        use_transductive = (
            req.mode in ("auto", "transductive_e06b")
            and req.ml_user_idx is not None
            and 0 <= req.ml_user_idx < self.n_train_users
            and (req.mode == "transductive_e06b" or len(mapped_history) == 0)
        )

        dummy_u = 0
        histories = {dummy_u: mapped_history}
        seen_map = {dummy_u: seen_item_indices}

        if use_transductive:
            strategy = "transductive_e06b"
            alpha_u = 1.0
            u_vec = self.user_embeddings[int(req.ml_user_idx)]
            if self.faiss_index is not None:
                search_k = min(self.n_train_items, cand_m + len(seen_item_indices) + 20)
                sims, idxs = self.faiss_index.search(u_vec[None, :], search_k)
                scores_1d = np.full(self.n_train_items, -1e9, dtype=np.float32)
                valid_mask = idxs[0] >= 0
                scores_1d[idxs[0][valid_mask]] = sims[0][valid_mask]
            else:
                scores_1d = self.item_embeddings @ u_vec
            cf_z_1d = zscore_normalize_rows(scores_1d[None, :])[0]
            ct_z_1d = np.zeros_like(cf_z_1d)
            blended_1d = cf_z_1d

        elif len(mapped_history) == 0:
            strategy = "cold_start_popularity"
            alpha_u = 0.0
            cf_z_1d = np.zeros(self.n_train_items, dtype=np.float32)
            ct_z_1d = zscore_normalize_rows(self.pop_prior[None, :])[0]
            blended_1d = ct_z_1d

        else:
            strategy = "inductive_a5"
            cf_raw = self.cf_scorer.score_users([dummy_u], histories)
            cf_z = zscore_normalize_rows(cf_raw)

            ct_raw = self.content_scorer.score_users([dummy_u], histories)
            ct_z = zscore_normalize_rows(ct_raw)

            u_feats = extract_user_gate_features(
                user_indices=[dummy_u],
                histories=histories,
                cf_z_scores=cf_z,
                content_z_scores=ct_z,
                item_genre_matrix=self.item_genre_matrix,
                global_mean=self.global_mean,
                m0=self.settings.locked_m0,
            )
            alphas = self.neural_gate.predict_alphas([dummy_u], histories, user_features=u_feats)
            alpha_u = float(alphas[0])
            blended_1d = blend_normalized_scores(cf_z, ct_z, alphas)[0]
            cf_z_1d = cf_z[0]
            ct_z_1d = ct_z[0]

        # Pre-MMR ranking order (for accurate "MMR Diversity Pick" attribution)
        masked_scores = blended_1d.copy()
        if seen_item_indices:
            masked_scores[list(seen_item_indices)] = -np.inf
        pre_order = np.argsort(-masked_scores)
        pre_rank_lookup = {int(idx): r_pos + 1 for r_pos, idx in enumerate(pre_order[:cand_m])}

        reranked = self.mmr_reranker.rerank_from_score_matrix(
            scores=blended_1d[None, :],
            user_indices=[dummy_u],
            seen_by_user=seen_map,
            k=req.k,
            candidate_m=cand_m,
            lam=lam,
        )[dummy_u]

        items: List[RecommendedMovieItem] = []
        for rank_idx, item_idx in enumerate(reranked, start=1):
            mid = int(self.item_idx_to_movie_id[item_idx])
            pre_rank = pre_rank_lookup.get(item_idx, rank_idx)
            badge, reason = self._build_explanation(
                cand_idx=item_idx,
                final_rank=rank_idx,
                pre_mmr_rank=pre_rank,
                alpha_u=alpha_u,
                cf_z_val=float(cf_z_1d[item_idx]),
                ct_z_val=float(ct_z_1d[item_idx]),
                positive_anchors=positive_anchors,
                strategy=strategy,
            )
            items.append(
                RecommendedMovieItem(
                    movie_id=mid,
                    rank=rank_idx,
                    score=round(float(blended_1d[item_idx]), 4),
                    cf_score=round(float(cf_z_1d[item_idx]), 4),
                    content_score=round(float(ct_z_1d[item_idx]), 4),
                    badge=badge,
                    reason=reason,
                )
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RecommendResponse(
            strategy=strategy,
            alpha_u=round(alpha_u, 4),
            mmr_lambda=round(lam, 4),
            candidate_pool_size=cand_m,
            latency_ms=latency_ms,
            items=items,
        )

    def similar_movies(self, seed_movie_id: int, k: int = 10) -> SimilarMoviesResponse:
        t0 = time.perf_counter()
        cat_pos = self.movie_id_to_cat_pos.get(seed_movie_id)
        if cat_pos is None:
            raise KeyError(f"Unknown seed movie_id={seed_movie_id}")

        seed_vec = self.catalog_tfidf[cat_pos]
        sims = self.catalog_tfidf @ seed_vec
        sims[cat_pos] = -np.inf  # Exclude self

        top_pos = np.argpartition(-sims, kth=min(k, len(sims) - 1))[:k]
        top_pos = top_pos[np.argsort(-sims[top_pos])]

        seed_genres = set(g for g in self.movie_genres.get(seed_movie_id, "").split("|") if g)
        items: List[SimilarMovieItem] = []
        for rank_idx, p in enumerate(top_pos, start=1):
            mid = int(self.catalog_movie_ids[int(p)])
            cand_genres = set(g for g in self.movie_genres.get(mid, "").split("|") if g)
            shared = sorted(seed_genres & cand_genres)
            reason = (
                f"Shares {', '.join(shared)} & metadata profile"
                if shared
                else "Similar metadata & release-era signature"
            )
            items.append(
                SimilarMovieItem(
                    movie_id=mid,
                    rank=rank_idx,
                    similarity=round(float(sims[int(p)]), 4),
                    reason=reason,
                )
            )

        is_cold = seed_movie_id not in self.movie_id_to_item_idx
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return SimilarMoviesResponse(
            seed_movie_id=seed_movie_id,
            is_cold_start_seed=is_cold,
            latency_ms=latency_ms,
            items=items,
        )