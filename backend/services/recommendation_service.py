from typing import Dict, List, Literal, Optional, Set

import httpx
from fastapi import HTTPException, status
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models import Movie, User
from backend.repositories import interaction_repo, movie_repo
from backend.schemas import (
    MoviePublic,
    RecommendationsResponse,
    RecommendedMoviePublic,
    SimilarMoviePublic,
    SimilarMoviesHydratedResponse,
)
from backend.services.engine_client import EngineClient


async def _fetch_movies_map(db: AsyncSession, movie_ids: List[int]) -> Dict[int, Movie]:
    if not movie_ids:
        return {}
    res = await db.execute(select(Movie).where(Movie.id.in_(list(set(movie_ids)))))
    return {m.id: m for m in res.scalars().all()}


async def get_personalized_recommendations(
    db: AsyncSession,
    user: User,
    engine_client: EngineClient,
    k: int = 10,
    mmr_lambda: Optional[float] = None,
    exclude_watchlist: bool = True,
    mode: Literal["auto", "inductive_a5", "transductive_e06b"] = "auto",
) -> RecommendationsResponse:
    ratings = await interaction_repo.list_user_ratings(db, user.id)
    watchlist_items = await interaction_repo.list_user_watchlist(db, user.id)

    exclude_ids: Set[int] = {r.movie_id for r in ratings}
    if exclude_watchlist:
        exclude_ids.update(w.movie_id for w in watchlist_items)

    payload = {
        "user_id": user.id,
        "ml_user_idx": user.ml_user_idx,
        "ratings": [{"movie_id": r.movie_id, "rating": r.rating} for r in ratings],
        "exclude_movie_ids": sorted(exclude_ids),
        "k": k,
        "mmr_lambda": mmr_lambda,
        "mode": mode,
    }

    try:
        raw = await engine_client.recommend(payload)
        raw_items = raw.get("items", [])
        movies_map = await _fetch_movies_map(db, [int(it["movie_id"]) for it in raw_items])

        hydrated: List[RecommendedMoviePublic] = []
        for it in raw_items:
            m = movies_map.get(int(it["movie_id"]))
            if m is None:
                continue
            hydrated.append(
                RecommendedMoviePublic(
                    rank=len(hydrated) + 1,
                    score=float(it["score"]),
                    cf_score=float(it["cf_score"]),
                    content_score=float(it["content_score"]),
                    badge=str(it["badge"]),
                    reason=str(it["reason"]),
                    movie=MoviePublic.model_validate(m),
                )
            )

        return RecommendationsResponse(
            strategy=str(raw["strategy"]),
            alpha_u=float(raw["alpha_u"]),
            mmr_lambda=float(raw["mmr_lambda"]),
            engine_latency_ms=float(raw["latency_ms"]),
            fallback_used=False,
            items=hydrated,
        )

    except (httpx.HTTPError, KeyError, ValueError):
        # Graceful degradation if inference microservice is offline
        stmt = select(Movie)
        if exclude_ids:
            stmt = stmt.where(Movie.id.notin_(list(exclude_ids)))
        stmt = stmt.order_by(desc(Movie.train_rating_count), desc(Movie.avg_rating)).limit(k)
        res = await db.execute(stmt)
        fallback_movies = list(res.scalars().all())

        hydrated_fb = [
            RecommendedMoviePublic(
                rank=idx,
                score=float(m.train_rating_count),
                cf_score=0.0,
                content_score=0.0,
                badge="Popular Fallback",
                reason="Served from catalog popularity while inference service warms up",
                movie=MoviePublic.model_validate(m),
            )
            for idx, m in enumerate(fallback_movies, start=1)
        ]
        return RecommendationsResponse(
            strategy="db_popularity_fallback",
            alpha_u=0.0,
            mmr_lambda=mmr_lambda if mmr_lambda is not None else 0.75,
            engine_latency_ms=0.0,
            fallback_used=True,
            items=hydrated_fb,
        )


async def get_hydrated_similar_movies(
    db: AsyncSession,
    seed_movie_id: int,
    engine_client: EngineClient,
    k: int = 10,
) -> SimilarMoviesHydratedResponse:
    seed_movie = await movie_repo.get_movie_by_id(db, seed_movie_id)
    if seed_movie is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {seed_movie_id} not found")

    try:
        raw = await engine_client.similar(seed_movie_id, k=k)
        raw_items = raw.get("items", [])
        movies_map = await _fetch_movies_map(db, [int(it["movie_id"]) for it in raw_items])

        hydrated: List[SimilarMoviePublic] = []
        for it in raw_items:
            m = movies_map.get(int(it["movie_id"]))
            if m is None:
                continue
            hydrated.append(
                SimilarMoviePublic(
                    rank=len(hydrated) + 1,
                    similarity=float(it["similarity"]),
                    reason=str(it["reason"]),
                    movie=MoviePublic.model_validate(m),
                )
            )
        return SimilarMoviesHydratedResponse(
            seed_movie=MoviePublic.model_validate(seed_movie),
            is_cold_start_seed=bool(raw.get("is_cold_start_seed", seed_movie.is_cold_start)),
            engine_latency_ms=float(raw.get("latency_ms", 0.0)),
            fallback_used=False,
            items=hydrated,
        )
    except (httpx.HTTPError, KeyError, ValueError):
        # Fallback: genre-overlap ordering from DB
        primary_genre = seed_movie.genres[0] if seed_movie.genres else None
        candidates, _ = await movie_repo.search_movies(db, genre=primary_genre, sort="popular", page=1, page_size=k + 1)
        filtered = [m for m in candidates if m.id != seed_movie_id][:k]
        return SimilarMoviesHydratedResponse(
            seed_movie=MoviePublic.model_validate(seed_movie),
            is_cold_start_seed=seed_movie.is_cold_start,
            engine_latency_ms=0.0,
            fallback_used=True,
            items=[
                SimilarMoviePublic(
                    rank=idx,
                    similarity=0.5,
                    reason=f"Shares {primary_genre} genre" if primary_genre else "Catalog fallback",
                    movie=MoviePublic.model_validate(m),
                )
                for idx, m in enumerate(filtered, start=1)
            ],
        )