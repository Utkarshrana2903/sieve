from collections import Counter
from typing import List

import numpy as np
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models import User
from backend.repositories import interaction_repo as repo
from backend.schemas import (
    GenreCount,
    InteractionEventCreate,
    InteractionEventPublic,
    OnboardingSubmitRequest,
    OnboardingSubmitResponse,
    RatingPublic,
    RatingUpsertRequest,
    TasteProfileSummary,
    WatchlistItemPublic,
    WatchlistUpsertRequest,
)


def classify_cold_start_regime(n_ratings: int) -> str:
    if n_ratings == 0:
        return "cold_start_zero"
    if n_ratings <= 5:
        return "cold_start_sparse"
    if n_ratings < 16:
        return "warm_inductive"
    return "veteran"


async def _ensure_movies_exist(db: AsyncSession, movie_ids: List[int]) -> None:
    existing = await repo.get_existing_movie_ids(db, movie_ids)
    missing = sorted(set(movie_ids) - existing)
    if missing:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Unknown movie_id(s): {missing}",
        )


async def save_rating(db: AsyncSession, user: User, payload: RatingUpsertRequest) -> RatingPublic:
    await _ensure_movies_exist(db, [payload.movie_id])
    row = await repo.upsert_rating(db, user.id, payload.movie_id, payload.rating)
    return RatingPublic.model_validate(row)


async def submit_onboarding_ratings(
    db: AsyncSession, user: User, payload: OnboardingSubmitRequest
) -> OnboardingSubmitResponse:
    mids = [item.movie_id for item in payload.ratings]
    await _ensure_movies_exist(db, mids)
    pairs = [(item.movie_id, item.rating) for item in payload.ratings]
    saved_count = await repo.upsert_ratings_batch(db, user.id, pairs)
    await repo.mark_onboarding_done(db, user.id)
    all_ratings = await repo.list_user_ratings(db, user.id)
    return OnboardingSubmitResponse(
        saved_count=saved_count,
        total_ratings=len(all_ratings),
        onboarding_done=True,
    )


async def remove_rating(db: AsyncSession, user: User, movie_id: int) -> None:
    deleted = await repo.delete_rating(db, user.id, movie_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No rating found for movie {movie_id}",
        )


async def save_watchlist_item(
    db: AsyncSession, user: User, payload: WatchlistUpsertRequest
) -> WatchlistItemPublic:
    await _ensure_movies_exist(db, [payload.movie_id])
    row = await repo.upsert_watchlist_item(db, user.id, payload.movie_id, payload.status)
    return WatchlistItemPublic.model_validate(row)


async def remove_watchlist_item(db: AsyncSession, user: User, movie_id: int) -> None:
    deleted = await repo.delete_watchlist_item(db, user.id, movie_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Movie {movie_id} is not in watchlist",
        )


async def record_implicit_event(
    db: AsyncSession, user: User, payload: InteractionEventCreate
) -> InteractionEventPublic:
    await _ensure_movies_exist(db, [payload.movie_id])
    ev = await repo.create_interaction_event(
        db=db,
        user_id=user.id,
        movie_id=payload.movie_id,
        event_type=payload.event_type,
        context_json=payload.context_json,
    )
    return InteractionEventPublic.model_validate(ev)


async def build_taste_profile(db: AsyncSession, user: User) -> TasteProfileSummary:
    """Compute live taste summary strictly from EXPLICIT ratings (never implicit events)."""
    ratings = await repo.list_user_ratings(db, user.id)
    watchlist_count = await repo.count_user_watchlist(db, user.id)
    event_count = await repo.count_user_events(db, user.id)

    n = len(ratings)
    if n == 0:
        return TasteProfileSummary(
            total_ratings=0,
            avg_rating=0.0,
            rating_std=0.0,
            positive_count=0,
            top_genres=[],
            cold_start_regime=classify_cold_start_regime(0),
            onboarding_done=user.onboarding_done,
            watchlist_count=watchlist_count,
            implicit_event_count=event_count,
        )

    vals = np.array([r.rating for r in ratings], dtype=np.float32)
    pos_ratings = [r for r in ratings if r.rating >= 4.0]
    genre_counts: Counter[str] = Counter()
    source_for_genres = pos_ratings if pos_ratings else ratings
    for r in source_for_genres:
        if r.movie and r.movie.genres:
            for g in r.movie.genres:
                genre_counts[g] += 1

    top_genres = [GenreCount(genre=g, count=c) for g, c in genre_counts.most_common(6)]

    return TasteProfileSummary(
        total_ratings=n,
        avg_rating=round(float(vals.mean()), 3),
        rating_std=round(float(vals.std()), 3) if n > 1 else 0.0,
        positive_count=len(pos_ratings),
        top_genres=top_genres,
        cold_start_regime=classify_cold_start_regime(n),
        onboarding_done=user.onboarding_done,
        watchlist_count=watchlist_count,
        implicit_event_count=event_count,
    )