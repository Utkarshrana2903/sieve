import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import httpx
from fastapi import HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.config import get_settings
from backend.models import MovieReview, User
from backend.repositories import interaction_repo
from backend.repositories.movie_repo import get_movie_by_id
from backend.schemas import (
    MovieReviewPublic,
    MovieReviewsResponse,
    MovieReviewUpsertRequest,
)

# In-memory cache: tmdb_id -> (expires_at_epoch, reviews)
_TMDB_CACHE: Dict[int, Tuple[float, List[MovieReviewPublic]]] = {}
_TMDB_CACHE_TTL_SEC = 1800.0


def _normalize_avatar_url(avatar_path: Optional[str]) -> Optional[str]:
    if not avatar_path:
        return None
    cleaned = avatar_path.strip()
    if cleaned.startswith("/http://") or cleaned.startswith("/https://"):
        return cleaned[1:]
    if cleaned.startswith("http://") or cleaned.startswith("https://"):
        return cleaned
    return f"https://image.tmdb.org/t/p/w185{cleaned}"


def _parse_iso_dt(value: Optional[str]) -> Optional[datetime]:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


async def _fetch_tmdb_reviews(tmdb_id: int, token: Optional[str]) -> List[MovieReviewPublic]:
    if not token:
        return []

    now = time.monotonic()
    cached = _TMDB_CACHE.get(tmdb_id)
    if cached and cached[0] > now:
        return cached[1]

    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}/reviews"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }

    items: List[MovieReviewPublic] = []
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.get(url, headers=headers, params={"language": "en-US", "page": 1})
            if resp.status_code != 200:
                return []
            payload = resp.json()
            for raw in payload.get("results", [])[:20]:
                content = (raw.get("content") or "").strip()
                if not content:
                    continue
                details = raw.get("author_details") or {}
                author_name = (
                    (raw.get("author") or "").strip()
                    or (details.get("username") or "").strip()
                    or "TMDB Member"
                )
                raw_rating = details.get("rating")
                rating_val = float(raw_rating) if isinstance(raw_rating, (int, float)) else None

                items.append(
                    MovieReviewPublic(
                        id=f"tmdb-{raw.get('id', len(items))}",
                        source="tmdb",
                        author=author_name,
                        author_user_id=None,
                        avatar_url=_normalize_avatar_url(details.get("avatar_path")),
                        rating=rating_val,
                        rating_scale=10,
                        title=None,
                        content=content,
                        created_at=_parse_iso_dt(raw.get("created_at")),
                        url=raw.get("url"),
                    )
                )
    except Exception:
        return []

    # Prioritize rated, substantive reviews first while preserving recency
    items.sort(
        key=lambda r: (
            1 if r.rating is not None else 0,
            r.rating or 0.0,
            r.created_at.timestamp() if r.created_at else 0.0,
        ),
        reverse=True,
    )
    _TMDB_CACHE[tmdb_id] = (now + _TMDB_CACHE_TTL_SEC, items)
    return items


def _to_sieve_public(row: MovieReview) -> MovieReviewPublic:
    return MovieReviewPublic(
        id=f"sieve-{row.id}",
        source="sieve",
        author=row.user.username if row.user else "Sieve Member",
        author_user_id=row.user_id,
        avatar_url=None,
        rating=row.rating,
        rating_scale=5,
        title=row.title,
        content=row.content,
        created_at=row.updated_at or row.created_at,
        url=None,
    )


async def get_movie_reviews(db: AsyncSession, movie_id: int) -> MovieReviewsResponse:
    movie = await get_movie_by_id(db, movie_id)
    if movie is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {movie_id} not found"
        )

    stmt = (
        select(MovieReview)
        .options(selectinload(MovieReview.user))
        .where(MovieReview.movie_id == movie_id)
        .order_by(MovieReview.updated_at.desc())
    )
    result = await db.execute(stmt)
    local_rows = list(result.scalars().all())
    sieve_items = [_to_sieve_public(r) for r in local_rows]

    settings = get_settings()
    tmdb_items: List[MovieReviewPublic] = []
    if movie.tmdb_id:
        tmdb_items = await _fetch_tmdb_reviews(movie.tmdb_id, settings.tmdb_read_access_token)

    merged = sieve_items + tmdb_items
    return MovieReviewsResponse(
        movie_id=movie_id,
        total_count=len(merged),
        sieve_count=len(sieve_items),
        tmdb_count=len(tmdb_items),
        items=merged,
    )


async def upsert_user_review(
    db: AsyncSession,
    user: User,
    movie_id: int,
    payload: MovieReviewUpsertRequest,
) -> MovieReviewPublic:
    movie = await get_movie_by_id(db, movie_id)
    if movie is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {movie_id} not found"
        )

    stmt = (
        select(MovieReview)
        .options(selectinload(MovieReview.user))
        .where(MovieReview.user_id == user.id, MovieReview.movie_id == movie_id)
    )
    result = await db.execute(stmt)
    row = result.scalar_one_or_none()

    cleaned_title = payload.title.strip() if payload.title and payload.title.strip() else None
    cleaned_content = payload.content.strip()
    if len(cleaned_content) < 4:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Review content must be at least 4 characters.",
        )

    if row is None:
        row = MovieReview(
            user_id=user.id,
            movie_id=movie_id,
            rating=payload.rating,
            title=cleaned_title,
            content=cleaned_content,
        )
        db.add(row)
    else:
        row.rating = payload.rating
        row.title = cleaned_title
        row.content = cleaned_content

    await db.commit()
    await db.refresh(row, attribute_names=["user", "created_at", "updated_at"])

    # Keep the user's explicit rating synced if they attached a star score to their review
    if payload.rating is not None:
        await interaction_repo.upsert_rating(db, user.id, movie_id, payload.rating)

    return _to_sieve_public(row)


async def delete_user_review(db: AsyncSession, user: User, movie_id: int) -> None:
    stmt = select(MovieReview).where(
        MovieReview.user_id == user.id, MovieReview.movie_id == movie_id
    )
    result = await db.execute(stmt)
    row = result.scalar_one_or_none()
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No review found for movie {movie_id}",
        )
    await db.delete(row)
    await db.commit()
