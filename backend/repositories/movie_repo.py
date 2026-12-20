from collections import Counter
from typing import List, Optional, Sequence, Tuple

from sqlalchemy import asc, desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models import Movie


async def get_movie_by_id(db: AsyncSession, movie_id: int) -> Optional[Movie]:
    res = await db.execute(select(Movie).where(Movie.id == movie_id))
    return res.scalar_one_or_none()


async def search_movies(
    db: AsyncSession,
    q: Optional[str] = None,
    genre: Optional[str] = None,
    source: Optional[str] = None,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    sort: str = "popular",
    page: int = 1,
    page_size: int = 24,
) -> Tuple[List[Movie], int]:
    stmt = select(Movie)
    count_stmt = select(func.count(Movie.id))

    if q and q.strip():
        pattern = f"%{q.strip()}%"
        cond = or_(
            Movie.title.ilike(pattern),
            Movie.director.ilike(pattern),
            Movie.top_cast.ilike(pattern),
            Movie.genres_search.ilike(pattern),
        )
        stmt = stmt.where(cond)
        count_stmt = count_stmt.where(cond)

    if genre and genre.strip():
        g_pattern = f"%|{genre.strip().lower()}|%"
        g_cond = Movie.genres_search.ilike(g_pattern)
        stmt = stmt.where(g_cond)
        count_stmt = count_stmt.where(g_cond)

    if source and source.strip():
        s_cond = Movie.source == source.strip()
        stmt = stmt.where(s_cond)
        count_stmt = count_stmt.where(s_cond)

    if year_min is not None:
        ymin_cond = Movie.release_year >= year_min
        stmt = stmt.where(ymin_cond)
        count_stmt = count_stmt.where(ymin_cond)

    if year_max is not None:
        ymax_cond = Movie.release_year <= year_max
        stmt = stmt.where(ymax_cond)
        count_stmt = count_stmt.where(ymax_cond)

    order_map = {
        "popular": (
            desc(Movie.train_rating_count),
            desc(Movie.tmdb_popularity),
            desc(Movie.avg_rating),
            asc(Movie.id),
        ),
        "trending": (
            desc(Movie.tmdb_popularity),
            desc(Movie.tmdb_vote_count),
            asc(Movie.id),
        ),
        "rating": (
            desc(Movie.avg_rating),
            desc(Movie.train_rating_count),
            asc(Movie.id),
        ),
        "year": (
            desc(Movie.release_year),
            desc(Movie.tmdb_popularity),
            desc(Movie.train_rating_count),
            asc(Movie.id),
        ),
        "title": (asc(Movie.title), asc(Movie.id)),
    }
    order_clauses = order_map.get(sort, order_map["popular"])

    total_res = await db.execute(count_stmt)
    total = int(total_res.scalar_one() or 0)

    offset = (max(page, 1) - 1) * page_size
    stmt = stmt.order_by(*order_clauses).offset(offset).limit(page_size)
    rows_res = await db.execute(stmt)
    return list(rows_res.scalars().all()), total


async def list_genre_counts(db: AsyncSession) -> List[Tuple[str, int]]:
    res = await db.execute(select(Movie.genres))
    counts: Counter[str] = Counter()
    for (g_list,) in res.all():
        if g_list:
            for g in g_list:
                counts[g] += 1
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))


async def get_onboarding_seed_movies(
    db: AsyncSession,
    genres: Optional[Sequence[str]] = None,
    limit: int = 12,
) -> List[Movie]:
    """
    Return recognizable, high-support movies (optionally filtered by preferred genres)
    so new users can rate 8-10 films during onboarding and clear the n=0..5 cold-start zone.
    """
    stmt = select(Movie).where(Movie.item_idx >= 0)
    if genres:
        cleaned = [g.strip().lower() for g in genres if g.strip()]
        if cleaned:
            stmt = stmt.where(or_(*[Movie.genres_search.ilike(f"%|{g}|%") for g in cleaned]))

    stmt = stmt.order_by(desc(Movie.train_rating_count), desc(Movie.avg_rating)).limit(limit)
    res = await db.execute(stmt)
    return list(res.scalars().all())
