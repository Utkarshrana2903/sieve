from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.models import InteractionEvent, Movie, Rating, User, WatchlistItem


async def get_existing_movie_ids(db: AsyncSession, movie_ids: Sequence[int]) -> set[int]:
    if not movie_ids:
        return set()
    res = await db.execute(select(Movie.id).where(Movie.id.in_(list(set(movie_ids)))))
    return set(res.scalars().all())


# --- Explicit Ratings ---
async def upsert_rating(db: AsyncSession, user_id: int, movie_id: int, rating_val: float) -> Rating:
    res = await db.execute(
        select(Rating)
        .options(selectinload(Rating.movie))
        .where(Rating.user_id == user_id, Rating.movie_id == movie_id)
    )
    existing = res.scalar_one_or_none()
    if existing is not None:
        existing.rating = float(rating_val)
        await db.commit()
        await db.refresh(existing)
        return existing

    obj = Rating(user_id=user_id, movie_id=movie_id, rating=float(rating_val))
    db.add(obj)
    await db.commit()
    res2 = await db.execute(
        select(Rating).options(selectinload(Rating.movie)).where(Rating.id == obj.id)
    )
    return res2.scalar_one()


async def upsert_ratings_batch(
    db: AsyncSession, user_id: int, pairs: Sequence[Tuple[int, float]]
) -> int:
    # Deduplicate by movie_id keeping the last submitted rating
    dedup: Dict[int, float] = {int(mid): float(val) for mid, val in pairs}
    existing_res = await db.execute(
        select(Rating).where(Rating.user_id == user_id, Rating.movie_id.in_(list(dedup.keys())))
    )
    existing_map = {r.movie_id: r for r in existing_res.scalars().all()}

    for mid, val in dedup.items():
        if mid in existing_map:
            existing_map[mid].rating = val
        else:
            db.add(Rating(user_id=user_id, movie_id=mid, rating=val))

    await db.commit()
    return len(dedup)


async def list_user_ratings(db: AsyncSession, user_id: int) -> List[Rating]:
    res = await db.execute(
        select(Rating)
        .options(selectinload(Rating.movie))
        .where(Rating.user_id == user_id)
        .order_by(desc(Rating.updated_at), desc(Rating.id))
    )
    return list(res.scalars().all())


async def delete_rating(db: AsyncSession, user_id: int, movie_id: int) -> bool:
    res = await db.execute(
        select(Rating).where(Rating.user_id == user_id, Rating.movie_id == movie_id)
    )
    obj = res.scalar_one_or_none()
    if obj is None:
        return False
    await db.delete(obj)
    await db.commit()
    return True


async def mark_onboarding_done(db: AsyncSession, user_id: int) -> None:
    res = await db.execute(select(User).where(User.id == user_id))
    user = res.scalar_one_or_none()
    if user is not None and not user.onboarding_done:
        user.onboarding_done = True
        await db.commit()


# --- Watchlist ---
async def upsert_watchlist_item(
    db: AsyncSession, user_id: int, movie_id: int, status_val: str
) -> WatchlistItem:
    res = await db.execute(
        select(WatchlistItem)
        .options(selectinload(WatchlistItem.movie))
        .where(WatchlistItem.user_id == user_id, WatchlistItem.movie_id == movie_id)
    )
    existing = res.scalar_one_or_none()
    if existing is not None:
        existing.status = status_val
        await db.commit()
        await db.refresh(existing)
        return existing

    obj = WatchlistItem(user_id=user_id, movie_id=movie_id, status=status_val)
    db.add(obj)
    await db.commit()
    res2 = await db.execute(
        select(WatchlistItem).options(selectinload(WatchlistItem.movie)).where(WatchlistItem.id == obj.id)
    )
    return res2.scalar_one()


async def list_user_watchlist(
    db: AsyncSession, user_id: int, status_filter: Optional[str] = None
) -> List[WatchlistItem]:
    stmt = (
        select(WatchlistItem)
        .options(selectinload(WatchlistItem.movie))
        .where(WatchlistItem.user_id == user_id)
    )
    if status_filter:
        stmt = stmt.where(WatchlistItem.status == status_filter)
    stmt = stmt.order_by(desc(WatchlistItem.added_at), desc(WatchlistItem.id))
    res = await db.execute(stmt)
    return list(res.scalars().all())


async def delete_watchlist_item(db: AsyncSession, user_id: int, movie_id: int) -> bool:
    res = await db.execute(
        select(WatchlistItem).where(WatchlistItem.user_id == user_id, WatchlistItem.movie_id == movie_id)
    )
    obj = res.scalar_one_or_none()
    if obj is None:
        return False
    await db.delete(obj)
    await db.commit()
    return True


async def count_user_watchlist(db: AsyncSession, user_id: int) -> int:
    res = await db.execute(select(func.count(WatchlistItem.id)).where(WatchlistItem.user_id == user_id))
    return int(res.scalar_one() or 0)


# --- Isolated Implicit Events ---
async def create_interaction_event(
    db: AsyncSession,
    user_id: int,
    movie_id: int,
    event_type: str,
    context_json: Optional[Dict[str, Any]] = None,
) -> InteractionEvent:
    ev = InteractionEvent(
        user_id=user_id,
        movie_id=movie_id,
        event_type=event_type,
        context_json=context_json,
    )
    db.add(ev)
    await db.commit()
    await db.refresh(ev)
    return ev


async def list_user_events(db: AsyncSession, user_id: int, limit: int = 50) -> List[InteractionEvent]:
    res = await db.execute(
        select(InteractionEvent)
        .where(InteractionEvent.user_id == user_id)
        .order_by(desc(InteractionEvent.created_at), desc(InteractionEvent.id))
        .limit(limit)
    )
    return list(res.scalars().all())


async def count_user_events(db: AsyncSession, user_id: int) -> int:
    res = await db.execute(
        select(func.count(InteractionEvent.id)).where(InteractionEvent.user_id == user_id)
    )
    return int(res.scalar_one() or 0)