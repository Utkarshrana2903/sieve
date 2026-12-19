from typing import List, Optional

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models import User
from backend.repositories import interaction_repo as repo
from backend.schemas import WatchlistItemPublic, WatchlistUpsertRequest
from backend.security import get_current_user
from backend.services.interaction_service import remove_watchlist_item, save_watchlist_item

router = APIRouter(prefix="/watchlist", tags=["watchlist"])


@router.get("", response_model=List[WatchlistItemPublic])
async def get_my_watchlist(
    status_filter: Optional[str] = Query(default=None, alias="status", pattern=r"^(planned|watched)$"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> List[WatchlistItemPublic]:
    rows = await repo.list_user_watchlist(db, current_user.id, status_filter=status_filter)
    return [WatchlistItemPublic.model_validate(r) for r in rows]


@router.put("", response_model=WatchlistItemPublic)
async def upsert_my_watchlist(
    payload: WatchlistUpsertRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> WatchlistItemPublic:
    return await save_watchlist_item(db, current_user, payload)


@router.delete("/{movie_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_my_watchlist_item(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    await remove_watchlist_item(db, current_user, movie_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)