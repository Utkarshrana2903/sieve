from typing import List

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models import User
from backend.repositories import interaction_repo as repo
from backend.schemas import InteractionEventCreate, InteractionEventPublic
from backend.security import get_current_user
from backend.services.interaction_service import record_implicit_event

router = APIRouter(prefix="/events", tags=["events"])


@router.post("", response_model=InteractionEventPublic, status_code=status.HTTP_201_CREATED)
async def log_event(
    payload: InteractionEventCreate,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> InteractionEventPublic:
    return await record_implicit_event(db, current_user, payload)


@router.get("", response_model=List[InteractionEventPublic])
async def get_my_events(
    limit: int = Query(default=50, ge=1, le=200),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> List[InteractionEventPublic]:
    rows = await repo.list_user_events(db, current_user.id, limit=limit)
    return [InteractionEventPublic.model_validate(r) for r in rows]