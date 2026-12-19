from typing import List

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models import User
from backend.repositories import interaction_repo as repo
from backend.schemas import (
    OnboardingSubmitRequest,
    OnboardingSubmitResponse,
    RatingPublic,
    RatingUpsertRequest,
)
from backend.security import get_current_user
from backend.services.interaction_service import (
    remove_rating,
    save_rating,
    submit_onboarding_ratings,
)

router = APIRouter(prefix="/ratings", tags=["ratings"])


@router.get("", response_model=List[RatingPublic])
async def get_my_ratings(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> List[RatingPublic]:
    rows = await repo.list_user_ratings(db, current_user.id)
    return [RatingPublic.model_validate(r) for r in rows]


@router.put("", response_model=RatingPublic)
async def upsert_my_rating(
    payload: RatingUpsertRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> RatingPublic:
    return await save_rating(db, current_user, payload)


@router.post("/onboarding", response_model=OnboardingSubmitResponse)
async def submit_onboarding(
    payload: OnboardingSubmitRequest,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> OnboardingSubmitResponse:
    return await submit_onboarding_ratings(db, current_user, payload)


@router.delete("/{movie_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_my_rating(
    movie_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    await remove_rating(db, current_user, movie_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)