from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models import User
from backend.schemas import RecommendationsResponse
from backend.security import get_current_user
from backend.services.engine_client import EngineClient, get_engine_client
from backend.services.recommendation_service import get_personalized_recommendations

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


@router.get("", response_model=RecommendationsResponse)
async def fetch_recommendations(
    k: int = Query(default=10, ge=1, le=50),
    mmr_lambda: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    exclude_watchlist: bool = Query(default=True),
    mode: Literal["auto", "inductive_a5", "transductive_e06b"] = Query(default="auto"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    engine_client: EngineClient = Depends(get_engine_client),
) -> RecommendationsResponse:
    return await get_personalized_recommendations(
        db=db,
        user=current_user,
        engine_client=engine_client,
        k=k,
        mmr_lambda=mmr_lambda,
        exclude_watchlist=exclude_watchlist,
        mode=mode,
    )