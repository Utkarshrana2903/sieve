from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.models import User
from backend.schemas import TasteProfileSummary
from backend.security import get_current_user
from backend.services.interaction_service import build_taste_profile

router = APIRouter(prefix="/profile", tags=["profile"])


@router.get("/taste", response_model=TasteProfileSummary)
async def get_my_taste_profile(
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TasteProfileSummary:
    return await build_taste_profile(db, current_user)