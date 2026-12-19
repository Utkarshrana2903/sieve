from fastapi import APIRouter

from backend.config import get_settings
from backend.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    settings = get_settings()
    return HealthResponse(status="ok", service="sieve-backend", version=settings.app_version)