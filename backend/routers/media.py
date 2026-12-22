from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from backend.services.media_proxy_service import get_cached_tmdb_media

router = APIRouter(prefix="/media", tags=["media"])


@router.get("/tmdb")
async def proxy_tmdb_media(
    url: str = Query(..., min_length=28, max_length=512),
) -> FileResponse:
    cache_path, media_type = await get_cached_tmdb_media(url)
    return FileResponse(
        path=str(cache_path),
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=604800, immutable"},
    )
