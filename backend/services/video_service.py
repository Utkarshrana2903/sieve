import logging
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import get_settings
from backend.repositories.movie_repo import get_movie_by_id
from backend.schemas import MovieVideoPublic, MovieVideosResponse

logger = logging.getLogger("sieve.videos")

# In-memory cache: tmdb_id -> (expires_at_epoch, videos)
_VIDEO_CACHE: Dict[int, Tuple[float, List[MovieVideoPublic]]] = {}
_VIDEO_CACHE_TTL_SEC = 6 * 3600.0


def _score_video(v: MovieVideoPublic) -> Tuple[int, int, int, str]:
    type_rank = {"Trailer": 3, "Teaser": 2, "Clip": 1}.get(v.type, 0)
    official_rank = 1 if v.official else 0
    title_bonus = 1 if "official" in v.name.lower() else 0
    return (type_rank, official_rank, title_bonus, v.published_at or "")


async def _fetch_tmdb_videos(
    tmdb_id: int, token: Optional[str]
) -> Tuple[str, List[MovieVideoPublic]]:
    if not token:
        logger.warning("TMDB_READ_ACCESS_TOKEN missing; cannot fetch trailers.")
        return "missing_token", []

    now = time.monotonic()
    cached = _VIDEO_CACHE.get(tmdb_id)
    if cached and cached[0] > now:
        return "ok", cached[1]

    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}/videos"
    headers = {
        "Authorization": f"Bearer {token.strip()}",
        "Accept": "application/json",
    }

    last_exc: Optional[Exception] = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(url, headers=headers, params={"language": "en-US"})
                if resp.status_code == 401:
                    return "invalid_token", []
                if resp.status_code != 200:
                    return "upstream_error", []
                raw_results: List[Dict[str, Any]] = resp.json().get("results") or []
                items: List[MovieVideoPublic] = []
                for raw in raw_results:
                    site = (raw.get("site") or "").strip()
                    key = (raw.get("key") or "").strip()
                    vtype = (raw.get("type") or "").strip()
                    if site != "YouTube" or not key:
                        continue
                    if vtype not in ("Trailer", "Teaser", "Clip", "Featurette"):
                        continue
                    items.append(
                        MovieVideoPublic(
                            id=str(raw.get("id") or key),
                            key=key,
                            name=(raw.get("name") or vtype).strip(),
                            site=site,
                            type=vtype,
                            official=bool(raw.get("official")),
                            published_at=raw.get("published_at"),
                        )
                    )
                items.sort(key=_score_video, reverse=True)
                _VIDEO_CACHE[tmdb_id] = (now + _VIDEO_CACHE_TTL_SEC, items)
                return "ok", items
        except Exception as exc:
            last_exc = exc
            if attempt == 0:
                continue

    logger.warning("TMDB videos network error for tmdb_id=%s: %s", tmdb_id, last_exc)
    return "network_error", []


async def get_movie_videos(db: AsyncSession, movie_id: int) -> MovieVideosResponse:
    movie = await get_movie_by_id(db, movie_id)
    if movie is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {movie_id} not found"
        )

    if not movie.tmdb_id:
        return MovieVideosResponse(movie_id=movie_id, status="no_tmdb_id", tmdb_id=None)

    settings = get_settings()
    fetch_status, items = await _fetch_tmdb_videos(
        movie.tmdb_id, settings.tmdb_read_access_token
    )
    if fetch_status != "ok":
        return MovieVideosResponse(
            movie_id=movie_id, status=fetch_status, tmdb_id=movie.tmdb_id
        )

    primary = next(
        (v for v in items if v.type in ("Trailer", "Teaser")),
        items[0] if items else None,
    )
    return MovieVideosResponse(
        movie_id=movie_id,
        status="ok",
        tmdb_id=movie.tmdb_id,
        primary_trailer=primary,
        items=items[:8],
    )
