import time
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import get_settings
from backend.repositories.movie_repo import get_movie_by_id
from backend.schemas import MovieWatchProvidersResponse, WatchProviderPublic

# In-memory cache: tmdb_id -> (expires_at_epoch, raw_results_by_region)
_PROVIDER_CACHE: Dict[int, Tuple[float, Dict[str, Any]]] = {}
_PROVIDER_CACHE_TTL_SEC = 6 * 3600.0


def _parse_providers(raw_list: Optional[List[Dict[str, Any]]]) -> List[WatchProviderPublic]:
    if not raw_list:
        return []
    ordered = sorted(raw_list, key=lambda item: item.get("display_priority", 999))
    seen = set()
    parsed: List[WatchProviderPublic] = []
    for entry in ordered:
        pid = entry.get("provider_id")
        name = (entry.get("provider_name") or "").strip()
        if not isinstance(pid, int) or not name or pid in seen:
            continue
        seen.add(pid)
        logo_path = entry.get("logo_path")
        logo_url = f"https://image.tmdb.org/t/p/w92{logo_path}" if logo_path else None
        parsed.append(
            WatchProviderPublic(
                provider_id=pid,
                provider_name=name,
                logo_url=logo_url,
            )
        )
    return parsed


async def _fetch_tmdb_provider_regions(
    tmdb_id: int, token: Optional[str]
) -> Dict[str, Any]:
    if not token:
        return {}

    now = time.monotonic()
    cached = _PROVIDER_CACHE.get(tmdb_id)
    if cached and cached[0] > now:
        return cached[1]

    url = f"https://api.themoviedb.org/3/movie/{tmdb_id}/watch/providers"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            resp = await client.get(url, headers=headers)
            if resp.status_code != 200:
                return {}
            results = resp.json().get("results") or {}
            if not isinstance(results, dict):
                return {}
            _PROVIDER_CACHE[tmdb_id] = (now + _PROVIDER_CACHE_TTL_SEC, results)
            return results
    except Exception:
        return {}


async def get_movie_watch_providers(
    db: AsyncSession, movie_id: int, region: str = "IN"
) -> MovieWatchProvidersResponse:
    movie = await get_movie_by_id(db, movie_id)
    if movie is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {movie_id} not found"
        )

    code = region.upper()
    if not movie.tmdb_id:
        return MovieWatchProvidersResponse(
            movie_id=movie_id, tmdb_id=None, region=code
        )

    settings = get_settings()
    all_regions = await _fetch_tmdb_provider_regions(
        movie.tmdb_id, settings.tmdb_read_access_token
    )
    region_data = all_regions.get(code) or {}

    free_raw = list(region_data.get("free") or []) + list(region_data.get("ads") or [])

    return MovieWatchProvidersResponse(
        movie_id=movie_id,
        tmdb_id=movie.tmdb_id,
        region=code,
        available_regions=sorted(all_regions.keys()),
        link=region_data.get("link"),
        stream=_parse_providers(region_data.get("flatrate")),
        free=_parse_providers(free_raw),
        rent=_parse_providers(region_data.get("rent")),
        buy=_parse_providers(region_data.get("buy")),
    )
