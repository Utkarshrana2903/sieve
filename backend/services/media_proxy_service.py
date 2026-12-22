import mimetypes
import re
import uuid
from pathlib import Path
from typing import Tuple
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException, status

from backend.config import ROOT_DIR

_MEDIA_CACHE_DIR = (ROOT_DIR / "artifacts" / "media_cache").resolve()
_MEDIA_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_ALLOWED_TMDB_PATH = re.compile(
    r"^/t/p/(w92|w154|w185|w300|w342|w500|w780|w1280|original)/([A-Za-z0-9_.-]+\.(?:jpg|jpeg|png|webp))$"
)

_EXT_TO_MEDIA = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def validate_tmdb_media_url(raw_url: str) -> Tuple[str, Path, str]:
    """Strict allowlist against SSRF: accepts only https://image.tmdb.org/t/p/<size>/<file>."""
    parsed = urlparse(raw_url.strip())
    if parsed.scheme != "https" or parsed.netloc.lower() != "image.tmdb.org":
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only https://image.tmdb.org media URLs are permitted.",
        )

    match = _ALLOWED_TMDB_PATH.match(parsed.path)
    if not match:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported TMDB media path format.",
        )

    size, filename = match.group(1), match.group(2)
    cache_path = (_MEDIA_CACHE_DIR / f"{size}_{filename}").resolve()
    if cache_path.parent != _MEDIA_CACHE_DIR:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid cache path.",
        )

    ext = Path(filename).suffix.lower()
    content_type = _EXT_TO_MEDIA.get(ext) or mimetypes.guess_type(filename)[0] or "image/jpeg"
    clean_url = f"https://image.tmdb.org{parsed.path}"
    return clean_url, cache_path, content_type


async def get_cached_tmdb_media(raw_url: str) -> Tuple[Path, str]:
    clean_url, cache_path, content_type = validate_tmdb_media_url(raw_url)
    if cache_path.exists() and cache_path.stat().st_size > 0:
        return cache_path, content_type

    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            resp = await client.get(clean_url)
            if resp.status_code != 200:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail="Upstream TMDB image unavailable.",
                )
            ct = resp.headers.get("content-type", "").lower()
            if not ct.startswith("image/"):
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Upstream response was not an image.",
                )
            tmp_path = _MEDIA_CACHE_DIR / f".{uuid.uuid4().hex}.tmp"
            tmp_path.write_bytes(resp.content)
            tmp_path.replace(cache_path)
            return cache_path, ct.split(";")[0].strip()
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Could not fetch TMDB image: {type(exc).__name__}",
        )
