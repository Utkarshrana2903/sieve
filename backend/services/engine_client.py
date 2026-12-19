from typing import Any, Dict, Optional

import httpx

from backend.config import get_settings


class EngineClient:
    def __init__(self, base_url: str, transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.transport = transport

    def _client(self) -> httpx.AsyncClient:
        kwargs: Dict[str, Any] = {"base_url": self.base_url, "timeout": 5.0}
        if self.transport is not None:
            kwargs["transport"] = self.transport
        return httpx.AsyncClient(**kwargs)

    async def recommend(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        async with self._client() as client:
            resp = await client.post("/v1/recommend", json=payload)
            resp.raise_for_status()
            return resp.json()

    async def similar(self, movie_id: int, k: int = 10) -> Dict[str, Any]:
        async with self._client() as client:
            resp = await client.get(f"/v1/similar/{movie_id}", params={"k": k})
            resp.raise_for_status()
            return resp.json()


def get_engine_client() -> EngineClient:
    settings = get_settings()
    return EngineClient(base_url=settings.engine_base_url)