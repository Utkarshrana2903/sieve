from typing import Any, Dict, Optional

import httpx

from backend.config import get_settings


class EngineClient:
    """Pooled async HTTP client for the decoupled ML inference engine."""

    _shared_clients: Dict[str, httpx.AsyncClient] = {}

    def __init__(self, base_url: str, transport: Optional[httpx.AsyncBaseTransport] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.transport = transport

    def _get_pooled_client(self) -> httpx.AsyncClient:
        client = self._shared_clients.get(self.base_url)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                base_url=self.base_url,
                timeout=5.0,
                limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
            )
            self._shared_clients[self.base_url] = client
        return client

    async def recommend(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if self.transport is not None:
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=5.0, transport=self.transport
            ) as client:
                resp = await client.post("/v1/recommend", json=payload)
                resp.raise_for_status()
                return resp.json()

        client = self._get_pooled_client()
        resp = await client.post("/v1/recommend", json=payload)
        resp.raise_for_status()
        return resp.json()

    async def similar(self, movie_id: int, k: int = 10) -> Dict[str, Any]:
        if self.transport is not None:
            async with httpx.AsyncClient(
                base_url=self.base_url, timeout=5.0, transport=self.transport
            ) as client:
                resp = await client.get(f"/v1/similar/{movie_id}", params={"k": k})
                resp.raise_for_status()
                return resp.json()

        client = self._get_pooled_client()
        resp = await client.get(f"/v1/similar/{movie_id}", params={"k": k})
        resp.raise_for_status()
        return resp.json()


def get_engine_client() -> EngineClient:
    settings = get_settings()
    return EngineClient(base_url=settings.engine_base_url)
