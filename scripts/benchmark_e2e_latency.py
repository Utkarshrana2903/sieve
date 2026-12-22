"""Phase 05, Part 5 — Live End-to-End HTTP Latency & Throughput Audit (Milestone M5)."""
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List

import httpx
import numpy as np

BACKEND_URL = "http://127.0.0.1:8000"
ENGINE_URL = "http://127.0.0.1:8001"
WARMUP_CALLS = 10
TIMED_CALLS = 60

REPORTS_DIR = Path("artifacts/reports")
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def bench(name: str, fn: Callable[[], httpx.Response]) -> Dict[str, Any]:
    for _ in range(WARMUP_CALLS):
        resp = fn()
        resp.raise_for_status()

    latencies_ms: List[float] = []
    for _ in range(TIMED_CALLS):
        t0 = time.perf_counter()
        resp = fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        resp.raise_for_status()
        latencies_ms.append(dt_ms)

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "endpoint": name,
        "n_calls": TIMED_CALLS,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(mean_ms, 2),
        "qps": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
    }


def get_auth_token(client: httpx.Client) -> str:
    # Try persisted Sci-Fi demo persona first
    r = client.post(
        f"{BACKEND_URL}/api/v1/auth/login",
        json={"email_or_username": "sim_scifi_arjun", "password": "SieveDemo!2026"},
    )
    if r.status_code == 200:
        return r.json()["access_token"]

    # Otherwise register a disposable benchmark account with 3 ratings
    tag = uuid.uuid4().hex[:8]
    reg = client.post(
        f"{BACKEND_URL}/api/v1/auth/register",
        json={
            "email": f"bench_{tag}@example.com",
            "username": f"bench_{tag}",
            "password": "BenchPassword!2026",
        },
    )
    reg.raise_for_status()
    token = reg.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    for mid in (2571, 109487, 79132):
        client.put(
            f"{BACKEND_URL}/api/v1/ratings",
            json={"movie_id": mid, "rating": 5.0},
            headers=headers,
        )
    return token


def main() -> None:
    with httpx.Client(timeout=15.0) as client:
        eng_health = client.get(f"{ENGINE_URL}/v1/health").json()
        back_health = client.get(f"{BACKEND_URL}/api/v1/health").json()
        token = get_auth_token(client)
        headers = {"Authorization": f"Bearer {token}"}

        # Inspect engine /v1/recommend payload contract cleanly from OpenAPI
        rec_payload: Dict[str, Any] = {
            "user_id": 999999,
            "ratings": [
                {"movie_id": 2571, "rating": 5.0},
                {"movie_id": 109487, "rating": 5.0},
                {"movie_id": 79132, "rating": 5.0},
            ],
            "k": 20,
            "mmr_lambda": 0.75,
        }
        probe = client.post(f"{ENGINE_URL}/v1/recommend", json=rec_payload)
        if probe.status_code == 422:
            rec_payload = {
                "user_ratings": [
                    {"movie_id": 2571, "rating": 5.0},
                    {"movie_id": 109487, "rating": 5.0},
                    {"movie_id": 79132, "rating": 5.0},
                ],
                "k": 20,
                "mmr_lambda": 0.75,
            }

        results = [
            bench(
                "Engine POST /v1/recommend (k=20, MMR 0.75)",
                lambda: client.post(f"{ENGINE_URL}/v1/recommend", json=rec_payload),
            ),
            bench(
                "Engine GET /v1/similar/2571 (384-d BGE HNSW)",
                lambda: client.get(f"{ENGINE_URL}/v1/similar/2571", params={"k": 12}),
            ),
            bench(
                "Backend E2E GET /api/v1/recommendations (Engine + DB Hydrate)",
                lambda: client.get(
                    f"{BACKEND_URL}/api/v1/recommendations",
                    params={"k": 20, "mmr_lambda": 0.75},
                    headers=headers,
                ),
            ),
            bench(
                "Backend GET /api/v1/movies (98.7k Catalog Browse)",
                lambda: client.get(
                    f"{BACKEND_URL}/api/v1/movies",
                    params={"sort": "popular", "page_size": 24},
                ),
            ),
            bench(
                "Backend GET /api/v1/movies/2571 (Movie Detail)",
                lambda: client.get(f"{BACKEND_URL}/api/v1/movies/2571"),
            ),
        ]

    payload = {
        "warmup_calls": WARMUP_CALLS,
        "timed_calls": TIMED_CALLS,
        "engine_health": eng_health,
        "backend_health": back_health,
        "results": results,
    }
    json_path = REPORTS_DIR / "milestone_m5_e2e_latency.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Milestone M5 — Live End-to-End HTTP Latency Audit",
        "",
        f"- **Catalog Size:** `{eng_health.get('n_catalog_movies', 'unknown')}` movies (`mode={eng_health.get('catalog_mode', 'ml32m')}`)",
        f"- **Protocol:** `{WARMUP_CALLS}` warm-up calls + `{TIMED_CALLS}` timed single-request (`batch=1`) HTTP calls per endpoint",
        "",
        "| Endpoint | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | QPS |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['endpoint']} | {r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['p99_ms']:.2f} | {r['mean_ms']:.2f} | {r['qps']:.1f} |"
        )
    md_text = "\n".join(lines) + "\n"
    md_path = REPORTS_DIR / "milestone_m5_e2e_latency.md"
    md_path.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()

