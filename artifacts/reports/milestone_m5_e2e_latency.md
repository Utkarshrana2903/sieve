# Milestone M5 — Live End-to-End HTTP Latency Audit

- **Catalog Size:** `98758` movies (`mode=ml32m`)
- **Protocol:** `10` warm-up calls + `60` timed single-request (`batch=1`) HTTP calls per endpoint

| Endpoint | P50 (ms) | P95 (ms) | P99 (ms) | Mean (ms) | QPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Engine POST /v1/recommend (k=20, MMR 0.75) | 10.04 | 28.91 | 32.70 | 11.45 | 87.4 |
| Engine GET /v1/similar/2571 (384-d BGE HNSW) | 3.85 | 4.90 | 5.19 | 3.99 | 250.9 |
| Backend E2E GET /api/v1/recommendations (Engine + DB Hydrate) | 44.65 | 63.75 | 66.21 | 46.68 | 21.4 |
| Backend GET /api/v1/movies (98.7k Catalog Browse) | 18.20 | 26.42 | 29.33 | 18.15 | 55.1 |
| Backend GET /api/v1/movies/2571 (Movie Detail) | 5.98 | 6.68 | 6.78 | 5.87 | 170.4 |
