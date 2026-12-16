# Sieve — Phase 03, Part 5: FAISS Vector Indexing & Latency Benchmark (val)

### Table A — MovieLens 1M FAISS Retrieval Benchmark (|I|=3667, d=64, batch=1, 1000 queries after 100 warm-up)
| Index | Size (MB) | Parity R@100 | Val R@100 | Val NDCG@10 | P50 (ms) | P95 (ms) | P99 (ms) | QPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `IndexFlatIP (Exact)` | 0.90 | 100.00% | 0.4591 | 0.0891 | 0.0936 | 0.1266 | 0.2087 | 10056 |
| `IndexIVFFlat (nlist=64, nprobe=1)` | 0.94 | 29.83% | 0.1228 | 0.0719 | 0.0116 | 0.0184 | 0.0208 | 79051 |
| `IndexIVFFlat (nlist=64, nprobe=4)` | 0.94 | 70.80% | 0.3405 | 0.0866 | 0.0194 | 0.0249 | 0.0322 | 49540 |
| `IndexIVFFlat (nlist=64, nprobe=8)` | 0.94 | 88.62% | 0.4196 | 0.0885 | 0.0245 | 0.0308 | 0.0354 | 39701 |
| `IndexIVFFlat (nlist=64, nprobe=16)` | 0.94 | 98.10% | 0.4532 | 0.0890 | 0.0297 | 0.0348 | 0.0425 | 32966 |
| `IndexHNSWFlat (M=32, efSearch=32)` | 1.84 | 89.13% | 0.4127 | 0.0890 | 0.0505 | 0.0664 | 0.1077 | 18860 |
| `IndexHNSWFlat (M=32, efSearch=64)` | 1.84 | 98.45% | 0.4497 | 0.0890 | 0.0720 | 0.0964 | 0.1210 | 13164 |
| `IndexHNSWFlat (M=32, efSearch=128)` | 1.84 | 99.96% | 0.4580 | 0.0890 | 0.1183 | 0.1577 | 0.2261 | 7993 |

### Table B — 100K-Item Scaling Stress Test (|I|=100,000, d=64, ML-32M Regime, batch=1)
| Index | Size (MB) | Build (ms) | Parity R@100 | P50 (ms) | P95 (ms) | P99 (ms) | QPS | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `IndexFlatIP (Exact, 100K)` | 24.41 | 10.6 | 100.00% | 1.6173 | 2.3224 | 2.7132 | 583 | 1.00x |
| `IndexIVFFlat (nlist=256, nprobe=4)` | 25.24 | 314.7 | 13.89% | 0.0783 | 0.0920 | 0.1601 | 12434 | 20.66x |
| `IndexIVFFlat (nlist=256, nprobe=8)` | 25.24 | 314.7 | 22.34% | 0.1155 | 0.1297 | 0.1479 | 8894 | 14.00x |
| `IndexIVFFlat (nlist=256, nprobe=16)` | 25.24 | 314.7 | 34.58% | 0.1870 | 0.3424 | 0.4108 | 4509 | 8.65x |
| `IndexHNSWFlat (M=32, efSearch=64)` | 50.37 | 9546.8 | 57.79% | 0.4804 | 0.6937 | 0.8572 | 2007 | 3.37x |
| `IndexHNSWFlat (M=32, efSearch=128)` | 50.37 | 9546.8 | 76.81% | 0.8086 | 1.1990 | 1.3702 | 1178 | 2.00x |
