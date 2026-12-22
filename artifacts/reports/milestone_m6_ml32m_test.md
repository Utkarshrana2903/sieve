# Milestone M6 — Locked ML-32M Holdout Test Benchmark (98,758-Movie Unified Catalog)

- **Split Fingerprint:** `20741d8394f72ccd` (`test.parquet`, `train U val` seen items masked)
- **Evaluated Users:** `5,000` sampled test users over full `98,758`-movie catalog (`>= 4.0*` relevance)
- **98.7k FAISS HNSW Latency (`batch=1`, `K=200`, `efSearch=64`):** `P50 = 0.2162 ms`, `P95 = 0.2829 ms`, `P99 = 0.4071 ms`, **`4433.8 QPS`** (`52.16 MB`)

## Full-Catalog Holdout Test Leaderboard

| Model | NDCG@10 | Recall@10 | Prec@10 | Recall@50 | Recall@100 | Cov@10 (Unique) | ILD@10 (BGE) | ARP@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| M6a_popularity | 0.0512 | 0.0542 | 0.0328 | 0.1516 | 0.2304 | 0.15% (148) | 0.3929 | 69,392.9 |
| M6b_e06c_hnsw | 0.0888 | 0.0938 | 0.0572 | 0.2891 | 0.4118 | 1.94% (1,913) | 0.3956 | 33,250.7 |
| M6c_e06c_mmr_075 | 0.0891 | 0.0945 | 0.0576 | 0.2891 | 0.4118 | 1.93% (1,904) | 0.3984 | 33,130.8 |

## Zero-Rating Cold-Start Item Retrieval (`item_idx == -1`, Untouched Test)

- **Zero-Rating Test Cohort:** `1,170` users with `2,687` `>= 4.0*` test interactions on completely unrated training movies
- **Popularity Baseline (`M6a`):** `0.0000` Recall@100 (zero-count items cannot be ranked by popularity)
- **`E06c` Inductive Two-Tower (`M6b`):** `Recall@10 = 0.0000`, `Recall@50 = 0.0000`, **`Recall@100 = 0.0000`** (`0` users matched a zero-rating film in Top 100)

_Completed in 15.1s._
