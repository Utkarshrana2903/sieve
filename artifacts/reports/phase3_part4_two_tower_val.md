# Sieve — Phase 03, Part 4: Two-Tower Retrieval (val)

### Stage-1 Retrieval & Top-10 Ranking — Primary Relevance (Rating >= 4.0) (split=val, full catalog=3667)
| Model | Ep | Fit (s) | R@10 | NDCG@10 | R@50 | R@100 | Cov@10 | ILD@10 | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E06a_two_tower_infonce_d64` | 40 | 177.43s | 0.0461 | 0.0339 | 0.1608 | 0.2559 | 98.94% | 0.5402 | 256.3 | 0.0638 |
| `E06b_two_tower_logq_d64` | 30 | 185.45s | 0.1004 | 0.0891 | 0.3091 | 0.4591 | 32.07% | 0.6489 | 1266.3 | 0.0701 |

### Stage-1 Retrieval & Top-10 Ranking — Sensitivity (Rating >= 5.0) (split=val, full catalog=3667)
| Model | Ep | Fit (s) | R@10 | NDCG@10 | R@50 | R@100 | Cov@10 | ILD@10 | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E06a_two_tower_infonce_d64` | 40 | 177.43s | 0.0445 | 0.0260 | 0.1522 | 0.2436 | 98.45% | 0.5455 | 242.6 | 0.0638 |
| `E06b_two_tower_logq_d64` | 30 | 185.45s | 0.1315 | 0.0873 | 0.3711 | 0.5349 | 30.60% | 0.6539 | 1248.7 | 0.0701 |
