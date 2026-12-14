# Sieve — Phase 02, Part 2: Item-KNN & Biased MF (test)

### Axis A — Explicit Rating Prediction (split=test, n_ratings=105068)
| Model | RMSE | MAE | Best Epoch | Fit (s) |
| :--- | :---: | :---: | :---: | :---: |
| `E03a_item_knn_k50_b25` | 0.9889 | 0.7623 | — | 6.51s |
| `E03b_biased_mf_d64_reg005` | 0.8949 | 0.7032 | 25 | 99.82s |
| `E03c_biased_mf_d64_reg010` | 0.9181 | 0.7232 | 25 | 51.49s |

### Axis B/C — Primary Relevance Threshold (Rating >= 4.0) (split=test, K=10, full catalog=3667)
| Model | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | Novelty | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E03a_item_knn_k50_b25` | 0.0543 | 0.0638 | 0.0720 | 0.0349 | 25.74% | 0.7219 | 9.198 | 1552.1 | 0.3321 |
| `E03b_biased_mf_d64_reg005` | 0.0242 | 0.0250 | 0.0281 | 0.0113 | 7.23% | 0.7911 | 10.844 | 878.2 | 0.1691 |
| `E03c_biased_mf_d64_reg010` | 0.0166 | 0.0167 | 0.0180 | 0.0065 | 2.24% | 0.8276 | 10.878 | 787.4 | 0.0905 |

### Axis B/C — Sensitivity Relevance Threshold (Rating >= 5.0) (split=test, K=10, full catalog=3667)
| Model | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | Novelty | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E03a_item_knn_k50_b25` | 0.0420 | 0.1043 | 0.0797 | 0.0439 | 23.62% | 0.7255 | 9.211 | 1539.2 | 0.3321 |
| `E03b_biased_mf_d64_reg005` | 0.0210 | 0.0472 | 0.0340 | 0.0160 | 7.04% | 0.7907 | 10.885 | 858.5 | 0.1691 |
| `E03c_biased_mf_d64_reg010` | 0.0143 | 0.0318 | 0.0213 | 0.0090 | 2.18% | 0.8270 | 10.901 | 778.7 | 0.0905 |
