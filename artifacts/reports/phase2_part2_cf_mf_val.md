# Sieve — Phase 02, Part 2: Item-KNN & Biased MF (val)

### Axis A — Explicit Rating Prediction (split=val, n_ratings=97383)
| Model | RMSE | MAE | Best Epoch | Fit (s) |
| :--- | :---: | :---: | :---: | :---: |
| `E03a_item_knn_k50_b25` | 0.9467 | 0.7297 | — | 3.74s |
| `E03b_biased_mf_d64_reg005` | 0.8727 | 0.6853 | 25 | 44.14s |
| `E03c_biased_mf_d64_reg010` | 0.8983 | 0.7071 | 25 | 43.54s |

### Axis B/C — Primary Relevance Threshold (Rating >= 4.0) (split=val, K=10, full catalog=3667)
| Model | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | Novelty | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E03a_item_knn_k50_b25` | 0.0566 | 0.0776 | 0.0800 | 0.0408 | 25.09% | 0.7211 | 9.179 | 1569.4 | 0.1729 |
| `E03b_biased_mf_d64_reg005` | 0.0231 | 0.0258 | 0.0269 | 0.0110 | 7.01% | 0.7915 | 10.804 | 895.1 | 0.0872 |
| `E03c_biased_mf_d64_reg010` | 0.0168 | 0.0184 | 0.0185 | 0.0068 | 2.10% | 0.8279 | 10.850 | 799.1 | 0.0889 |

### Axis B/C — Sensitivity Relevance Threshold (Rating >= 5.0) (split=val, K=10, full catalog=3667)
| Model | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | Novelty | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E03a_item_knn_k50_b25` | 0.0453 | 0.1205 | 0.0896 | 0.0513 | 22.58% | 0.7260 | 9.192 | 1555.1 | 0.1729 |
| `E03b_biased_mf_d64_reg005` | 0.0214 | 0.0473 | 0.0333 | 0.0155 | 6.76% | 0.7904 | 10.835 | 878.4 | 0.0872 |
| `E03c_biased_mf_d64_reg010` | 0.0150 | 0.0331 | 0.0221 | 0.0095 | 2.02% | 0.8271 | 10.870 | 790.6 | 0.0889 |
