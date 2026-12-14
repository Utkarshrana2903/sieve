# Sieve — Phase 02, Part 3: BPR-MF (test)

### Axis B/C — Primary Relevance Threshold (Rating >= 4.0) (split=test, K=10, full catalog=3667)
| Model | Ep | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | Novelty | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E04a_bpr_mf_d64_reg001` | 30 | 0.0550 | 0.0670 | 0.0751 | 0.0368 | 23.89% | 0.6837 | 9.114 | 1623.7 | 0.1678 |
| `E04b_bpr_mf_d64_reg0002` | 25 | 0.0554 | 0.0664 | 0.0757 | 0.0370 | 24.16% | 0.6890 | 9.010 | 1729.1 | 0.1097 |

### Axis B/C — Sensitivity Relevance Threshold (Rating >= 5.0) (split=test, K=10, full catalog=3667)
| Model | Ep | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | Novelty | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E04a_bpr_mf_d64_reg001` | 30 | 0.0353 | 0.0944 | 0.0697 | 0.0385 | 23.64% | 0.6835 | 9.161 | 1578.8 | 0.1678 |
| `E04b_bpr_mf_d64_reg0002` | 25 | 0.0354 | 0.0937 | 0.0708 | 0.0393 | 23.92% | 0.6894 | 9.060 | 1681.5 | 0.1097 |
