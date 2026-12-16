# Sieve — Phase 03, Part 1: PyTorch BPR-MF Parity (val)

### Axis B/C — Primary Relevance Threshold (Rating >= 4.0) (split=val, K=10, full catalog=3667)
| Model | Ep | Fit (s) | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E04_torch_bpr_d64_wd1e4` | 30 | 79.28s | 0.0557 | 0.0944 | 0.0857 | 0.0424 | 40.55% | 0.6527 | 1314.5 | 0.1148 |
| `E04_torch_bpr_d64_wd1e3` | 30 | 96.89s | 0.0557 | 0.0943 | 0.0857 | 0.0424 | 40.44% | 0.6529 | 1316.4 | 0.1085 |

### Axis B/C — Sensitivity Relevance Threshold (Rating >= 5.0) (split=val, K=10, full catalog=3667)
| Model | Ep | Fit (s) | Prec@10 | Recall@10 | NDCG@10 | MAP@10 | Cov@10 | ILD@10 | ARP | ms/user |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `E04_torch_bpr_d64_wd1e4` | 30 | 79.28s | 0.0369 | 0.1213 | 0.0834 | 0.0481 | 38.97% | 0.6557 | 1288.5 | 0.1148 |
| `E04_torch_bpr_d64_wd1e3` | 30 | 96.89s | 0.0371 | 0.1215 | 0.0836 | 0.0483 | 38.86% | 0.6558 | 1290.5 | 0.1085 |
