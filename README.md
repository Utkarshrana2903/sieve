<p align="center">
  <img src="assets/banner.png" alt="Sieve — Adaptive Hybrid Neural Movie Discovery System" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/PyTorch-Next%20(Phase%2003)-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Tracking-MLflow%20(SQLite)-0194E2?style=flat-square&logo=mlflow&logoColor=white" alt="MLflow" />
  <img src="https://img.shields.io/badge/Tests-10%2F10%20Passing-2EA043?style=flat-square&logo=pytest&logoColor=white" alt="Pytest" />
  <img src="https://img.shields.io/badge/Milestone-M2%20Complete-0D9488?style=flat-square" alt="Milestone M2" />
</p>

**Sieve** is a research-oriented, full-stack movie recommendation and discovery system. It is named after a multi-stage physical sieve that separates signal from bulk noise through progressively finer meshes—mirroring its two-stage retrieval and ranking pipeline: coarse neural candidate retrieval (**Two-Tower + FAISS**) narrowing thousands of films into top-$K$ candidates, followed by an **adaptive hybrid ranker** and **diversity-aware reranker** that suppress popularity bias and filter bubbles.

> **Project Status:** **Phase 02 (Classical Baselines — Milestone M2)** is complete and verified (`10/10` passing tests, locked holdout benchmark on `test.parquet`). Every dataset statistic, split artifact, and evaluation metric below is reproducible from code in this repository.

---

## Table of Contents

1. [Research Question & Core Contribution](#1-research-question--core-contribution)
2. [System Architecture](#2-system-architecture)
3. [Phase 01 — MovieLens 1M Empirical Audit](#3-phase-01--movielens-1m-empirical-audit)
4. [Experimental Methodology & Zero-Leakage Protocol](#4-experimental-methodology--zero-leakage-protocol)
5. [4-Axis Evaluation Framework](#5-4-axis-evaluation-framework)
6. [Phase 02 — Milestone M2 Locked Holdout Test Leaderboard](#6-phase-02--milestone-m2-locked-holdout-test-leaderboard)
7. [Experiment Matrix & Controlled Ablations](#7-experiment-matrix--controlled-ablations)
8. [Repository Structure](#8-repository-structure)
9. [Quickstart & Reproducibility](#9-quickstart--reproducibility)
10. [Phase-by-Phase Development Roadmap](#10-phase-by-phase-development-roadmap)

---

## 1. Research Question & Core Contribution

> **Central Research Question:** _Can an adaptive hybrid neural recommendation system improve personalized Top-$N$ ranking for users with sparse interaction histories while preserving catalog coverage and list diversity?_

Collaborative filtering excels when users have dense rating histories, but degrades sharply under user/item cold-start and amplifies popularity bias. Pure content-based models solve cold-start, yet lack crowd quality signals. Sieve investigates combining both through history-dependent weighting:

$$S(u, i) = \alpha_u \, S_{\text{CF}}(u, i) + (1 - \alpha_u) \, S_{\text{Content}}(u, i)$$

Rather than treating a hand-crafted weighting formula as a standalone novelty, Sieve's Phase 04 contribution is a **controlled empirical comparison** across three progressively richer blending regimes (evaluated on identical full-catalog candidate pools and user-activity slices):

1. **Fixed Global Hybrid Baseline:** Constant global $\alpha$ shared across all users.
2. **Heuristic Adaptive Baseline:** Interaction-count saturation curve $\alpha_u = \frac{n_u}{n_u + c}$ (where $c$ is the 50/50 transition point tuned strictly on Validation).
3. **Learned Neural Gating Network:** A lightweight gating layer conditioned on multiple user-history quality signals (interaction count, rating variance, and item-popularity profile) trained end-to-end.

Supporting investigations include **content-aware user profiles** and **diversity-aware reranking** ($\lambda \cdot \text{Relevance} + (1 - \lambda) \cdot \text{Diversity}$), with both positive and negative results preserved.

---

## 2. System Architecture

Sieve is structured as **three decoupled products** so offline research models can iterate independently of online serving and application logic:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  1. SIEVE RESEARCH LAB (Offline Training & Controlled Experiments)           │
│  MovieLens 1M (Dev) -> MovieLens 32M (Final) + TMDB Metadata                 │
│   └── Per-User Temporal Split -> Baselines (E01-E04) -> Neural (E05-E08)     │
│   └── 4-Axis Eval Harness + MLflow (SQLite) + Reproducible Artifacts         │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     │ Versioned Checkpoints & FAISS Index
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  2. SIEVE RECOMMENDATION ENGINE (Standalone Inference Service — Phase 05)    │
│  Stage 1 (Coarse Sieve): Two-Tower User/Item Embeddings + FAISS Top-K        │
│  Stage 2 (Fine Sieve):   Adaptive Hybrid Ranker + Diversity Reranker         │
│  Fallback:               Content/Popularity Cold-Start Routing               │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     │ Internal REST API
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  3. SIEVE PLATFORM (Full-Stack Application — Phase 05)                       │
│  Backend:  FastAPI + PostgreSQL + SQLAlchemy (Auth, Ratings, Watchlist)      │
│  Frontend: React + TypeScript + Tailwind (Discovery, Taste Profile, Explain) │
└──────────────────────────────────────────────────────────────────────────────┘
```

**Design Guardrails:**

- **Demographic-Free Core:** MovieLens 1M includes user demographics (`users.dat`), whereas MovieLens 32M omits them. Sieve intentionally ignores `users.dat` so every architecture transfers cleanly from 1M to 32M.
- **Explicit vs. Implicit Separation:** Explicit star ratings (RMSE/MAE) are kept strictly distinct from binarized Top-$N$ relevance targets and implicit platform events (clicks $\neq$ watched/liked; unrated $\neq$ negative).

---

## 3. Phase 01 — MovieLens 1M Empirical Audit

Generated directly from raw GroupLens data via `scripts/download_ml1m.py` and `research/eda_movielens1m.py` (saved in [`artifacts/reports/week2_eda_summary.json`](artifacts/reports/week2_eda_summary.json)).

![MovieLens 1M Empirical Exploration](artifacts/reports/week2_eda.png)

| Audit Metric                            |              Verified Value (ML-1M)              | Engineering Implication for Sieve                                            |
| :-------------------------------------- | :----------------------------------------------: | :--------------------------------------------------------------------------- |
| **Total Observed Ratings**              |                   `1,000,209`                    | Fast iteration dev set prior to ML-32M scale-up                              |
| **Unique Users**                        |                     `6,040`                      | All users have $\ge 20$ ratings (enables per-user 80/10/10 split)            |
| **Active / Catalog Movies**             |                `3,706` / `3,883`                 | **`177` zero-rating cold-start movies** require content features             |
| **Matrix Density / Sparsity**           |             `4.468%` / **`95.532%`**             | Sparse user rows require content assistance & negative sampling              |
| **Timestamp Span**                      |           `2000-04-25` → `2003-02-28`            | ~2.8-year chronological axis for leak-free temporal splitting                |
| **Head Concentration (Top 5%)**         |             `28.28%` (`185` movies)              | Strong heavy-tailed skew; popularity baselines are non-trivial               |
| **Tail Share (Bottom 50%)**             |             `7.63%` (`1,853` movies)             | Motivates Catalog Coverage, Novelty, and Diversity tracking                  |
| **Rating Mean / $\ge 4\bigstar$ Share** |               `3.582★` / `57.52%`                | $3\bigstar$ is below average; $4\bigstar$ and $5\bigstar$ sensitivity tested |
| **User Activity Quantiles**             | `min 20 · p25 44 · med 96 · p75 208 · max 2,314` | Wide activity spread enables stratified cold- vs. dense-user eval            |

---

## 4. Experimental Methodology & Zero-Leakage Protocol

Executed via `python -m ml.preprocessing.split_ml1m` using [`ml/config/base_ml1m.yaml`](ml/config/base_ml1m.yaml) and tracked via SHA-256 fingerprint in [`data/processed/ml-1m/split_manifest.json`](data/processed/ml-1m/split_manifest.json).

### Verified Split Manifest (`split_hash: 70774e47be7e768e`)

| Partition                 | Interactions | Unique Users | Unique Train-Mapped Items | Unseen-Item Interactions | Users w/ $\ge 4\bigstar$ Positives |
| :------------------------ | :----------: | :----------: | :-----------------------: | :----------------------: | :--------------------------------: |
| **Train (Earliest 80%)**  |  `797,758`   |   `6,040`    |          `3,667`          |           `0`            |                 —                  |
| **Validation (Next 10%)** |   `97,383`   |   `6,040`    |             —             |           `17`           |              `5,752`               |
| **Test (Latest 10%)**     |  `105,068`   |   `6,040`    |             —             |           `37`           |              `5,846`               |

- **Train Global Mean Rating:** `3.6171★`
- **Per-User Chronological Scope:** Each user's history is sorted by `(timestamp, movie_id)` and sliced 80/10/10. This evaluates **personalized future preference per user** with zero within-user future leakage (`max(train.ts) <= min(val.ts) <= max(val.ts) <= min(test.ts)`). Because per-user splits do not enforce a single global wall-clock cutoff across different users, cross-user temporal leakage is explicitly acknowledged and tracked for global-cutoff sanity checks on final benchmarks.
- **Fit Strictly on Train:** All integer ID maps (`user2idx`, `item2idx`), popularity tables, TF-IDF vocabularies, and global means are fit solely on `train.parquet`. Seen items (`train` for `val`; `train ∪ val` for `test`) are masked (`-inf`) during ranking evaluation.
- **Full-Catalog Ranking (No 99-Negative Shortcuts):** Every model scores the full unseen catalog for each evaluated user—guaranteeing identical candidate pools across `E01`–`E09`.
- **Relevance Threshold Sensitivity:** Top-$N$ ranking uses $\text{rating} \ge 4.0$ as the primary convention and runs parallel sensitivity checks at $\text{rating} \ge 5.0$ to verify that model conclusions do not depend on a single cutoff.

---

## 5. 4-Axis Evaluation Framework

Implemented in [`ml/evaluation/metrics.py`](ml/evaluation/metrics.py) and logged uniformly to local SQLite MLflow (`ml/experiments/tracker.py`):

| Evaluation Axis           | Metrics                                                  | Definition / Purpose                                                                                                                                                                             |
| :------------------------ | :------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **A. Prediction Quality** | `RMSE`, `MAE`                                            | Explicit 1–5★ rating regression accuracy (kept separate from ranking)                                                                                                                            |
| **B. Ranking Quality**    | `Precision@10`, `Recall@10`, `NDCG@10`, `MAP@10`         | Full-catalog Top-10 relevance and position-weighted ordering                                                                                                                                     |
| **C. Beyond-Relevance**   | `Coverage@10`, `ILD@10`, `Novelty@10`, `ARP@10`          | Catalog reach, pairwise cosine dissimilarity, Shannon self-information $-\log_2 p(i)$ where $p(i) = \frac{\text{count}_{\text{train}}(i)}{\text{total train interactions}}$, and popularity bias |
| **D. Engineering Cost**   | `P50/P95 Latency`, `Throughput`, `RAM/VRAM`, `Size (MB)` | Candidate retrieval vs. end-to-end serving cost trade-offs                                                                                                                                       |

---

## 6. Phase 02 — Milestone M2 Locked Holdout Test Leaderboard

All hyperparameters and model selections were tuned strictly on Validation (`split = val`) before running **one single locked evaluation** on untouched `test.parquet` (`105,068` explicit ratings, `5,846` users with $\ge 4\bigstar$ positives, full catalog = `3,667`, `split_hash = 70774e47be7e768e`). Full reports are saved in `artifacts/reports/phase2_part*_test.{json,md}`.

### Primary Relevance ($\ge 4.0\bigstar$) & Axis A Explicit Prediction (`split = test`)

| Model (Locked Config)                     |     RMSE / MAE      | Recall@10  |  Prec@10   |  NDCG@10   |   MAP@10   |   Cov@10   | ILD@10 |  Novelty   |    ARP    |  ms/user  |
| :---------------------------------------- | :-----------------: | :--------: | :--------: | :--------: | :--------: | :--------: | :----: | :--------: | :-------: | :-------: |
| `E01a` Popularity (Count)                 |          —          |   0.0469   |   0.0447   |   0.0569   |   0.0262   |   4.01%    | 0.6644 |   8.464    |  2,290.3  |   0.015   |
| `E01b` Popularity (Bayes $m=50$)          |          —          |   0.0242   |   0.0247   |   0.0302   |   0.0128   |   2.51%    | 0.8558 |   9.549    |  1,269.7  |   0.015   |
| `E02b` TF-IDF (Centered)                  |          —          |   0.0101   |   0.0076   |   0.0104   |   0.0043   | **66.38%** | 0.1562 | **13.247** | **230.7** |   0.374   |
| `E03b` Biased MF ($d=64, \lambda=0.05$)   | **0.8949 / 0.7032** |   0.0250   |   0.0242   |   0.0281   |   0.0113   |   7.23%    | 0.7911 |   10.844   |   878.2   |   0.169   |
| `E03a` Item-KNN ($K=50, \beta=25$)        |   0.9889 / 0.7623   |   0.0638   |   0.0543   |   0.0720   |   0.0349   |   25.74%   | 0.7219 |   9.198    |  1,552.1  |   0.332   |
| `E04a` BPR-MF ($d=64, \lambda=0.01$)      |          —          | **0.0670** |   0.0550   |   0.0751   |   0.0368   |   23.89%   | 0.6837 |   9.114    |  1,623.7  |   0.168   |
| **`E04b` BPR-MF ($d=64, \lambda=0.002$)** |          —          |   0.0664   | **0.0554** | **0.0757** | **0.0370** |   24.16%   | 0.6890 |   9.010    |  1,729.1  | **0.110** |

### Key Milestone M2 Findings

- **Temporal Stability (`E04b` BPR-MF Overtakes `E03a` Item-KNN on Test):** Item-KNN led slightly on Validation (`0.0800` vs. `0.0772` NDCG@10) but dropped `-10.0%` on the chronologically later Test split (`0.0720`), whereas **`E04b` BPR-MF** held nearly steady (`-1.9%` to **`0.0757` NDCG@10**, `+33.0%` over the Popularity floor) while running **3× faster** (`0.110 ms` vs. `0.332 ms/user`) and scaling linearly to MovieLens 32M.
- **Explicit-vs.-Ranking Gap (`+169.4%` Lift from Loss Alone):** Using the exact same 64-dim latent factorization, `E03b` Biased MF wins Axis A star prediction (`0.8949` RMSE / `0.7032` MAE) yet collapses to `0.0281` NDCG@10 on full-catalog ranking; switching to pairwise BPR loss (`E04b`) lifts Top-10 NDCG by **`+169.4%`**.
- **Strict $\ge 5.0\bigstar$ Sensitivity Nuance:** Raising the relevance cutoff strictly to 5★ favorites puts `E03a` Item-KNN (`0.0797` NDCG@10, `0.1043` Recall@10) slightly ahead of `E04b` BPR-MF (`0.0708` NDCG@10, `0.0937` Recall@10) because Item-KNN weights user history by positive rating magnitude ($r_{uj} - \mu_u$), whereas binary BPR treats 4★ and 5★ identically.
- **Content Filter Bubble & Cold-Start (`FR-08`):** `E02b` TF-IDF expands catalog coverage `16.5×` (`66.38%`) and cleanly retrieves similar films for zero-rating cold-start catalog titles (e.g., _Guardian Angel (1994)_, `item_idx = -1`), but collapses `ILD@10` to `0.1562`—providing quantitative evidence for Phase 04's adaptive hybrid + diversity reranker.

---

## 7. Experiment Matrix & Controlled Ablations

### Core Experiments (`E00`–`E09`)

|   ID    | Model / Architecture                                  | Learning Objective                          | Primary Focus                         |       Status        |
| :-----: | :---------------------------------------------------- | :------------------------------------------ | :------------------------------------ | :-----------------: |
| **E00** | Infrastructure & Leakage Verification                 | Temporal split + 4-axis harness + MLflow    | Zero-leakage proof (`10/10` tests)    |      **Done**       |
| **E01** | Popularity Baseline (Count + Bayesian Mean)           | Global training statistics                  | Non-personalized floor & bias ceiling |      **Done**       |
| **E02** | Content-Based TF-IDF + Cosine                         | Metadata vectors + user centroid            | Item cold-start & Similar Movies      |      **Done**       |
| **E03** | Item-KNN & Biased Matrix Factorization (FunkSVD)      | Adjusted cosine + explicit MSE with L2      | Latent factors (`RMSE`, `MAE`) & CF   |      **Done**       |
| **E04** | BPR-MF (Pairwise Ranking)                             | Implicit pairwise BPR loss + neg sampling   | Scalable Top-$N$ bar (`0.0757` NDCG)  |      **Done**       |
| **E05** | Neural Collaborative Filtering (GMF + MLP + NeuMF)    | Nonlinear user-item interactions            | Deep CF vs. BPR-MF                    | **Next (Phase 03)** |
| **E06** | Two-Tower Neural Retrieval + FAISS                    | Contrastive / sampled-softmax embeddings    | `Recall@K` & retrieval latency        | Planned (Phase 03)  |
| **E07** | Adaptive Hybrid Model (Fixed vs. Heuristic vs. Gated) | History-aware CF + Content fusion           | Sparse-user ranking lift              | Planned (Phase 04)  |
| **E08** | Diversity-Aware Reranker                              | Relevance + ILD trade-off optimization      | Pareto relevance vs. diversity        | Planned (Phase 04)  |
| **E09** | Controlled Ablations (`A1`–`A5`)                      | Component removal across user-activity bins | Attribution & negative results        | Planned (Phase 04)  |

### Planned Ablation Suite (`A1`–`A5`)

`A1` Remove movie content features · `A2` Remove collaborative signals · `A3` Replace adaptive weighting with fixed global $\alpha$ · `A4` Remove diversity-aware reranking · `A5` Remove multi-signal user-history quality features.

---

## 8. Repository Structure

```text
sieve/
├── assets/
│   └── banner.png                            # Repository header banner
├── artifacts/
│   ├── checkpoints/                          # Saved PyTorch weights (gitignored)
│   ├── embeddings/                           # Saved movie vectors & FAISS indexes (gitignored)
│   └── reports/
│       ├── week2_eda.png                     # 4-panel MovieLens 1M empirical audit chart
│       ├── week2_eda_summary.json            # Reproducible dataset audit JSON
│       ├── phase2_part1_baselines_val.{json,md}
│       ├── phase2_part1_baselines_test.{json,md}
│       ├── phase2_part2_cf_mf_val.{json,md}
│       ├── phase2_part2_cf_mf_test.{json,md}
│       ├── phase2_part3_bpr_val.{json,md}
│       └── phase2_part3_bpr_test.{json,md}
├── data/
│   ├── raw/                                  # Raw MovieLens .dat files (gitignored)
│   └── processed/ml-1m/
│       └── split_manifest.json               # Tracked SHA-256 split metadata (Parquet gitignored)
├── ml/
│   ├── config/
│   │   └── base_ml1m.yaml                    # Unified split, seed, and evaluation config
│   ├── evaluation/
│   │   └── metrics.py                        # 4-axis evaluation harness (A, B, C)
│   ├── experiments/
│   │   ├── tracker.py                        # Local SQLite MLflow logging wrapper
│   │   ├── run_phase2_part1_baselines.py     # E01 (Popularity) & E02 (TF-IDF) runner
│   │   ├── run_phase2_part2_cf_mf.py         # E03a (Item-KNN) & E03b/c (Biased MF) runner
│   │   └── run_phase2_part3_bpr.py           # E04a/b (BPR-MF) runner
│   ├── models/
│   │   └── baselines/
│   │       ├── popularity.py                 # E01: Count & Bayesian-damped mean
│   │       ├── tfidf_content.py              # E02: L2 TF-IDF & FR-08 cold-start similarity
│   │       ├── item_knn.py                   # E03a: Adjusted Cosine + shrinkage Item-KNN
│   │       ├── biased_mf.py                  # E03b/c: FunkSVD with L2 & val early stopping
│   │       └── bpr_mf.py                     # E04: Pairwise BPR-Opt with uniform neg sampling
│   └── preprocessing/
│       └── split_ml1m.py                     # Leak-free per-user temporal split pipeline
├── research/
│   └── eda_movielens1m.py                    # MovieLens 1M empirical audit script
├── scripts/
│   └── download_ml1m.py                      # Official GroupLens ML-1M downloader
├── tests/
│   ├── test_week3_infra.py                   # Leakage, metric math, and MLflow smoke tests
│   ├── test_phase2_part1_baselines.py        # Popularity damping & TF-IDF cold-start tests
│   ├── test_phase2_part2_cf_mf.py            # Item-KNN shrinkage & Biased MF convergence tests
│   └── test_phase2_part3_bpr.py              # BPR negative-sampling & ranking tests
├── requirements.txt
└── README.md
```

---

## 9. Quickstart & Reproducibility

### 1. Clone & Install Dependencies

```bash
git clone [https://github.com/Utkarshrana2903/sieve.git](https://github.com/Utkarshrana2903/sieve.git)
cd sieve

python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### 2. Reproduce Phase 01 (Download, Audit, Temporal Split & Verification)

```bash
# Download official MovieLens 1M dataset into data/raw/ml-1m/
python scripts/download_ml1m.py

# Generate empirical audit JSON & 4-panel EDA plot in artifacts/reports/
python research/eda_movielens1m.py

# Build leak-free 80/10/10 temporal splits & SHA-256 manifest
python -m ml.preprocessing.split_ml1m

# Run full automated verification suite (10/10 passing)
pytest -v
```

### 3. Reproduce Phase 02 Benchmarks (Milestone M2)

```bash
# Swap --split test for --split val to reproduce validation tuning runs
python -m ml.experiments.run_phase2_part1_baselines --split test
python -m ml.experiments.run_phase2_part2_cf_mf --split test
python -m ml.experiments.run_phase2_part3_bpr --split test
```

### 4. Inspect Experiment Runs in MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

---

## 10. Phase-by-Phase Development Roadmap

| Phase        | Parts | Focus                                                                                    | Milestone Gate                         |    Status    |
| :----------- | :---: | :--------------------------------------------------------------------------------------- | :------------------------------------- | :----------: |
| **Phase 01** |  1–3  | RecSys Fundamentals, ML-1M Audit, Temporal Split, Eval Harness, MLflow                   | **M1:** Reproducible pipeline & tests  | **Complete** |
| **Phase 02** |  1–3  | Popularity (`E01`), TF-IDF (`E02`), Item-KNN & Biased MF (`E03`), BPR-MF (`E04`)         | **M2:** Classical baseline report      | **Complete** |
| **Phase 03** |  1–5  | PyTorch RecSys Foundations, NCF (`E05`), Two-Tower (`E06`), FAISS Retrieval              | **M3:** Neural & retrieval benchmarks  |   Up Next    |
| **Phase 04** |  1–4  | Content-Aware Profiles, Adaptive Weighting (`E07`), Diversity (`E08`), Ablations (`E09`) | **M4:** Research findings & ablations  |   Upcoming   |
| **Phase 05** |  1–5  | FastAPI + PostgreSQL Backend, Standalone Inference Service, React/TS Frontend            | **M5:** Integrated full-stack platform |   Upcoming   |
| **Phase 06** |  1–4  | MovieLens 32M Scale-Up, Extension (LightGCN / SASRec), Profiling, Final Report           | **M6:** Final benchmark & deployment   |   Upcoming   |
