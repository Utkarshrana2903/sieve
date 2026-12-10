<p align="center">
  <img src="assets/banner.png" alt="Sieve — Adaptive Hybrid Neural Movie Discovery System" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/PyTorch-Planned%20(Phase%2003)-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Tracking-MLflow%20(SQLite)-0194E2?style=flat-square&logo=mlflow&logoColor=white" alt="MLflow" />
  <img src="https://img.shields.io/badge/Tests-4%2F4%20Passing-2EA043?style=flat-square&logo=pytest&logoColor=white" alt="Pytest" />
  <img src="https://img.shields.io/badge/Milestone-M1%20Complete-0D9488?style=flat-square" alt="Milestone M1" />
</p>

**Sieve** is a research-oriented, full-stack movie recommendation and discovery system. It is named after a multi-stage physical sieve that separates signal from bulk noise through progressively finer meshes—mirroring its two-stage retrieval and ranking pipeline: coarse neural candidate retrieval (**Two-Tower + FAISS**) narrowing thousands of films into top-$K$ candidates, followed by an **adaptive hybrid ranker** and **diversity-aware reranker** that suppress popularity bias and filter bubbles.

> **Project Status:** **Phase 01 (Research Foundations — Milestone M1)** is complete and verified. Every dataset statistic, split artifact, and evaluation metric below is reproducible from code in this repository.

---

## Table of Contents

1. [Research Question & Core Contribution](#1-research-question--core-contribution)
2. [System Architecture](#2-system-architecture)
3. [Phase 01 — MovieLens 1M Empirical Audit](#3-phase-01--movielens-1m-empirical-audit)
4. [Experimental Methodology & Zero-Leakage Protocol](#4-experimental-methodology--zero-leakage-protocol)
5. [4-Axis Evaluation Framework](#5-4-axis-evaluation-framework)
6. [Experiment Matrix & Controlled Ablations](#6-experiment-matrix--controlled-ablations)
7. [Repository Structure](#7-repository-structure)
8. [Quickstart & Reproducibility](#8-quickstart--reproducibility)
9. [24-Week Development Roadmap](#9-24-week-development-roadmap)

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
- **Fit Strictly on Train:** All integer ID maps (`user2idx`, `item2idx`), popularity tables, TF-IDF vocabularies, and global means are fit solely on `train.parquet`. Seen training items are masked (`-inf`) during ranking evaluation.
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

## 6. Experiment Matrix & Controlled Ablations

### Core Experiments (`E01`–`E09`)

|   ID    | Model / Architecture                                  | Learning Objective                          | Primary Focus                         |      Status      |
| :-----: | :---------------------------------------------------- | :------------------------------------------ | :------------------------------------ | :--------------: |
| **E00** | Infrastructure & Leakage Verification                 | Temporal split + 4-axis harness + MLflow    | Zero-leakage proof (`4/4` tests)      |       Done       |
| **E01** | Popularity Baseline (Count + Bayesian Mean)           | Global training statistics                  | Non-personalized floor & bias ceiling |    Next (W4)     |
| **E02** | Content-Based TF-IDF + Cosine                         | Metadata vectors + user centroid            | Item cold-start & Similar Movies      |    Next (W4)     |
| **E03** | Collaborative Filtering & Matrix Factorization        | Explicit rating prediction                  | Latent factors (`RMSE`, `MAE`)        |   Planned (W5)   |
| **E04** | BPR-MF (Pairwise Ranking)                             | Implicit pairwise BPR loss + neg sampling   | Ranking vs. regression gain           |   Planned (W6)   |
| **E05** | Neural Collaborative Filtering (GMF + MLP + NeuMF)    | Nonlinear user-item interactions            | Deep CF vs. MF                        |  Planned (W8–9)  |
| **E06** | Two-Tower Neural Retrieval + FAISS                    | Contrastive / sampled-softmax embeddings    | `Recall@K` & retrieval latency        | Planned (W10–11) |
| **E07** | Adaptive Hybrid Model (Fixed vs. Heuristic vs. Gated) | History-aware CF + Content fusion           | Sparse-user ranking lift              | Planned (W12–13) |
| **E08** | Diversity-Aware Reranker                              | Relevance + ILD trade-off optimization      | Pareto relevance vs. diversity        |  Planned (W14)   |
| **E09** | Controlled Ablations (`A1`–`A5`)                      | Component removal across user-activity bins | Attribution & negative results        |  Planned (W15)   |

### Planned Ablation Suite (`A1`–`A5`)

`A1` Remove movie content features · `A2` Remove collaborative signals · `A3` Replace adaptive weighting with fixed global $\alpha$ · `A4` Remove diversity-aware reranking · `A5` Remove multi-signal user-history quality features.

---

## 7. Repository Structure

```text
sieve/
├── assets/
│   └── banner.png                  # Repository header banner
├── artifacts/
│   ├── checkpoints/                # Saved PyTorch weights (gitignored)
│   ├── embeddings/                 # Saved movie vectors & FAISS indexes (gitignored)
│   └── reports/
│       ├── week2_eda.png           # 4-panel MovieLens 1M empirical audit chart
│       └── week2_eda_summary.json  # Reproducible dataset audit JSON
├── data/
│   ├── raw/                        # Raw MovieLens .dat files (gitignored)
│   └── processed/ml-1m/
│       └── split_manifest.json     # Tracked SHA-256 split metadata (Parquet gitignored)
├── ml/
│   ├── config/
│   │   └── base_ml1m.yaml          # Unified split, seed, and evaluation config
│   ├── evaluation/
│   │   └── metrics.py              # 4-axis evaluation harness (A, B, C)
│   ├── experiments/
│   │   └── tracker.py              # Local SQLite MLflow logging wrapper
│   └── preprocessing/
│       └── split_ml1m.py           # Leak-free per-user temporal split pipeline
├── research/
│   └── eda_movielens1m.py          # MovieLens 1M empirical audit script
├── scripts/
│   └── download_ml1m.py            # Official GroupLens ML-1M downloader
├── tests/
│   └── test_week3_infra.py         # Automated leakage, metric math, and MLflow tests
├── requirements.txt
└── README.md
```

---

## 8. Quickstart & Reproducibility

### 1. Clone & Install Dependencies

```bash
git clone [https://github.com/Utkarshrana2903/sieve.git](https://github.com/Utkarshrana2903/sieve.git)
cd sieve

python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

### 2. Reproduce Phase 01 (Download, Audit, Temporal Split & Tests)

```bash
# Download official MovieLens 1M dataset into data/raw/ml-1m/
python scripts/download_ml1m.py

# Generate empirical audit JSON & 4-panel EDA plot in artifacts/reports/
python research/eda_movielens1m.py

# Build leak-free 80/10/10 temporal splits & SHA-256 manifest
python -m ml.preprocessing.split_ml1m

# Run automated verification suite (zero-leakage, exact metric math, MLflow smoke test)
pytest -v
```

### 3. Inspect Experiment Runs in MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

---

## 9. 24-Week Development Roadmap

| Phase        | Weeks | Focus                                                                                    | Milestone Gate                         |    Status    |
| :----------- | :---: | :--------------------------------------------------------------------------------------- | :------------------------------------- | :----------: |
| **Phase 01** |  1–3  | RecSys Fundamentals, ML-1M Audit, Temporal Split, Eval Harness, MLflow                   | **M1:** Reproducible pipeline & tests  | **Complete** |
| **Phase 02** |  4–6  | Popularity (`E01`), TF-IDF (`E02`), User/Item CF, MF (`E03`), BPR-MF (`E04`)             | **M2:** Classical baseline report      |   Up Next    |
| **Phase 03** | 7–11  | PyTorch RecSys Foundations, NCF (`E05`), Two-Tower (`E06`), FAISS Retrieval              | **M3:** Neural & retrieval benchmarks  |   Upcoming   |
| **Phase 04** | 12–15 | Content-Aware Profiles, Adaptive Weighting (`E07`), Diversity (`E08`), Ablations (`E09`) | **M4:** Research findings & ablations  |   Upcoming   |
| **Phase 05** | 16–20 | FastAPI + PostgreSQL Backend, Standalone Inference Service, React/TS Frontend            | **M5:** Integrated full-stack platform |   Upcoming   |
| **Phase 06** | 21–24 | MovieLens 32M Scale-Up, Extension (LightGCN / SASRec), Profiling, Final Report           | **M6:** Final benchmark & deployment   |   Upcoming   |
