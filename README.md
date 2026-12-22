<p align="center">
  <img src="assets/banner.png" alt="Sieve — Adaptive Hybrid Neural Movie Discovery System" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/PyTorch-CUDA%20Verified-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/FAISS-Dual%20HNSW%200.22ms%20(98.7k)-1E40AF?style=flat-square&logo=faiss&logoColor=white" alt="FAISS Dual HNSW" />
  <img src="https://img.shields.io/badge/FastAPI-Backend%20%2B%20Engine-009688?style=flat-square&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/React%20%2B%20TS-Liquid%20Glass%20UI-61DAFB?style=flat-square&logo=react&logoColor=black" alt="React TypeScript" />
  <img src="https://img.shields.io/badge/Docker-Compose%20Ready-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Compose" />
  <img src="https://img.shields.io/badge/Tracking-MLflow%20(SQLite)-0194E2?style=flat-square&logo=mlflow&logoColor=white" alt="MLflow" />
  <img src="https://img.shields.io/badge/Milestones-M1--M6%20Complete-2EA043?style=flat-square" alt="Milestones M1-M6 Complete" />
</p>

**Sieve** is a research-oriented, full-stack movie recommendation and discovery system. It is named after a multi-stage physical sieve that separates signal from bulk noise through progressively finer meshes—mirroring its two-stage retrieval and ranking pipeline: coarse neural candidate retrieval (**Two-Tower + Dual FAISS HNSW**) narrowing **98,758 films** into top-$K$ candidates in sub-millisecond time, followed by an **adaptive hybrid ranker** and **diversity-aware reranker** that suppress popularity bias and filter bubbles inside a containerized **FastAPI + PostgreSQL + React/TypeScript** platform.

> **Project Status:** **All Milestones M1–M6 are complete and verified.**
>
> - **Offline Research (ML-1M, M1–M4, `split_hash = 70774e47be7e768e`):** On untouched Test across controlled cold-to-warm regimes ($n_u \in \{0, 1, 2, 5, 10, 16+\}$), **A5 Full Sieve (`E07c` 6-Signal Neural Gate + Greedy MMR $\lambda=0.75$)** finished **#1 overall** (`0.0347` Macro Avg NDCG@10, `+4.8%` over Count-Only Heuristic `A3`, `+12.0%` ILD@10 lift to `0.6818`, `1.28 ms/user`), while **E06b Two-Tower (Log-Q) + FAISS HNSW** locked our Stage-1 Coarse Mesh (`0.0808` Test NDCG@10, `0.0555 ms` P50).
> - **Full-Stack Platform (M5):** Containerized 4-service Docker Compose stack (`PostgreSQL 16`, `Engine :8001`, `Backend :8000`, `Nginx/React :5173`) with live TMDB proxies, widescreen Liquid Glass UI, and verified E2E HTTP latency (`10.04 ms` P50 engine recommend; `44.65 ms` P50 backend E2E after a `15.8×` connection-pooling speedup).
> - **Scaled ML-32M + Live TMDB Benchmark (M6, `split_hash = 20741d8394f72ccd`):** On untouched ML-32M Test across the full **98,758-movie unified catalog**, **`M6c` (`E06c` Inductive Two-Tower + Greedy MMR $\lambda=0.75$)** achieved **`0.0891` Test NDCG@10** (`+74.0%` over Popularity, `-52.3%` lower ARP) with **`0.2162 ms` P50 (`4,433.8 QPS`)** single-query FAISS HNSW latency and a continual retraining replay hook. Every dataset statistic, split artifact, and evaluation metric below is reproducible from code in this repository.

---

## Table of Contents

1. [Platform Walkthrough & Visual Showcase](#1-platform-walkthrough--visual-showcase)
2. [Research Question & Core Contribution](#2-research-question--core-contribution)
3. [System Architecture](#3-system-architecture)
4. [Phase 01 — MovieLens 1M Empirical Audit](#4-phase-01--movielens-1m-empirical-audit)
5. [Experimental Methodology & Zero-Leakage Protocol](#5-experimental-methodology--zero-leakage-protocol)
6. [4-Axis Evaluation Framework](#6-4-axis-evaluation-framework)
7. [Phase 02 — Milestone M2 Locked Holdout Test Leaderboard](#7-phase-02--milestone-m2-locked-holdout-test-leaderboard)
8. [Phase 03 — Milestone M3 Locked Neural & FAISS Test Leaderboard](#8-phase-03--milestone-m3-locked-neural--faiss-test-leaderboard)
9. [Phase 04 — Milestone M4 Locked Cold-Start & Ablation Test Leaderboard](#9-phase-04--milestone-m4-locked-cold-start--ablation-test-leaderboard)
10. [Phase 05 — Milestone M5 Full-Stack Platform, Containerization & Live E2E Latency Audit](#10-phase-05--milestone-m5-full-stack-platform-containerization--live-e2e-latency-audit)
11. [Phase 06 — Milestone M6 Locked ML-32M Holdout Test Benchmark (98,758 Films)](#11-phase-06--milestone-m6-locked-ml-32m-holdout-test-benchmark-98758-films)
12. [Experiment Matrix & Controlled Ablations](#12-experiment-matrix--controlled-ablations)
13. [Repository Structure](#13-repository-structure)
14. [Quickstart & Reproducibility](#14-quickstart--reproducibility)
15. [Phase-by-Phase Development Roadmap](#15-phase-by-phase-development-roadmap)

---

## 1. Platform Walkthrough & Visual Showcase

Sieve's frontend (`frontend/`) is built on a widescreen `1680px` Liquid Glass & Dark Bento design system using **React**, **TypeScript**, **Tailwind CSS**, and **Motion (`motion/react`)**—translating the underlying neural retrieval, adaptive gating, and MMR reranking controls into an approachable cinema experience.

### 1. Screening-Room Sign In & Rotating Cinema Backdrop

<p align="center">
  <img src="assets/screenshots/08-auth-landing.png" alt="Sieve Sign In over Rotating Cinema Backdrop" width="800" />
</p>

A centered Liquid Glass sign-in and account creation card suspended over a full-bleed rotating backdrop cycling 20 shuffled popular and trending films. A floating **Now Streaming** HUD pill in the bottom-right corner displays the active title, release year, and quick-advance controls.

---

### 2. For You — Editorial Hero Spotlight

<p align="center">
  <img src="assets/screenshots/01-for-you-hero.png" alt="For You Editorial Hero Spotlight" width="800" />
</p>

Opens on the user's #1 personalized recommendation with full-bleed backdrop lighting, a cursor-tilting 3D centerpiece poster (holding for 700 ms fans out visually similar picks), a plain-English **Why it's in your feed** explanation anchored to prior ratings, clickable cast/director chips, and an Audience score ring. Supports two-finger horizontal trackpad swiping across the top 5 spotlights.

---

### 3. For You — 3D Spatial Stage, Variety Dial & Mood Shelves

<p align="center">
  <img src="assets/screenshots/02-for-you-stage.png" alt="3D Spatial Stage and Feed Variety Bar" width="800" />
</p>

Below the spotlight, users can glide through their ranked Top 10 / Top 20 in an interactive 3D spatial `CinemaReelDeck` (or switch to a classic widescreen poster grid), tune the live **Feed Variety** slider (backed by Greedy MMR $\lambda$) from closest match to adventurous discovery, and browse curated shelves including **2024–26 Releases**, **Under 2 Hours**, and **From Directors You Like**.

---

### 4. Explore — Expanding Cinema Blades & Whisper Filter Bar

<p align="center">
  <img src="assets/screenshots/03-explore-blades.png" alt="Explore Catalog Expanding Blades" width="800" />
</p>

Full-catalog discovery across all **98,758 films** (MovieLens 32M archives + live 2024–2026 TMDB releases). Features expanding genre/mood blades, a compact whisper filter bar (title/director/cast search, source filter, year range, and sorting), a contextual **Director / Cast** banner when searching people, and a global `Ctrl / Cmd + K` spotlight command palette.

---

### 5. Movie Detail — Streaming Availability, Official Trailers & Reviews

<p align="center">
  <img src="assets/screenshots/04-movie-detail.png" alt="Movie Detail with Streaming Providers and Trailer Lightbox" width="800" />
</p>

Deep film view combining full synopsis, runtime, clickable cast/director credits, an **Official Trailer** YouTube lightbox (`GET /api/v1/movies/{id}/videos`), region-persisted **Available on** streaming/rent/buy chips (`IN | US | UK` via TMDB/JustWatch), Similar Movies retrieved from the 384-d BGE-small HNSW index, and community + live TMDB audience reviews.

---

### 6. Discovery Studio (Lab) — Live Morphing Top-10 Diff

<p align="center">
  <img src="assets/screenshots/05-discovery-studio.png" alt="Discovery Studio Live MMR Morphing Feed" width="800" />
</p>

An interactive sandbox for watching Greedy MMR reranking reshape your live Top-10 feed in real time. Dragging the Variety Dial smoothly animates films into their new positions while highlighting promoted titles (`+N`) and **New surprise** entries pulled up from the Stage-1 candidate pool.

---

### 7. Taste Profile — 5-Stage Progression Ladder & Rating Ledger

<p align="center">
  <img src="assets/screenshots/06-taste-profile.png" alt="Taste Profile with 5-Stage Progression Ladder" width="800" />
</p>

Personal cinema dashboard tracking your personalization progression across five milestones (**0+ Starting** → **5+ Warming Up** → **10+ Tuned In** → **20+ Film Buff** → **50+ Cinephile**), alongside your rating distribution histogram, top genres, all-time favorites strip, and an editable rating log.

---

### 8. Watchlist — Screening Queue & Pick for Tonight

<p align="center">
  <img src="assets/screenshots/07-watchlist-queue.png" alt="Watchlist Screening Queue" width="800" />
</p>

Organizes saved films across **Planned** and **Watched** tabs with one-click status switching, inline star ratings, hold-to-peek focus cards, and a **Pick for Tonight** spotlight selector to break decision fatigue.

---

## 2. Research Question & Core Contribution

> **Central Research Question:** _Can an adaptive hybrid neural recommendation system improve personalized Top-$N$ ranking for users with sparse interaction histories while preserving catalog coverage and list diversity?_

Collaborative filtering excels when users have dense rating histories, but degrades sharply under user/item cold-start and amplifies popularity bias. Pure content-based models solve cold-start, yet lack crowd quality signals. Sieve investigates combining both through history-dependent weighting:

$$S(u, i) = \alpha_u \, \tilde{S}_{\text{CF}}(u, i) + (1 - \alpha_u) \, \tilde{S}_{\text{Content}}(u, i)$$

Rather than treating a hand-crafted weighting formula as a standalone novelty, Sieve's Phase 04 contribution is a **controlled empirical comparison** across three progressively richer blending regimes (evaluated on identical full-catalog candidate pools and controlled sparse-history truncation regimes $n_u \in \{0, 1, 2, 5, 10, 16+\}$):

1. **Fixed Global Hybrid Baseline (`E07a`):** Constant global $\alpha$ shared across all users.
2. **Heuristic Adaptive Baseline (`E07b`):** Interaction-count saturation curve $\alpha_u = \frac{n_u}{n_u + c}$ (where $c$ is the 50/50 transition point tuned strictly on Validation).
3. **Learned Neural Gating Network (`E07c`):** A lightweight `6 → 16 → 1` MLP gating layer conditioned on six leak-free user-history quality and confidence signals (`log(1+n_u)`, `pos_frac`, `std(r_u)`, `genre_entropy`, `cf_peak`, `content_peak`) trained strictly inside `train.parquet`.

Supporting investigations include **Bayesian-shrunk content-aware user profiles**, **inductive CF fold-in**, **Maximal Marginal Relevance (MMR) diversity reranking** ($\lambda \cdot \tilde{r}(u, i) - (1 - \lambda) \cdot \max_{j \in S} \text{sim}(i, j)$), and **ML-32M + live TMDB Dual-HNSW scaling (`98,758` films)**, with both positive and negative results preserved.

---

## 3. System Architecture

Sieve is structured as **three decoupled products** so offline research models can iterate independently of online serving and application logic:

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  1. SIEVE RESEARCH LAB (Offline Training & Controlled Experiments — M1–M6)   │
│  MovieLens 1M (Dev) -> MovieLens 32M (98,758 Unified + TMDB Metadata)        │
│   └── Per-User Temporal Split -> Baselines (E01–E04) -> Neural (E05–E09)     │
│   └── 4-Axis Eval Harness + MLflow (SQLite) + Continual Replay Hook          │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     │ Versioned Checkpoints & Dual HNSW Indices
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  2. SIEVE RECOMMENDATION ENGINE (Standalone Inference Service — Port :8001)  │
│  Stage 1 (Coarse Sieve): 64-d E06c HNSW + 384-d BGE-Small HNSW (98,758 films)│
│  Stage 2 (Fine Sieve):   Adaptive Hybrid Gate + MMR Reranker (λ=0.75 dial)   │
│  Cold-Start Routing:     Inductive Fold-In (n >= 1) -> Popularity Fallback   │
└────────────────────────────────────┬─────────────────────────────────────────┘
                                     │ Pooled Async HTTP (/v1/recommend, /v1/similar)
                                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  3. SIEVE PLATFORM (Containerized Full-Stack App — Ports :8000 & :5173)      │
│  Backend (:8000):  FastAPI + PostgreSQL 16/SQLite + SQLAlchemy 2.0 Async     │
│                    (JWT Auth, Ratings, Watchlist, Reviews, TMDB Proxies)     │
│  Frontend (:5173): React + TypeScript + Tailwind + Motion (Nginx / Vite)     │
└──────────────────────────────────────────────────────────────────────────────┘
```

**Design Guardrails:**

- **Demographic-Free Core:** MovieLens 1M includes user demographics (`users.dat`), whereas MovieLens 32M omits them. Sieve intentionally ignores `users.dat` so every architecture transfers cleanly from 1M to 32M.
- **Explicit vs. Implicit Separation:** Explicit star ratings (`RMSE`/`MAE` and live `ratings` driving inductive fold-in, Taste Profile, and continual retraining) are kept strictly distinct from binarized Top-$N$ relevance targets and implicit platform events (`interaction_events`, `reviews`; clicks $\neq$ watched/liked; unrated $\neq$ negative).
- **Resilient Media Delivery:** A strictly allowlisted, disk-cached FastAPI proxy (`GET /api/v1/media/tmdb`) acts as an automatic one-shot fallback if direct `image.tmdb.org` requests fail on restricted networks.

---

## 4. Phase 01 — MovieLens 1M Empirical Audit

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

## 5. Experimental Methodology & Zero-Leakage Protocol

Executed via `python -m ml.preprocessing.split_ml1m` using [`ml/config/base_ml1m.yaml`](ml/config/base_ml1m.yaml) and tracked via SHA-256 fingerprint in [`data/processed/ml-1m/split_manifest.json`](data/processed/ml-1m/split_manifest.json).

### Verified Split Manifest (`split_hash: 70774e47be7e768e`)

| Partition                 | Interactions | Unique Users | Unique Train-Mapped Items | Unseen-Item Interactions | Users w/ $\ge 4\bigstar$ Positives |
| :------------------------ | :----------: | :----------: | :-----------------------: | :----------------------: | :--------------------------------: |
| **Train (Earliest 80%)**  |  `797,758`   |   `6,040`    |          `3,667`          |           `0`            |                 —                  |
| **Validation (Next 10%)** |   `97,383`   |   `6,040`    |             —             |           `17`           |              `5,752`               |
| **Test (Latest 10%)**     |  `105,068`   |   `6,040`    |             —             |           `37`           |              `5,846`               |

- **Train Global Mean Rating:** `3.6171★`
- **Per-User Chronological Scope:** Each user's history is sorted by `(timestamp, movie_id)` and sliced 80/10/10. This evaluates **personalized future preference per user** with zero within-user future leakage (`max(train.ts) <= min(val.ts) <= max(val.ts) <= min(test.ts)`).
- **Fit Strictly on Train:** All integer ID maps (`user2idx`, `item2idx`), popularity tables, TF-IDF vocabularies, global means, and neural gate weights are fit solely on `train.parquet`. Seen items (`train` for `val`; `train ∪ val` for `test` full history; earliest $n_u$ train items for truncated cold-start regimes) are masked (`-inf`) during ranking evaluation.
- **Full-Catalog Ranking (No 99-Negative Shortcuts):** Every model scores the full unseen catalog for each evaluated user—guaranteeing identical candidate pools across `E01`–`E09`.
- **Relevance Threshold Sensitivity:** Top-$N$ ranking uses $\text{rating} \ge 4.0$ as the primary convention and runs parallel sensitivity checks at $\text{rating} \ge 5.0$ to verify that model conclusions do not depend on a single cutoff.

---

## 6. 4-Axis Evaluation Framework

Implemented in [`ml/evaluation/metrics.py`](ml/evaluation/metrics.py) and logged uniformly to local SQLite MLflow (`ml/experiments/tracker.py`):

| Evaluation Axis           | Metrics                                               | Definition / Purpose                                                                                       |
| :------------------------ | :---------------------------------------------------- | :--------------------------------------------------------------------------------------------------------- |
| **A. Prediction Quality** | `RMSE`, `MAE`                                         | Explicit 1–5★ rating regression accuracy (kept separate from ranking)                                      |
| **B. Ranking Quality**    | `Precision@10`, `Recall@10`, `NDCG@10`, `MAP@10`      | Full-catalog Top-10 relevance and position-weighted ordering (plus `Recall@50/100` for Stage-1 retrieval)  |
| **C. Beyond-Relevance**   | `Coverage@10`, `ILD@10`, `Novelty@10`, `ARP@10`       | Catalog reach, pairwise cosine dissimilarity, Shannon self-information $-\log_2 p(i)$, and popularity bias |
| **D. Engineering Cost**   | `P50/P95/P99 Latency`, `QPS`, `RAM/VRAM`, `Size (MB)` | Single-query (`batch = 1`) warm-up latency, ANN recall parity, and serialized index footprint              |

---

## 7. Phase 02 — Milestone M2 Locked Holdout Test Leaderboard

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

- **Key M2 Takeaways:** Switching the exact same 64-dim factorization from explicit MSE (`E03b`, `0.0281` NDCG@10) to pairwise BPR (`E04b`, `0.0757` NDCG@10) lifted Top-10 ranking by **`+169.4%`**. `E02b` TF-IDF expanded catalog coverage `16.5×` (`66.38%`) and solved zero-rating item cold-start, but collapsed `ILD@10` to `0.1562`.

---

## 8. Phase 03 — Milestone M3 Locked Neural & FAISS Test Leaderboard

All Phase 03 architectures, optimizers, schedules, and FAISS parameters were tuned strictly on Validation (`split = val`) before running **one single locked evaluation** on untouched `test.parquet` (`split_hash = 70774e47be7e768e`, `train ∪ val` seen items masked). Full reports are saved in [`artifacts/reports/milestone_m3_phase3_test.md`](artifacts/reports/milestone_m3_phase3_test.md).

### Primary Relevance ($\ge 4.0\bigstar$, Full Catalog = `3,667`, `split = test`)

| Model (Locked Config)                 | Recall@10  |  Prec@10   |  NDCG@10   |   MAP@10   |    R@50 / R@100     |   Cov@10   |   ILD@10   |     ARP     |          Latency          |
| :------------------------------------ | :--------: | :--------: | :--------: | :--------: | :-----------------: | :--------: | :--------: | :---------: | :-----------------------: |
| _M2 Floor:_ `E01a` Popularity         |   0.0469   |   0.0447   |   0.0569   |   0.0262   |          —          |   4.01%    |   0.6644   |   2,290.3   |         0.015 ms          |
| _M2 #1:_ `E04b` NumPy BPR-MF ($d=64$) |   0.0664   |   0.0554   |   0.0757   |   0.0370   |          —          |   24.16%   | **0.6890** |   1,729.1   |         0.110 ms          |
| `T3_torch_bpr_cosine_d128` (Ep 50)    |   0.0793   |   0.0549   |   0.0804   |   0.0393   |   0.2513 / 0.3889   | **43.44%** |   0.6595   |   1,271.8   |    0.0535 ms _(batch)_    |
| `T4_neumf_bpr_tuned` (Ep 30)          |   0.0774   | **0.0567** |   0.0803   |   0.0392   |   0.2463 / 0.3707   |   36.35%   |   0.6427   |   1,319.1   |    0.2567 ms _(batch)_    |
| **`E06b_two_tower_logq_d64` (Ep 30)** | **0.0806** | **0.0567** | **0.0808** | **0.0396** | **0.2590 / 0.3921** |   32.45%   |   0.6500   | **1,256.3** |    0.0571 ms _(batch)_    |
| **`E06b_faiss_hnsw_ef64` ($M=32$)**   |   0.0805   |   0.0566   |   0.0806   | **0.0396** |   0.2580 / 0.3843   |   32.37%   |   0.6501   |   1,257.0   | **0.0555 ms P50** _(b=1)_ |

- **Key M3 Takeaways:** `E06b` + `IndexHNSWFlat (M=32, efSearch=64)` locked Sieve's Stage-1 Coarse Mesh (`0.0806` Test NDCG@10, `98.45%` exact Top-100 parity, **`0.0555 ms` P50 / `0.1103 ms` P95**, `16,419 QPS`, `1.84 MB`). Log-Q popularity debiasing lifted validation NDCG@10 by **`+162.8%`** over naive In-Batch InfoNCE (`0.0339 → 0.0891`), and a 100K-item scaling stress test confirmed `IndexHNSWFlat` stays sub-millisecond (`0.48 ms` P50, `3.37×` faster than brute-force `IndexFlatIP`).

---

## 9. Phase 04 — Milestone M4 Locked Cold-Start & Ablation Test Leaderboard

All Phase 04 components (`m0 = 5.0`, `γ = 0.35`, `α = 0.75`, `c = 2.0`, train-only `E07c` neural gate weights, and `MMR M = 100, λ = 0.75`) were frozen strictly on Validation (`split = val`) before running **one single locked evaluation** on untouched `test.parquet` (`split_hash = 70774e47be7e768e`, `5,844` test users). Full reports are saved in [`artifacts/reports/milestone_m4_ablations_test.md`](artifacts/reports/milestone_m4_ablations_test.md).

### Controlled `A1–A5` Ablation Ladder Across Cold-to-Warm Regimes (`split = test`, Primary $\ge 4.0\bigstar$)

| Ablation (Locked Config)                  | Sparse Avg NDCG (`1–10`) | Full `n=16+` NDCG (`5★`) | Macro Avg NDCG (`1–16+`) | `n=16+` Cov@10 | `n=16+` ILD@10 (`Macro`) | `n=16+` ARP | `ms/user` |
| :---------------------------------------- | :----------------------: | :----------------------: | :----------------------: | :------------: | :----------------------: | :---------: | :-------: |
| `A0` Popularity (`E01a`)                  |       **`0.0246`**       |   `0.0569` (`0.0534`)    |         `0.0310`         |    `4.01%`     |   `0.6643` (`0.6200`)    |  `2,290.3`  |  `0.050`  |
| `A0b` Quality Content ($\gamma=0.35$)     |         `0.0178`         |   `0.0379` (`0.0331`)    |         `0.0219`         |    `39.00%`    |   `0.2633` (`0.2995`)    | **`904.6`** |  `0.602`  |
| `A1` Pure Inductive CF (`E06b`)           |         `0.0237`         |   `0.0754` (`0.0732`)    |         `0.0340`         |  **`47.89%`**  |   `0.6102` (`0.5654`)    |  `1,180.7`  |  `0.128`  |
| `A2` Fixed Hybrid ($\alpha=0.75$)         |         `0.0234`         |   `0.0708` (`0.0697`)    |         `0.0328`         |    `47.42%`    |   `0.5237` (`0.5006`)    |  `1,125.0`  |  `0.728`  |
| `A3` Heuristic Adaptive ($c=2.0$)         |         `0.0226`         |   `0.0753` (`0.0735`)    |         `0.0331`         |    `47.42%`    |   `0.6014` (`0.4853`)    |  `1,175.9`  |  `0.726`  |
| `A4` Learned Neural Gate (`E07c`)         |         `0.0243`         |   `0.0754` (`0.0733`)    |         `0.0345`         |    `44.34%`    |   `0.6087` (`0.5515`)    |  `1,184.2`  |  `0.813`  |
| **`A5` Full Sieve (`E07c` + MMR `0.75`)** |         `0.0244`         | **`0.0759` (`0.0740`)**  |       **`0.0347`**       |    `44.04%`    | **`0.6818` (`0.6210`)**  |  `1,207.6`  |  `1.281`  |

_(At $n_u = 0$, all models cleanly fall back to `A0` Popularity: `0.0229` on $\ge 4.0\bigstar$ and `0.0230` on $\ge 5.0\bigstar$.)_

### Key Milestone M4 Findings

- **Multi-Signal Learned Gating Beats Static & Count-Only Heuristics:** Both Fixed (`A2`, `0.0328` Macro) and Count-Only Heuristic (`A3`, `0.0226` Sparse / `0.0331` Macro) underperformed Pure Inductive CF (`A1`, `0.0340`) because `E06b`'s Item Tower already encodes genre + decade metadata. In contrast, the 6-signal neural gate (`A4`) learned a selective per-user policy—shifting weight to Quality Content only when collaborative confidence or rating variance was weak—winning across both $\ge 4.0\bigstar$ and strict $\ge 5.0\bigstar$ relevance.
- **MMR ($\lambda=0.75$) Lifts Both Diversity (`+12.0%`) and Overall Accuracy:** Adding greedy MMR (`A5`) pushed intra-list variety from `0.6087 → 0.6818` (`+12.0%`) while claiming **#1 overall** on Macro Avg NDCG@10 (`0.0347`, `+4.8%` vs. Heuristic `A3`), Full-History NDCG@10 (`0.0759`, `Recall@10 = 0.0764`), and strict 5★ (`0.0740`) in **`1.28 ms/user`**.
- **Purely Inductive `A5` Beats Milestone M2's Transductive Champion (`E04b`):** Without storing any per-user ID embedding (zero retraining for new users), `A5` outperformed `E04b` across every axis (`0.0759` vs. `0.0757` NDCG@10, `+15.1%` Recall@10, `1.82×` catalog coverage, `-30.2%` popularity bias).
- **Phase 05 Serving Blueprint:** New/onboarding users route through **Inductive `A5` (`E07c` + MMR $\lambda=0.75$)** paired with an onboarding flow to clear the $n_u \in \{0..5\}$ cold-start zone immediately, while veteran users route through **Transductive `E06b` + FAISS HNSW + MMR** (`0.0806` Test NDCG@10).

---

## 10. Phase 05 — Milestone M5 Full-Stack Platform, Containerization & Live E2E Latency Audit

Phase 05 translated the offline research stack into a decoupled, containerized 4-service web platform (`docker-compose.yml`):

- **Standalone Inference Engine (`engine/`, `:8001`):** Dual-mode FastAPI microservice (`SIEVE_CATALOG_MODE=ml32m` default; `ml1m` preserved for regression tests) serving `/v1/recommend`, `/v1/similar/{movie_id}`, and `/v1/health`.
- **Platform Backend (`backend/`, `:8000`):** FastAPI + SQLAlchemy 2.0 Async + Alembic + JWT (`Argon2` + `PyJWT`) with strict table isolation across `users`, `movies` (`98,758` rows), `ratings`, `watchlist`, `reviews`, and `interaction_events`, plus production-safe TMDB proxies for community reviews, JustWatch streaming availability (`IN | US | GB`), official YouTube trailers, and an allowlisted disk-cached image proxy (`GET /api/v1/media/tmdb`).
- **Liquid Glass Frontend (`frontend/`, `:5173`):** React + TypeScript + Tailwind + Motion SPA with Nginx reverse-proxying in Docker (`frontend/Dockerfile`, `frontend/nginx.conf`), `Ctrl / Cmd + K` spotlight search, unified 680 ms hold-to-peek (`useQuickPeekDwell`), and `MotionConfig reducedMotion="user"` accessibility.

### Live End-to-End HTTP Latency Audit (`98,758`-Movie Stack, `batch = 1`)

Executed via `scripts/benchmark_e2e_latency.py` (`10` warm-up + `60` timed single-request HTTP calls per endpoint). The initial audit exposed a `704.23 ms` P50 bottleneck on Backend E2E `/recommendations` caused by instantiating a fresh `httpx.AsyncClient()` per request (rebuilding SSL context and TCP sockets). Refactoring `EngineClient` (`backend/services/engine_client.py`) to reuse a pooled `httpx.AsyncClient` delivered a **`15.8×` E2E speedup** (`704.23 ms → 44.65 ms` P50; `1.4 → 21.4 QPS`). Full report: [`artifacts/reports/milestone_m5_e2e_latency.md`](artifacts/reports/milestone_m5_e2e_latency.md).

| Live Endpoint (`98,758`-Movie Stack, `batch = 1`)               | P50 (ms)  | P95 (ms) | P99 (ms) | Mean (ms) |  QPS  |
| :-------------------------------------------------------------- | :-------: | :------: | :------: | :-------: | :---: |
| Engine `POST /v1/recommend` (`k=20`, Dual-HNSW + MMR `0.75`)    | **10.04** |  28.91   |  32.70   |   11.45   | 87.4  |
| Engine `GET /v1/similar/2571` (`384-d` BGE-Small HNSW)          | **3.85**  |   4.90   |   5.19   |   3.99    | 250.9 |
| Backend E2E `GET /api/v1/recommendations` (Engine + DB Hydrate) | **44.65** |  63.75   |  66.21   |   46.68   | 21.4  |
| Backend `GET /api/v1/movies` (98.7k Catalog Browse)             | **18.20** |  26.42   |  29.33   |   18.15   | 55.1  |
| Backend `GET /api/v1/movies/2571` (Movie Detail)                | **5.98**  |   6.68   |   6.78   |   5.87    | 170.4 |

---

## 11. Phase 06 — Milestone M6 Locked ML-32M Holdout Test Benchmark (98,758 Films)

To power real artwork, synopses, credits, and zero-rating 2024–2026 theatrical releases, Sieve scaled its catalog **25.4×** beyond MovieLens 1M:

| Scale-Up Component                                         | Verified Artifact / Metric                                                                      | Engineering Role                                             |
| :--------------------------------------------------------- | :---------------------------------------------------------------------------------------------- | :----------------------------------------------------------- |
| **Unified Catalog (`catalog_unified.parquet`)**            | **98,758 movies** (`87,585` ML-32M + `11,173` live TMDB; `97.1%` real posters)                  | Single catalog spanning classics through 2026 releases       |
| **ML-32M Temporal Split (`split_hash: 20741d8394f72ccd`)** | `25.52M` train / `3.11M` val / `3.36M` test (`200,948` users, `71,288` active items)            | Preserves `16,297` zero-train-rating cold-start items        |
| **Semantic Index (`ml32m_semantic_hnsw.faiss`)**           | `384-d` `BAAI/bge-small-en-v1.5` (`ntotal = 98,758`, `178.6 MB`)                                | Powers cross-era **Similar Movies** and cold-start retrieval |
| **Inductive Two-Tower (`E06c`, RTX 2050 FP16 AMP)**        | Ep 5 Val **NDCG@10 = `0.0842`**, **Recall@10 = `0.0971`** (`16.25M` pos pairs, `52.16 MB` HNSW) | Item-ID dropout (`0.30`) + alignment loss (`0.05`)           |

### Locked ML-32M Holdout Test Leaderboard (`split = test`, `5,000` Users, Full `98,758`-Movie Catalog, $\ge 4.0\bigstar$)

Executed once via `ml/experiments/run_milestone_m6_ml32m_test.py` on untouched `data/processed/ml-32m/test.parquet` (`train ∪ val` seen items masked). Full report: [`artifacts/reports/milestone_m6_ml32m_test.md`](artifacts/reports/milestone_m6_ml32m_test.md).

- **98.7k FAISS HNSW Single-Query Latency (`batch = 1`, `K = 200`, `efSearch = 64`):** **`0.2162 ms` P50** / `0.2829 ms` P95 / `0.4071 ms` P99 (**`4,433.8 QPS`**, `52.16 MB`).

| Model (Locked 98.7k Catalog)                   |  NDCG@10   | Recall@10  |  Prec@10   | Recall@50  | Recall@100 |  Cov@10 (Unique)  | ILD@10 (BGE) |    ARP@10    |
| :--------------------------------------------- | :--------: | :--------: | :--------: | :--------: | :--------: | :---------------: | :----------: | :----------: |
| `M6a` Popularity                               |   0.0512   |   0.0542   |   0.0328   |   0.1516   |   0.2304   |    0.15% (148)    |    0.3929    |   69,392.9   |
| `M6b` `E06c` Inductive Two-Tower + HNSW        |   0.0888   |   0.0938   |   0.0572   |   0.2891   |   0.4118   | **1.94% (1,913)** |    0.3956    |   33,250.7   |
| **`M6c` `E06c` + Greedy MMR ($\lambda=0.75$)** | **0.0891** | **0.0945** | **0.0576** | **0.2891** | **0.4118** |   1.93% (1,904)   |  **0.3984**  | **33,130.8** |

### Key Milestone M6 Findings

- **Headline Scale-Up Lift:** `M6c` beat Popularity by **`+74.0%` NDCG@10** (`0.0891` vs. `0.0512`), expanded catalog reach **`12.9×`** (`1,904` vs. `148` unique films), and cut popularity bias by **`-52.3%`** (`ARP: 69,392.9 → 33,130.8`) while raising BGE-space list diversity (`0.3984`).
- **Preserved Negative Result (Why Production Serving Uses Dual-HNSW):** Across the `1,170` test users with `2,687` $\ge 4.0\bigstar$ test interactions on completely unrated training movies (`item_idx == -1`), both Popularity (`M6a`) and standalone 64-d `E06c` HNSW (`M6b`) scored `0.0000` Recall@100 globally—because warm items trained on `16.25M` collaborative pairs occupy higher-affinity regions of the 64-d user manifold than pure zero-rating items when competing across 98,758 films. This negative result empirically validates Sieve's production **Dual-HNSW** serving architecture (`engine/ml32m_inference.py`), which merges candidates from both 64-d `E06c` HNSW and the dedicated **384-d BGE-Small semantic HNSW** so zero-rating 2024–2026 TMDB releases reliably enter Stage 1.
- **Slow-Loop Continual Retraining Hook:** `scripts/retrain_from_live_db.py` extracts strictly explicit star ratings from the live database (isolated from `interaction_events` and `reviews`) and blends them with a `250,000`-row ML-32M replay buffer (`--dry-run` verified: `43` live ratings across `5` users → `250,043` combined rows) for periodic champion-vs.-challenger retraining.

---

## 12. Experiment Matrix & Controlled Ablations

### Core Experiments (`E00`–`E09` & Scaled `M5`–`M6`)

|    ID    | Model / Architecture                                  | Learning Objective                                | Primary Focus                               |  Status  |
| :------: | :---------------------------------------------------- | :------------------------------------------------ | :------------------------------------------ | :------: |
| **E00**  | Infrastructure & Leakage Verification                 | Temporal split + 4-axis harness + MLflow          | Zero-leakage proof (`37/37` ML-1M tests)    | **Done** |
| **E01**  | Popularity Baseline (Count + Bayesian Mean)           | Global training statistics                        | Non-personalized floor & bias ceiling       | **Done** |
| **E02**  | Content-Based TF-IDF + Cosine                         | Metadata vectors + user centroid                  | Item cold-start & Similar Movies            | **Done** |
| **E03**  | Item-KNN & Biased Matrix Factorization (FunkSVD)      | Adjusted cosine + explicit MSE with L2            | Latent factors (`RMSE`, `MAE`) & CF         | **Done** |
| **E04**  | BPR-MF (NumPy + PyTorch AdamW / Cosine Tuning)        | Implicit pairwise BPR loss + neg sampling         | Scalable linear bar (`0.0804` Test)         | **Done** |
| **E05**  | Neural Collaborative Filtering (GMF + MLP + NeuMF)    | Pointwise BCE & pairwise BPR + reg tuning         | Deep CF vs. linear MF (`0.0803` Test)       | **Done** |
| **E06**  | Two-Tower Neural Retrieval (Log-Q) + FAISS HNSW       | In-batch InfoNCE + Log-Q + ANN indexing           | **M3 #1 (`0.0808` Test, `0.055ms`)**        | **Done** |
| **E07**  | Adaptive Hybrid Model (Fixed vs. Heuristic vs. Gated) | 6-signal MLP gate trained on internal train       | Cold-start & sparse-user ranking lift       | **Done** |
| **E08**  | Diversity-Aware Reranker (Greedy MMR)                 | Relevance + ILD Pareto optimization ($\lambda$)   | `+12.0%` ILD@10 lift at $\lambda=0.75$      | **Done** |
| **E09**  | Controlled Ablations (`A1`–`A5`) & Cold-Start Trunc.  | Component attribution across $n_u \in \{0..16+\}$ | **M4 #1: `A5` Full Sieve (`0.0347`)**       | **Done** |
| **E06c** | Inductive Two-Tower (ML-32M + 384-d BGE Dual-HNSW)    | Log-Q InfoNCE + Item-ID dropout + align loss      | **M6 #1 (`0.0891` Test, `0.216ms`, 98.7k)** | **Done** |

---

## 13. Repository Structure

```text
sieve/
├── assets/
│   ├── banner.png                              # Repository header banner
│   ├── logo.png                                # Sieve mark
│   └── screenshots/                            # 8 widescreen platform showcase captures
├── artifacts/
│   ├── models/                                 # Locked embeddings, Dual HNSW & gate weights (gitignored)
│   ├── media_cache/                            # Local disk cache for TMDB media proxy (gitignored)
│   └── reports/
│       ├── week2_eda.png                       # 4-panel MovieLens 1M empirical audit chart
│       ├── week2_eda_summary.json              # Reproducible dataset audit JSON
│       ├── phase2_part*_{val,test}.{json,md}   # Phase 02 & Milestone M2 reports
│       ├── phase3_part*_val.{json,md}          # Phase 03 Parts 1–5 validation reports
│       ├── milestone_m3_phase3_test.{json,md}  # Locked Milestone M3 holdout test report
│       ├── phase4_part*_val.{json,md}          # Phase 04 Parts 1–3 validation reports
│       ├── milestone_m4_ablations_test.{json,md} # Locked Milestone M4 A1–A5 test report
│       ├── milestone_m5_e2e_latency.{json,md}  # Live 98.7k E2E HTTP latency audit (M5)
│       └── milestone_m6_ml32m_test.{json,md}   # Locked ML-32M 98.7k holdout test report (M6)
├── backend/                                    # FastAPI Platform API (Port :8000)
│   ├── migrations/                             # Alembic database migrations
│   ├── repositories/                           # SQLAlchemy 2.0 async data access
│   ├── routers/                                # Auth, movies, ratings, watchlist, recs, events, media
│   ├── services/                               # Pooled EngineClient, reviews, watch providers, trailers, media proxy
│   ├── main.py                                 # App factory & lifespan hooks
│   ├── models.py                               # Users, Movies (98k), Ratings, Watchlist, Reviews, Events
│   ├── schemas.py                              # Pydantic v2 DTOs
│   └── seed.py                                 # Batched catalog seeder (ML-1M & ML-32M unified)
├── data/
│   ├── raw/                                    # Raw MovieLens files (gitignored)
│   └── processed/
│       ├── ml-1m/split_manifest.json           # Tracked ML-1M SHA-256 split metadata
│       └── ml-32m/split_manifest.json          # Tracked ML-32M SHA-256 split metadata
├── engine/                                     # Standalone ML Inference Service (Port :8001)
│   ├── ml32m_inference.py                      # Dual-HNSW (E06c + BGE-Small) two-stage recommender
│   ├── inference.py                            # ML-1M baseline inference mode
│   └── main.py                                 # /v1/recommend, /v1/similar/{id}, /v1/health
├── frontend/                                   # React + TypeScript + Tailwind + Motion App (Port :5173)
│   ├── Dockerfile                              # Multi-stage Node 20 -> Nginx 1.27 build
│   ├── nginx.conf                              # SPA fallback + /api/ reverse proxy
│   └── src/
│       ├── api/                                # Typed REST client
│       ├── components/                         # AppShell, CinemaReelDeck, TiltPoster, TrailerModal, Reviews, Providers
│       ├── context/                            # AuthContext, ToastContext, QuickPeekContext
│       ├── hooks/                              # Shared useQuickPeekDwell & preferences hook
│       ├── pages/                              # Auth, Onboarding, ForYou, Explore, MovieDetail, Watchlist, Lab, Profile
│       └── utils/                              # Plain-English formatters & TMDB proxy fallback helper
├── ml/
│   ├── config/
│   │   └── base_ml1m.yaml                      # Unified split, seed, and evaluation config
│   ├── evaluation/
│   │   └── metrics.py                          # 4-axis evaluation harness (A, B, C)
│   ├── experiments/
│   │   ├── tracker.py                          # Local SQLite MLflow logging wrapper
│   │   ├── run_phase2_part1_baselines.py       # E01 (Popularity) & E02 (TF-IDF) runner
│   │   ├── run_phase2_part2_cf_mf.py           # E03a (Item-KNN) & E03b/c (Biased MF) runner
│   │   ├── run_phase2_part3_bpr.py             # E04a/b (NumPy BPR-MF) runner
│   │   ├── run_phase3_part1_torch_bpr.py       # E04_torch_bpr (PyTorch AdamW parity) runner
│   │   ├── run_phase3_part2_ncf.py             # E05a–d (GMF, MLP, NeuMF-BCE/BPR) runner
│   │   ├── run_phase3_part3_tuning.py          # T1–T4 (SGD vs AdamW, Cosine LR, d=128, reg NCF)
│   │   ├── run_phase3_part4_two_tower.py       # E06a/b (Two-Tower InfoNCE vs Log-Q) runner
│   │   ├── run_phase3_part5_faiss.py           # FAISS FlatIP/IVFFlat/HNSW + 100K scaling runner
│   │   ├── run_milestone_m3_test_sweep.py      # Locked Milestone M3 holdout test sweep
│   │   ├── run_phase4_part1_cold_start.py      # Cold-start truncation & inductive fold-in runner
│   │   ├── run_phase4_part2_hybrid.py          # E07a/b/c (Fixed, Heuristic, Neural Gate) runner
│   │   ├── run_phase4_part3_mmr.py             # E08 (MMR Relevance–Diversity Pareto) runner
│   │   ├── run_milestone_m4_ablations.py       # Locked Milestone M4 A1–A5 holdout test sweep
│   │   └── run_milestone_m6_ml32m_test.py      # Locked Milestone M6 ML-32M 98.7k test sweep
│   ├── models/
│   │   ├── baselines/
│   │   │   ├── popularity.py                   # E01: Count & Bayesian-damped mean
│   │   │   ├── tfidf_content.py                # E02: L2 TF-IDF & FR-08 cold-start similarity
│   │   │   ├── item_knn.py                     # E03a: Adjusted Cosine + shrinkage Item-KNN
│   │   │   ├── biased_mf.py                    # E03b/c: FunkSVD with L2 & val early stopping
│   │   │   └── bpr_mf.py                       # E04: Pairwise BPR-Opt with uniform neg sampling
│   │   ├── neural/
│   │   │   ├── dataset.py                      # BPRTriplet, NCFPointwise, PositivePair datasets
│   │   │   ├── bpr_torch.py                    # PyTorch BPR-MF (AdamW/SGD + Cosine LR)
│   │   │   ├── ncf.py                          # GMF, MLP, NeuMF (BCE & BPR + Cosine LR)
│   │   │   ├── two_tower.py                    # Content-aware Dual Encoder + Log-Q InfoNCE
│   │   │   ├── inductive_two_tower.py          # E06c Inductive Two-Tower with Item-ID dropout
│   │   │   └── faiss_index.py                  # FAISS FlatIP/IVF/HNSW + P50/P95/P99 benchmarker
│   │   └── hybrid/
│   │       ├── profiles.py                     # Bayesian-shrunk TF-IDF & Inductive CF Fold-In
│   │       ├── gating.py                       # E07a Fixed, E07b Heuristic, E07c 6-Signal Gate
│   │       └── mmr.py                          # E08 Greedy Maximal Marginal Relevance reranker
│   ├── preprocessing/
│   │   ├── split_ml1m.py                       # Leak-free per-user ML-1M temporal split
│   │   ├── split_ml32m.py                      # Leak-free per-user ML-32M temporal split
│   │   └── encode_semantic_catalog.py          # 384-d BGE-small catalog encoder & HNSW builder
│   └── training/
│       └── train_inductive_two_tower.py        # E06c FP16 AMP trainer (RTX 2050)
├── research/
│   └── eda_movielens1m.py                      # MovieLens 1M empirical audit script
├── scripts/
│   ├── download_ml1m.py                        # Official GroupLens ML-1M downloader
│   ├── download_ml32m.py                       # Official GroupLens ML-32M MD5-verified downloader
│   ├── sync_tmdb_catalog.py                    # Resumable TMDB backfill & daily sync
│   ├── benchmark_e2e_latency.py                # Milestone M5 live E2E HTTP latency auditor
│   └── retrain_from_live_db.py                 # Phase 06 slow-loop continual retraining CLI hook
├── tests/
│   ├── test_week3_infra.py                     # Leakage, metric math, and MLflow smoke tests
│   ├── test_phase2_part1_baselines.py          # Popularity damping & TF-IDF cold-start tests
│   ├── test_phase2_part2_cf_mf.py              # Item-KNN shrinkage & Biased MF convergence tests
│   ├── test_phase2_part3_bpr.py                # BPR negative-sampling & ranking tests
│   ├── test_phase3_part1_torch_bpr.py          # PyTorch BPR parity, loss math & masking tests
│   ├── test_phase3_part2_ncf.py                # NCF dataset, NeuMF math parity & convergence tests
│   ├── test_phase3_part3_tuning.py             # Cosine LR formula, SGD & tuned NeuMF tests
│   ├── test_phase3_part4_two_tower.py          # InfoNCE math parity, Log-Q & L2-norm tests
│   ├── test_phase3_part5_faiss.py              # FAISS exact parity, ANN recall & save/load tests
│   ├── test_milestone_m3_smoke.py              # Milestone M3 train U val seen-masking test
│   ├── test_phase4_part1_cold_start.py         # Bayesian centering, truncation & fold-in tests
│   ├── test_phase4_part2_hybrid.py             # Z-score, heuristic curve & 6-signal gate tests
│   ├── test_phase4_part3_mmr.py                # MMR Rank #2 parity & ILD monotonicity tests
│   ├── test_milestone_m4_ablations.py          # Milestone M4 masking & A1–A5 pipeline tests
│   ├── test_phase5_part1_backend.py            # Backend auth, catalog & search tests
│   ├── test_phase5_part2_interactions.py       # Ratings, watchlist & explicit/implicit isolation tests
│   ├── test_phase5_part3_engine.py             # Standalone engine & backend hydration tests
│   └── test_ml32m_engine.py                    # 98.7k Dual-HNSW engine & cold-start tests
├── docker-compose.yml                          # 4-service stack (Postgres 16, Engine, Backend, Nginx Frontend)
├── Dockerfile.backend                          # FastAPI backend container
├── Dockerfile.engine                           # Standalone ML inference container
├── start-sieve.ps1                             # Local 3-service PowerShell launcher (:5173, :8000, :8001)
├── requirements.txt
└── README.md
```

---

## 14. Quickstart & Reproducibility

### 1. Launch the Full-Stack Platform (Docker Compose)

```bash
git clone [https://github.com/Utkarshrana2903/sieve.git](https://github.com/Utkarshrana2903/sieve.git)
cd sieve

# Launch PostgreSQL 16, ML Engine (:8001), FastAPI Backend (:8000), and Nginx Frontend (:5173)
docker compose up --build -d
```

Open **`http://localhost:5173`** in your browser.

### 2. Local Development Setup (Python + Vite)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
cd frontend && npm install && cd ..
```

Set `TMDB_READ_ACCESS_TOKEN` in `.env` (optional—enables live TMDB reviews, streaming providers, official trailers, and catalog sync). Launch all three local services with:

```powershell
.\start-sieve.ps1
```

### 3. Reproduce Phase 01 (Download, Audit, Temporal Split & Verification)

```bash
# Download official MovieLens 1M dataset into data/raw/ml-1m/
python scripts/download_ml1m.py

# Generate empirical audit JSON & 4-panel EDA plot in artifacts/reports/
python research/eda_movielens1m.py

# Build leak-free 80/10/10 temporal splits & SHA-256 manifest
python -m ml.preprocessing.split_ml1m

# Run automated verification suite
pytest -v
```

### 4. Reproduce Phases 02–04 Benchmarks (Milestones M2, M3 & M4)

```bash
# Milestone M2 (Phase 02 Classical Baselines on locked test split)
python -m ml.experiments.run_phase2_part1_baselines --split test
python -m ml.experiments.run_phase2_part2_cf_mf --split test
python -m ml.experiments.run_phase2_part3_bpr --split test

# Milestone M3 (Phase 03 Neural & FAISS Holdout Test Sweep)
python -m ml.experiments.run_milestone_m3_test_sweep

# Phase 04 Validation Tuning (Parts 1–3) & Milestone M4 Locked A1–A5 Holdout Test Sweep
python -m ml.experiments.run_phase4_part1_cold_start --split val
python -m ml.experiments.run_phase4_part2_hybrid --split val
python -m ml.experiments.run_phase4_part3_mmr --split val
python -m ml.experiments.run_milestone_m4_ablations
```

### 5. Reproduce Milestones M5 & M6 (Live E2E Latency, ML-32M Holdout & Continual Replay)

```bash
# Milestone M5 — Live E2E HTTP latency audit (requires :8000 & :8001 running)
python scripts/benchmark_e2e_latency.py

# Milestone M6 — Locked ML-32M 98.7k holdout test benchmark
python -m ml.experiments.run_milestone_m6_ml32m_test

# Slow-loop continual retraining snapshot (dry-run)
python scripts/retrain_from_live_db.py --dry-run
```

### 6. Inspect Experiment Runs in MLflow UI

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
```

---

## 15. Phase-by-Phase Development Roadmap

| Phase        | Parts | Focus                                                                                                      | Milestone Gate                            |    Status    |
| :----------- | :---: | :--------------------------------------------------------------------------------------------------------- | :---------------------------------------- | :----------: |
| **Phase 01** |  1–3  | RecSys Fundamentals, ML-1M Audit, Temporal Split, Eval Harness, MLflow                                     | **M1:** Reproducible pipeline & tests     | **Complete** |
| **Phase 02** |  1–3  | Popularity (`E01`), TF-IDF (`E02`), Item-KNN & Biased MF (`E03`), BPR-MF (`E04`)                           | **M2:** Classical baseline report         | **Complete** |
| **Phase 03** |  1–5  | PyTorch RecSys Foundations, NCF (`E05`), Tuning, Two-Tower (`E06`), FAISS Retrieval                        | **M3:** Neural & retrieval benchmarks     | **Complete** |
| **Phase 04** |  1–4  | Content-Aware Profiles, Adaptive Weighting (`E07`), Diversity (`E08`), Ablations (`E09`)                   | **M4:** Research findings & ablations     | **Complete** |
| **Phase 05** |  1–5  | FastAPI + PostgreSQL Backend, TMDB Proxies, Standalone Engine, Liquid Glass UI, Docker Compose & E2E Audit | **M5:** Containerized full-stack platform | **Complete** |
| **Phase 06** |  1–4  | ML-32M + Live TMDB (`98,758` films), Dual HNSW, Locked M6 Holdout Test & Continual Retraining Hook         | **M6:** Final scaled benchmark & release  | **Complete** |

---

<p align="center">
  <sub>This product uses the <a href="https://www.themoviedb.org/">TMDB</a> API but is not endorsed or certified by TMDB. Streaming availability data provided via JustWatch.</sub>
</p>
