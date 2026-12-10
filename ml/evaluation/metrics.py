import math
from typing import Dict, Iterable, List, Optional, Sequence, Set

import numpy as np


# ---------------------------------------------------------------------------
# Axis A — Explicit Rating Prediction Metrics
# ---------------------------------------------------------------------------
def rmse(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def mae(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(yt - yp)))


# ---------------------------------------------------------------------------
# Axis B — Top-K Ranking Metrics (Per-User)
# ---------------------------------------------------------------------------
def precision_at_k(recommended: Sequence[int], relevant: Set[int], k: int = 10) -> float:
    if k <= 0:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def recall_at_k(recommended: Sequence[int], relevant: Set[int], k: int = 10) -> float:
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[int], relevant: Set[int], k: int = 10) -> float:
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(top_k, start=1)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision_at_k(recommended: Sequence[int], relevant: Set[int], k: int = 10) -> float:
    if not relevant or k <= 0:
        return 0.0
    top_k = recommended[:k]
    hits = 0
    precision_sum = 0.0
    for rank, item in enumerate(top_k, start=1):
        if item in relevant:
            hits += 1
            precision_sum += hits / rank
    return precision_sum / min(len(relevant), k)


# ---------------------------------------------------------------------------
# Axis C — Beyond-Relevance Metrics (Coverage, Diversity, Novelty, Popularity)
# ---------------------------------------------------------------------------
def catalog_coverage(all_recs: Iterable[Sequence[int]], catalog_size: int) -> float:
    if catalog_size <= 0:
        return 0.0
    unique_items: Set[int] = set()
    for recs in all_recs:
        unique_items.update(recs)
    return len(unique_items) / catalog_size


def intra_list_diversity(
    recommended: Sequence[int],
    item_vectors: np.ndarray,
) -> float:
    """
    Average pairwise cosine dissimilarity (1 - cos_sim) inside a Top-K list.
    Expects `item_vectors` to be L2-normalized with shape (n_items, dim).
    """
    valid = [i for i in recommended if 0 <= i < item_vectors.shape[0]]
    k = len(valid)
    if k < 2:
        return 0.0
    vecs = item_vectors[valid]
    sim_matrix = vecs @ vecs.T
    # Extract strict upper triangle (i < j)
    tri_idx = np.triu_indices(k, k=1)
    dissimilarities = 1.0 - np.clip(sim_matrix[tri_idx], -1.0, 1.0)
    return float(np.mean(dissimilarities))


def mean_novelty(
    all_recs: Iterable[Sequence[int]],
    train_item_counts: Dict[int, int],
    total_train_interactions: Optional[int] = None,
) -> float:
    """Mean self-information -log2(p(i)) where p(i) = count(i) / total_train_interactions."""
    total = total_train_interactions if total_train_interactions is not None else sum(train_item_counts.values())
    total = max(total, 1)
    scores: List[float] = []
    for recs in all_recs:
        for item in recs:
            p_i = max(train_item_counts.get(item, 0), 1) / total
            scores.append(-math.log2(min(p_i, 1.0)))
    return float(np.mean(scores)) if scores else 0.0


def average_recommendation_popularity(
    all_recs: Iterable[Sequence[int]],
    train_item_counts: Dict[int, int],
) -> float:
    """Average training rating count (ARP) of recommended items."""
    counts = [train_item_counts.get(item, 0) for recs in all_recs for item in recs]
    return float(np.mean(counts)) if counts else 0.0


# ---------------------------------------------------------------------------
# Unified Top-K Evaluation Harness
# ---------------------------------------------------------------------------
def evaluate_top_k(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, Set[int]],
    train_item_counts: Dict[int, int],
    catalog_size: int,
    k: int = 10,
    item_vectors: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Evaluates Top-K recommendations across all users with >= 1 relevant item.
    Guarantees identical aggregation across E01-E09.
    """
    prec_list, rec_list, ndcg_list, ap_list, ild_list = [], [], [], [], []
    eval_recs: List[List[int]] = []

    for user_idx, rel_items in ground_truth.items():
        if not rel_items:
            continue
        recs = recommendations.get(user_idx, [])[:k]
        eval_recs.append(recs)

        prec_list.append(precision_at_k(recs, rel_items, k))
        rec_list.append(recall_at_k(recs, rel_items, k))
        ndcg_list.append(ndcg_at_k(recs, rel_items, k))
        ap_list.append(average_precision_at_k(recs, rel_items, k))
        if item_vectors is not None:
            ild_list.append(intra_list_diversity(recs, item_vectors))

    results = {
        f"precision_at_{k}": float(np.mean(prec_list)) if prec_list else 0.0,
        f"recall_at_{k}": float(np.mean(rec_list)) if rec_list else 0.0,
        f"ndcg_at_{k}": float(np.mean(ndcg_list)) if ndcg_list else 0.0,
        f"map_at_{k}": float(np.mean(ap_list)) if ap_list else 0.0,
        f"coverage_at_{k}": catalog_coverage(eval_recs, catalog_size),
        f"novelty_at_{k}": mean_novelty(eval_recs, train_item_counts),
        f"arp_at_{k}": average_recommendation_popularity(eval_recs, train_item_counts),
        "n_eval_users": float(len(prec_list)),
    }
    if item_vectors is not None:
        results[f"ild_at_{k}"] = float(np.mean(ild_list)) if ild_list else 0.0
    return results