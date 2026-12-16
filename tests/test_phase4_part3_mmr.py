import numpy as np

from ml.models.hybrid.mmr import MMRReranker


def _mean_ild(item_ids, vecs: np.ndarray) -> float:
    sub = vecs[list(item_ids)]
    sim = sub @ sub.T
    k = len(item_ids)
    triu = sim[np.triu_indices(k, k=1)]
    return float(np.mean(1.0 - triu))


def test_mmr_matches_worked_maya_rank2_example():
    # Item 0: The Matrix = [1.0, 0.0]
    # Item 1: Dark City  = [0.90, sqrt(1 - 0.90^2)] -> cos(0, 1) = 0.90
    # Item 2: Memento    = [0.25, sqrt(1 - 0.25^2)] -> cos(0, 2) = 0.25
    vecs = np.array(
        [
            [1.0, 0.0],
            [0.90, np.sqrt(1.0 - 0.90**2)],
            [0.25, np.sqrt(1.0 - 0.25**2)],
        ],
        dtype=np.float32,
    )
    reranker = MMRReranker(vecs)
    cand_ids = [0, 1, 2]
    norm_rel = [1.00, 0.92, 0.86]

    # Pure relevance (lam=1.0) -> Dark City (#1) beats Memento (#2)
    pure = reranker.rerank_single(cand_ids, norm_rel, k=3, lam=1.00, pre_normalized=True)
    assert pure == [0, 1, 2]

    # MMR (lam=0.70): Dark City = 0.374, Memento = 0.527 -> Memento wins Rank #2
    diversified = reranker.rerank_single(cand_ids, norm_rel, k=3, lam=0.70, pre_normalized=True)
    assert diversified[:2] == [0, 2]


def test_mmr_lambda_1_matches_pure_ranking_and_masks_seen():
    rng = np.random.default_rng(7)
    vecs = np.abs(rng.standard_normal((20, 8))).astype(np.float32)
    scores = rng.standard_normal((2, 20)).astype(np.float32)
    seen = {0: {0, 1, 2}, 1: {5, 6}}

    reranker = MMRReranker(vecs)
    recs = reranker.rerank_from_score_matrix(scores, [0, 1], seen_by_user=seen, k=10, candidate_m=15, lam=1.00)

    for u in (0, 1):
        assert len(recs[u]) == 10
        assert set(recs[u]).isdisjoint(seen[u])
        row = scores[u].copy()
        row[list(seen[u])] = -np.inf
        expected = np.argsort(-row, kind="mergesort")[:10].tolist()
        assert recs[u] == expected


def test_mmr_increases_intra_list_diversity_monotonically():
    # 5 near-clones in Cluster A (top relevance) + 5 distinct items in Cluster B (slightly lower relevance)
    vecs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.99, 0.14, 0.0, 0.0],
            [0.98, 0.20, 0.0, 0.0],
            [0.97, 0.24, 0.0, 0.0],
            [0.96, 0.28, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.707, 0.707, 0.0],
            [0.0, 0.0, 0.707, 0.707],
        ],
        dtype=np.float32,
    )
    scores = np.array([1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.78, 0.76, 0.74, 0.72], dtype=np.float32)
    reranker = MMRReranker(vecs)

    ild_100 = _mean_ild(reranker.rerank_single(range(10), scores, k=5, lam=1.00), reranker.item_vectors)
    ild_075 = _mean_ild(reranker.rerank_single(range(10), scores, k=5, lam=0.75), reranker.item_vectors)
    ild_050 = _mean_ild(reranker.rerank_single(range(10), scores, k=5, lam=0.50), reranker.item_vectors)

    assert ild_050 >= ild_075 > ild_100