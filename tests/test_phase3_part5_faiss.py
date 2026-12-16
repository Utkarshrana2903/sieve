from pathlib import Path

import numpy as np

from ml.models.neural.faiss_index import (
    FAISSRetriever,
    benchmark_single_query_latency,
    compute_ann_recall_parity,
)


def _unit_vectors(n: int, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim), dtype=np.float32)
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def test_faiss_flat_ip_matches_numpy_exact_dot_product():
    items = _unit_vectors(200, 16, seed=1)
    queries = _unit_vectors(10, 16, seed=2)

    flat = FAISSRetriever(index_type="flat_ip").build(items)
    _, faiss_ids = flat.search(queries, k=10)

    exact_scores = queries @ items.T
    numpy_ids = np.argsort(-exact_scores, axis=1)[:, :10]
    assert np.array_equal(faiss_ids, numpy_ids)


def test_faiss_ivf_and_hnsw_high_recall_and_save_load(tmp_path: Path):
    items = _unit_vectors(500, 16, seed=7)
    queries = _unit_vectors(25, 16, seed=8)

    flat = FAISSRetriever(index_type="flat_ip").build(items)
    _, exact_ids = flat.search(queries, k=20)

    ivf = FAISSRetriever(index_type="ivf_flat", nlist=16, nprobe=8).build(items)
    _, ivf_ids = ivf.search(queries, k=20)
    assert compute_ann_recall_parity(ivf_ids, exact_ids) >= 0.90

    hnsw = FAISSRetriever(index_type="hnsw_flat", hnsw_m=32, ef_construction=100, ef_search=64).build(items)
    _, hnsw_ids = hnsw.search(queries, k=20)
    assert compute_ann_recall_parity(hnsw_ids, exact_ids) >= 0.95

    save_path = tmp_path / "test_hnsw.faiss"
    hnsw.save(save_path)
    loaded = FAISSRetriever.load(save_path, index_type="hnsw_flat")
    loaded.set_search_params(ef_search=64)
    _, loaded_ids = loaded.search(queries, k=20)
    assert np.array_equal(hnsw_ids, loaded_ids)


def test_faiss_recommend_masks_seen_items_and_benchmarks_latency():
    items = _unit_vectors(100, 16, seed=11)
    users = _unit_vectors(5, 16, seed=12)

    flat = FAISSRetriever(index_type="flat_ip").build(items)
    seen = {0: {0, 1, 2, 3, 4}, 1: {10, 20, 30}}
    recs = flat.recommend_for_users(users, user_indices=[0, 1], seen_by_user=seen, k=10)

    for u in (0, 1):
        assert len(recs[u]) == 10
        assert set(recs[u]).isdisjoint(seen[u])

    lat = benchmark_single_query_latency(flat, users, k=10, n_warmup=5, n_timed=20, seed=42)
    assert lat["p50_ms"] >= 0.0 and lat["p95_ms"] >= lat["p50_ms"] and lat["qps"] > 0.0