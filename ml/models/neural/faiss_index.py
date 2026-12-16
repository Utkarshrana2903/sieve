import os
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import faiss
import numpy as np


def _as_f32_contiguous(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return np.ascontiguousarray(arr, dtype=np.float32)


class FAISSRetriever:
    """Phase 03, Part 5 — FAISS Inner-Product / Cosine ANN index wrapper for Sieve Stage-1 retrieval."""

    def __init__(
        self,
        index_type: str = "flat_ip",
        nlist: int = 64,
        nprobe: int = 8,
        hnsw_m: int = 32,
        ef_construction: int = 100,
        ef_search: int = 64,
    ) -> None:
        if index_type not in ("flat_ip", "ivf_flat", "hnsw_flat"):
            raise ValueError("index_type must be 'flat_ip', 'ivf_flat', or 'hnsw_flat'")

        self.index_type = index_type
        self.nlist = int(nlist)
        self.nprobe = int(nprobe)
        self.hnsw_m = int(hnsw_m)
        self.ef_construction = int(ef_construction)
        self.ef_search = int(ef_search)

        self.dim_: int = 0
        self.n_items_: int = 0
        self.build_ms_: float = 0.0
        self._quantizer: Optional[faiss.Index] = None  # Keep alive for IVFFlat on Windows
        self.index_: Optional[faiss.Index] = None

    def build(self, item_embeddings: np.ndarray) -> "FAISSRetriever":
        vecs = _as_f32_contiguous(item_embeddings)
        self.n_items_, self.dim_ = vecs.shape

        t0 = time.perf_counter()
        if self.index_type == "flat_ip":
            index = faiss.IndexFlatIP(self.dim_)
            index.add(vecs)
        elif self.index_type == "ivf_flat":
            eff_nlist = min(self.nlist, max(1, self.n_items_ // 10))
            self._quantizer = faiss.IndexFlatIP(self.dim_)
            index = faiss.IndexIVFFlat(
                self._quantizer, self.dim_, eff_nlist, faiss.METRIC_INNER_PRODUCT
            )
            index.train(vecs)
            index.add(vecs)
            index.nprobe = min(self.nprobe, eff_nlist)
        else:
            index = faiss.IndexHNSWFlat(self.dim_, self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = self.ef_construction
            index.add(vecs)
            index.hnsw.efSearch = self.ef_search

        self.build_ms_ = (time.perf_counter() - t0) * 1000.0
        self.index_ = index
        return self

    def set_search_params(self, nprobe: Optional[int] = None, ef_search: Optional[int] = None) -> None:
        assert self.index_ is not None, "Call build() before set_search_params()."
        if self.index_type == "ivf_flat" and nprobe is not None:
            self.nprobe = int(nprobe)
            self.index_.nprobe = self.nprobe
        if self.index_type == "hnsw_flat" and ef_search is not None:
            self.ef_search = int(ef_search)
            self.index_.hnsw.efSearch = self.ef_search

    def search(self, query_vectors: np.ndarray, k: int = 100) -> Tuple[np.ndarray, np.ndarray]:
        assert self.index_ is not None, "Call build() before search()."
        q = _as_f32_contiguous(query_vectors)
        eff_k = min(int(k), self.n_items_)
        scores, indices = self.index_.search(q, eff_k)
        return scores, indices

    def recommend_for_users(
        self,
        user_embeddings: np.ndarray,
        user_indices: List[int],
        seen_by_user: Dict[int, Set[int]],
        k: int = 100,
    ) -> Dict[int, List[int]]:
        """Retrieve Top-K unseen item indices per user via FAISS, over-fetching to absorb seen masks."""
        assert self.index_ is not None, "Call build() before recommend_for_users()."
        recs: Dict[int, List[int]] = {}

        for u in user_indices:
            seen = seen_by_user.get(u, set())
            fetch_k = min(self.n_items_, k + len(seen) + 16)
            q = _as_f32_contiguous(user_embeddings[u])
            _, ids = self.index_.search(q, fetch_k)
            filtered = [int(i) for i in ids[0] if i >= 0 and int(i) not in seen][:k]
            recs[u] = filtered

        return recs

    def save(self, path: Path) -> None:
        assert self.index_ is not None, "Call build() before save()."
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index_, str(path))

    @classmethod
    def load(cls, path: Path, index_type: str = "flat_ip") -> "FAISSRetriever":
        retriever = cls(index_type=index_type)
        retriever.index_ = faiss.read_index(str(path))
        retriever.dim_ = int(retriever.index_.d)
        retriever.n_items_ = int(retriever.index_.ntotal)
        return retriever

    def serialized_size_mb(self) -> float:
        """Exact serialized index footprint in megabytes."""
        assert self.index_ is not None, "Call build() before serialized_size_mb()."
        with tempfile.NamedTemporaryFile(suffix=".faiss", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            faiss.write_index(self.index_, tmp_path)
            return os.path.getsize(tmp_path) / (1024.0 * 1024.0)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


def compute_ann_recall_parity(ann_ids: np.ndarray, exact_ids: np.ndarray) -> float:
    """Average fraction of IndexFlatIP exact Top-K items recovered by an ANN index."""
    n_queries, k = exact_ids.shape
    overlaps = []
    for row in range(n_queries):
        exact_set = set(int(x) for x in exact_ids[row] if x >= 0)
        ann_set = set(int(x) for x in ann_ids[row] if x >= 0)
        overlaps.append(len(exact_set & ann_set) / max(len(exact_set), 1))
    return float(np.mean(overlaps)) if overlaps else 0.0


def benchmark_single_query_latency(
    retriever: FAISSRetriever,
    query_vectors: np.ndarray,
    k: int = 100,
    n_warmup: int = 100,
    n_timed: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Rigorous Axis-D single-query (batch=1) latency benchmark after explicit warm-up."""
    q_all = _as_f32_contiguous(query_vectors)
    rng = np.random.default_rng(seed)
    n_pool = q_all.shape[0]

    warm_idx = rng.integers(0, n_pool, size=n_warmup)
    for idx in warm_idx:
        retriever.search(q_all[idx : idx + 1], k=k)

    timed_idx = rng.integers(0, n_pool, size=n_timed)
    latencies_ms = np.empty(n_timed, dtype=np.float64)
    for pos, idx in enumerate(timed_idx):
        q = q_all[idx : idx + 1]
        t0 = time.perf_counter()
        retriever.search(q, k=k)
        latencies_ms[pos] = (time.perf_counter() - t0) * 1000.0

    mean_ms = float(np.mean(latencies_ms))
    return {
        "p50_ms": round(float(np.percentile(latencies_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(latencies_ms, 95)), 4),
        "p99_ms": round(float(np.percentile(latencies_ms, 99)), 4),
        "mean_ms": round(mean_ms, 4),
        "qps": round(1000.0 / max(mean_ms, 1e-9), 1),
    }