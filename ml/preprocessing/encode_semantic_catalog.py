import argparse
import time
from pathlib import Path
from typing import List, Optional

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed" / "ml-32m"
MODELS_DIR = ROOT_DIR / "artifacts" / "models"

DEFAULT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
DEFAULT_UNIFIED_CATALOG = PROC_DIR / "catalog_unified.parquet"
DEFAULT_OUTPUT_NPZ = MODELS_DIR / "ml32m_semantic_embeddings.npz"
DEFAULT_SEMANTIC_FAISS = MODELS_DIR / "ml32m_semantic_hnsw.faiss"


class SemanticCatalogEncoder:
    """Reusable BGE-small encoder for full-catalog & incremental daily release encoding."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: Optional[str] = None,
        use_fp16: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_name, device=self.device)
        if use_fp16 and self.device == "cuda":
            self.model.half()

    def encode_texts(
        self, texts: List[str], batch_size: int = 256, show_progress: bool = True
    ) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.ascontiguousarray(vecs, dtype=np.float32)


def build_semantic_hnsw_index(
    embeddings_f32: np.ndarray, m: int = 32, ef_construction: int = 128
) -> faiss.Index:
    dim = int(embeddings_f32.shape[1])
    index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = 64
    index.add(np.ascontiguousarray(embeddings_f32, dtype=np.float32))
    return index


def run_encode(args: argparse.Namespace) -> Path:
    t0 = time.perf_counter()
    catalog_path = Path(args.catalog) if args.catalog else DEFAULT_UNIFIED_CATALOG
    if not catalog_path.exists():
        raise FileNotFoundError(f"Missing {catalog_path}. Complete Step 1 TMDB sync first.")

    df = pd.read_parquet(catalog_path)
    titles = df["title"].fillna("Unknown Movie").astype(str).tolist()
    raw_texts = df["semantic_text"].fillna("").astype(str).tolist()
    texts = [t if t.strip() else titles[i] for i, t in enumerate(raw_texts)]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[encode] Encoding {len(texts):,} movies with {args.model_name} on {device}...")
    encoder = SemanticCatalogEncoder(model_name=args.model_name, device=device)
    vecs_f32 = encoder.encode_texts(texts, batch_size=args.batch_size, show_progress=True)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_npz = Path(args.output) if args.output else DEFAULT_OUTPUT_NPZ
    np.savez_compressed(
        out_npz,
        movie_ids=df["movie_id"].to_numpy(dtype=np.int64),
        item_indices=df["item_idx"].to_numpy(dtype=np.int32),
        embeddings=vecs_f32.astype(np.float16),
        model_name=np.array(args.model_name),
        catalog_source=np.array(catalog_path.name),
    )
    print(f"[saved] {out_npz} | shape={vecs_f32.shape} (fp16) | size={out_npz.stat().st_size / 1e6:.1f} MB")

    if not args.skip_faiss:
        print("[faiss] Building 384-d semantic HNSW index...")
        t_idx = time.perf_counter()
        sem_index = build_semantic_hnsw_index(vecs_f32)
        out_faiss = Path(args.faiss_output) if args.faiss_output else DEFAULT_SEMANTIC_FAISS
        faiss.write_index(sem_index, str(out_faiss))
        print(
            f"[saved] {out_faiss} | ntotal={sem_index.ntotal:,} | "
            f"build={time.perf_counter() - t_idx:.1f}s | size={out_faiss.stat().st_size / 1e6:.1f} MB"
        )

    print(f"[done] Semantic catalog encoding finished in {time.perf_counter() - t0:.1f}s")
    return out_npz


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode unified Sieve catalog into dense semantic vectors")
    parser.add_argument("--catalog", type=str, default="")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--faiss-output", type=str, default="")
    parser.add_argument("--skip-faiss", action="store_true")
    args = parser.parse_args()
    run_encode(args)


if __name__ == "__main__":
    main()