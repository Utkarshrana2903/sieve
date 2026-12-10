import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = ROOT_DIR / "ml" / "config" / "base_ml1m.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 64), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw_ml1m(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(
        raw_dir / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    movies = pd.read_csv(
        raw_dir / "movies.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["movie_id", "title", "genres"],
    )
    # Remove any exact duplicates deterministically
    ratings = ratings.drop_duplicates(subset=["user_id", "movie_id"], keep="last").reset_index(drop=True)
    return ratings, movies


def per_user_temporal_split(
    ratings: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronologically splits each user's history into train / val / test."""
    df = ratings.sort_values(["user_id", "timestamp", "movie_id"]).reset_index(drop=True)

    # Vectorized per-user position and count
    grp = df.groupby("user_id", sort=False)
    pos = grp.cumcount().to_numpy()
    counts = grp["movie_id"].transform("count").to_numpy()

    n_train = np.floor(counts * train_ratio).astype(int)
    n_val = np.maximum(1, np.floor(counts * val_ratio).astype(int))
    # Guarantee at least 1 test interaction per user
    n_train = np.where(n_train + n_val >= counts, counts - n_val - 1, n_train)

    is_train = pos < n_train
    is_val = (pos >= n_train) & (pos < n_train + n_val)
    is_test = pos >= (n_train + n_val)

    train_df = df[is_train].reset_index(drop=True)
    val_df = df[is_val].reset_index(drop=True)
    test_df = df[is_test].reset_index(drop=True)
    return train_df, val_df, test_df


def run_split(config_path: Path = DEFAULT_CONFIG) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw_dir = ROOT_DIR / cfg["dataset"]["raw_dir"]
    out_dir = ROOT_DIR / cfg["dataset"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    ratings, movies = load_raw_ml1m(raw_dir)
    train_df, val_df, test_df = per_user_temporal_split(
        ratings,
        train_ratio=cfg["dataset"]["train_ratio"],
        val_ratio=cfg["dataset"]["val_ratio"],
    )

    # Fit ID mappings STRICTLY on train (zero leakage)
    train_users = sorted(train_df["user_id"].unique().tolist())
    train_items = sorted(train_df["movie_id"].unique().tolist())
    user2idx = {int(u): idx for idx, u in enumerate(train_users)}
    item2idx = {int(m): idx for idx, m in enumerate(train_items)}

    for split_df in (train_df, val_df, test_df):
        split_df["user_idx"] = split_df["user_id"].map(user2idx).fillna(-1).astype(int)
        split_df["item_idx"] = split_df["movie_id"].map(item2idx).fillna(-1).astype(int)

    movies["item_idx"] = movies["movie_id"].map(item2idx).fillna(-1).astype(int)
    movies["release_year"] = (
        movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype(float)
    )

    # Save versioned artifacts
    train_path = out_dir / "train.parquet"
    val_path = out_dir / "val.parquet"
    test_path = out_dir / "test.parquet"
    movies_path = out_dir / "movies.parquet"
    mappings_path = out_dir / "id_mappings.json"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)
    movies.to_parquet(movies_path, index=False)
    mappings_path.write_text(
        json.dumps({"user2idx": user2idx, "item2idx": item2idx}, indent=2),
        encoding="utf-8",
    )

    rel_thresh = float(cfg["evaluation"]["relevance_threshold"])
    val_cold_items = int((val_df["item_idx"] == -1).sum())
    test_cold_items = int((test_df["item_idx"] == -1).sum())

    # Combined split hash for MLflow reproducibility
    combined_hash = hashlib.sha256(
        (sha256_file(train_path) + sha256_file(val_path) + sha256_file(test_path)).encode()
    ).hexdigest()[:16]

    manifest = {
        "dataset": cfg["dataset"]["name"],
        "split_protocol": cfg["dataset"]["split_protocol"],
        "split_hash": combined_hash,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "n_train_users": len(user2idx),
        "n_train_items": len(item2idx),
        "n_catalog_movies": len(movies),
        "val_unseen_item_interactions": val_cold_items,
        "test_unseen_item_interactions": test_cold_items,
        "val_users_with_pos_4plus": int(val_df[val_df["rating"] >= rel_thresh]["user_idx"].nunique()),
        "test_users_with_pos_4plus": int(test_df[test_df["rating"] >= rel_thresh]["user_idx"].nunique()),
        "train_global_mean_rating": round(float(train_df["rating"].mean()), 4),
    }

    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== Sieve — Temporal Split Complete (ML-1M) ===")
    for k, v in manifest.items():
        print(f"  {k}: {v}")
    return manifest


if __name__ == "__main__":
    run_split()