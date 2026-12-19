import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG = ROOT_DIR / "ml" / "config" / "base_ml32m.yaml"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw_ml32m(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(
        raw_dir / "ratings.csv",
        dtype={
            "userId": "int32",
            "movieId": "int32",
            "rating": "float32",
            "timestamp": "int64",
        },
    ).rename(columns={"userId": "user_id", "movieId": "movie_id"})
    ratings = ratings.drop_duplicates(subset=["user_id", "movie_id"], keep="last").reset_index(drop=True)

    movies = pd.read_csv(raw_dir / "movies.csv").rename(columns={"movieId": "movie_id"})
    movies["movie_id"] = movies["movie_id"].astype("int32")

    links = pd.read_csv(
        raw_dir / "links.csv",
        dtype={"movieId": "int32", "imdbId": "string", "tmdbId": "Int64"},
    ).rename(columns={"movieId": "movie_id", "imdbId": "imdb_id", "tmdbId": "tmdb_id"})
    movies = movies.merge(links, on="movie_id", how="left")

    tags_path = raw_dir / "tags.csv"
    if tags_path.exists():
        tags = pd.read_csv(
            tags_path,
            dtype={"userId": "int32", "movieId": "int32", "tag": "string", "timestamp": "int64"},
        ).rename(columns={"userId": "user_id", "movieId": "movie_id"})
    else:
        tags = pd.DataFrame(columns=["user_id", "movie_id", "tag", "timestamp"])

    return ratings, movies, tags


def per_user_temporal_split(
    ratings: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronologically splits each user's history into train / val / test."""
    df = ratings.sort_values(["user_id", "timestamp", "movie_id"], kind="mergesort").reset_index(drop=True)

    grp = df.groupby("user_id", sort=False)
    pos = grp.cumcount().to_numpy(dtype=np.int32)
    counts = grp["movie_id"].transform("count").to_numpy(dtype=np.int32)

    n_train = np.floor(counts * train_ratio).astype(np.int32)
    n_val = np.maximum(1, np.floor(counts * val_ratio).astype(np.int32))
    n_train = np.where(n_train + n_val >= counts, counts - n_val - 1, n_train)

    is_train = pos < n_train
    is_val = (pos >= n_train) & (pos < n_train + n_val)
    is_test = pos >= (n_train + n_val)

    return (
        df.loc[is_train].reset_index(drop=True),
        df.loc[is_val].reset_index(drop=True),
        df.loc[is_test].reset_index(drop=True),
    )


def aggregate_train_safe_tags(
    tags: pd.DataFrame,
    train_df: pd.DataFrame,
    max_tags_per_movie: int = 12,
) -> pd.Series:
    """Keep only tags applied on or before each user's last training timestamp."""
    if tags.empty:
        return pd.Series(dtype="string")

    user_max_ts = train_df.groupby("user_id", sort=False)["timestamp"].max()
    t = tags.dropna(subset=["tag"]).copy()
    t["user_cutoff"] = t["user_id"].map(user_max_ts)
    t = t[t["user_cutoff"].notna() & (t["timestamp"] <= t["user_cutoff"])]
    if t.empty:
        return pd.Series(dtype="string")

    t["tag_norm"] = t["tag"].str.strip().str.lower()
    t = t[t["tag_norm"].str.len().between(2, 40)]

    counts = (
        t.groupby(["movie_id", "tag_norm"], sort=False)
        .size()
        .reset_index(name="cnt")
        .sort_values(["movie_id", "cnt", "tag_norm"], ascending=[True, False, True])
    )
    top_tags = (
        counts.groupby("movie_id", sort=False)["tag_norm"]
        .apply(lambda s: "|".join(s.head(max_tags_per_movie).tolist()))
    )
    return top_tags


def run_split(config_path: Path = DEFAULT_CONFIG) -> dict:
    t0 = time.perf_counter()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw_dir = ROOT_DIR / cfg["dataset"]["raw_dir"]
    out_dir = ROOT_DIR / cfg["dataset"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading raw MovieLens 32M CSVs...")
    ratings, movies, tags = load_raw_ml32m(raw_dir)

    print(f"[2/4] Running per-user temporal split on {len(ratings):,} ratings...")
    train_df, val_df, test_df = per_user_temporal_split(
        ratings,
        train_ratio=float(cfg["dataset"]["train_ratio"]),
        val_ratio=float(cfg["dataset"]["val_ratio"]),
    )
    del ratings

    print("[3/4] Fitting train-only ID maps, stats, and leak-free tags...")
    train_users = np.sort(train_df["user_id"].unique())
    train_items = np.sort(train_df["movie_id"].unique())
    user2idx = {int(u): idx for idx, u in enumerate(train_users.tolist())}
    item2idx = {int(m): idx for idx, m in enumerate(train_items.tolist())}

    for split_df in (train_df, val_df, test_df):
        split_df["user_idx"] = split_df["user_id"].map(user2idx).fillna(-1).astype("int32")
        split_df["item_idx"] = split_df["movie_id"].map(item2idx).fillna(-1).astype("int32")

    movies["item_idx"] = movies["movie_id"].map(item2idx).fillna(-1).astype("int32")
    movies["release_year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$")[0].astype("float32")

    # Train-only popularity and rating summary (zero leakage)
    item_stats = train_df.groupby("movie_id", sort=False)["rating"].agg(["count", "mean"])
    movies["train_rating_count"] = (
        movies["movie_id"].map(item_stats["count"]).fillna(0).astype("int32")
    )
    movies["train_avg_rating"] = (
        movies["movie_id"].map(item_stats["mean"]).fillna(0.0).astype("float32")
    )

    top_tags = aggregate_train_safe_tags(tags, train_df)
    movies["ml_tags"] = movies["movie_id"].map(top_tags).fillna("").astype("string")

    print("[4/4] Writing Parquet splits, ID maps, and SHA-256 manifest...")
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
        json.dumps({"user2idx": user2idx, "item2idx": item2idx}, separators=(",", ":")),
        encoding="utf-8",
    )

    rel_thresh = float(cfg["evaluation"]["relevance_threshold"])
    combined_hash = hashlib.sha256(
        (sha256_file(train_path) + sha256_file(val_path) + sha256_file(test_path)).encode()
    ).hexdigest()[:16]

    manifest = {
        "dataset": cfg["dataset"]["name"],
        "split_protocol": cfg["dataset"]["split_protocol"],
        "split_hash": combined_hash,
        "n_train": int(len(train_df)),
        "n_val": int(len(val_df)),
        "n_test": int(len(test_df)),
        "n_train_users": int(len(user2idx)),
        "n_train_items": int(len(item2idx)),
        "n_catalog_movies": int(len(movies)),
        "n_movies_with_tmdb_id": int(movies["tmdb_id"].notna().sum()),
        "val_unseen_item_interactions": int((val_df["item_idx"] == -1).sum()),
        "test_unseen_item_interactions": int((test_df["item_idx"] == -1).sum()),
        "val_users_with_pos_4plus": int(val_df[val_df["rating"] >= rel_thresh]["user_idx"].nunique()),
        "test_users_with_pos_4plus": int(test_df[test_df["rating"] >= rel_thresh]["user_idx"].nunique()),
        "train_global_mean_rating": round(float(train_df["rating"].mean()), 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("=== Sieve — Temporal Split Complete (ML-32M) ===")
    for k, v in manifest.items():
        print(f"  {k}: {v}")
    return manifest


if __name__ == "__main__":
    run_split()