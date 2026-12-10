import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "raw" / "ml-1m"
REPORT_DIR = ROOT_DIR / "artifacts" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_ml1m() -> tuple[pd.DataFrame, pd.DataFrame]:
    ratings = pd.read_csv(
        DATA_DIR / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "movie_id", "rating", "timestamp"],
    )
    movies = pd.read_csv(
        DATA_DIR / "movies.dat",
        sep="::",
        engine="python",
        encoding="latin-1",
        names=["movie_id", "title", "genres"],
    )
    return ratings, movies


def run_eda() -> None:
    ratings, movies = load_ml1m()

    n_ratings = len(ratings)
    n_users = ratings["user_id"].nunique()
    n_active_movies = ratings["movie_id"].nunique()
    n_catalog_movies = len(movies)

    # 1. Sparsity math
    total_cells = n_users * n_active_movies
    density = n_ratings / total_cells
    sparsity = 1.0 - density

    # 2. Long-tail popularity concentration
    movie_counts = ratings["movie_id"].value_counts()
    top_10_share = movie_counts.iloc[:10].sum() / n_ratings
    top_5pct_k = max(1, int(0.05 * len(movie_counts)))
    top_5pct_share = movie_counts.iloc[:top_5pct_k].sum() / n_ratings
    bottom_50pct_k = len(movie_counts) // 2
    bottom_50pct_share = movie_counts.iloc[-bottom_50pct_k:].sum() / n_ratings

    # 3. Rating skew
    rating_dist = (ratings["rating"].value_counts(normalize=True).sort_index() * 100).round(2)
    mean_rating = float(ratings["rating"].mean())
    pos_share = float((ratings["rating"] >= 4).mean() * 100)

    # 4. User activity quantiles
    user_counts = ratings["user_id"].value_counts()
    user_q = {
        "min": int(user_counts.min()),
        "p25": int(user_counts.quantile(0.25)),
        "median": int(user_counts.median()),
        "p75": int(user_counts.quantile(0.75)),
        "max": int(user_counts.max()),
    }

    # 5. Timestamp span (critical for Week 3 temporal splitting)
    ts_min = pd.to_datetime(ratings["timestamp"].min(), unit="s")
    ts_max = pd.to_datetime(ratings["timestamp"].max(), unit="s")

    # 6. Top 5 most-rated movies
    top5 = (
        movie_counts.head(5)
        .rename("count")
        .reset_index()
        .merge(movies[["movie_id", "title"]], on="movie_id", how="left")
    )

    # Print console report
    print("=== Sieve — MovieLens 1M Empirical Audit ===")
    print(f"Ratings:         {n_ratings:,}")
    print(f"Unique Users:    {n_users:,}")
    print(f"Active Movies:   {n_active_movies:,} / {n_catalog_movies:,} in catalog")
    print(f"Density:         {density * 100:.3f}% | Sparsity: {sparsity * 100:.3f}%")
    print(f"Time Range:      {ts_min.date()} -> {ts_max.date()}")
    print(f"\n--- Long-Tail Concentration ---")
    print(f"Top 10 movies:   {top_10_share * 100:.2f}% of all ratings")
    print(f"Top 5% movies:   {top_5pct_share * 100:.2f}% of all ratings ({top_5pct_k} movies)")
    print(f"Bottom 50%:      {bottom_50pct_share * 100:.2f}% of all ratings")
    print(f"\n--- Rating Distribution (Mean = {mean_rating:.3f}, >=4 stars = {pos_share:.2f}%) ---")
    for star, pct in rating_dist.items():
        print(f"  {star} star: {pct:5.2f}%")
    print(f"\n--- User Activity Quantiles ---")
    print(f"  {user_q}")
    print(f"\n--- Top 5 Most-Rated Movies ---")
    for _, row in top5.iterrows():
        print(f"  {row['count']:4d} ratings | {row['title']}")

    # Save structured JSON artifact
    summary = {
        "n_ratings": n_ratings,
        "n_users": n_users,
        "n_active_movies": n_active_movies,
        "n_catalog_movies": n_catalog_movies,
        "density_pct": round(density * 100, 4),
        "sparsity_pct": round(sparsity * 100, 4),
        "top_10_share_pct": round(top_10_share * 100, 2),
        "top_5pct_share_pct": round(top_5pct_share * 100, 2),
        "bottom_50pct_share_pct": round(bottom_50pct_share * 100, 2),
        "mean_rating": round(mean_rating, 4),
        "positive_4plus_pct": round(pos_share, 2),
        "rating_distribution_pct": {str(k): float(v) for k, v in rating_dist.items()},
        "user_activity_quantiles": user_q,
        "time_range": [str(ts_min.date()), str(ts_max.date())],
    }
    json_path = REPORT_DIR / "week2_eda_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Save 4-panel Matplotlib chart
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Sieve — MovieLens 1M Empirical Exploration", fontsize=14, fontweight="bold")

    # Panel 1: Long-tail movie popularity
    axes[0, 0].plot(np.arange(1, len(movie_counts) + 1), movie_counts.values, color="#1f4e79")
    axes[0, 0].fill_between(np.arange(1, len(movie_counts) + 1), movie_counts.values, alpha=0.25, color="#1f4e79")
    axes[0, 0].set_title("Long-Tail Movie Popularity")
    axes[0, 0].set_xlabel("Movie Rank (by rating count)")
    axes[0, 0].set_ylabel("Ratings per Movie")

    # Panel 2: Rating value distribution
    axes[0, 1].bar(rating_dist.index, rating_dist.values, color="#2e75b6")
    axes[0, 1].set_title(f"Rating Skew (Mean = {mean_rating:.2f})")
    axes[0, 1].set_xlabel("Star Rating")
    axes[0, 1].set_ylabel("Percentage of Ratings (%)")
    axes[0, 1].set_xticks([1, 2, 3, 4, 5])

    # Panel 3: User activity histogram (clipped at 95th pct for readability)
    clip_val = int(user_counts.quantile(0.95))
    axes[1, 0].hist(user_counts.clip(upper=clip_val), bins=40, color="#4f81bd", edgecolor="white")
    axes[1, 0].axvline(user_q["median"], color="#c00000", linestyle="--", label=f"Median = {user_q['median']}")
    axes[1, 0].set_title(f"User Activity (clipped at p95 = {clip_val})")
    axes[1, 0].set_xlabel("Ratings per User")
    axes[1, 0].set_ylabel("Number of Users")
    axes[1, 0].legend()

    # Panel 4: Top 10 genres
    genre_counts = movies["genres"].str.split("|").explode().value_counts().head(10)
    axes[1, 1].barh(genre_counts.index[::-1], genre_counts.values[::-1], color="#5b9bd5")
    axes[1, 1].set_title("Top 10 Movie Genres in Catalog")
    axes[1, 1].set_xlabel("Number of Movies")

    plt.tight_layout()
    plot_path = REPORT_DIR / "week2_eda.png"
    plt.savefig(plot_path, dpi=150)
    print(f"\n[saved] Summary JSON -> {json_path}")
    print(f"[saved] EDA Chart    -> {plot_path}")


if __name__ == "__main__":
    run_eda()