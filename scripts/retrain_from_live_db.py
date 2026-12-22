"""Phase 06, Part 3 — Slow-Loop Continual Retraining CLI Hook (Live Explicit Ratings + ML-32M Replay)."""
import argparse
import sqlite3
from pathlib import Path
from typing import Optional

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB = ROOT_DIR / "artifacts" / "sieve_dev.db"
DEFAULT_ML32M_TRAIN = ROOT_DIR / "data" / "processed" / "ml-32m" / "train.parquet"
DEFAULT_OUT = ROOT_DIR / "data" / "processed" / "ml-32m" / "continual_replay_train.parquet"


def load_live_explicit_ratings(db_path: Path) -> pd.DataFrame:
    """Read strictly explicit star ratings from live DB (never interaction_events or reviews)."""
    if not db_path.exists():
        raise FileNotFoundError(f"Live database not found at {db_path}")
    conn = sqlite3.connect(str(db_path))
    try:
        df = pd.read_sql_query(
            """
            SELECT
                r.user_id AS live_user_id,
                r.movie_id AS movie_id,
                r.rating AS rating,
                strftime('%s', r.updated_at) AS timestamp
            FROM ratings r
            WHERE r.rating IS NOT NULL
            """,
            conn,
        )
    finally:
        conn.close()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0).astype("int64")
    return df


def build_replay_dataset(
    db_path: Path,
    replay_source: Path,
    replay_sample_n: int,
    output_path: Optional[Path],
    seed: int = 42,
) -> dict:
    live_df = load_live_explicit_ratings(db_path)
    base_df = pd.read_parquet(replay_source, columns=["user_idx", "movie_id", "rating", "timestamp"])

    max_base_user = int(base_df["user_idx"].max())
    live_df = live_df.copy()
    live_df["user_idx"] = max_base_user + 1 + live_df["live_user_id"].astype("int64")
    live_df["source"] = "live_explicit"

    n_sample = min(replay_sample_n, len(base_df))
    replay_df = base_df.sample(n=n_sample, random_state=seed).copy()
    replay_df["source"] = "ml32m_replay"

    cols = ["user_idx", "movie_id", "rating", "timestamp", "source"]
    merged = pd.concat([replay_df[cols], live_df[cols]], ignore_index=True)

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(output_path, index=False)

    return {
        "live_explicit_ratings": int(len(live_df)),
        "live_unique_users": int(live_df["live_user_id"].nunique()) if len(live_df) else 0,
        "ml32m_replay_rows": int(len(replay_df)),
        "combined_rows": int(len(merged)),
        "output_written": str(output_path) if output_path else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export live explicit ratings + ML-32M replay buffer for continual E06c retraining")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--replay-source", type=Path, default=DEFAULT_ML32M_TRAIN)
    parser.add_argument("--replay-sample", type=int, default=250_000)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dry-run", action="store_true", help="Inspect live explicit ratings and replay stats without writing parquet")
    args = parser.parse_args()

    stats = build_replay_dataset(
        db_path=args.db,
        replay_source=args.replay_source,
        replay_sample_n=args.replay_sample,
        output_path=None if args.dry_run else args.output,
    )
    print("=== Sieve Continual Retraining Snapshot ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
