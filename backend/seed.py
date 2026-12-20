import argparse
import asyncio
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import ROOT_DIR, get_settings
from backend.database import AsyncSessionLocal, Base, engine
from backend.models import Movie

YEAR_RE = re.compile(r"\((\d{4})\)\s*$")
DEFAULT_ML32M_CATALOG = ROOT_DIR / "data" / "processed" / "ml-32m" / "catalog_unified.parquet"


def parse_release_year(title: str) -> Optional[int]:
    m = YEAR_RE.search(str(title).strip())
    return int(m.group(1)) if m else None


def parse_genres(genres_raw: Any) -> Tuple[List[str], str]:
    if genres_raw is None or (isinstance(genres_raw, float) and pd.isna(genres_raw)):
        return [], ""
    parts = [
        g.strip()
        for g in str(genres_raw).split("|")
        if g.strip() and g.strip() != "(no genres listed)"
    ]
    search_str = f"|{'|'.join(g.lower() for g in parts)}|" if parts else ""
    return parts, search_str


def _opt_int(val: Any) -> Optional[int]:
    if val is None or pd.isna(val):
        return None
    return int(val)


def _opt_str(val: Any, max_len: Optional[int] = None) -> Optional[str]:
    if val is None or pd.isna(val):
        return None
    s = str(val).strip()
    if not s:
        return None
    return s[:max_len] if max_len else s


async def seed_movies_from_parquet(db: AsyncSession, processed_dir: Path) -> Tuple[int, int]:
    """Idempotently load MovieLens 1M catalog movies + train-only rating stats (used by Phase 5 tests)."""
    movies_df = pd.read_parquet(processed_dir / "movies.parquet")
    train_df = pd.read_parquet(processed_dir / "train.parquet")

    train_active = train_df[train_df["item_idx"] >= 0]
    stats = (
        train_active.groupby("item_idx")["rating"]
        .agg(["count", "mean"])
        .to_dict(orient="index")
    )

    existing_res = await db.execute(select(Movie.id))
    existing_ids = set(existing_res.scalars().all())

    id_col = "movie_id" if "movie_id" in movies_df.columns else "movieId"
    to_insert: List[Movie] = []

    for row in movies_df.itertuples(index=False):
        mid = int(getattr(row, id_col))
        if mid in existing_ids:
            continue
        item_idx = int(getattr(row, "item_idx", -1))
        title = str(getattr(row, "title"))
        genres_list, genres_search = parse_genres(getattr(row, "genres", ""))
        item_stat = stats.get(item_idx) if item_idx >= 0 else None

        to_insert.append(
            Movie(
                id=mid,
                item_idx=item_idx,
                source="ml1m",
                title=title,
                release_year=parse_release_year(title),
                genres=genres_list,
                genres_search=genres_search,
                train_rating_count=int(item_stat["count"]) if item_stat else 0,
                avg_rating=round(float(item_stat["mean"]), 3) if item_stat else 0.0,
                poster_url=None,
            )
        )

    if to_insert:
        db.add_all(to_insert)
        await db.commit()

    return len(to_insert), len(existing_ids) + len(to_insert)


async def seed_unified_catalog_from_parquet(
    db: AsyncSession,
    catalog_path: Path = DEFAULT_ML32M_CATALOG,
    batch_size: int = 2000,
) -> Tuple[int, int]:
    """Idempotently bulk-load the 98,758-movie ML-32M + TMDB unified catalog in batches."""
    df = pd.read_parquet(catalog_path)

    existing_res = await db.execute(select(Movie.id))
    existing_ids = set(existing_res.scalars().all())

    batch: List[Dict[str, Any]] = []
    inserted = 0

    for row in df.itertuples(index=False):
        mid = int(row.movie_id)
        if mid in existing_ids:
            continue

        title = _opt_str(getattr(row, "title", None), 255) or f"Movie {mid}"
        genres_list, genres_search = parse_genres(getattr(row, "genres", ""))
        release_year = _opt_int(getattr(row, "release_year", None))
        if release_year is None:
            release_year = parse_release_year(getattr(row, "ml_title", title))

        avg_val = getattr(row, "train_avg_rating", 0.0)
        pop_val = getattr(row, "tmdb_popularity", 0.0)
        vote_avg_val = getattr(row, "tmdb_vote_avg", 0.0)

        batch.append(
            {
                "id": mid,
                "tmdb_id": _opt_int(getattr(row, "tmdb_id", None)),
                "item_idx": int(getattr(row, "item_idx", -1)),
                "source": _opt_str(getattr(row, "source", "ml32m"), 32) or "ml32m",
                "title": title,
                "release_date": _opt_str(getattr(row, "release_date", None), 16),
                "release_year": release_year,
                "genres": genres_list,
                "genres_search": genres_search[:255],
                "overview": _opt_str(getattr(row, "overview", None)),
                "director": _opt_str(getattr(row, "director", None), 255),
                "top_cast": _opt_str(getattr(row, "top_cast", None), 512),
                "runtime_mins": _opt_int(getattr(row, "runtime_mins", None)),
                "train_rating_count": int(getattr(row, "train_rating_count", 0) or 0),
                "avg_rating": round(float(avg_val), 3) if not pd.isna(avg_val) else 0.0,
                "tmdb_popularity": round(float(pop_val), 4) if not pd.isna(pop_val) else 0.0,
                "tmdb_vote_avg": round(float(vote_avg_val), 3) if not pd.isna(vote_avg_val) else 0.0,
                "tmdb_vote_count": int(getattr(row, "tmdb_vote_count", 0) or 0),
                "poster_url": _opt_str(getattr(row, "poster_url", None), 512),
                "backdrop_url": _opt_str(getattr(row, "backdrop_url", None), 512),
            }
        )

        if len(batch) >= batch_size:
            await db.execute(insert(Movie), batch)
            await db.commit()
            inserted += len(batch)
            batch.clear()

    if batch:
        await db.execute(insert(Movie), batch)
        await db.commit()
        inserted += len(batch)

    return inserted, len(existing_ids) + inserted


async def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Sieve movie catalog")
    parser.add_argument("--catalog", choices=["ml32m", "ml1m"], default="ml32m")
    parser.add_argument("--batch-size", type=int, default=2000)
    args = parser.parse_args()

    t0 = time.perf_counter()
    settings = get_settings()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as db:
        if args.catalog == "ml32m":
            inserted, total = await seed_unified_catalog_from_parquet(
                db, DEFAULT_ML32M_CATALOG, batch_size=args.batch_size
            )
        else:
            inserted, total = await seed_movies_from_parquet(db, Path(settings.ml1m_processed_dir))
        print(
            f"[seed complete] catalog={args.catalog} | inserted={inserted:,} | "
            f"total_movies_in_db={total:,} | elapsed={time.perf_counter() - t0:.1f}s"
        )
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())