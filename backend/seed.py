import asyncio
import re
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import get_settings
from backend.database import AsyncSessionLocal, Base, engine
from backend.models import Movie

YEAR_RE = re.compile(r"\((\d{4})\)\s*$")


def parse_release_year(title: str) -> Optional[int]:
    m = YEAR_RE.search(str(title).strip())
    return int(m.group(1)) if m else None


def parse_genres(genres_raw: str) -> Tuple[List[str], str]:
    parts = [g.strip() for g in str(genres_raw or "").split("|") if g.strip() and g.strip() != "(no genres listed)"]
    search_str = f"|{'|'.join(g.lower() for g in parts)}|" if parts else ""
    return parts, search_str


async def seed_movies_from_parquet(db: AsyncSession, processed_dir: Path) -> Tuple[int, int]:
    """Idempotently load all MovieLens 1M catalog movies + train-only rating stats."""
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


async def main() -> None:
    settings = get_settings()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncSessionLocal() as db:
        inserted, total = await seed_movies_from_parquet(db, Path(settings.ml1m_processed_dir))
        print(f"[seed complete] inserted={inserted} | total_movies_in_db={total}")
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())