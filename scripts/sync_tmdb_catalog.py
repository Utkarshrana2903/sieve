import argparse
import asyncio
import gzip
import json
import os
import io
import sqlite3
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import httpx
import pandas as pd
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT_DIR / "data" / "processed" / "ml-32m"
CACHE_DB_PATH = PROC_DIR / "tmdb_cache.sqlite"
UNIFIED_CATALOG_PATH = PROC_DIR / "catalog_unified.parquet"

TMDB_API_BASE = "https://api.themoviedb.org/3"
TMDB_EXPORT_BASE = "https://files.tmdb.org/p/exports"
TMDB_POSTER_PREFIX = "https://image.tmdb.org/t/p/w500"
TMDB_BACKDROP_PREFIX = "https://image.tmdb.org/t/p/w1280"

PURE_TMDB_ID_OFFSET = 1_000_000  # Guarantees zero collision with ML-32M movie_id (max ~292,757)


def init_cache_db(db_path: Path = CACHE_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tmdb_movies (
            tmdb_id INTEGER PRIMARY KEY,
            status TEXT NOT NULL,
            title TEXT,
            original_title TEXT,
            release_date TEXT,
            release_year INTEGER,
            genres TEXT,
            overview TEXT,
            director TEXT,
            top_cast TEXT,
            keywords TEXT,
            runtime_mins INTEGER,
            poster_path TEXT,
            backdrop_path TEXT,
            popularity REAL,
            vote_average REAL,
            vote_count INTEGER,
            original_language TEXT,
            release_status TEXT,
            fetched_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    return conn


def parse_tmdb_movie_payload(tmdb_id: int, data: Dict[str, Any]) -> Dict[str, Any]:
    title = (data.get("title") or data.get("original_title") or "").strip()
    release_date = (data.get("release_date") or "").strip()
    release_year: Optional[int] = None
    if len(release_date) >= 4 and release_date[:4].isdigit():
        release_year = int(release_date[:4])

    genres = "|".join(
        g["name"].strip() for g in (data.get("genres") or []) if g.get("name")
    )

    credits = data.get("credits") or {}
    directors = [
        c["name"].strip()
        for c in (credits.get("crew") or [])
        if c.get("job") == "Director" and c.get("name")
    ]
    top_cast = [
        c["name"].strip()
        for c in (credits.get("cast") or [])[:6]
        if c.get("name")
    ]

    kw_block = data.get("keywords") or {}
    kw_list = kw_block.get("keywords") if isinstance(kw_block, dict) else kw_block
    keywords = [k["name"].strip() for k in (kw_list or [])[:12] if k.get("name")]

    runtime = data.get("runtime")
    runtime_mins = int(runtime) if isinstance(runtime, (int, float)) and runtime > 0 else None

    return {
        "tmdb_id": int(tmdb_id),
        "status": "ok",
        "title": title,
        "original_title": (data.get("original_title") or "").strip(),
        "release_date": release_date,
        "release_year": release_year,
        "genres": genres,
        "overview": (data.get("overview") or "").strip(),
        "director": ", ".join(directors[:3]),
        "top_cast": ", ".join(top_cast),
        "keywords": "|".join(keywords),
        "runtime_mins": runtime_mins,
        "poster_path": data.get("poster_path") or "",
        "backdrop_path": data.get("backdrop_path") or "",
        "popularity": float(data.get("popularity") or 0.0),
        "vote_average": float(data.get("vote_average") or 0.0),
        "vote_count": int(data.get("vote_count") or 0),
        "original_language": (data.get("original_language") or "").strip(),
        "release_status": (data.get("status") or "").strip(),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def build_semantic_text(row: Dict[str, Any]) -> str:
    parts: List[str] = []
    title = str(row.get("title") or "").strip()
    year = row.get("release_year")
    if title:
        parts.append(f"{title} ({int(year)})" if pd.notna(year) and int(year) > 0 else title)
    genres = str(row.get("genres") or "").replace("|", ", ").strip()
    if genres and genres != "(no genres listed)":
        parts.append(f"Genres: {genres}")
    director = str(row.get("director") or "").strip()
    if director:
        parts.append(f"Director: {director}")
    cast = str(row.get("top_cast") or "").strip()
    if cast:
        parts.append(f"Cast: {cast}")
    kw = str(row.get("keywords") or "").replace("|", ", ").strip()
    ml_tags = str(row.get("ml_tags") or "").replace("|", ", ").strip()
    tags_combined = ", ".join(x for x in (kw, ml_tags) if x)
    if tags_combined:
        parts.append(f"Themes: {tags_combined}")
    overview = str(row.get("overview") or "").strip()
    if overview:
        parts.append(overview[:450])
    return ". ".join(parts)


async def fetch_daily_export_ids(
    client: httpx.AsyncClient,
    min_popularity: float = 1.5,
) -> List[int]:
    """Download TMDB's latest daily movie ID export and filter out adult/video stubs."""
    now_utc = datetime.now(timezone.utc)
    raw_bytes: Optional[bytes] = None
    used_url = ""

    for days_back in range(0, 4):
        dt = now_utc - timedelta(days=days_back)
        fname = f"movie_ids_{dt.strftime('%m_%d_%Y')}.json.gz"
        url = f"{TMDB_EXPORT_BASE}/{fname}"
        resp = await client.get(url, timeout=60.0)
        if resp.status_code == 200:
            raw_bytes = resp.content
            used_url = url
            break

    if raw_bytes is None:
        raise RuntimeError("Could not fetch TMDB daily ID export for the last 4 days.")

    print(f"[export] Downloaded {used_url} ({len(raw_bytes) / 1e6:.1f} MB compressed)")
    ids: List[int] = []
    total_lines = 0
    with gzip.GzipFile(fileobj=io.BytesIO(raw_bytes)) as gz:  # type: ignore[attr-defined]
        for line in gz:
            total_lines += 1
            obj = json.loads(line)
            if obj.get("adult") or obj.get("video"):
                continue
            if float(obj.get("popularity") or 0.0) < min_popularity:
                continue
            ids.append(int(obj["id"]))

    print(f"[export] Scanned {total_lines:,} IDs -> kept {len(ids):,} non-adult movies (popularity >= {min_popularity})")
    return ids


async def fetch_daily_incremental_ids(
    client: httpx.AsyncClient,
    headers: Dict[str, str],
    lookback_days: int = 3,
    max_change_pages: int = 30,
) -> List[int]:
    """Fetch IDs from /movie/now_playing, /movie/upcoming, and /movie/changes."""
    found: Set[int] = set()

    for endpoint in ("/movie/now_playing", "/movie/upcoming"):
        for page in range(1, 11):
            r = await client.get(f"{TMDB_API_BASE}{endpoint}", headers=headers, params={"page": page})
            if r.status_code != 200:
                break
            body = r.json()
            for item in body.get("results") or []:
                if not item.get("adult") and item.get("id"):
                    found.add(int(item["id"]))
            if page >= int(body.get("total_pages") or 1):
                break

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=min(lookback_days, 14))
    params_base = {
        "start_date": start_dt.strftime("%Y-%m-%d"),
        "end_date": end_dt.strftime("%Y-%m-%d"),
    }
    for page in range(1, max_change_pages + 1):
        r = await client.get(
            f"{TMDB_API_BASE}/movie/changes",
            headers=headers,
            params={**params_base, "page": page},
        )
        if r.status_code != 200:
            break
        body = r.json()
        for item in body.get("results") or []:
            if not item.get("adult") and item.get("id"):
                found.add(int(item["id"]))
        if page >= int(body.get("total_pages") or 1):
            break

    print(f"[daily] Discovered {len(found):,} active/changed TMDB IDs over last {lookback_days} day(s)")
    return sorted(found)


async def fetch_one_movie(
    client: httpx.AsyncClient,
    headers: Dict[str, str],
    tmdb_id: int,
    sem: asyncio.Semaphore,
    rate_interval: float,
) -> Dict[str, Any]:
    url = f"{TMDB_API_BASE}/movie/{tmdb_id}"
    params = {"append_to_response": "credits,keywords", "language": "en-US"}

    async with sem:
        for attempt in range(5):
            if rate_interval > 0:
                await asyncio.sleep(rate_interval)
            try:
                resp = await client.get(url, headers=headers, params=params, timeout=15.0)
                if resp.status_code == 200:
                    return parse_tmdb_movie_payload(tmdb_id, resp.json())
                if resp.status_code == 404:
                    return {
                        "tmdb_id": int(tmdb_id),
                        "status": "not_found",
                        "fetched_at": datetime.now(timezone.utc).isoformat(),
                    }
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("Retry-After", "2"))
                    await asyncio.sleep(retry_after + 0.5 * attempt)
                    continue
                if resp.status_code >= 500:
                    await asyncio.sleep(1.0 * (attempt + 1))
                    continue
                return {
                    "tmdb_id": int(tmdb_id),
                    "status": f"http_{resp.status_code}",
                    "fetched_at": datetime.now(timezone.utc).isoformat(),
                }
            except httpx.HTTPError:
                await asyncio.sleep(1.0 * (attempt + 1))

    return {
        "tmdb_id": int(tmdb_id),
        "status": "error_timeout",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


def upsert_cache_batch(conn: sqlite3.Connection, rows: Sequence[Dict[str, Any]]) -> None:
    sql = """
    INSERT INTO tmdb_movies (
        tmdb_id, status, title, original_title, release_date, release_year,
        genres, overview, director, top_cast, keywords, runtime_mins,
        poster_path, backdrop_path, popularity, vote_average, vote_count,
        original_language, release_status, fetched_at
    ) VALUES (
        :tmdb_id, :status, :title, :original_title, :release_date, :release_year,
        :genres, :overview, :director, :top_cast, :keywords, :runtime_mins,
        :poster_path, :backdrop_path, :popularity, :vote_average, :vote_count,
        :original_language, :release_status, :fetched_at
    )
    ON CONFLICT(tmdb_id) DO UPDATE SET
        status=excluded.status,
        title=excluded.title,
        original_title=excluded.original_title,
        release_date=excluded.release_date,
        release_year=excluded.release_year,
        genres=excluded.genres,
        overview=excluded.overview,
        director=excluded.director,
        top_cast=excluded.top_cast,
        keywords=excluded.keywords,
        runtime_mins=excluded.runtime_mins,
        poster_path=excluded.poster_path,
        backdrop_path=excluded.backdrop_path,
        popularity=excluded.popularity,
        vote_average=excluded.vote_average,
        vote_count=excluded.vote_count,
        original_language=excluded.original_language,
        release_status=excluded.release_status,
        fetched_at=excluded.fetched_at;
    """
    defaults = {
        "title": None,
        "original_title": None,
        "release_date": None,
        "release_year": None,
        "genres": None,
        "overview": None,
        "director": None,
        "top_cast": None,
        "keywords": None,
        "runtime_mins": None,
        "poster_path": None,
        "backdrop_path": None,
        "popularity": None,
        "vote_average": None,
        "vote_count": None,
        "original_language": None,
        "release_status": None,
    }
    prepared = [{**defaults, **r} for r in rows]
    conn.executemany(sql, prepared)
    conn.commit()


def export_unified_catalog(conn: sqlite3.Connection, min_new_vote_count: int = 3) -> Path:
    """Merge ML-32M movies.parquet + TMDB SQLite cache into catalog_unified.parquet."""
    ml_movies_path = PROC_DIR / "movies.parquet"
    if not ml_movies_path.exists():
        raise FileNotFoundError(f"Run split_ml32m.py first: missing {ml_movies_path}")

    ml_df = pd.read_parquet(ml_movies_path)
    tmdb_df = pd.read_sql_query("SELECT * FROM tmdb_movies WHERE status = 'ok'", conn)

    # Deduplicate by tmdb_id on ML side (keep highest train_rating_count if rare duplicate exists)
    tmdb_by_id = tmdb_df.set_index("tmdb_id") if not tmdb_df.empty else pd.DataFrame()
    ml_tmdb_set: Set[int] = set(int(x) for x in ml_df["tmdb_id"].dropna().tolist())

    unified_rows: List[Dict[str, Any]] = []

    # 1. All 87,585 MovieLens 32M movies (enriched with TMDB where available)
    for row in ml_df.itertuples(index=False):
        tid = int(row.tmdb_id) if pd.notna(row.tmdb_id) else None
        t = tmdb_by_id.loc[tid] if (tid is not None and not tmdb_by_id.empty and tid in tmdb_by_id.index) else None

        poster_path = str(t["poster_path"]) if t is not None and t["poster_path"] else ""
        backdrop_path = str(t["backdrop_path"]) if t is not None and t["backdrop_path"] else ""

        rec = {
            "movie_id": int(row.movie_id),
            "tmdb_id": tid,
            "item_idx": int(row.item_idx),
            "source": "ml32m",
            "title": str(t["title"]) if (t is not None and t["title"]) else str(row.title),
            "ml_title": str(row.title),
            "release_date": str(t["release_date"]) if t is not None and t["release_date"] else "",
            "release_year": (
                int(t["release_year"])
                if (t is not None and pd.notna(t["release_year"]))
                else (int(row.release_year) if pd.notna(row.release_year) else None)
            ),
            "genres": str(t["genres"]) if (t is not None and t["genres"]) else str(row.genres),
            "overview": str(t["overview"]) if t is not None and t["overview"] else "",
            "director": str(t["director"]) if t is not None and t["director"] else "",
            "top_cast": str(t["top_cast"]) if t is not None and t["top_cast"] else "",
            "keywords": str(t["keywords"]) if t is not None and t["keywords"] else "",
            "ml_tags": str(getattr(row, "ml_tags", "") or ""),
            "runtime_mins": int(t["runtime_mins"]) if (t is not None and pd.notna(t["runtime_mins"])) else None,
            "poster_url": f"{TMDB_POSTER_PREFIX}{poster_path}" if poster_path else None,
            "backdrop_url": f"{TMDB_BACKDROP_PREFIX}{backdrop_path}" if backdrop_path else None,
            "train_rating_count": int(row.train_rating_count),
            "train_avg_rating": float(row.train_avg_rating),
            "tmdb_popularity": float(t["popularity"]) if (t is not None and pd.notna(t["popularity"])) else 0.0,
            "tmdb_vote_avg": float(t["vote_average"]) if (t is not None and pd.notna(t["vote_average"])) else 0.0,
            "tmdb_vote_count": int(t["vote_count"]) if (t is not None and pd.notna(t["vote_count"])) else 0,
            "is_cold_start": bool(int(row.item_idx) < 0),
        }
        rec["semantic_text"] = build_semantic_text(rec)
        unified_rows.append(rec)

    # 2. Pure-TMDB movies not in ML-32M (including 2023-2026+ and upcoming releases)
    if not tmdb_df.empty:
        new_df = tmdb_df[~tmdb_df["tmdb_id"].isin(ml_tmdb_set)]
        for row in new_df.itertuples(index=False):
            is_upcoming = str(row.release_status or "") in ("Upcoming", "In Production", "Post Production")
            v_cnt = int(row.vote_count or 0)
            pop = float(row.popularity or 0.0)
            if not is_upcoming and v_cnt < min_new_vote_count and pop < 3.0:
                continue
            if not row.title:
                continue
            poster_path = str(row.poster_path or "")
            backdrop_path = str(row.backdrop_path or "")
            rec = {
                "movie_id": PURE_TMDB_ID_OFFSET + int(row.tmdb_id),
                "tmdb_id": int(row.tmdb_id),
                "item_idx": -1,
                "source": "tmdb_live",
                "title": str(row.title),
                "ml_title": str(row.title),
                "release_date": str(row.release_date or ""),
                "release_year": int(row.release_year) if pd.notna(row.release_year) else None,
                "genres": str(row.genres or ""),
                "overview": str(row.overview or ""),
                "director": str(row.director or ""),
                "top_cast": str(row.top_cast or ""),
                "keywords": str(row.keywords or ""),
                "ml_tags": "",
                "runtime_mins": int(row.runtime_mins) if pd.notna(row.runtime_mins) else None,
                "poster_url": f"{TMDB_POSTER_PREFIX}{poster_path}" if poster_path else None,
                "backdrop_url": f"{TMDB_BACKDROP_PREFIX}{backdrop_path}" if backdrop_path else None,
                "train_rating_count": 0,
                "train_avg_rating": 0.0,
                "tmdb_popularity": pop,
                "tmdb_vote_avg": float(row.vote_average or 0.0),
                "tmdb_vote_count": v_cnt,
                "is_cold_start": True,
            }
            rec["semantic_text"] = build_semantic_text(rec)
            unified_rows.append(rec)

    out_df = pd.DataFrame(unified_rows)
    out_df.to_parquet(UNIFIED_CATALOG_PATH, index=False)
    print(
        f"[export] Saved {len(out_df):,} unified movies -> {UNIFIED_CATALOG_PATH} "
        f"(ML-32M: {(out_df['source'] == 'ml32m').sum():,}, "
        f"TMDB-new: {(out_df['source'] == 'tmdb_live').sum():,}, "
        f"with posters: {out_df['poster_url'].notna().sum():,})"
    )
    return UNIFIED_CATALOG_PATH


async def run_sync(args: argparse.Namespace) -> None:
    load_dotenv(ROOT_DIR / ".env")
    token = os.getenv("TMDB_READ_ACCESS_TOKEN", "").strip()
    if args.mode != "export-only" and not token:
        raise RuntimeError(
            "Missing TMDB_READ_ACCESS_TOKEN in .env. "
            "Get a free API Read Access Token at https://www.themoviedb.org/settings/api"
        )

    conn = init_cache_db()
    if args.mode == "export-only":
        export_unified_catalog(conn)
        conn.close()
        return

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
    }

    existing_ok: Set[int] = set(
        r[0]
        for r in conn.execute(
            "SELECT tmdb_id FROM tmdb_movies WHERE status IN ('ok', 'not_found')"
        ).fetchall()
    )

    async with httpx.AsyncClient(http2=False, limits=httpx.Limits(max_connections=args.concurrency + 10)) as client:
        if args.mode == "ml32m":
            ml_df = pd.read_parquet(PROC_DIR / "movies.parquet", columns=["tmdb_id", "train_rating_count"])
            ml_df = ml_df.dropna(subset=["tmdb_id"]).sort_values("train_rating_count", ascending=False)
            target_ids = [int(x) for x in ml_df["tmdb_id"].drop_duplicates().tolist()]
        elif args.mode == "backfill":
            target_ids = await fetch_daily_export_ids(client, min_popularity=args.min_popularity)
        elif args.mode == "daily":
            target_ids = await fetch_daily_incremental_ids(client, headers, lookback_days=args.lookback_days)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")

        # In daily mode, re-fetch even if cached; otherwise skip already-fetched IDs
        pending = target_ids if args.mode == "daily" else [i for i in target_ids if i not in existing_ok]
        if args.limit and args.limit > 0:
            pending = pending[: args.limit]

        print(
            f"[sync:{args.mode}] Target={len(target_ids):,} | Already cached={len(existing_ok):,} | "
            f"Pending this run={len(pending):,}"
        )

        sem = asyncio.Semaphore(args.concurrency)
        # Keep aggregate rate comfortably around ~25-30 req/s
        rate_interval = max(0.0, args.concurrency / max(args.max_rps, 1.0))

        t0 = time.perf_counter()
        done = 0
        ok_count = 0
        batch_size = 250

        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            tasks = [
                fetch_one_movie(client, headers, tid, sem, rate_interval)
                for tid in chunk
            ]
            results = await asyncio.gather(*tasks)
            upsert_cache_batch(conn, results)

            done += len(results)
            ok_count += sum(1 for r in results if r["status"] == "ok")
            elapsed = max(time.perf_counter() - t0, 1e-3)
            rps = done / elapsed
            eta_min = ((len(pending) - done) / max(rps, 1e-3)) / 60.0
            print(
                f"  [{done:,}/{len(pending):,}] ok={ok_count:,} | {rps:.1f} req/s | ETA {eta_min:.1f} min"
            )

    export_unified_catalog(conn)
    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Sieve TMDB Catalog Enricher & Daily Release Sync")
    parser.add_argument(
        "--mode",
        choices=["ml32m", "backfill", "daily", "export-only"],
        required=True,
        help="ml32m=enrich ML-32M titles, backfill=all TMDB daily export movies, daily=new/changed releases",
    )
    parser.add_argument("--concurrency", type=int, default=20)
    parser.add_argument("--max-rps", type=float, default=28.0)
    parser.add_argument("--min-popularity", type=float, default=1.5)
    parser.add_argument("--lookback-days", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0, help="Cap requests for a quick smoke test (0 = no cap)")
    args = parser.parse_args()
    asyncio.run(run_sync(args))


if __name__ == "__main__":
    main()      