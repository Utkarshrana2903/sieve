import argparse
import asyncio
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx
from sqlalchemy import delete, select

from backend.config import ROOT_DIR
from backend.database import AsyncSessionLocal, engine as db_engine
from backend.main import create_app
from backend.models import InteractionEvent, Movie, Rating, User, WatchlistItem
from backend.services.engine_client import EngineClient, get_engine_client
from engine.main import create_engine_app

SIM_PASSWORD = "SieveDemo!2026"
SIM_EMAIL_DOMAIN = "sievedemo.com"


def _fmt_movie_line(item: dict) -> str:
    m = item["movie"]
    year = m.get("release_year") or "????"
    src = m.get("source", "ml32m")
    genres = ", ".join((m.get("genres") or [])[:3]) or "—"
    poster = "P" if m.get("poster_url") else "-"
    return (
        f"  #{item['rank']:02d} [{poster}] {m['title']} ({year}) [{src}] "
        f"| {genres} | {item['badge']} "
        f"(score={item['score']:.3f}, cf={item['cf_score']:.3f}, sem={item['content_score']:.3f})\n"
        f"      -> {item['reason']}"
    )


def _print_feed(title: str, rec: dict) -> None:
    print(f"\n--- {title} ---")
    print(
        f"strategy={rec['strategy']} | alpha_u={rec['alpha_u']} | "
        f"mmr_lambda={rec['mmr_lambda']} | latency={rec['engine_latency_ms']} ms | "
        f"fallback={rec['fallback_used']}"
    )
    for it in rec["items"]:
        print(_fmt_movie_line(it))


async def _find_movie(
    api: httpx.AsyncClient,
    query: str,
    year_min: Optional[int] = None,
    year_max: Optional[int] = None,
    source: Optional[str] = None,
    sort: str = "popular",
) -> Optional[dict]:
    params: Dict[str, object] = {"q": query, "sort": sort, "page_size": 10}
    if year_min is not None:
        params["year_min"] = year_min
    if year_max is not None:
        params["year_max"] = year_max
    if source is not None:
        params["source"] = source
    resp = await api.get("/api/v1/movies", params=params)
    resp.raise_for_status()
    items = resp.json()["items"]
    if not items:
        return None
    # Prefer exact case-insensitive title match when available
    q_low = query.strip().lower()
    for m in items:
        if m["title"].strip().lower() == q_low:
            return m
    return items[0]


async def _register_or_login(api: httpx.AsyncClient, username: str) -> Tuple[dict, str]:
    email = f"{username}@{SIM_EMAIL_DOMAIN}"
    reg = await api.post(
        "/api/v1/auth/register",
        json={"email": email, "username": username, "password": SIM_PASSWORD},
    )
    if reg.status_code == 201:
        data = reg.json()
    elif reg.status_code == 409:
        login = await api.post(
            "/api/v1/auth/login",
            json={"email_or_username": username, "password": SIM_PASSWORD},
        )
        login.raise_for_status()
        data = login.json()
    else:
        reg.raise_for_status()
        raise RuntimeError("Unexpected auth response")
    return data["user"], data["access_token"]


async def _auth_headers(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


async def _cleanup_sim_users(usernames: List[str]) -> int:
    async with AsyncSessionLocal() as db:
        res = await db.execute(select(User.id).where(User.username.in_(usernames)))
        user_ids = list(res.scalars().all())
        if not user_ids:
            return 0
        await db.execute(delete(Rating).where(Rating.user_id.in_(user_ids)))
        await db.execute(delete(WatchlistItem).where(WatchlistItem.user_id.in_(user_ids)))
        await db.execute(delete(InteractionEvent).where(InteractionEvent.user_id.in_(user_ids)))
        await db.execute(delete(User).where(User.id.in_(user_ids)))
        await db.commit()
        return len(user_ids)


async def run_simulation(seed: int, keep: bool, k: int) -> None:
    db_path = ROOT_DIR / "artifacts" / "sieve_dev.db"
    if not db_path.exists():
        print(f"Database not found at {db_path}. Run: python -m backend.seed --catalog ml32m")
        return

    rng = random.Random(seed)
    created_usernames: List[str] = []

    # Boot real ML-32M engine and backend in-process (zero extra terminals needed)
    print("Loading ML-32M + TMDB two-stage engine (first load ~10-20s)...")
    engine_app = create_engine_app(catalog_mode="ml32m")
    engine_transport = httpx.ASGITransport(app=engine_app)

    async with httpx.AsyncClient(transport=engine_transport, base_url="http://engine") as e_client:
        health = (await e_client.get("/v1/health")).json()
        print(
            f"Engine ready: service={health['service']} | catalog={health['n_catalog_movies']:,} | "
            f"train_users={health['n_train_users']:,} | train_items={health['n_train_items']:,} | "
            f"faiss={health['faiss_loaded']}"
        )

    backend_app = create_app()
    backend_app.dependency_overrides[get_engine_client] = lambda: EngineClient(
        base_url="http://engine", transport=engine_transport
    )
    backend_transport = httpx.ASGITransport(app=backend_app)

    async with httpx.AsyncClient(transport=backend_transport, base_url="http://backend") as api:
        # 1. Pure Cold-Start User (n=0)
        print("\n" + "=" * 78)
        print("PERSONA 1: sim_blank_maya (Pure Cold-Start, n = 0 ratings)")
        print("=" * 78)
        _, tok = await _register_or_login(api, "sim_blank_maya")
        created_usernames.append("sim_blank_maya")
        hdr = await _auth_headers(tok)
        rec0 = (await api.get("/api/v1/recommendations", params={"k": k}, headers=hdr)).json()
        _print_feed("Maya (n=0, skipped onboarding)", rec0)

        # 2. Modern Sci-Fi Fan (Progression n=0 -> n=2 -> n=6 + Implicit Isolation + Cold Similar)
        print("\n" + "=" * 78)
        print("PERSONA 2: sim_scifi_arjun (Cold -> Warm + 2024 TMDB Live + Event Isolation)")
        print("=" * 78)
        _, tok = await _register_or_login(api, "sim_scifi_arjun")
        created_usernames.append("sim_scifi_arjun")
        hdr = await _auth_headers(tok)

        dune2 = await _find_movie(api, "Dune: Part Two", year_min=2024, source="tmdb_live", sort="trending")
        scifi_picks = [
            dune2,
            await _find_movie(api, "The Matrix", year_max=2000),
            await _find_movie(api, "Blade Runner 2049", year_min=2017, year_max=2018),
            await _find_movie(api, "Interstellar", year_min=2014, year_max=2015),
            await _find_movie(api, "Arrival", year_min=2016, year_max=2017),
            await _find_movie(api, "Inception", year_min=2010, year_max=2011),
        ]
        scifi_picks = [m for m in scifi_picks if m is not None]
        print("Seeded picks:")
        for m in scifi_picks:
            print(f"  - {m['title']} ({m.get('release_year')}) [{m['source']}] id={m['id']}")

        # Rate first 2 -> n=2
        for m in scifi_picks[:2]:
            await api.put("/api/v1/ratings", json={"movie_id": m["id"], "rating": 5.0}, headers=hdr)
        rec2 = (await api.get("/api/v1/recommendations", params={"k": k}, headers=hdr)).json()
        _print_feed("Arjun after 2 ratings (n=2, early cold-start)", rec2)

        # Submit remaining ratings via onboarding endpoint -> n=6
        rest = [{"movie_id": m["id"], "rating": 5.0} for m in scifi_picks[2:]]
        if rest:
            onb = (await api.post("/api/v1/ratings/onboarding", json={"ratings": rest}, headers=hdr)).json()
            print(f"\nOnboarding batch saved={onb['saved_count']}, total={onb['total_ratings']}")
        rec6 = (await api.get("/api/v1/recommendations", params={"k": k}, headers=hdr)).json()
        _print_feed(f"Arjun after {len(scifi_picks)} ratings (n={len(scifi_picks)})", rec6)

        # Test explicit vs implicit isolation: log clicks/detail_views on a rom-com
        romcom = await _find_movie(api, "The Notebook", year_min=2004, year_max=2005)
        if romcom:
            for _ in range(3):
                await api.post(
                    "/api/v1/events",
                    json={"movie_id": romcom["id"], "event_type": "detail_view", "context_json": {"sim": True}},
                    headers=hdr,
                )
            rec6_after = (await api.get("/api/v1/recommendations", params={"k": k}, headers=hdr)).json()
            prof = (await api.get("/api/v1/profile/taste", headers=hdr)).json()
            ids_before = [it["movie"]["id"] for it in rec6["items"]]
            ids_after = [it["movie"]["id"] for it in rec6_after["items"]]
            print(
                f"\n[Isolation Check] Logged 3 detail_views on '{romcom['title']}'. "
                f"implicit_event_count={prof['implicit_event_count']}, "
                f"regime={prof['cold_start_regime']}, "
                f"top-{k} unchanged={ids_before == ids_after}, "
                f"alpha_u unchanged={rec6['alpha_u'] == rec6_after['alpha_u']}"
            )

        # Similar Movies on zero-rating 2024 release (Dune: Part Two)
        if dune2:
            sim = (await api.get(f"/api/v1/movies/{dune2['id']}/similar", params={"k": 6})).json()
            print(
                f"\n--- Similar Movies to '{dune2['title']}' ({dune2.get('release_year')}) "
                f"[cold_start_seed={sim['is_cold_start_seed']}, latency={sim['engine_latency_ms']} ms] ---"
            )
            for it in sim["items"]:
                m = it["movie"]
                print(
                    f"  #{it['rank']} {m['title']} ({m.get('release_year')}) [{m['source']}] "
                    f"sim={it['similarity']:.4f}"
                )

        # 3. Animation fan + Explicit dislikes
        print("\n" + "=" * 78)
        print("PERSONA 3: sim_anim_sora (Animation 5★ + Horror 1★ Dislikes)")
        print("=" * 78)
        _, tok = await _register_or_login(api, "sim_anim_sora")
        created_usernames.append("sim_anim_sora")
        hdr = await _auth_headers(tok)

        anim_ratings = [
            (await _find_movie(api, "Spirited Away", year_min=2001, year_max=2002), 5.0),
            (await _find_movie(api, "Toy Story", year_min=1995, year_max=1996), 5.0),
            (await _find_movie(api, "Princess Mononoke", year_min=1997, year_max=1998), 5.0),
            (await _find_movie(api, "WALL-E", year_min=2008, year_max=2009), 4.5),
            (await _find_movie(api, "Saw", year_min=2004, year_max=2005), 1.0),
            (await _find_movie(api, "The Texas Chain Saw Massacre", year_min=1974, year_max=1975), 1.0),
        ]
        anim_payload = [{"movie_id": m["id"], "rating": r} for m, r in anim_ratings if m is not None]
        for m, r in anim_ratings:
            if m:
                print(f"  rated {r:.1f}* : {m['title']} ({m.get('release_year')})")
        await api.post("/api/v1/ratings/onboarding", json={"ratings": anim_payload}, headers=hdr)
        rec_anim = (await api.get("/api/v1/recommendations", params={"k": k}, headers=hdr)).json()
        _print_feed("Sora (Animation lover, Horror disliker)", rec_anim)

        # 4. Crime / Thriller fan + MMR Diversity Slider Diff (1.00 vs 0.75 vs 0.50)
        print("\n" + "=" * 78)
        print("PERSONA 4: sim_noir_nina (MMR Diversity Slider Diff: lam=1.00 vs 0.75 vs 0.50)")
        print("=" * 78)
        _, tok = await _register_or_login(api, "sim_noir_nina")
        created_usernames.append("sim_noir_nina")
        hdr = await _auth_headers(tok)

        nina_titles = [
            ("The Godfather", 1972, 1973, 5.0),
            ("Goodfellas", 1990, 1991, 5.0),
            ("Pulp Fiction", 1994, 1995, 5.0),
            ("Se7en", 1995, 1996, 4.5),
            ("Memento", 2000, 2001, 5.0),
            ("The Shawshank Redemption", 1994, 1995, 4.5),
        ]
        nina_payload = []
        for q, y1, y2, r in nina_titles:
            m = await _find_movie(api, q, year_min=y1, year_max=y2)
            if m:
                nina_payload.append({"movie_id": m["id"], "rating": r})
        await api.post("/api/v1/ratings/onboarding", json={"ratings": nina_payload}, headers=hdr)

        for lam in (1.00, 0.75, 0.50):
            rec_l = (
                await api.get("/api/v1/recommendations", params={"k": 8, "mmr_lambda": lam}, headers=hdr)
            ).json()
            titles_line = [f"{it['movie']['title']} ({it['movie'].get('release_year')})" for it in rec_l["items"]]
            unique_genres = set()
            for it in rec_l["items"]:
                unique_genres.update(it["movie"].get("genres") or [])
            print(f"\nmmr_lambda={lam:.2f} | unique_genres={len(unique_genres)} | latency={rec_l['engine_latency_ms']} ms")
            for idx, t in enumerate(titles_line, 1):
                print(f"  {idx}. {t}")

        # 5. Random User with Random Ratings + Watchlist Exclusion Check
        rand_name = f"sim_rand_{seed}"
        print("\n" + "=" * 78)
        print(f"PERSONA 5: {rand_name} (Random 98k User + Watchlist Exclusion)")
        print("=" * 78)
        _, tok = await _register_or_login(api, rand_name)
        created_usernames.append(rand_name)
        hdr = await _auth_headers(tok)

        genres_resp = (await api.get("/api/v1/movies/genres")).json()
        chosen_genres = rng.sample([g["genre"] for g in genres_resp[:15]], k=2)
        pool: List[dict] = []
        for g in chosen_genres:
            sort_mode = rng.choice(["popular", "trending"])
            page_items = (
                await api.get("/api/v1/movies", params={"genre": g, "sort": sort_mode, "page_size": 30})
            ).json()["items"]
            pool.extend(page_items)
        # Deduplicate pool
        seen_ids = set()
        uniq_pool = []
        for m in pool:
            if m["id"] not in seen_ids:
                seen_ids.add(m["id"])
                uniq_pool.append(m)
        picked = rng.sample(uniq_pool, k=min(9, len(uniq_pool)))
        rand_payload = []
        print(f"Random genres: {chosen_genres} | Ratings:")
        for m in picked:
            rating = rng.choice([2.0, 3.0, 4.0, 4.5, 5.0])
            rand_payload.append({"movie_id": m["id"], "rating": rating})
            print(f"  rated {rating:.1f}* : {m['title']} ({m.get('release_year')}) [{m['source']}]")

        await api.post("/api/v1/ratings/onboarding", json={"ratings": rand_payload}, headers=hdr)
        rec_r = (await api.get("/api/v1/recommendations", params={"k": k}, headers=hdr)).json()
        _print_feed(f"{rand_name} live feed", rec_r)

        # Put #1 rec on watchlist and confirm it disappears on next call
        top1_id = rec_r["items"][0]["movie"]["id"]
        top1_title = rec_r["items"][0]["movie"]["title"]
        await api.put("/api/v1/watchlist", json={"movie_id": top1_id, "status": "planned"}, headers=hdr)
        rec_r2 = (await api.get("/api/v1/recommendations", params={"k": k}, headers=hdr)).json()
        still_there = top1_id in {it["movie"]["id"] for it in rec_r2["items"]}
        print(f"\n[Watchlist Exclusion Check] Added '{top1_title}' to planned -> still in feed? {still_there}")

        # 6. Bonus: Direct Transductive Veteran ML-32M User Check
        print("\n" + "=" * 78)
        print("BONUS: Veteran ML-32M User (ml_user_idx = 0, transductive_e06c_faiss)")
        print("=" * 78)
        async with httpx.AsyncClient(transport=engine_transport, base_url="http://engine") as e_client:
            vet_raw = (
                await e_client.post(
                    "/v1/recommend",
                    json={"ml_user_idx": 0, "k": 8, "mode": "transductive_e06b"},
                )
            ).json()
        async with AsyncSessionLocal() as db:
            mids = [it["movie_id"] for it in vet_raw["items"]]
            res = await db.execute(select(Movie).where(Movie.id.in_(mids)))
            mmap = {m.id: m for m in res.scalars().all()}
        print(
            f"strategy={vet_raw['strategy']} | alpha_u={vet_raw['alpha_u']} | "
            f"latency={vet_raw['latency_ms']} ms"
        )
        for it in vet_raw["items"]:
            m = mmap.get(it["movie_id"])
            label = f"{m.title} ({m.release_year}) [{m.source}]" if m else f"id={it['movie_id']}"
            print(f"  #{it['rank']:02d} {label} | score={it['score']:.3f} | {it['badge']}")

    # Cleanup test accounts unless --keep is passed
    if not keep:
        removed = await _cleanup_sim_users(created_usernames)
        print(f"\n[Cleanup] Removed {removed} temporary sim_* user(s) from sieve_dev.db (pass --keep to persist).")
    else:
        print(f"\n[Kept] {len(created_usernames)} sim_* users remain in sieve_dev.db (password: {SIM_PASSWORD}).")

    await db_engine.dispose()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Simulate Sieve users end-to-end against 98k catalog")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for random persona")
    parser.add_argument("--k", type=int, default=8, help="Recommendations per feed")
    parser.add_argument("--keep", action="store_true", help="Keep sim_* accounts in artifacts/sieve_dev.db")
    args = parser.parse_args()
    asyncio.run(run_simulation(seed=args.seed, keep=args.keep, k=args.k))


if __name__ == "__main__":
    main()
