import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.database import Base, get_db
from backend.main import create_app
from backend.models import Movie


@pytest_asyncio.fixture
async def authed_client():
    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(
        bind=test_engine, class_=AsyncSession, autoflush=False, expire_on_commit=False
    )

    async with session_factory() as db:
        db.add_all(
            [
                Movie(
                    id=mid,
                    item_idx=idx,
                    title=f"SciFi Classic {mid} (1999)",
                    release_year=1999,
                    genres=["Sci-Fi", "Thriller"] if idx % 2 == 0 else ["Drama", "Action"],
                    genres_search="|sci-fi|thriller|" if idx % 2 == 0 else "|drama|action|",
                    train_rating_count=1000 - idx * 50,
                    avg_rating=4.2,
                )
                for idx, mid in enumerate([101, 102, 103, 104, 105, 106, 107])
            ]
        )
        await db.commit()

    app = create_app()

    async def _override_get_db():
        async with session_factory() as db:
            yield db

    app.dependency_overrides[get_db] = _override_get_db

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "dev@sieve.ai", "username": "dev_user", "password": "strongpassword123"},
        )
        token = reg.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        yield client, headers

    await test_engine.dispose()


@pytest.mark.asyncio
async def test_ratings_crud_and_onboarding_batch(authed_client):
    client, headers = authed_client

    # Out-of-range rating rejected by Pydantic (422)
    bad = await client.put("/api/v1/ratings", json={"movie_id": 101, "rating": 6.0}, headers=headers)
    assert bad.status_code == 422

    # Unknown movie rejected (404)
    missing = await client.put("/api/v1/ratings", json={"movie_id": 9999, "rating": 5.0}, headers=headers)
    assert missing.status_code == 404

    # Upsert create then update same movie
    r1 = await client.put("/api/v1/ratings", json={"movie_id": 101, "rating": 4.0}, headers=headers)
    assert r1.status_code == 200 and r1.json()["rating"] == 4.0

    r2 = await client.put("/api/v1/ratings", json={"movie_id": 101, "rating": 5.0}, headers=headers)
    assert r2.status_code == 200 and r2.json()["rating"] == 5.0

    # Onboarding batch of 6 movies flips onboarding_done=True and transitions regime -> warm_inductive
    batch = await client.post(
        "/api/v1/ratings/onboarding",
        json={
            "ratings": [
                {"movie_id": 101, "rating": 5.0},
                {"movie_id": 102, "rating": 4.0},
                {"movie_id": 103, "rating": 5.0},
                {"movie_id": 104, "rating": 3.0},
                {"movie_id": 105, "rating": 5.0},
                {"movie_id": 106, "rating": 4.0},
            ]
        },
        headers=headers,
    )
    assert batch.status_code == 200
    assert batch.json()["onboarding_done"] is True
    assert batch.json()["total_ratings"] == 6

    # Delete rating reduces total back to 5
    deleted = await client.delete("/api/v1/ratings/104", headers=headers)
    assert deleted.status_code == 204
    listed = await client.get("/api/v1/ratings", headers=headers)
    assert len(listed.json()) == 5


@pytest.mark.asyncio
async def test_watchlist_and_explicit_implicit_isolation(authed_client):
    client, headers = authed_client

    # Initial taste profile at 0 ratings
    prof0 = (await client.get("/api/v1/profile/taste", headers=headers)).json()
    assert prof0["total_ratings"] == 0
    assert prof0["cold_start_regime"] == "cold_start_zero"

    # Log 3 implicit events (clicks/views) — MUST NOT affect explicit ratings or regime!
    for ev_type, mid in [("click", 101), ("detail_view", 102), ("dismiss", 103)]:
        res = await client.post(
            "/api/v1/events",
            json={"movie_id": mid, "event_type": ev_type, "context_json": {"rank": 1}},
            headers=headers,
        )
        assert res.status_code == 201

    prof1 = (await client.get("/api/v1/profile/taste", headers=headers)).json()
    assert prof1["total_ratings"] == 0
    assert prof1["cold_start_regime"] == "cold_start_zero"
    assert prof1["implicit_event_count"] == 3

    # Watchlist lifecycle: add planned -> update to watched -> filter -> delete
    w1 = await client.put("/api/v1/watchlist", json={"movie_id": 101, "status": "planned"}, headers=headers)
    assert w1.status_code == 200 and w1.json()["status"] == "planned"

    w2 = await client.put("/api/v1/watchlist", json={"movie_id": 101, "status": "watched"}, headers=headers)
    assert w2.status_code == 200 and w2.json()["status"] == "watched"

    watched_list = await client.get("/api/v1/watchlist?status=watched", headers=headers)
    assert [w["movie_id"] for w in watched_list.json()] == [101]

    del_w = await client.delete("/api/v1/watchlist/101", headers=headers)
    assert del_w.status_code == 204