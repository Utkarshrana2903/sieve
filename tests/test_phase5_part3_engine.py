import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.database import Base, get_db
from backend.main import create_app
from backend.models import Movie
from backend.services.engine_client import EngineClient, get_engine_client
from engine.main import create_engine_app


@pytest_asyncio.fixture(scope="module")
async def engine_client_fixture():
    engine_app = create_engine_app()
    transport = httpx.ASGITransport(app=engine_app)
    async with httpx.AsyncClient(transport=transport, base_url="http://engine") as client:
        yield client, transport, engine_app


@pytest.mark.asyncio
async def test_standalone_engine_routing_and_cold_start_similar_movies(engine_client_fixture):
    client, _, engine_app = engine_client_fixture

    health = await client.get("/v1/health")
    assert health.status_code == 200
    h_body = health.json()
    assert h_body["status"] == "ok"
    assert h_body["faiss_loaded"] is True
    assert h_body["neural_gate_loaded"] is True
    assert h_body["n_catalog_movies"] == 3883

    # 1. Cold-start (n=0) -> cold_start_popularity + MMR
    rec0 = await client.post("/v1/recommend", json={"ratings": [], "k": 5})
    assert rec0.status_code == 200
    b0 = rec0.json()
    assert b0["strategy"] == "cold_start_popularity"
    assert b0["alpha_u"] == 0.0
    assert len(b0["items"]) == 5

    # 2. Live user (n=3 Sci-Fi likes) -> inductive_a5 with seen-item masking & explanations
    rated_ids = [2571, 541, 260]  # The Matrix, Blade Runner, Star Wars IV
    rec_live = await client.post(
        "/v1/recommend",
        json={
            "ratings": [{"movie_id": mid, "rating": 5.0} for mid in rated_ids],
            "k": 10,
            "mmr_lambda": 0.75,
        },
    )
    assert rec_live.status_code == 200
    bl = rec_live.json()
    assert bl["strategy"] == "inductive_a5"
    assert 0.0 < bl["alpha_u"] <= 1.0
    returned_ids = [it["movie_id"] for it in bl["items"]]
    assert len(returned_ids) == 10
    assert set(returned_ids).isdisjoint(set(rated_ids))
    assert any("Matches your 5.0★ interest" in it["reason"] for it in bl["items"])

    # 3. Veteran user (ml_user_idx=0) -> transductive_e06b + FAISS HNSW
    rec_vet = await client.post(
        "/v1/recommend",
        json={"ml_user_idx": 0, "ratings": [], "k": 5, "mode": "transductive_e06b"},
    )
    assert rec_vet.status_code == 200
    assert rec_vet.json()["strategy"] == "transductive_e06b"
    assert len(rec_vet.json()["items"]) == 5

    # 4. FR-08 Similar Movies on head title (Toy Story = 1) & a real zero-rating cold-start title
    sim_head = await client.get("/v1/similar/1?k=5")
    assert sim_head.status_code == 200
    assert sim_head.json()["is_cold_start_seed"] is False
    assert len(sim_head.json()["items"]) == 5

    rt = engine_app.state.runtime
    real_cold_id = next(mid for mid in rt.catalog_movie_ids if mid not in rt.movie_id_to_item_idx)
    sim_cold = await client.get(f"/v1/similar/{real_cold_id}?k=5")
    assert sim_cold.status_code == 200
    assert sim_cold.json()["is_cold_start_seed"] is True
    assert len(sim_cold.json()["items"]) == 5


@pytest.mark.asyncio
async def test_backend_to_engine_integration_and_graceful_fallback(engine_client_fixture):
    _, engine_transport, _ = engine_client_fixture

    test_db_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with test_db_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(
        bind=test_db_engine, class_=AsyncSession, autoflush=False, expire_on_commit=False
    )

    # Seed sample catalog movies (including Toy Story=1, Star Wars IV=260, Matrix=2571, plus extras)
    sample_movies = [
        (1, 0, "Toy Story (1995)", 1995, ["Animation", "Children's", "Comedy"], "|animation|children's|comedy|", 1800, 4.15),
        (260, 1, "Star Wars: Episode IV (1977)", 1977, ["Action", "Adventure", "Sci-Fi"], "|action|adventure|sci-fi|", 2500, 4.45),
        (541, 2, "Blade Runner (1982)", 1982, ["Film-Noir", "Sci-Fi"], "|film-noir|sci-fi|", 1500, 4.28),
        (1196, 3, "Star Wars: Episode V (1980)", 1980, ["Action", "Adventure", "Drama", "Sci-Fi"], "|action|adventure|drama|sci-fi|", 2400, 4.40),
        (2571, 4, "Matrix, The (1999)", 1999, ["Action", "Sci-Fi", "Thriller"], "|action|sci-fi|thriller|", 2200, 4.35),
        (3114, 5, "Toy Story 2 (1999)", 1999, ["Animation", "Children's", "Comedy"], "|animation|children's|comedy|", 1400, 4.22),
        (3999, -1, "Guardian Angel (1994)", 1994, ["Action", "Drama", "Thriller"], "|action|drama|thriller|", 0, 0.0),
    ]
    async with session_factory() as db:
        db.add_all(
            [
                Movie(
                    id=mid,
                    item_idx=i_idx,
                    title=title,
                    release_year=yr,
                    genres=genres,
                    genres_search=g_search,
                    train_rating_count=cnt,
                    avg_rating=avg,
                )
                for mid, i_idx, title, yr, genres, g_search, cnt, avg in sample_movies
            ]
        )
        await db.commit()

    backend_app = create_app()

    async def _override_db():
        async with session_factory() as db:
            yield db

    def _override_live_engine():
        return EngineClient(base_url="http://engine", transport=engine_transport)

    backend_app.dependency_overrides[get_db] = _override_db
    backend_app.dependency_overrides[get_engine_client] = _override_live_engine

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=backend_app), base_url="http://backend"
    ) as client:
        reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "neo@sieve.ai", "username": "neo", "password": "strongpassword123"},
        )
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        await client.put("/api/v1/ratings", json={"movie_id": 2571, "rating": 5.0}, headers=headers)
        await client.put("/api/v1/watchlist", json={"movie_id": 541, "status": "planned"}, headers=headers)

        # Live backend -> engine recommendations
        rec_res = await client.get("/api/v1/recommendations?k=10", headers=headers)
        assert rec_res.status_code == 200
        rec_body = rec_res.json()
        assert rec_body["strategy"] == "inductive_a5"
        assert rec_body["fallback_used"] is False
        hydrated_ids = [item["movie"]["id"] for item in rec_body["items"]]
        assert 2571 not in hydrated_ids
        assert 541 not in hydrated_ids

        # Live backend -> engine FR-08 similar movies
        sim_res = await client.get("/api/v1/movies/1/similar?k=5")
        assert sim_res.status_code == 200
        assert sim_res.json()["fallback_used"] is False
        assert sim_res.json()["seed_movie"]["id"] == 1

        # Simulate offline engine -> verify graceful DB popularity fallback
        backend_app.dependency_overrides[get_engine_client] = lambda: EngineClient(
            base_url="http://127.0.0.1:59999"
        )
        fb_res = await client.get("/api/v1/recommendations?k=3", headers=headers)
        assert fb_res.status_code == 200
        fb_body = fb_res.json()
        assert fb_body["fallback_used"] is True
        assert fb_body["strategy"] == "db_popularity_fallback"
        assert len(fb_body["items"]) == 3

    await test_db_engine.dispose()