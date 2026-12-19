import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.database import Base, get_db
from backend.main import create_app
from backend.models import Movie


@pytest_asyncio.fixture
async def api_client():
    test_engine = create_async_engine("sqlite+aiosqlite:///:memory:", echo=False)
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(
        bind=test_engine, class_=AsyncSession, autoflush=False, expire_on_commit=False
    )

    # Seed 4 representative movies (3 train-active + 1 zero-rating cold-start item)
    async with session_factory() as db:
        db.add_all(
            [
                Movie(
                    id=2571,
                    item_idx=10,
                    title="Matrix, The (1999)",
                    release_year=1999,
                    genres=["Action", "Sci-Fi", "Thriller"],
                    genres_search="|action|sci-fi|thriller|",
                    train_rating_count=2200,
                    avg_rating=4.35,
                ),
                Movie(
                    id=1,
                    item_idx=0,
                    title="Toy Story (1995)",
                    release_year=1995,
                    genres=["Animation", "Children's", "Comedy"],
                    genres_search="|animation|children's|comedy|",
                    train_rating_count=1800,
                    avg_rating=4.15,
                ),
                Movie(
                    id=541,
                    item_idx=42,
                    title="Blade Runner (1982)",
                    release_year=1982,
                    genres=["Film-Noir", "Sci-Fi"],
                    genres_search="|film-noir|sci-fi|",
                    train_rating_count=1500,
                    avg_rating=4.28,
                ),
                Movie(
                    id=3999,
                    item_idx=-1,
                    title="Guardian Angel (1994)",
                    release_year=1994,
                    genres=["Action", "Drama", "Thriller"],
                    genres_search="|action|drama|thriller|",
                    train_rating_count=0,
                    avg_rating=0.0,
                ),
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
        yield client

    await test_engine.dispose()


@pytest.mark.asyncio
async def test_health_and_jwt_auth_lifecycle(api_client: httpx.AsyncClient):
    h = await api_client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # Protected route rejects missing token
    unauth = await api_client.get("/api/v1/auth/me")
    assert unauth.status_code == 401

    # Register new user
    reg = await api_client.post(
        "/api/v1/auth/register",
        json={"email": "maya@sieve.ai", "username": "maya_dev", "password": "strongpassword123"},
    )
    assert reg.status_code == 201
    reg_body = reg.json()
    assert reg_body["token_type"] == "bearer"
    assert reg_body["user"]["username"] == "maya_dev"
    assert reg_body["user"]["onboarding_done"] is False

    # Duplicate email/username rejected with 409
    dup = await api_client.post(
        "/api/v1/auth/register",
        json={"email": "maya@sieve.ai", "username": "maya_dev", "password": "strongpassword123"},
    )
    assert dup.status_code == 409

    # Login succeeds and returns valid JWT
    bad_login = await api_client.post(
        "/api/v1/auth/login",
        json={"email_or_username": "maya_dev", "password": "wrongpassword"},
    )
    assert bad_login.status_code == 401

    login = await api_client.post(
        "/api/v1/auth/login",
        json={"email_or_username": "maya_dev", "password": "strongpassword123"},
    )
    assert login.status_code == 200
    token = login.json()["access_token"]

    me = await api_client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["email"] == "maya@sieve.ai"


@pytest.mark.asyncio
async def test_catalog_search_genre_filter_onboarding_seeds_and_cold_start_detail(api_client: httpx.AsyncClient):
    # Full catalog sorted by popularity
    all_res = await api_client.get("/api/v1/movies?sort=popular&page=1&page_size=10")
    assert all_res.status_code == 200
    body = all_res.json()
    assert body["total"] == 4
    assert body["items"][0]["id"] == 2571  # The Matrix (2,200 train ratings)

    # Search by query + genre filter
    scifi = await api_client.get("/api/v1/movies?genre=Sci-Fi")
    assert scifi.status_code == 200
    assert scifi.json()["total"] == 2

    q_res = await api_client.get("/api/v1/movies?q=blade")
    assert q_res.status_code == 200
    assert [m["id"] for m in q_res.json()["items"]] == [541]

    # Genre counts endpoint
    g_res = await api_client.get("/api/v1/movies/genres")
    assert g_res.status_code == 200
    genres_map = {row["genre"]: row["count"] for row in g_res.json()}
    assert genres_map["Sci-Fi"] == 2

    # Onboarding seeds exclude zero-rating cold-start items (item_idx = -1)
    seeds = await api_client.get("/api/v1/movies/onboarding-seeds?genres=Action&limit=10")
    assert seeds.status_code == 200
    seed_ids = [m["id"] for m in seeds.json()]
    assert 2571 in seed_ids
    assert 3999 not in seed_ids

    # Cold-start item detail still resolves cleanly with is_cold_start = True
    cold = await api_client.get("/api/v1/movies/3999")
    assert cold.status_code == 200
    assert cold.json()["is_cold_start"] is True

    missing = await api_client.get("/api/v1/movies/999999")
    assert missing.status_code == 404