import pandas as pd
import pytest
import httpx
from engine.main import create_engine_app

from engine.ml32m_inference import ML32MRecommendationEngine, PROC_DIR
from engine.schemas import RatedMovieInput, RecommendRequest


@pytest.fixture(scope="module")
def ml32m_engine():
    return ML32MRecommendationEngine()


def test_ml32m_engine_health_and_catalog_scale(ml32m_engine):
    h = ml32m_engine.health()
    assert h.status == "ok"
    assert h.n_catalog_movies == 98758
    assert h.n_train_users == 200948
    assert h.faiss_loaded is True


def test_ml32m_cold_start_and_inductive_fold_in_with_2024_release(ml32m_engine):
    # 1. Zero-history cold start
    res0 = ml32m_engine.recommend(RecommendRequest(ratings=[], k=10))
    assert res0.strategy == "cold_start_popularity"
    assert len(res0.items) == 10
    assert res0.latency_ms < 250.0

    # 2. Inductive fold-in seeded with a zero-rating 2024 release (Dune: Part Two) + classic sci-fi
    df = pd.read_parquet(PROC_DIR / "catalog_unified.parquet")
    dune2_id = int(df.loc[df["title"].str.contains("Dune: Part Two", case=False, na=False), "movie_id"].iloc[0])
    matrix_id = 2571  # The Matrix (1999) in ML-32M

    res_ind = ml32m_engine.recommend(
        RecommendRequest(
            ratings=[
                RatedMovieInput(movie_id=dune2_id, rating=5.0),
                RatedMovieInput(movie_id=matrix_id, rating=5.0),
            ],
            k=10,
        )
    )
    assert res_ind.strategy == "inductive_ml32m_two_stage"
    assert len(res_ind.items) == 10
    assert dune2_id not in {it.movie_id for it in res_ind.items}
    assert matrix_id not in {it.movie_id for it in res_ind.items}
    assert res_ind.candidate_pool_size >= 150
    assert res_ind.latency_ms < 250.0


def test_ml32m_transductive_and_similar_cold_start_movie(ml32m_engine):
    # Transductive veteran user
    res_t = ml32m_engine.recommend(RecommendRequest(ml_user_idx=0, k=10, mode="transductive_e06b"))
    assert res_t.strategy == "transductive_e06c_faiss"
    assert len(res_t.items) == 10

    # FR-08 Similar Movies on zero-rating 2024 release
    df = pd.read_parquet(PROC_DIR / "catalog_unified.parquet")
    dune2_id = int(df.loc[df["title"].str.contains("Dune: Part Two", case=False, na=False), "movie_id"].iloc[0])
    sim = ml32m_engine.similar_movies(dune2_id, k=8)
    assert sim.is_cold_start_seed is True
    assert len(sim.items) == 8
    assert sim.latency_ms < 100.0

@pytest.mark.asyncio
async def test_ml32m_engine_fastapi_endpoints():
    app = create_engine_app(catalog_mode="ml32m")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        h = await client.get("/v1/health")
        assert h.status_code == 200
        assert h.json()["n_catalog_movies"] == 98758

        r = await client.post(
            "/v1/recommend",
            json={"ratings": [{"movie_id": 2571, "rating": 5.0}], "k": 5},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["strategy"] == "inductive_ml32m_two_stage"
        assert len(body["items"]) == 5

        s = await client.get("/v1/similar/2571", params={"k": 5})
        assert s.status_code == 200
        assert len(s.json()["items"]) == 5