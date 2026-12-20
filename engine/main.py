from contextlib import asynccontextmanager
from typing import Optional, Union

from fastapi import FastAPI, HTTPException, Query, Request, status

from engine.config import EngineSettings, get_engine_settings
from engine.inference import SieveInferenceRuntime
from engine.ml32m_inference import ML32MRecommendationEngine
from engine.schemas import (
    EngineHealthResponse,
    RecommendRequest,
    RecommendResponse,
    SimilarMoviesResponse,
)

RuntimeType = Union[SieveInferenceRuntime, ML32MRecommendationEngine]


def _build_runtime(settings: EngineSettings, catalog_mode: Optional[str] = None) -> RuntimeType:
    mode = (catalog_mode or settings.catalog_mode).lower()
    if mode == "ml32m":
        return ML32MRecommendationEngine(
            default_mmr_lambda=settings.ml32m_mmr_lam,
            stage1_k=settings.ml32m_stage1_k,
        )
    return SieveInferenceRuntime(settings)


def create_engine_app(catalog_mode: Optional[str] = None) -> FastAPI:
    settings = get_engine_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.runtime = _build_runtime(settings, catalog_mode=catalog_mode)
        yield
        app.state.runtime = None

    app = FastAPI(
        title="Sieve Recommendation Engine",
        version=settings.version,
        lifespan=lifespan,
    )

    def _get_runtime(request: Request) -> RuntimeType:
        rt = getattr(request.app.state, "runtime", None)
        if rt is None:
            rt = _build_runtime(settings, catalog_mode=catalog_mode)
            request.app.state.runtime = rt
        return rt

    @app.get("/v1/health", response_model=EngineHealthResponse)
    async def health(request: Request) -> EngineHealthResponse:
        rt = _get_runtime(request)
        if isinstance(rt, ML32MRecommendationEngine):
            return rt.health()
        return EngineHealthResponse(
            status="ok",
            service=settings.service_name,
            version=settings.version,
            split_hash=rt.split_hash,
            n_train_users=rt.n_train_users,
            n_train_items=rt.n_train_items,
            n_catalog_movies=len(rt.catalog_movie_ids),
            faiss_loaded=rt.faiss_index is not None,
            neural_gate_loaded=rt.neural_gate.model_ is not None,
        )

    @app.post("/v1/recommend", response_model=RecommendResponse)
    async def recommend(payload: RecommendRequest, request: Request) -> RecommendResponse:
        rt = _get_runtime(request)
        return rt.recommend(payload)

    @app.get("/v1/similar/{movie_id}", response_model=SimilarMoviesResponse)
    async def similar(
        movie_id: int,
        request: Request,
        k: int = Query(default=10, ge=1, le=50),
    ) -> SimilarMoviesResponse:
        rt = _get_runtime(request)
        try:
            return rt.similar_movies(seed_movie_id=movie_id, k=k)
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return app


app = create_engine_app()