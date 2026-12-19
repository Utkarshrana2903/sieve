from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class RatedMovieInput(BaseModel):
    movie_id: int = Field(ge=1)
    rating: float = Field(ge=1.0, le=5.0)


class RecommendRequest(BaseModel):
    user_id: Optional[int] = None
    ml_user_idx: Optional[int] = None
    ratings: List[RatedMovieInput] = Field(default_factory=list)
    exclude_movie_ids: List[int] = Field(default_factory=list)
    k: int = Field(default=10, ge=1, le=50)
    mmr_lambda: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    mode: Literal["auto", "inductive_a5", "transductive_e06b"] = "auto"


class RecommendedMovieItem(BaseModel):
    movie_id: int
    rank: int
    score: float
    cf_score: float
    content_score: float
    badge: str
    reason: str


class RecommendResponse(BaseModel):
    strategy: str
    alpha_u: float
    mmr_lambda: float
    candidate_pool_size: int
    latency_ms: float
    items: List[RecommendedMovieItem]


class SimilarMovieItem(BaseModel):
    movie_id: int
    rank: int
    similarity: float
    reason: str


class SimilarMoviesResponse(BaseModel):
    seed_movie_id: int
    is_cold_start_seed: bool
    latency_ms: float
    items: List[SimilarMovieItem]


class EngineHealthResponse(BaseModel):
    status: str
    service: str
    version: str
    split_hash: str
    n_train_users: int
    n_train_items: int
    n_catalog_movies: int
    faiss_loaded: bool
    neural_gate_loaded: bool