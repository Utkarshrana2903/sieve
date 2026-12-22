from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


# --- Auth & User DTOs ---
class UserRegisterRequest(BaseModel):
    email: EmailStr
    username: str = Field(min_length=3, max_length=64, pattern=r"^[a-zA-Z0-9_.-]+$")
    password: str = Field(min_length=8, max_length=128)


class UserLoginRequest(BaseModel):
    email_or_username: str = Field(min_length=1, max_length=255)
    password: str = Field(min_length=1, max_length=128)


class UserPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: EmailStr
    username: str
    ml_user_idx: Optional[int] = None
    onboarding_done: bool
    created_at: datetime


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserPublic


# --- Movie Catalog DTOs ---
class MoviePublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    tmdb_id: Optional[int] = None
    item_idx: int
    source: str = "ml32m"
    title: str
    release_date: Optional[str] = None
    release_year: Optional[int] = None
    genres: List[str]
    overview: Optional[str] = None
    director: Optional[str] = None
    top_cast: Optional[str] = None
    runtime_mins: Optional[int] = None
    train_rating_count: int
    avg_rating: float
    tmdb_popularity: float = 0.0
    tmdb_vote_avg: float = 0.0
    tmdb_vote_count: int = 0
    poster_url: Optional[str] = None
    backdrop_url: Optional[str] = None
    is_cold_start: bool


class PaginatedMoviesResponse(BaseModel):
    items: List[MoviePublic]
    total: int
    page: int
    page_size: int


class GenreCount(BaseModel):
    genre: str
    count: int


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str

# --- Ratings & Onboarding DTOs ---
class RatingUpsertRequest(BaseModel):
    movie_id: int = Field(ge=1)
    rating: float = Field(ge=1.0, le=5.0)


class RatingPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    movie_id: int
    rating: float
    created_at: datetime
    updated_at: datetime
    movie: MoviePublic


class OnboardingSubmitRequest(BaseModel):
    ratings: List[RatingUpsertRequest] = Field(min_length=1, max_length=30)


class OnboardingSubmitResponse(BaseModel):
    saved_count: int
    total_ratings: int
    onboarding_done: bool


# --- Watchlist DTOs ---
class WatchlistUpsertRequest(BaseModel):
    movie_id: int = Field(ge=1)
    status: Literal["planned", "watched"] = "planned"


class WatchlistItemPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    movie_id: int
    status: str
    added_at: datetime
    movie: MoviePublic


# --- Isolated Implicit Telemetry DTOs ---
class InteractionEventCreate(BaseModel):
    movie_id: int = Field(ge=1)
    event_type: Literal["click", "detail_view", "dismiss", "impression"]
    context_json: Optional[Dict[str, Any]] = None


class InteractionEventPublic(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    movie_id: int
    event_type: str
    context_json: Optional[Dict[str, Any]] = None
    created_at: datetime


# --- Taste Profile DTO ---
class TasteProfileSummary(BaseModel):
    total_ratings: int
    avg_rating: float
    rating_std: float
    positive_count: int
    top_genres: List[GenreCount]
    cold_start_regime: str
    onboarding_done: bool
    watchlist_count: int
    implicit_event_count: int

# --- Personalized Recommendations & Similar Movies DTOs ---
class RecommendedMoviePublic(BaseModel):
    rank: int
    score: float
    cf_score: float
    content_score: float
    badge: str
    reason: str
    movie: MoviePublic


class RecommendationsResponse(BaseModel):
    strategy: str
    alpha_u: float
    mmr_lambda: float
    engine_latency_ms: float
    fallback_used: bool
    items: List[RecommendedMoviePublic]


class SimilarMoviePublic(BaseModel):
    rank: int
    similarity: float
    reason: str
    movie: MoviePublic


class SimilarMoviesHydratedResponse(BaseModel):
    seed_movie: MoviePublic
    is_cold_start_seed: bool
    engine_latency_ms: float
    fallback_used: bool
    items: List[SimilarMoviePublic]

# --- Movie Reviews DTOs ---
class MovieReviewUpsertRequest(BaseModel):
    rating: Optional[float] = Field(default=None, ge=1.0, le=5.0)
    title: Optional[str] = Field(default=None, max_length=140)
    content: str = Field(min_length=4, max_length=4000)


class MovieReviewPublic(BaseModel):
    id: str
    source: Literal["sieve", "tmdb"]
    author: str
    author_user_id: Optional[int] = None
    avatar_url: Optional[str] = None
    rating: Optional[float] = None
    rating_scale: int = 5
    title: Optional[str] = None
    content: str
    created_at: Optional[datetime] = None
    url: Optional[str] = None


class MovieReviewsResponse(BaseModel):
    movie_id: int
    total_count: int
    sieve_count: int
    tmdb_count: int
    items: List[MovieReviewPublic]


# --- Watch Providers (Where to Watch) DTOs ---
class WatchProviderPublic(BaseModel):
    provider_id: int
    provider_name: str
    logo_url: Optional[str] = None


class MovieWatchProvidersResponse(BaseModel):
    movie_id: int
    tmdb_id: Optional[int] = None
    region: str
    available_regions: List[str] = Field(default_factory=list)
    link: Optional[str] = None
    stream: List[WatchProviderPublic] = Field(default_factory=list)
    free: List[WatchProviderPublic] = Field(default_factory=list)
    rent: List[WatchProviderPublic] = Field(default_factory=list)
    buy: List[WatchProviderPublic] = Field(default_factory=list)


# --- Movie Videos / Trailers DTOs ---
class MovieVideoPublic(BaseModel):
    id: str
    key: str
    name: str
    site: str
    type: str
    official: bool = False
    published_at: Optional[str] = None


class MovieVideosResponse(BaseModel):
    movie_id: int
    status: str = "ok"
    tmdb_id: Optional[int] = None
    primary_trailer: Optional[MovieVideoPublic] = None
    items: List[MovieVideoPublic] = Field(default_factory=list)
