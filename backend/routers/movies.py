from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from backend.database import get_db
from backend.repositories.movie_repo import (
    get_movie_by_id,
    get_onboarding_seed_movies,
    list_genre_counts,
    search_movies,
)
from backend.schemas import GenreCount, MoviePublic, PaginatedMoviesResponse, SimilarMoviesHydratedResponse
from backend.services.engine_client import EngineClient, get_engine_client
from backend.services.recommendation_service import get_hydrated_similar_movies

router = APIRouter(prefix="/movies", tags=["movies"])


@router.get("", response_model=PaginatedMoviesResponse)
async def browse_movies(
    q: Optional[str] = Query(default=None, max_length=120),
    genre: Optional[str] = Query(default=None, max_length=64),
    source: Optional[str] = Query(default=None, pattern=r"^(ml32m|tmdb_live|ml1m)$"),
    year_min: Optional[int] = Query(default=None, ge=1880, le=2035),
    year_max: Optional[int] = Query(default=None, ge=1880, le=2035),
    sort: str = Query(default="popular", pattern=r"^(popular|trending|rating|year|title)$"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> PaginatedMoviesResponse:
    movies, total = await search_movies(
        db,
        q=q,
        genre=genre,
        source=source,
        year_min=year_min,
        year_max=year_max,
        sort=sort,
        page=page,
        page_size=page_size,
    )
    return PaginatedMoviesResponse(
        items=[MoviePublic.model_validate(m) for m in movies],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/genres", response_model=List[GenreCount])
async def get_genres(db: AsyncSession = Depends(get_db)) -> List[GenreCount]:
    pairs = await list_genre_counts(db)
    return [GenreCount(genre=g, count=c) for g, c in pairs]


@router.get("/onboarding-seeds", response_model=List[MoviePublic])
async def get_onboarding_seeds(
    genres: Optional[List[str]] = Query(default=None),
    limit: int = Query(default=12, ge=4, le=30),
    db: AsyncSession = Depends(get_db),
) -> List[MoviePublic]:
    movies = await get_onboarding_seed_movies(db, genres=genres, limit=limit)
    return [MoviePublic.model_validate(m) for m in movies]


@router.get("/{movie_id}", response_model=MoviePublic)
async def get_movie_detail(movie_id: int, db: AsyncSession = Depends(get_db)) -> MoviePublic:
    movie = await get_movie_by_id(db, movie_id)
    if movie is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Movie {movie_id} not found")
    return MoviePublic.model_validate(movie)

@router.get("/{movie_id}/similar", response_model=SimilarMoviesHydratedResponse)
async def get_similar_movies(
    movie_id: int,
    k: int = Query(default=10, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
    engine_client: EngineClient = Depends(get_engine_client),
) -> SimilarMoviesHydratedResponse:
    return await get_hydrated_similar_movies(db=db, seed_movie_id=movie_id, engine_client=engine_client, k=k)