export interface UserPublic {
  id: number;
  email: string;
  username: string;
  ml_user_idx: number | null;
  onboarding_done: boolean;
  created_at: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  user: UserPublic;
}

export interface MoviePublic {
  id: number;
  item_idx: number;
  tmdb_id?: number | null;
  source?: string;
  title: string;
  release_year: number | null;
  release_date?: string | null;
  genres: string[];
  overview?: string | null;
  director?: string | null;
  top_cast?: string | null;
  runtime_mins?: number | null;
  train_rating_count: number;
  avg_rating: number;
  tmdb_popularity?: number;
  tmdb_vote_avg?: number;
  tmdb_vote_count?: number;
  poster_url: string | null;
  backdrop_url?: string | null;
  is_cold_start: boolean;
}

export interface PaginatedMoviesResponse {
  items: MoviePublic[];
  total: number;
  page: number;
  page_size: number;
}

export interface GenreCount {
  genre: string;
  count: number;
}

export interface RatingPublic {
  movie_id: number;
  rating: number;
  created_at: string;
  updated_at: string;
  movie: MoviePublic;
}

export interface OnboardingSubmitResponse {
  saved_count: number;
  total_ratings: number;
  onboarding_done: boolean;
}

export interface WatchlistItemPublic {
  movie_id: number;
  status: "planned" | "watched";
  added_at: string;
  movie: MoviePublic;
}

export interface TasteProfileSummary {
  total_ratings: number;
  avg_rating: number;
  rating_std: number;
  positive_count: number;
  top_genres: GenreCount[];
  cold_start_regime: string;
  onboarding_done: boolean;
  watchlist_count: number;
  implicit_event_count: number;
}

export interface RecommendedMoviePublic {
  rank: number;
  score: number;
  cf_score: number;
  content_score: number;
  badge: string;
  reason: string;
  movie: MoviePublic;
}

export interface RecommendationsResponse {
  strategy: string;
  alpha_u: number;
  mmr_lambda: number;
  engine_latency_ms: number;
  fallback_used: boolean;
  items: RecommendedMoviePublic[];
}

export interface SimilarMoviePublic {
  rank: number;
  similarity: number;
  reason: string;
  movie: MoviePublic;
}

export interface SimilarMoviesHydratedResponse {
  seed_movie: MoviePublic;
  is_cold_start_seed: boolean;
  engine_latency_ms: number;
  fallback_used: boolean;
  items: SimilarMoviePublic[];
}

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
}

export type RecommendationMode = "auto" | "inductive_a5" | "transductive_e06b";
export type MovieSort = "popular" | "trending" | "rating" | "year" | "title";
export type MovieSourceFilter = "" | "ml32m" | "tmdb_live";

export interface MovieReviewPublic {
  id: string;
  source: "sieve" | "tmdb";
  author: string;
  author_user_id: number | null;
  avatar_url: string | null;
  rating: number | null;
  rating_scale: number;
  title: string | null;
  content: string;
  created_at: string | null;
  url: string | null;
}

export interface MovieReviewsResponse {
  movie_id: number;
  total_count: number;
  sieve_count: number;
  tmdb_count: number;
  items: MovieReviewPublic[];
}

export interface WatchProviderPublic {
  provider_id: number;
  provider_name: string;
  logo_url: string | null;
}

export interface MovieWatchProvidersResponse {
  movie_id: number;
  status?: string;
  tmdb_id: number | null;
  region: string;
  available_regions: string[];
  link: string | null;
  stream: WatchProviderPublic[];
  free: WatchProviderPublic[];
  rent: WatchProviderPublic[];
  buy: WatchProviderPublic[];
}

export interface MovieVideoPublic {
  id: string;
  key: string;
  name: string;
  site: string;
  type: string;
  official: boolean;
  published_at: string | null;
}

export interface MovieVideosResponse {
  movie_id: number;
  status?: string;
  tmdb_id: number | null;
  primary_trailer: MovieVideoPublic | null;
  items: MovieVideoPublic[];
}
