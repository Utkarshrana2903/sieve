import type {
  AuthTokenResponse,
  GenreCount,
  HealthResponse,
  MoviePublic,
  MovieReviewPublic,
  MovieReviewsResponse,
  MovieVideosResponse,
  MovieWatchProvidersResponse,
  MovieSort,
  MovieSourceFilter,
  OnboardingSubmitResponse,
  PaginatedMoviesResponse,
  RatingPublic,
  RecommendationMode,
  RecommendationsResponse,
  SimilarMoviesHydratedResponse,
  TasteProfileSummary,
  UserPublic,
  WatchlistItemPublic,
} from "../types/api";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";
const TOKEN_KEY = "sieve_access_token";

export class ApiError extends Error {
  status: number;
  detail: string;
  isNetworkError: boolean;

  constructor(status: number, detail: string, isNetworkError = false) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
    this.isNetworkError = isNetworkError;
  }
}

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_KEY);
  }
}

let unauthorizedHandler: (() => void) | null = null;
export function onUnauthorized(cb: () => void): void {
  unauthorizedHandler = cb;
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  params?: Record<string, string | number | boolean | string[] | undefined | null>
): Promise<T> {
  const url = new URL(`${API_BASE}${path}`, window.location.origin);
  if (params) {
    for (const [k, v] of Object.entries(params)) {
      if (v === undefined || v === null || v === "") continue;
      if (Array.isArray(v)) {
        v.forEach((entry) => url.searchParams.append(k, entry));
      } else {
        url.searchParams.set(k, String(v));
      }
    }
  }

  const headers = new Headers(options.headers);
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const token = getStoredToken();
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  let resp: Response;
  try {
    resp = await fetch(url.toString(), { ...options, headers });
  } catch {
    throw new ApiError(
      0,
      "Unable to reach the Sieve API server on port 8000. Check that backend and engine are running.",
      true
    );
  }

  if (resp.status === 401 && !path.startsWith("/auth/")) {
    setStoredToken(null);
    unauthorizedHandler?.();
  }

  if (!resp.ok) {
    let detail = `Request failed (${resp.status})`;
    try {
      const body = await resp.json();
      if (typeof body?.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body?.detail) && body.detail[0]?.msg) {
        detail = body.detail.map((e: { msg: string }) => e.msg).join("; ");
      }
    } catch {
      // keep generic status message
    }
    throw new ApiError(resp.status, detail);
  }

  if (resp.status === 204) {
    return undefined as T;
  }
  return (await resp.json()) as T;
}

export const api = {
  health: () => request<HealthResponse>("/health"),

  // Auth
  register: (email: string, username: string, password: string) =>
    request<AuthTokenResponse>("/auth/register", {
      method: "POST",
      body: JSON.stringify({ email, username, password }),
    }),
  login: (email_or_username: string, password: string) =>
    request<AuthTokenResponse>("/auth/login", {
      method: "POST",
      body: JSON.stringify({ email_or_username, password }),
    }),
  me: () => request<UserPublic>("/auth/me"),

  // Catalog
  browseMovies: (opts: {
    q?: string;
    genre?: string;
    source?: MovieSourceFilter;
    year_min?: number;
    year_max?: number;
    sort?: MovieSort;
    page?: number;
    page_size?: number;
  }) => request<PaginatedMoviesResponse>("/movies", {}, opts),
  genres: () => request<GenreCount[]>("/movies/genres"),
  onboardingSeeds: (genres?: string[], limit = 16) =>
    request<MoviePublic[]>("/movies/onboarding-seeds", {}, { genres, limit }),
  movieDetail: (movieId: number) => request<MoviePublic>(`/movies/${movieId}`),
  similarMovies: (movieId: number, k = 10) =>
    request<SimilarMoviesHydratedResponse>(`/movies/${movieId}/similar`, {}, { k }),
  movieReviews: (movieId: number) =>
    request<MovieReviewsResponse>(`/movies/${movieId}/reviews`),
  movieWatchProviders: (movieId: number, region = "IN") =>
    request<MovieWatchProvidersResponse>(`/movies/${movieId}/watch-providers`, {}, { region }),
  movieVideos: (movieId: number) =>
    request<MovieVideosResponse>(`/movies/${movieId}/videos`),
  upsertMovieReview: (
    movieId: number,
    body: { rating?: number | null; title?: string | null; content: string }
  ) =>
    request<MovieReviewPublic>(`/movies/${movieId}/reviews`, {
      method: "PUT",
      body: JSON.stringify(body),
    }),
  deleteMovieReview: (movieId: number) =>
    request<void>(`/movies/${movieId}/reviews`, { method: "DELETE" }),

  // Recommendations
  recommendations: (opts: {
    k?: number;
    mmr_lambda?: number;
    exclude_watchlist?: boolean;
    mode?: RecommendationMode;
  }) => request<RecommendationsResponse>("/recommendations", {}, opts),

  // Ratings & Onboarding
  myRatings: () => request<RatingPublic[]>("/ratings"),
  upsertRating: (movie_id: number, rating: number) =>
    request<RatingPublic>("/ratings", {
      method: "PUT",
      body: JSON.stringify({ movie_id, rating }),
    }),
  deleteRating: (movieId: number) =>
    request<void>(`/ratings/${movieId}`, { method: "DELETE" }),
  submitOnboarding: (ratings: { movie_id: number; rating: number }[]) =>
    request<OnboardingSubmitResponse>("/ratings/onboarding", {
      method: "POST",
      body: JSON.stringify({ ratings }),
    }),

  // Watchlist
  myWatchlist: (status?: "planned" | "watched") =>
    request<WatchlistItemPublic[]>("/watchlist", {}, { status }),
  upsertWatchlist: (movie_id: number, status: "planned" | "watched" = "planned") =>
    request<WatchlistItemPublic>("/watchlist", {
      method: "PUT",
      body: JSON.stringify({ movie_id, status }),
    }),
  deleteWatchlist: (movieId: number) =>
    request<void>(`/watchlist/${movieId}`, { method: "DELETE" }),

  // Isolated Implicit Events
  logEvent: (
    movie_id: number,
    event_type: "click" | "detail_view" | "dismiss" | "impression",
    context_json?: Record<string, unknown>
  ) =>
    request<unknown>("/events", {
      method: "POST",
      body: JSON.stringify({ movie_id, event_type, context_json }),
    }).catch(() => undefined),

  // Taste Profile
  tasteProfile: () => request<TasteProfileSummary>("/profile/taste"),
};
