import React, { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  ArrowLeft,
  Bookmark,
  Check,
  Clapperboard,
  Clock,
  EyeOff,
  Play,
  Trash2,
} from "lucide-react";
import { motion } from "motion/react";
import { api, ApiError } from "../api/client";
import { ApiErrorPanel } from "../components/ApiErrorPanel";
import { MovieCard } from "../components/MovieCard";
import { MovieReviewsSection } from "../components/MovieReviewsSection";
import { StarRating } from "../components/StarRating";
import { TiltPoster } from "../components/TiltPoster";
import { TrailerModal } from "../components/TrailerModal";
import { WatchProvidersCard } from "../components/WatchProvidersCard";
import { useToast } from "../context/ToastContext";
import type { MoviePublic, MovieVideosResponse, SimilarMoviesHydratedResponse } from "../types/api";
import { formatRuntime, normalizeTitle } from "../utils/format";
import { tryTmdbProxyFallback } from "../utils/media";

const AudienceScoreRing: React.FC<{ value: number; max: number }> = ({ value, max }) => {
  const radius = 21;
  const circumference = 2 * Math.PI * radius;
  const ratio = Math.min(1, Math.max(0, value / max));
  const dashOffset = circumference * (1 - ratio);

  return (
    <div className="relative h-14 w-14 shrink-0 flex items-center justify-center">
      <svg className="h-14 w-14 -rotate-90" viewBox="0 0 52 52" aria-hidden="true">
        <circle
          cx="26"
          cy="26"
          r={radius}
          fill="none"
          stroke="rgba(255,255,255,0.1)"
          strokeWidth="3.5"
        />
        <circle
          cx="26"
          cy="26"
          r={radius}
          fill="none"
          stroke="#E5A93C"
          strokeWidth="3.5"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          className="transition-all duration-500"
        />
      </svg>
      <span className="absolute font-mono text-[13px] font-semibold tabular-nums text-[#F4F2ED]">
        {value.toFixed(1)}
      </span>
    </div>
  );
};

export const MovieDetailPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const movieId = Number(id);
  const navigate = useNavigate();
  const { pushToast } = useToast();

  const [movie, setMovie] = useState<MoviePublic | null>(null);
  const [similar, setSimilar] = useState<SimilarMoviesHydratedResponse | null>(null);
  const [videos, setVideos] = useState<MovieVideosResponse | null>(null);
  const [trailerOpen, setTrailerOpen] = useState(false);
  const [ratingsMap, setRatingsMap] = useState<Record<number, number>>({});
  const [watchlistMap, setWatchlistMap] = useState<Record<number, "planned" | "watched">>({});
  const [loading, setLoading] = useState(true);
  const [notFound, setNotFound] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    window.scrollTo({ top: 0 });
    if (!Number.isInteger(movieId) || movieId < 1) {
      setNotFound(true);
      setLoading(false);
      return;
    }

    let active = true;
    setLoading(true);
    setNotFound(false);
    setError(null);

    (async () => {
      try {
        setTrailerOpen(false);
        const [detail, sim, vids, rats, wl] = await Promise.all([
          api.movieDetail(movieId),
          api.similarMovies(movieId, 12).catch(() => null),
          api.movieVideos(movieId).catch(() => null),
          api.myRatings().catch(() => []),
          api.myWatchlist().catch(() => []),
        ]);
        if (!active) return;

        setMovie(detail);
        setSimilar(sim);
        setVideos(vids);
        const rMap: Record<number, number> = {};
        rats.forEach((r) => {
          rMap[r.movie_id] = r.rating;
        });
        const wMap: Record<number, "planned" | "watched"> = {};
        wl.forEach((w) => {
          wMap[w.movie_id] = w.status;
        });
        setRatingsMap(rMap);
        setWatchlistMap(wMap);
      } catch (err) {
        if (!active) return;
        if (err instanceof ApiError && err.status === 404) {
          setNotFound(true);
        } else {
          setError(err instanceof ApiError ? err.detail : "Could not load film details.");
        }
      } finally {
        if (active) setLoading(false);
      }
    })();

    return () => {
      active = false;
    };
  }, [movieId]);

  const userRating = ratingsMap[movieId] ?? null;
  const watchlistStatus = watchlistMap[movieId] ?? null;

  const handleRateAny = async (targetId: number, rating: number) => {
    const prev = ratingsMap[targetId];
    setRatingsMap((m) => ({ ...m, [targetId]: rating }));
    try {
      await api.upsertRating(targetId, rating);
      pushToast(`Saved ${rating.toFixed(0)}★ rating`, "success");
    } catch (err) {
      setRatingsMap((m) => {
        const next = { ...m };
        if (prev === undefined) delete next[targetId];
        else next[targetId] = prev;
        return next;
      });
      pushToast(err instanceof ApiError ? err.detail : "Could not save rating.", "error");
    }
  };

  const handleClearRating = async () => {
    const prev = ratingsMap[movieId];
    setRatingsMap((m) => {
      const next = { ...m };
      delete next[movieId];
      return next;
    });
    try {
      await api.deleteRating(movieId);
      pushToast("Removed rating", "info");
    } catch (err) {
      if (prev !== undefined) setRatingsMap((m) => ({ ...m, [movieId]: prev }));
      pushToast(err instanceof ApiError ? err.detail : "Could not remove rating.", "error");
    }
  };

  const handleWatchlistStatus = async (nextStatus: "planned" | "watched") => {
    const prev = watchlistMap[movieId];
    try {
      if (prev === nextStatus) {
        setWatchlistMap((m) => {
          const next = { ...m };
          delete next[movieId];
          return next;
        });
        await api.deleteWatchlist(movieId);
        pushToast("Removed from watchlist", "info");
      } else {
        setWatchlistMap((m) => ({ ...m, [movieId]: nextStatus }));
        await api.upsertWatchlist(movieId, nextStatus);
        pushToast(
          nextStatus === "watched" ? "Marked as watched" : "Saved to planned watchlist",
          "success"
        );
      }
    } catch (err) {
      if (prev) setWatchlistMap((m) => ({ ...m, [movieId]: prev }));
      pushToast(err instanceof ApiError ? err.detail : "Watchlist update failed.", "error");
    }
  };

  const handleToggleSimilarWatchlist = async (targetId: number) => {
    const prev = watchlistMap[targetId];
    try {
      if (prev) {
        setWatchlistMap((m) => {
          const next = { ...m };
          delete next[targetId];
          return next;
        });
        await api.deleteWatchlist(targetId);
        pushToast("Removed from watchlist", "info");
      } else {
        setWatchlistMap((m) => ({ ...m, [targetId]: "planned" }));
        await api.upsertWatchlist(targetId, "planned");
        pushToast("Added to watchlist", "success");
      }
    } catch (err) {
      if (prev) setWatchlistMap((m) => ({ ...m, [targetId]: prev }));
      pushToast(err instanceof ApiError ? err.detail : "Watchlist update failed.", "error");
    }
  };

  const handleDismiss = async () => {
    await api.logEvent(movieId, "dismiss", { source: "movie_detail" });
    pushToast("Marked as not interested", "info");
  };

  if (loading) {
    return (
      <div className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 pt-8 space-y-8">
        <div className="h-[420px] w-full glass-hud rounded-[18px] animate-pulse" />
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {[0, 1, 2].map((i) => (
            <div key={i} className="h-44 bento-tile rounded-[16px] animate-pulse" />
          ))}
        </div>
      </div>
    );
  }

  if (notFound) {
    return (
      <div className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 py-24 space-y-4">
        <span className="font-mono text-xs text-[#E5A93C]">404 · Not found</span>
        <h1 className="text-3xl font-semibold text-[#F4F2ED]">
          Film #{id} isn't in this catalog
        </h1>
        <p className="text-sm text-[#9CA3AF]">
          Try searching by title, director, or cast in Explore.
        </p>
        <Link
          to="/explore"
          className="inline-block px-5 py-2.5 text-xs font-semibold bg-[#E5A93C] text-[#08090C] rounded-full"
        >
          Back to Explore
        </Link>
      </div>
    );
  }

  if (error || !movie) {
    return (
      <div className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 pt-10">
        <ApiErrorPanel
          message={error ?? "Film unavailable."}
          onRetry={() => window.location.reload()}
        />
      </div>
    );
  }

  const cleanTitle = normalizeTitle(movie.title);
  const runtime = formatRuntime(movie.runtime_mins);
  const directors = (movie.director ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 3);
  const castChips = (movie.top_cast ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 6);

  const hasTmdbScore = Boolean(movie.tmdb_vote_count && movie.tmdb_vote_avg);
  const scoreVal = hasTmdbScore ? movie.tmdb_vote_avg! : movie.avg_rating;
  const scoreMax = hasTmdbScore ? 10 : 5;

  return (
    <div className="-mt-20">
      {/* 1. FULL-BLEED ATMOSPHERIC CINEMA HERO (Balanced 3-Column Layout) */}
      <section className="relative overflow-hidden border-b border-white/8 pt-24 pb-12">
        {movie.backdrop_url && (
          <img
            src={movie.backdrop_url}
            alt=""
            className="pointer-events-none absolute inset-0 w-full h-full object-cover opacity-32 blur-[2px]"
            onError={(e) => { tryTmdbProxyFallback(e.currentTarget, movie.backdrop_url); }}
          />
        )}
        <div className="pointer-events-none absolute inset-0 bg-gradient-to-t from-[#08090C] via-[#08090C]/78 to-[#08090C]/65" />
        <div
          className="pointer-events-none absolute inset-0"
          style={{
            background:
              "linear-gradient(90deg, rgba(8,9,12,0.92) 0%, rgba(8,9,12,0.52) 45%, rgba(8,9,12,0.9) 100%)",
          }}
        />

        <div className="relative z-10 max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 space-y-6">
          <button
            type="button"
            onClick={() => navigate(-1)}
            className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-full glass-hud text-xs text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25 transition-colors cursor-pointer"
          >
            <ArrowLeft className="h-3.5 w-3.5" strokeWidth={1.7} />
            Back
          </button>

          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-10 items-center">
            {/* LEFT (3 cols): 3D Tilting Poster Anchor */}
            <motion.div
              initial={{ opacity: 0, scale: 0.96, y: 12 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
              className="lg:col-span-3 flex justify-center lg:justify-start"
            >
              <div className="w-[235px] sm:w-[270px]">
                <TiltPoster
                  movieId={movie.id}
                  title={cleanTitle}
                  year={movie.release_year}
                  posterUrl={movie.poster_url}
                  genres={movie.genres}
                />
              </div>
            </motion.div>

            {/* CENTER (6 cols): Editorial Film Details & Interactive Actions */}
            <motion.div
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.36, ease: [0.16, 1, 0.3, 1] }}
              className="lg:col-span-6 space-y-5"
            >
              <div className="space-y-3">
                <div className="flex flex-wrap items-center gap-2.5 text-xs text-[#9CA3AF]">
                  {movie.source === "tmdb_live" && (
                    <span className="px-2.5 py-0.5 rounded-full bg-[#E5A93C]/16 border border-[#E5A93C]/40 text-[11px] font-medium text-[#E5A93C]">
                      New release
                    </span>
                  )}
                  {movie.release_year && (
                    <span className="font-mono tabular-nums text-[#F4F2ED] font-medium">
                      {movie.release_year}
                    </span>
                  )}
                  {runtime && (
                    <>
                      <span className="text-white/25">·</span>
                      <span className="inline-flex items-center gap-1">
                        <Clock className="h-3.5 w-3.5 text-[#636B78]" strokeWidth={1.6} />
                        {runtime}
                      </span>
                    </>
                  )}
                </div>

                <h1 className="text-3xl sm:text-5xl font-semibold text-[#F4F2ED] leading-[1.06] tracking-tight">
                  {cleanTitle}
                </h1>

                {movie.genres.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 pt-1">
                    {movie.genres.map((g) => (
                      <Link
                        key={g}
                        to={`/explore?genre=${encodeURIComponent(g)}`}
                        className="px-3 py-1 rounded-full bg-white/[0.06] border border-white/12 text-xs text-[#F4F2ED]/85 hover:border-[#E5A93C]/50 hover:text-[#E5A93C] transition-colors"
                      >
                        {g}
                      </Link>
                    ))}
                  </div>
                )}
              </div>

              {movie.overview && (
                <p className="text-sm sm:text-[15px] text-[#F4F2ED]/85 leading-relaxed">
                  {movie.overview}
                </p>
              )}

              {/* Clickable Director & Cast Discovery Chips */}
              {(directors.length > 0 || castChips.length > 0) && (
                <div className="flex flex-wrap items-center gap-2">
                  {directors.map((name) => (
                    <Link
                      key={`dir-${name}`}
                      to={`/explore?q=${encodeURIComponent(name)}`}
                      className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#E5A93C]/14 border border-[#E5A93C]/35 text-xs font-medium text-[#F4F2ED] hover:bg-[#E5A93C]/24 transition-colors"
                    >
                      <Clapperboard className="h-3.5 w-3.5 text-[#E5A93C]" strokeWidth={1.7} />
                      {name}
                    </Link>
                  ))}
                  {castChips.map((name) => (
                    <Link
                      key={`cast-${name}`}
                      to={`/explore?q=${encodeURIComponent(name)}`}
                      className="px-3 py-1 rounded-full bg-white/[0.05] border border-white/10 text-xs text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25 transition-colors"
                    >
                      {name}
                    </Link>
                  ))}
                </div>
              )}

              {/* Interactive Action Dock */}
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <div className="inline-flex items-center gap-3 px-4 py-2 rounded-full glass-dock">
                  <span className="text-xs text-[#9CA3AF]">
                    {userRating !== null
                      ? `Your rating · ${userRating.toFixed(0)}★`
                      : "Rate this film"}
                  </span>
                  <StarRating
                    value={userRating}
                    onChange={(r) => void handleRateAny(movieId, r)}
                    size="md"
                  />
                  {userRating !== null && (
                    <button
                      type="button"
                      onClick={() => void handleClearRating()}
                      className="text-[#636B78] hover:text-[#E05A52] transition-colors cursor-pointer"
                      title="Remove rating"
                      aria-label="Remove rating"
                    >
                      <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} />
                    </button>
                  )}
                </div>

                {(videos?.primary_trailer || (videos?.items.length ?? 0) > 0) && (
                  <button
                    type="button"
                    onClick={() => setTrailerOpen(true)}
                    className="inline-flex items-center gap-1.5 px-4 py-2.5 text-xs font-semibold rounded-full bg-[#E5A93C] text-[#08090C] hover:bg-[#eab44f] shadow-[0_12px_28px_-10px_rgba(229,169,60,0.65)] transition-colors cursor-pointer"
                  >
                    <Play className="h-3.5 w-3.5 fill-[#08090C]" />
                    Watch trailer
                  </button>
                )}

                <button
                  type="button"
                  onClick={() => void handleWatchlistStatus("planned")}
                  className={`inline-flex items-center gap-1.5 px-4 py-2.5 text-xs rounded-full border transition-colors cursor-pointer ${
                    watchlistStatus === "planned"
                      ? "bg-[#E5A93C] border-[#E5A93C] text-[#08090C] font-semibold"
                      : "glass-hud text-[#F4F2ED] hover:border-[#E5A93C]/50"
                  }`}
                >
                  <Bookmark
                    className={`h-3.5 w-3.5 ${
                      watchlistStatus === "planned" ? "fill-[#08090C]" : ""
                    }`}
                    strokeWidth={1.7}
                  />
                  {watchlistStatus === "planned" ? "In planned" : "Plan to watch"}
                </button>

                <button
                  type="button"
                  onClick={() => void handleWatchlistStatus("watched")}
                  className={`inline-flex items-center gap-1.5 px-4 py-2.5 text-xs rounded-full border transition-colors cursor-pointer ${
                    watchlistStatus === "watched"
                      ? "bg-[#5BA882] border-[#5BA882] text-[#08090C] font-semibold"
                      : "glass-hud text-[#F4F2ED] hover:border-white/25"
                  }`}
                >
                  <Check className="h-3.5 w-3.5" strokeWidth={2} />
                  {watchlistStatus === "watched" ? "Watched" : "Mark watched"}
                </button>

                <button
                  type="button"
                  onClick={() => void handleDismiss()}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs text-[#9CA3AF] hover:text-[#F4F2ED] transition-colors cursor-pointer"
                  title="Mark as not interested"
                >
                  <EyeOff className="h-3.5 w-3.5" strokeWidth={1.6} />
                  Not interested
                </button>
              </div>
            </motion.div>

            {/* RIGHT (3 cols): Stacked Bento Rail — Audience Score + Available On */}
            <motion.aside
              initial={{ opacity: 0, x: 14 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.38, ease: [0.16, 1, 0.3, 1] }}
              className="lg:col-span-3 space-y-3.5"
            >
              {scoreVal > 0 && (
                <div className="bento-tile rounded-[16px] p-4 flex items-center justify-between gap-3">
                  <div className="flex items-center gap-3.5 min-w-0">
                    <AudienceScoreRing value={scoreVal} max={scoreMax} />
                    <div className="min-w-0">
                      <p className="text-xs font-medium text-[#F4F2ED]">Audience score</p>
                      <p className="text-[11px] text-[#9CA3AF] mt-0.5 font-mono tabular-nums truncate">
                        {hasTmdbScore
                          ? `${movie.tmdb_vote_count!.toLocaleString()} votes`
                          : `${movie.train_rating_count.toLocaleString()} ratings`}
                      </p>
                    </div>
                  </div>
                  <span className="font-mono text-[10px] text-[#636B78] shrink-0">
                    /{scoreMax}
                  </span>
                </div>
              )}

              <WatchProvidersCard movieId={movie.id} movieTitle={cleanTitle} />
            </motion.aside>
          </div>
        </div>
      </section>

      {/* 2. USER REVIEWS SECTION (Top 3 shown -> Expand to see more + Write your own) */}
      <MovieReviewsSection
        movieId={movie.id}
        movieTitle={cleanTitle}
        userRating={userRating}
        onUserRatingSynced={(r) => setRatingsMap((m) => ({ ...m, [movie.id]: r }))}
      />

      {/* 3. SIMILAR FILMS SHELF */}
      <section className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 py-10 space-y-5">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-xl sm:text-2xl font-semibold text-[#F4F2ED]">
              Because you're viewing {cleanTitle}
            </h2>
            <p className="text-xs text-[#9CA3AF] mt-1">
              Similar films matched by story, tone, and filmmaker — hold any poster to peek inside.
            </p>
          </div>
        </div>

        {!similar || similar.items.length === 0 ? (
          <p className="text-xs text-[#636B78]">No similar titles found yet.</p>
        ) : (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-x-5 gap-y-8">
            {similar.items.map((item) => (
              <MovieCard
                key={item.movie.id}
                movie={item.movie}
                userRating={ratingsMap[item.movie.id] ?? null}
                watchlistStatus={watchlistMap[item.movie.id] ?? null}
                sourceView="movie_detail_similar"
                onRate={(id, r) => void handleRateAny(id, r)}
                onToggleWatchlist={(id) => void handleToggleSimilarWatchlist(id)}
              />
            ))}
          </div>
        )}
      </section>

      <TrailerModal
        open={trailerOpen}
        movieTitle={cleanTitle}
        videos={videos?.items ?? []}
        initialVideo={videos?.primary_trailer ?? null}
        onClose={() => setTrailerOpen(false)}
      />
    </div>
  );
};
