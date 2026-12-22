import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import { Link, useLocation } from "react-router-dom";
import {
  ArrowUpRight,
  Bookmark,
  Check,
  Clapperboard,
  Sparkles,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { api } from "../api/client";
import { PosterPlate } from "../components/PosterPlate";
import { StarRating } from "../components/StarRating";
import { TiltPoster } from "../components/TiltPoster";
import type { MoviePublic, SimilarMoviePublic } from "../types/api";
import { formatRuntime, humanizeReason, normalizeTitle } from "../utils/format";

export interface QuickPeekPayload {
  movie: MoviePublic;
  userRating: number | null;
  watchlistStatus: "planned" | "watched" | null;
  reason?: string;
  onRate?: (movieId: number, rating: number) => void;
  onToggleWatchlist?: (movieId: number) => void;
}

interface QuickPeekContextValue {
  isOpen: boolean;
  activeMovieId: number | null;
  openPeek: (payload: QuickPeekPayload) => void;
  closeNow: () => void;
}

const QuickPeekContext = createContext<QuickPeekContextValue | null>(null);

function distanceToRect(x: number, y: number, rect: DOMRect): number {
  const dx = Math.max(rect.left - x, 0, x - rect.right);
  const dy = Math.max(rect.top - y, 0, y - rect.bottom);
  return Math.hypot(dx, dy);
}

const ScoreRing: React.FC<{ value: number; max: number }> = ({ value, max }) => {
  const radius = 17;
  const circumference = 2 * Math.PI * radius;
  const ratio = Math.min(1, Math.max(0, value / max));
  const dashOffset = circumference * (1 - ratio);

  return (
    <div className="relative h-11 w-11 shrink-0 flex items-center justify-center">
      <svg className="h-11 w-11 -rotate-90" viewBox="0 0 44 44" aria-hidden="true">
        <circle
          cx="22"
          cy="22"
          r={radius}
          fill="none"
          stroke="rgba(255,255,255,0.1)"
          strokeWidth="3"
        />
        <circle
          cx="22"
          cy="22"
          r={radius}
          fill="none"
          stroke="#E5A93C"
          strokeWidth="3"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
        />
      </svg>
      <span className="absolute font-mono text-[11px] font-semibold tabular-nums text-[#F4F2ED]">
        {value.toFixed(1)}
      </span>
    </div>
  );
};

export const QuickPeekProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const location = useLocation();
  const [payload, setPayload] = useState<QuickPeekPayload | null>(null);
  const [similarCache, setSimilarCache] = useState<Record<number, SimilarMoviePublic[]>>({});
  const [loadingSimilar, setLoadingSimilar] = useState(false);

  const cardRef = useRef<HTMLDivElement | null>(null);
  const closeTimerRef = useRef<number | null>(null);
  const hasEnteredCardRef = useRef(false);
  const minOutsideDistRef = useRef<number | null>(null);

  const cancelClose = useCallback(() => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const closeNow = useCallback(() => {
    cancelClose();
    hasEnteredCardRef.current = false;
    minOutsideDistRef.current = null;
    setPayload(null);
  }, [cancelClose]);

  const scheduleClose = useCallback(
    (delayMs = 160) => {
      cancelClose();
      closeTimerRef.current = window.setTimeout(() => {
        closeTimerRef.current = null;
        hasEnteredCardRef.current = false;
        minOutsideDistRef.current = null;
        setPayload(null);
      }, delayMs);
    },
    [cancelClose]
  );

  const openPeek = useCallback(
    (next: QuickPeekPayload) => {
      cancelClose();
      hasEnteredCardRef.current = false;
      minOutsideDistRef.current = null;
      setPayload(next);
    },
    [cancelClose]
  );

  // Close pop-out on route navigation
  useEffect(() => {
    closeNow();
  }, [location.pathname, location.search, closeNow]);

  // Close pop-out on Escape
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeNow();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      cancelClose();
    };
  }, [closeNow, cancelClose]);

  // Lazily fetch 3 similar films for whichever movie is popped out
  const activeMovieId = payload?.movie.id ?? null;
  useEffect(() => {
    if (activeMovieId === null) return;
    if (similarCache[activeMovieId]) return;

    let active = true;
    setLoadingSimilar(true);
    (async () => {
      try {
        const res = await api.similarMovies(activeMovieId, 3);
        if (active) {
          setSimilarCache((prev) => ({ ...prev, [activeMovieId]: res.items.slice(0, 3) }));
        }
      } catch {
        if (active) {
          setSimilarCache((prev) => ({ ...prev, [activeMovieId]: [] }));
        }
      } finally {
        if (active) setLoadingSimilar(false);
      }
    })();

    return () => {
      active = false;
    };
  }, [activeMovieId, similarCache]);

  const handleBackdropMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!cardRef.current) return;
    const dist = distanceToRect(e.clientX, e.clientY, cardRef.current.getBoundingClientRect());
    if (dist === 0) {
      hasEnteredCardRef.current = true;
      cancelClose();
      return;
    }

    if (hasEnteredCardRef.current) {
      if (closeTimerRef.current === null) {
        scheduleClose(160);
      }
      return;
    }

    // Cursor started outside the centered card (e.g., far-edge column):
    // allow gliding inward toward the card, dismiss immediately if moving away
    if (minOutsideDistRef.current === null) {
      minOutsideDistRef.current = dist;
    } else if (dist < minOutsideDistRef.current) {
      minOutsideDistRef.current = dist;
    } else if (dist > minOutsideDistRef.current + 32) {
      closeNow();
    }
  };

  const handleRateInside = (rating: number) => {
    if (!payload) return;
    const movieId = payload.movie.id;
    setPayload((prev) => (prev ? { ...prev, userRating: rating } : prev));
    if (payload.onRate) {
      payload.onRate(movieId, rating);
    } else {
      void api.upsertRating(movieId, rating);
    }
  };

  const handleWatchlistInside = () => {
    if (!payload) return;
    const movieId = payload.movie.id;
    const nextStatus = payload.watchlistStatus ? null : "planned";
    setPayload((prev) => (prev ? { ...prev, watchlistStatus: nextStatus } : prev));
    if (payload.onToggleWatchlist) {
      payload.onToggleWatchlist(movieId);
    } else if (nextStatus) {
      void api.upsertWatchlist(movieId, "planned");
    } else {
      void api.deleteWatchlist(movieId);
    }
  };

  const hopToSimilar = (sim: SimilarMoviePublic) => {
    if (!payload) return;
    cancelClose();
    setPayload({
      movie: sim.movie,
      userRating: null,
      watchlistStatus: null,
      reason: undefined,
      onRate: payload.onRate,
      onToggleWatchlist: payload.onToggleWatchlist,
    });
  };

  const movie = payload?.movie ?? null;
  const cleanTitle = movie ? normalizeTitle(movie.title) : "";
  const runtime = formatRuntime(movie?.runtime_mins);
  const directors = (movie?.director ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 2);
  const cast = (movie?.top_cast ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 4);
  const hasTmdb = Boolean(movie?.tmdb_vote_count && movie.tmdb_vote_avg);
  const ringVal = hasTmdb ? movie!.tmdb_vote_avg! : movie?.avg_rating ?? 0;
  const ringMax = hasTmdb ? 10 : 5;
  const similarItems = movie ? similarCache[movie.id] ?? [] : [];

  return (
    <QuickPeekContext.Provider
      value={{
        isOpen: payload !== null,
        activeMovieId,
        openPeek,
        closeNow,
      }}
    >
      {children}

      {/* CENTERED POP-OUT CINEMA FOCUS STAGE (Closes on hover-out of the card pill) */}
      <AnimatePresence>
        {payload && movie && (
          <motion.div
            key="cinema-popout-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.2 }}
            onClick={closeNow}
            onMouseMove={handleBackdropMouseMove}
            className="fixed inset-0 z-50 bg-[#050608]/76 backdrop-blur-xl flex flex-col items-center justify-center p-4 sm:p-6 overflow-y-auto"
          >
            <motion.div
              key="cinema-popout-shell"
              initial={{ opacity: 0, scale: 0.9, y: 20 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.94, y: 14 }}
              transition={{ type: "spring", stiffness: 290, damping: 27 }}
              onClick={(e: React.MouseEvent) => e.stopPropagation()}
              className="relative w-full max-w-[960px] my-auto"
            >
              {/* Ambient Glow Behind Popped-Out Card */}
              <div
                className="pointer-events-none absolute -inset-6 rounded-[32px] opacity-60 blur-2xl"
                style={{
                  background:
                    "radial-gradient(50% 60% at 24% 50%, rgba(229,169,60,0.28), transparent 70%)",
                }}
              />

              {/* Main Liquid Glass Card Pill — Hovering outside this boundary closes the preview */}
              <div
                ref={cardRef}
                onMouseEnter={() => {
                  hasEnteredCardRef.current = true;
                  cancelClose();
                }}
                onMouseMove={() => {
                  hasEnteredCardRef.current = true;
                  cancelClose();
                }}
                onMouseLeave={() => {
                  scheduleClose(160);
                }}
                className="relative glass-dock rounded-[22px] border-[#E5A93C]/28 overflow-hidden shadow-[0_44px_110px_-20px_rgba(0,0,0,0.98)]"
              >
                {/* Atmospheric 16:9 Backdrop Wash */}
                <AnimatePresence mode="wait">
                  {movie.backdrop_url && (
                    <motion.img
                      key={`pop-bg-${movie.id}`}
                      src={movie.backdrop_url}
                      alt=""
                      initial={{ opacity: 0, scale: 1.05 }}
                      animate={{ opacity: 0.26, scale: 1 }}
                      exit={{ opacity: 0 }}
                      transition={{ duration: 0.45 }}
                      className="pointer-events-none absolute inset-0 h-full w-full object-cover blur-[4px]"
                    />
                  )}
                </AnimatePresence>
                <div className="pointer-events-none absolute inset-0 bg-gradient-to-r from-[#090B10]/90 via-[#0C0F16]/86 to-[#090B10]/95" />

                {/* Close Button */}
                <button
                  type="button"
                  onClick={closeNow}
                  aria-label="Close movie preview"
                  className="absolute top-4 right-4 z-30 p-2 rounded-full bg-black/50 border border-white/15 text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-[#E5A93C]/50 transition-colors cursor-pointer"
                >
                  <X className="h-4 w-4" strokeWidth={1.8} />
                </button>

                <AnimatePresence mode="wait">
                  <motion.div
                    key={movie.id}
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -6 }}
                    transition={{ duration: 0.2 }}
                    className="relative z-10 grid grid-cols-1 md:grid-cols-12 gap-6 sm:gap-8 p-6 sm:p-8 items-center"
                  >
                    {/* LEFT: POPPED-OUT BIGGER 3D TILTING POSTER */}
                    <div className="md:col-span-5 flex flex-col items-center">
                      <Link
                        to={`/movies/${movie.id}`}
                        className="w-[220px] sm:w-[275px] block"
                      >
                        <TiltPoster
                          movieId={movie.id}
                          title={cleanTitle}
                          year={movie.release_year}
                          posterUrl={movie.poster_url}
                          genres={movie.genres}
                          isDwelling={true}
                        />
                      </Link>
                    </div>

                    {/* RIGHT: RICH MOVIE DETAILS SHOWCASE */}
                    <div className="md:col-span-7 space-y-4 pr-0 sm:pr-4">
                      <div className="flex items-start justify-between gap-4">
                        <div className="space-y-1.5 min-w-0">
                          <div className="flex flex-wrap items-center gap-2 text-xs text-[#9CA3AF]">
                            {movie.source === "tmdb_live" && (
                              <span className="px-2 py-0.5 rounded-full bg-[#E5A93C]/16 border border-[#E5A93C]/40 text-[10px] font-medium text-[#E5A93C]">
                                New release
                              </span>
                            )}
                            {movie.release_year && (
                              <span className="font-mono tabular-nums text-[#F4F2ED]/90">
                                {movie.release_year}
                              </span>
                            )}
                            {runtime && (
                              <>
                                <span className="text-white/25">·</span>
                                <span>{runtime}</span>
                              </>
                            )}
                          </div>

                          <h2 className="text-2xl sm:text-3xl font-semibold text-[#F4F2ED] leading-[1.1]">
                            {cleanTitle}
                          </h2>
                        </div>

                        {ringVal > 0 && (
                          <div className="flex items-center gap-2 shrink-0 pt-1">
                            <ScoreRing value={ringVal} max={ringMax} />
                          </div>
                        )}
                      </div>

                      {movie.genres.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          {movie.genres.slice(0, 4).map((g) => (
                            <Link
                              key={`pop-g-${g}`}
                              to={`/explore?genre=${encodeURIComponent(g)}`}
                              className="px-2.5 py-0.5 rounded-full bg-white/[0.06] border border-white/12 text-[11px] text-[#F4F2ED]/85 hover:border-[#E5A93C]/50 hover:text-[#E5A93C] transition-colors"
                            >
                              {g}
                            </Link>
                          ))}
                        </div>
                      )}

                      {payload.reason && (
                        <div className="rounded-[10px] bg-[#E5A93C]/10 border border-[#E5A93C]/28 px-3.5 py-2 text-xs text-[#F4F2ED]">
                          <span className="text-[#E5A93C] font-medium mr-1.5">Why it's here:</span>
                          {humanizeReason(payload.reason)}
                        </div>
                      )}

                      {movie.overview && (
                        <p className="text-[13px] text-[#F4F2ED]/82 leading-relaxed line-clamp-4">
                          {movie.overview}
                        </p>
                      )}

                      {(directors.length > 0 || cast.length > 0) && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          {directors.map((d) => (
                            <Link
                              key={`pop-dir-${d}`}
                              to={`/explore?q=${encodeURIComponent(d)}`}
                              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#E5A93C]/14 border border-[#E5A93C]/35 text-[11px] font-medium text-[#F4F2ED] hover:bg-[#E5A93C]/24 transition-colors"
                            >
                              <Clapperboard className="h-3 w-3 text-[#E5A93C]" strokeWidth={1.7} />
                              {d}
                            </Link>
                          ))}
                          {cast.map((c) => (
                            <Link
                              key={`pop-cast-${c}`}
                              to={`/explore?q=${encodeURIComponent(c)}`}
                              className="px-2.5 py-1 rounded-full bg-white/[0.05] border border-white/10 text-[11px] text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25 transition-colors"
                            >
                              {c}
                            </Link>
                          ))}
                        </div>
                      )}

                      <div className="flex flex-wrap items-center gap-2.5 pt-1">
                        <Link
                          to={`/movies/${movie.id}`}
                          className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold bg-[#E5A93C] text-[#08090C] rounded-full hover:bg-[#eab44f] transition-colors"
                        >
                          Open full film
                          <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={2} />
                        </Link>

                        <button
                          type="button"
                          onClick={handleWatchlistInside}
                          className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs rounded-full bg-white/[0.07] border border-white/14 text-[#F4F2ED] hover:border-[#E5A93C]/50 transition-colors cursor-pointer"
                        >
                          {payload.watchlistStatus === "watched" ? (
                            <Check className="h-3.5 w-3.5 text-[#5BA882]" strokeWidth={2} />
                          ) : (
                            <Bookmark
                              className={`h-3.5 w-3.5 ${
                                payload.watchlistStatus ? "fill-[#E5A93C] text-[#E5A93C]" : ""
                              }`}
                              strokeWidth={1.6}
                            />
                          )}
                          {payload.watchlistStatus ? "In watchlist" : "Watchlist"}
                        </button>

                        <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-black/45 border border-white/12">
                          <span className="text-[11px] text-[#9CA3AF]">
                            {payload.userRating !== null
                              ? `Rated ${payload.userRating.toFixed(0)}★`
                              : "Rate"}
                          </span>
                          <StarRating
                            value={payload.userRating}
                            onChange={handleRateInside}
                            size="sm"
                          />
                        </div>
                      </div>

                      {(loadingSimilar || similarItems.length > 0) && (
                        <div className="pt-3 border-t border-white/10 space-y-2">
                          <div className="flex items-center justify-between text-[11px]">
                            <span className="inline-flex items-center gap-1.5 text-[#9CA3AF] font-medium">
                              <Sparkles className="h-3 w-3 text-[#E5A93C]" strokeWidth={1.7} />
                              More like this
                            </span>
                            <span className="text-[10px] text-[#636B78]">Click to hop</span>
                          </div>

                          {loadingSimilar && similarItems.length === 0 ? (
                            <div className="grid grid-cols-3 gap-2">
                              {[0, 1, 2].map((i) => (
                                <div
                                  key={i}
                                  className="h-12 rounded-[8px] bg-white/[0.04] animate-pulse"
                                />
                              ))}
                            </div>
                          ) : (
                            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                              {similarItems.map((sim) => {
                                const simTitle = normalizeTitle(sim.movie.title);
                                return (
                                  <button
                                    key={sim.movie.id}
                                    type="button"
                                    onClick={() => hopToSimilar(sim)}
                                    className="group/sim text-left flex items-center gap-2.5 p-1.5 rounded-[10px] bg-white/[0.04] border border-white/8 hover:border-[#E5A93C]/50 hover:bg-white/[0.08] transition-all cursor-pointer"
                                  >
                                    <div className="w-8 shrink-0 rounded-[4px] overflow-hidden border border-white/10">
                                      <PosterPlate
                                        movieId={sim.movie.id}
                                        title={simTitle}
                                        year={sim.movie.release_year}
                                        posterUrl={sim.movie.poster_url}
                                        genres={sim.movie.genres}
                                        className="border-0 rounded-none"
                                      />
                                    </div>
                                    <div className="min-w-0">
                                      <p className="text-[11px] font-medium text-[#F4F2ED] group-hover/sim:text-[#E5A93C] truncate">
                                        {simTitle}
                                      </p>
                                      <p className="font-mono text-[9px] text-[#9CA3AF]">
                                        {Math.round(sim.similarity * 100)}% match
                                      </p>
                                    </div>
                                  </button>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </motion.div>
                </AnimatePresence>
              </div>

              <p className="pointer-events-none text-center text-[11px] text-[#9CA3AF]/70 mt-3 select-none">
                Move cursor off the card or press <kbd className="font-mono px-1.5 py-0.5 rounded bg-white/10 text-[#F4F2ED]">Esc</kbd> to return
              </p>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </QuickPeekContext.Provider>
  );
};

export const useQuickPeek = (): QuickPeekContextValue | null => {
  return useContext(QuickPeekContext);
};
