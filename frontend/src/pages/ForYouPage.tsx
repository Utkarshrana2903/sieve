import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowUpRight,
  Bookmark,
  Check,
  Clapperboard,
  Clock,
  Film,
  Flame,
  FlaskConical,
  HelpCircle,
  LayoutGrid,
  RefreshCw,
  SlidersHorizontal,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { api, ApiError } from "../api/client";
import { ApiErrorPanel } from "../components/ApiErrorPanel";
import { CinemaReelDeck } from "../components/CinemaReelDeck";
import { MovieCard } from "../components/MovieCard";
import { PosterPlate } from "../components/PosterPlate";
import { StarRating } from "../components/StarRating";
import { TiltPoster } from "../components/TiltPoster";
import { useAuth } from "../context/AuthContext";
import { useToast } from "../context/ToastContext";
import type {
  MoviePublic,
  RatingPublic,
  RecommendationsResponse,
  SimilarMoviePublic,
} from "../types/api";
import {
  extractAnchorTitle,
  formatMatchPercent,
  formatRuntime,
  humanizeReason,
  normalizeTitle,
} from "../utils/format";
import { tryTmdbProxyFallback } from "../utils/media";

const DWELL_MS = 700;

const AudienceRing: React.FC<{ value: number; max: number }> = ({ value, max }) => {
  const radius = 19;
  const circumference = 2 * Math.PI * radius;
  const ratio = Math.min(1, Math.max(0, value / max));
  const dashOffset = circumference * (1 - ratio);

  return (
    <div className="relative h-12 w-12 shrink-0 flex items-center justify-center">
      <svg className="h-12 w-12 -rotate-90" viewBox="0 0 48 48" aria-hidden="true">
        <circle
          cx="24"
          cy="24"
          r={radius}
          fill="none"
          stroke="rgba(255,255,255,0.09)"
          strokeWidth="3.2"
        />
        <circle
          cx="24"
          cy="24"
          r={radius}
          fill="none"
          stroke="#E5A93C"
          strokeWidth="3.2"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={dashOffset}
          className="transition-all duration-500"
        />
      </svg>
      <span className="absolute font-mono text-[12px] font-semibold tabular-nums text-[#F4F2ED]">
        {value.toFixed(1)}
      </span>
    </div>
  );
};

export const ForYouPage: React.FC = () => {
  const { setTelemetry } = useAuth();
  const { pushToast } = useToast();

  const [varietyLevel, setVarietyLevel] = useState(50);
  const mmrLambda = Number((1.0 - (varietyLevel / 100) * 0.5).toFixed(2));

  const [excludeWatchlist, setExcludeWatchlist] = useState(true);
  const [showVarietyTip, setShowVarietyTip] = useState(false);
  const [topN, setTopN] = useState<10 | 20>(20);
  const [viewMode, setViewMode] = useState<"reel" | "grid">("reel");

  const [heroIdx, setHeroIdx] = useState(0);
  const [swipeDir, setSwipeDir] = useState<1 | -1>(1);

  const [feed, setFeed] = useState<RecommendationsResponse | null>(null);
  const [userRatings, setUserRatings] = useState<RatingPublic[]>([]);
  const [ratingsMap, setRatingsMap] = useState<Record<number, number>>({});
  const [watchlistMap, setWatchlistMap] = useState<Record<number, "planned" | "watched">>({});
  const [similarCache, setSimilarCache] = useState<Record<number, SimilarMoviePublic[]>>({});
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const firstLoad = useRef(true);

  // Mood Shelves state
  const [quickWatches, setQuickWatches] = useState<MoviePublic[]>([]);
  const [freshReleases, setFreshReleases] = useState<MoviePublic[]>([]);
  const [directorPicks, setDirectorPicks] = useState<MoviePublic[]>([]);
  const [directorShelfLabel, setDirectorShelfLabel] = useState<string>("Acclaimed classics");
  const [directorQueryLink, setDirectorQueryLink] = useState<string>("/explore?sort=rating");

  const heroSectionRef = useRef<HTMLElement | null>(null);
  const swipeAccumRef = useRef(0);
  const lastWheelAtRef = useRef(0);
  const lastSwipeAtRef = useRef(0);
  const touchStartXRef = useRef<number | null>(null);
  const touchStartYRef = useRef<number | null>(null);

  const [isCharging, setIsCharging] = useState(false);
  const [isDwelling, setIsDwelling] = useState(false);
  const dwellTimerRef = useRef<number | null>(null);

  const clearDwell = useCallback(() => {
    if (dwellTimerRef.current !== null) {
      window.clearTimeout(dwellTimerRef.current);
      dwellTimerRef.current = null;
    }
    setIsCharging(false);
    setIsDwelling(false);
  }, []);

  const handleStageEnter = () => {
    if (isDwelling || isCharging) return;
    setIsCharging(true);
    dwellTimerRef.current = window.setTimeout(() => {
      setIsCharging(false);
      setIsDwelling(true);
    }, DWELL_MS);
  };

  useEffect(() => {
    return () => {
      if (dwellTimerRef.current !== null) {
        window.clearTimeout(dwellTimerRef.current);
      }
    };
  }, []);

  const loadUserMaps = useCallback(async () => {
    try {
      const [rats, wl] = await Promise.all([api.myRatings(), api.myWatchlist()]);
      setUserRatings(rats);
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
    } catch {
      // non-fatal
    }
  }, []);

  const fetchFeed = useCallback(
    async (lam: number, excl: boolean, count: number) => {
      if (firstLoad.current) setLoading(true);
      else setRefreshing(true);
      setError(null);
      try {
        const res = await api.recommendations({
          k: count,
          mmr_lambda: lam,
          exclude_watchlist: excl,
          mode: "auto",
        });
        setFeed(res);
        setHeroIdx(0);
        clearDwell();
        setTelemetry({
          strategy: res.strategy,
          alpha_u: res.alpha_u,
          latency_ms: res.engine_latency_ms,
          fallback_used: res.fallback_used,
        });
      } catch (err) {
        setError(
          err instanceof ApiError ? err.detail : "Unable to load personalized recommendations."
        );
      } finally {
        firstLoad.current = false;
        setLoading(false);
        setRefreshing(false);
      }
    },
    [setTelemetry, clearDwell]
  );

  useEffect(() => {
    void loadUserMaps();
  }, [loadUserMaps]);

  useEffect(() => {
    const delay = firstLoad.current ? 0 : 150;
    const t = window.setTimeout(() => {
      void fetchFeed(mmrLambda, excludeWatchlist, topN);
    }, delay);
    return () => window.clearTimeout(t);
  }, [mmrLambda, excludeWatchlist, topN, fetchFeed]);

  // Load static mood shelves (Under 2 hours + 2024–26 Releases)
  useEffect(() => {
    let active = true;
    (async () => {
      const [popRes, freshRes] = await Promise.all([
        api.browseMovies({ sort: "popular", page_size: 48 }).catch(() => null),
        api
          .browseMovies({
            source: "tmdb_live",
            sort: "trending",
            year_min: 2024,
            year_max: 2026,
            page_size: 16,
          })
          .catch(() => null),
      ]);
      if (!active) return;

      if (popRes?.items) {
        const underTwo = popRes.items
          .filter((m) => m.runtime_mins && m.runtime_mins <= 120 && Boolean(m.poster_url))
          .slice(0, 6);
        setQuickWatches(underTwo);
      }
      if (freshRes?.items) {
        const fresh = freshRes.items.filter((m) => Boolean(m.poster_url)).slice(0, 6);
        setFreshReleases(fresh);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  // Load dynamic director shelf derived from the user's 4★–5★ rated films
  useEffect(() => {
    let active = true;
    (async () => {
      const liked = userRatings.filter((r) => r.rating >= 4);
      const counts = new Map<string, number>();
      liked.forEach((r) => {
        (r.movie.director ?? "")
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean)
          .forEach((d) => counts.set(d, (counts.get(d) ?? 0) + 1));
      });
      const topDirectors = Array.from(counts.entries())
        .sort((a, b) => b[1] - a[1])
        .slice(0, 2)
        .map(([name]) => name);

      if (topDirectors.length === 0) {
        const classics = await api
          .browseMovies({ sort: "rating", year_max: 1999, page_size: 10 })
          .catch(() => null);
        if (!active || !classics) return;
        setDirectorShelfLabel("Timeless essentials");
        setDirectorQueryLink("/explore");
        setDirectorPicks(classics.items.filter((m) => Boolean(m.poster_url)).slice(0, 6));
        return;
      }

      const ratedIds = new Set(userRatings.map((r) => r.movie_id));
      const responses = await Promise.all(
        topDirectors.map((dir) =>
          api.browseMovies({ q: dir, sort: "rating", page_size: 8 }).catch(() => null)
        )
      );
      if (!active) return;

      const seen = new Set<number>();
      const collected: MoviePublic[] = [];
      responses.forEach((res) => {
        (res?.items ?? []).forEach((m) => {
          if (!seen.has(m.id) && !ratedIds.has(m.id) && Boolean(m.poster_url)) {
            seen.add(m.id);
            collected.push(m);
          }
        });
      });

      setDirectorShelfLabel(
        topDirectors.length === 1
          ? `More from ${topDirectors[0]}`
          : `From ${topDirectors[0]} & ${topDirectors[1]}`
      );
      setDirectorQueryLink(`/explore?q=${encodeURIComponent(topDirectors[0])}`);
      setDirectorPicks(collected.slice(0, 6));
    })();
    return () => {
      active = false;
    };
  }, [userRatings]);

  const spotlightCandidates = feed?.items.slice(0, 5) ?? [];
  const heroItem = spotlightCandidates[heroIdx] ?? feed?.items[0] ?? null;

  const stepHero = useCallback(
    (dir: 1 | -1) => {
      const len = spotlightCandidates.length;
      if (len <= 1) return;
      setSwipeDir(dir);
      setHeroIdx((prev) => (prev + dir + len) % len);
    },
    [spotlightCandidates.length]
  );

  useEffect(() => {
    const el = heroSectionRef.current;
    if (!el || spotlightCandidates.length <= 1) return;

    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaX) <= Math.abs(e.deltaY) || Math.abs(e.deltaX) < 4) {
        return;
      }
      e.preventDefault();

      const now = Date.now();
      if (now - lastSwipeAtRef.current < 440) {
        swipeAccumRef.current = 0;
        return;
      }
      if (now - lastWheelAtRef.current > 180) {
        swipeAccumRef.current = 0;
      }
      lastWheelAtRef.current = now;
      swipeAccumRef.current += e.deltaX;

      if (Math.abs(swipeAccumRef.current) >= 42) {
        const dir: 1 | -1 = swipeAccumRef.current > 0 ? 1 : -1;
        swipeAccumRef.current = 0;
        lastSwipeAtRef.current = now;
        stepHero(dir);
      }
    };

    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [spotlightCandidates.length, stepHero]);

  const handleHeroTouchStart = (e: React.TouchEvent<HTMLElement>) => {
    if (e.touches.length === 0) return;
    touchStartXRef.current = e.touches[0].clientX;
    touchStartYRef.current = e.touches[0].clientY;
  };

  const handleHeroTouchEnd = (e: React.TouchEvent<HTMLElement>) => {
    if (touchStartXRef.current === null || touchStartYRef.current === null) return;
    if (e.changedTouches.length === 0) return;
    const dx = touchStartXRef.current - e.changedTouches[0].clientX;
    const dy = touchStartYRef.current - e.changedTouches[0].clientY;
    touchStartXRef.current = null;
    touchStartYRef.current = null;

    if (Math.abs(dx) > Math.abs(dy) && Math.abs(dx) >= 48) {
      stepHero(dx > 0 ? 1 : -1);
    }
  };

  useEffect(() => {
    if (!heroItem) return;
    const mid = heroItem.movie.id;
    if (similarCache[mid]) return;
    let active = true;
    (async () => {
      try {
        const res = await api.similarMovies(mid, 4);
        if (active) {
          setSimilarCache((prev) => ({ ...prev, [mid]: res.items.slice(0, 2) }));
        }
      } catch {
        // non-fatal
      }
    })();
    return () => {
      active = false;
    };
  }, [heroItem, similarCache]);

  useEffect(() => {
    clearDwell();
  }, [heroIdx, clearDwell]);

  const anchorRating = useMemo(() => {
    if (!heroItem) return null;
    const anchorName = extractAnchorTitle(heroItem.reason);
    if (!anchorName) return null;
    const target = anchorName.toLowerCase();
    return (
      userRatings.find((r) => normalizeTitle(r.movie.title).toLowerCase() === target) ??
      userRatings.find((r) => normalizeTitle(r.movie.title).toLowerCase().includes(target)) ??
      null
    );
  }, [heroItem, userRatings]);

  const handleRate = async (movieId: number, rating: number) => {
    const prev = ratingsMap[movieId];
    setRatingsMap((m) => ({ ...m, [movieId]: rating }));
    try {
      await api.upsertRating(movieId, rating);
      pushToast(`Rated ${rating.toFixed(0)}★ — updating your recommendations`, "success");
      await Promise.all([fetchFeed(mmrLambda, excludeWatchlist, topN), loadUserMaps()]);
    } catch (err) {
      setRatingsMap((m) => {
        const next = { ...m };
        if (prev === undefined) delete next[movieId];
        else next[movieId] = prev;
        return next;
      });
      pushToast(err instanceof ApiError ? err.detail : "Could not save rating.", "error");
    }
  };

  const handleToggleWatchlist = async (movieId: number) => {
    const prev = watchlistMap[movieId];
    try {
      if (prev) {
        setWatchlistMap((m) => {
          const next = { ...m };
          delete next[movieId];
          return next;
        });
        await api.deleteWatchlist(movieId);
        pushToast("Removed from watchlist", "info");
      } else {
        setWatchlistMap((m) => ({ ...m, [movieId]: "planned" }));
        await api.upsertWatchlist(movieId, "planned");
        pushToast(
          excludeWatchlist ? "Saved to watchlist — refreshing feed" : "Saved to watchlist",
          "success"
        );
        if (excludeWatchlist) {
          await fetchFeed(mmrLambda, excludeWatchlist, topN);
        }
      }
    } catch (err) {
      if (prev) setWatchlistMap((m) => ({ ...m, [movieId]: prev }));
      pushToast(err instanceof ApiError ? err.detail : "Watchlist update failed.", "error");
    }
  };

  const handleSwitcherKeyDown = (e: React.KeyboardEvent<HTMLDivElement>) => {
    if (!spotlightCandidates.length) return;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      stepHero(1);
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepHero(-1);
    }
  };

  const varietyLabel =
    varietyLevel <= 20
      ? "Closest match"
      : varietyLevel <= 65
      ? "Balanced"
      : "Adventurous";

  const heroTitle = heroItem ? normalizeTitle(heroItem.movie.title) : "";
  const heroRuntime = formatRuntime(heroItem?.movie.runtime_mins);
  const heroUserRating = heroItem ? ratingsMap[heroItem.movie.id] ?? null : null;
  const heroMatchPct = heroItem ? formatMatchPercent(heroItem.score, feed?.strategy) : null;
  const fanSimilar = heroItem ? similarCache[heroItem.movie.id] ?? [] : [];

  const directors = (heroItem?.movie.director ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 2);
  const castChips = (heroItem?.movie.top_cast ?? "")
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean)
    .slice(0, 4);

  const hasTmdbScore = Boolean(heroItem?.movie.tmdb_vote_count && heroItem.movie.tmdb_vote_avg);
  const ringVal = hasTmdbScore
    ? heroItem!.movie.tmdb_vote_avg!
    : heroItem?.movie.avg_rating ?? 0;
  const ringMax = hasTmdbScore ? 10 : 5;

  return (
    <div className="-mt-20 space-y-14">
      {/* FULL-VIEWPORT EDITORIAL HERO STAGE */}
      <section
        ref={heroSectionRef}
        onTouchStart={handleHeroTouchStart}
        onTouchEnd={handleHeroTouchEnd}
        className="relative min-h-[82vh] flex flex-col justify-center overflow-hidden border-b border-white/8 pt-24 pb-12 overscroll-x-contain"
      >
        <AnimatePresence mode="wait">
          {heroItem?.movie.backdrop_url && (
            <motion.img
              key={heroItem.movie.id}
              src={heroItem.movie.backdrop_url}
              alt=""
              onError={(e: React.SyntheticEvent<HTMLImageElement>) => {
                tryTmdbProxyFallback(e.currentTarget, heroItem.movie.backdrop_url);
              }}
              initial={{ opacity: 0, scale: 1.05 }}
              animate={{
                opacity: isDwelling ? 0.52 : 0.27,
                scale: isDwelling ? 1.04 : 1,
                filter: isDwelling ? "blur(0px)" : "blur(2.5px)",
              }}
              exit={{ opacity: 0 }}
              transition={{ duration: isDwelling ? 1.2 : 0.55, ease: [0.16, 1, 0.3, 1] }}
              className="absolute inset-0 w-full h-full object-cover"
            />
          )}
        </AnimatePresence>

        <div
          className={`absolute inset-0 transition-opacity duration-500 bg-gradient-to-t from-[#08090C] via-[#08090C]/70 to-[#08090C]/65 ${
            isDwelling ? "opacity-75" : "opacity-100"
          }`}
        />
        <div
          className={`absolute inset-0 pointer-events-none transition-opacity duration-500 ${
            isDwelling ? "opacity-55" : "opacity-100"
          }`}
          style={{
            background:
              "linear-gradient(90deg, rgba(8,9,12,0.88) 0%, rgba(8,9,12,0.28) 38%, rgba(8,9,12,0.28) 62%, rgba(8,9,12,0.88) 100%)",
          }}
        />
        <div
          className="absolute inset-0 pointer-events-none"
          style={{
            background:
              "radial-gradient(42% 54% at 50% 48%, rgba(229,169,60,0.14), transparent 72%)",
          }}
        />

        {heroItem && (
          <div
            className="absolute inset-x-0 top-1/2 -translate-y-1/2 overflow-hidden flex justify-center pointer-events-none px-4"
            style={{
              maskImage:
                "linear-gradient(90deg, transparent 8%, rgba(0,0,0,0.9) 34%, rgba(0,0,0,0.9) 66%, transparent 92%)",
              WebkitMaskImage:
                "linear-gradient(90deg, transparent 8%, rgba(0,0,0,0.9) 34%, rgba(0,0,0,0.9) 66%, transparent 92%)",
            }}
          >
            <motion.span
              key={`wordmark-${heroItem.movie.id}`}
              initial={{ opacity: 0, x: swipeDir * 30 }}
              animate={{ opacity: isDwelling ? 0.025 : 0.055, x: 0 }}
              transition={{ duration: 0.45 }}
              className="depth-wordmark text-[clamp(4rem,11vw,10rem)] text-[#F4F2ED] whitespace-nowrap"
            >
              {heroTitle}
            </motion.span>
          </div>
        )}

        <div className="relative z-10 max-w-[1680px] w-full mx-auto px-5 sm:px-8 lg:px-12">
          {error && (
            <ApiErrorPanel
              title="Could not load your recommendations"
              message={error}
              onRetry={() => void fetchFeed(mmrLambda, excludeWatchlist, topN)}
            />
          )}

          {loading && !error && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center py-12">
              <div className="lg:col-span-4 h-52 glass-hud rounded-[14px] animate-pulse" />
              <div className="lg:col-span-4 flex justify-center">
                <div className="w-[250px] aspect-[2/3] glass-hud rounded-[12px] animate-pulse" />
              </div>
              <div className="lg:col-span-4 h-52 glass-hud rounded-[14px] animate-pulse" />
            </div>
          )}

          {!loading && !error && heroItem && (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-8 items-center">
              {/* LEFT: Film Presentation & Actions */}
              <motion.div
                key={`left-${heroItem.movie.id}`}
                initial={{ opacity: 0, x: swipeDir * 18 }}
                animate={{
                  opacity: isDwelling ? 0.28 : 1,
                  scale: isDwelling ? 0.985 : 1,
                  x: 0,
                }}
                transition={{ duration: 0.34, ease: [0.16, 1, 0.3, 1] }}
                className="lg:col-span-4 space-y-5 order-2 lg:order-1"
              >
                <div className="space-y-3">
                  <span className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#E5A93C]/12 border border-[#E5A93C]/35 text-[11px] font-medium text-[#E5A93C]">
                    {heroItem.rank === 1 ? "Top pick for you" : `Spotlight #${heroItem.rank}`}
                  </span>

                  <h1 className="text-3xl sm:text-4xl lg:text-[46px] font-semibold text-[#F4F2ED] leading-[1.06]">
                    {heroTitle}
                  </h1>

                  <div className="flex flex-wrap items-center gap-x-2.5 gap-y-2 pt-0.5 text-[13px] text-[#9CA3AF]">
                    {heroItem.movie.release_year && (
                      <span className="text-[#F4F2ED]/90 font-medium tabular-nums">
                        {heroItem.movie.release_year}
                      </span>
                    )}
                    {heroRuntime && (
                      <>
                        <span className="text-white/25">·</span>
                        <span>{heroRuntime}</span>
                      </>
                    )}
                    {heroItem.movie.genres.length > 0 && (
                      <div className="flex flex-wrap items-center gap-1.5 w-full pt-1">
                        {heroItem.movie.genres.slice(0, 3).map((g) => (
                          <Link
                            key={g}
                            to={`/explore?genre=${encodeURIComponent(g)}`}
                            className="px-2.5 py-0.5 text-[11px] rounded-full bg-white/[0.06] border border-white/10 text-[#F4F2ED]/85 hover:border-[#E5A93C]/50 hover:text-[#E5A93C] transition-colors"
                          >
                            {g}
                          </Link>
                        ))}
                      </div>
                    )}
                  </div>
                </div>

                {heroItem.movie.overview && (
                  <p className="text-[14px] text-[#F4F2ED]/80 leading-relaxed line-clamp-3">
                    {heroItem.movie.overview}
                  </p>
                )}

                <div className="space-y-3 pt-1">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <Link
                      to={`/movies/${heroItem.movie.id}`}
                      className="inline-flex items-center gap-1.5 px-4 py-2.5 text-xs font-semibold bg-[#E5A93C] text-[#08090C] rounded-full hover:bg-[#eab44f] transition-colors"
                    >
                      View film details
                      <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={2} />
                    </Link>

                    <button
                      type="button"
                      onClick={() => void handleToggleWatchlist(heroItem.movie.id)}
                      className="inline-flex items-center gap-1.5 px-4 py-2.5 text-xs glass-hud rounded-full text-[#F4F2ED] hover:border-[#E5A93C]/50 transition-colors cursor-pointer"
                    >
                      {watchlistMap[heroItem.movie.id] === "watched" ? (
                        <Check className="h-3.5 w-3.5 text-[#5BA882]" strokeWidth={2} />
                      ) : (
                        <Bookmark
                          className={`h-3.5 w-3.5 ${
                            watchlistMap[heroItem.movie.id]
                              ? "fill-[#E5A93C] text-[#E5A93C]"
                              : ""
                          }`}
                          strokeWidth={1.6}
                        />
                      )}
                      {watchlistMap[heroItem.movie.id] ? "In watchlist" : "Add to watchlist"}
                    </button>
                  </div>

                  <div className="inline-flex items-center gap-3 px-3.5 py-2 rounded-full glass-hud">
                    <span className="text-xs text-[#9CA3AF]">
                      {heroUserRating !== null
                        ? `Your rating · ${heroUserRating.toFixed(0)}★`
                        : "Rate this film"}
                    </span>
                    <StarRating
                      value={heroUserRating}
                      onChange={(r) => void handleRate(heroItem.movie.id, r)}
                      size="sm"
                    />
                  </div>
                </div>
              </motion.div>

              {/* CENTER: 3D Poster Anchor + 700ms Fan-Out */}
              <motion.div
                key={`center-${heroItem.movie.id}`}
                initial={{ opacity: 0, x: swipeDir * 36, scale: 0.94 }}
                animate={{ opacity: 1, x: 0, scale: 1 }}
                transition={{ duration: 0.38, ease: [0.16, 1, 0.3, 1] }}
                className="lg:col-span-4 flex flex-col items-center order-1 lg:order-2"
              >
                <div
                  onMouseEnter={handleStageEnter}
                  onMouseLeave={clearDwell}
                  className="relative flex items-center justify-center py-2 px-4 sm:px-24"
                >
                  <AnimatePresence>
                    {isDwelling && fanSimilar[0] && (
                      <motion.div
                        key={`fan-left-${fanSimilar[0].movie.id}`}
                        initial={{ opacity: 0, x: 20, scale: 0.82, rotate: 0 }}
                        animate={{ opacity: 1, x: -175, scale: 0.95, rotate: -7 }}
                        exit={{ opacity: 0, x: 20, scale: 0.82, rotate: 0 }}
                        transition={{ type: "spring", stiffness: 260, damping: 24 }}
                        whileHover={{ scale: 1.03, rotate: -4, zIndex: 30 }}
                        className="hidden sm:block absolute left-1/2 -translate-x-1/2 z-10 w-[146px]"
                      >
                        <Link
                          to={`/movies/${fanSimilar[0].movie.id}`}
                          className="group/fan block rounded-[10px] p-1 glass-dock hover:border-[#E5A93C]/60 transition-colors"
                        >
                          <PosterPlate
                            movieId={fanSimilar[0].movie.id}
                            title={normalizeTitle(fanSimilar[0].movie.title)}
                            year={fanSimilar[0].movie.release_year}
                            posterUrl={fanSimilar[0].movie.poster_url}
                            genres={fanSimilar[0].movie.genres}
                            className="border-0 rounded-[7px]"
                          />
                          <div className="px-1.5 pt-1.5 pb-1">
                            <p className="text-[11px] font-medium text-[#F4F2ED] group-hover/fan:text-[#E5A93C] truncate">
                              {normalizeTitle(fanSimilar[0].movie.title)}
                            </p>
                            <p className="font-mono text-[9px] text-[#9CA3AF]">
                              {Math.round(fanSimilar[0].similarity * 100)}% similar
                            </p>
                          </div>
                        </Link>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  <AnimatePresence>
                    {isDwelling && fanSimilar[1] && (
                      <motion.div
                        key={`fan-right-${fanSimilar[1].movie.id}`}
                        initial={{ opacity: 0, x: -20, scale: 0.82, rotate: 0 }}
                        animate={{ opacity: 1, x: 175, scale: 0.95, rotate: 7 }}
                        exit={{ opacity: 0, x: -20, scale: 0.82, rotate: 0 }}
                        transition={{ type: "spring", stiffness: 260, damping: 24, delay: 0.04 }}
                        whileHover={{ scale: 1.03, rotate: 4, zIndex: 30 }}
                        className="hidden sm:block absolute left-1/2 -translate-x-1/2 z-10 w-[146px]"
                      >
                        <Link
                          to={`/movies/${fanSimilar[1].movie.id}`}
                          className="group/fan block rounded-[10px] p-1 glass-dock hover:border-[#E5A93C]/60 transition-colors"
                        >
                          <PosterPlate
                            movieId={fanSimilar[1].movie.id}
                            title={normalizeTitle(fanSimilar[1].movie.title)}
                            year={fanSimilar[1].movie.release_year}
                            posterUrl={fanSimilar[1].movie.poster_url}
                            genres={fanSimilar[1].movie.genres}
                            className="border-0 rounded-[7px]"
                          />
                          <div className="px-1.5 pt-1.5 pb-1">
                            <p className="text-[11px] font-medium text-[#F4F2ED] group-hover/fan:text-[#E5A93C] truncate">
                              {normalizeTitle(fanSimilar[1].movie.title)}
                            </p>
                            <p className="font-mono text-[9px] text-[#9CA3AF]">
                              {Math.round(fanSimilar[1].similarity * 100)}% similar
                            </p>
                          </div>
                        </Link>
                      </motion.div>
                    )}
                  </AnimatePresence>

                  <Link
                    to={`/movies/${heroItem.movie.id}`}
                    className="relative z-20 w-[240px] sm:w-[285px] block"
                  >
                    <TiltPoster
                      movieId={heroItem.movie.id}
                      title={heroTitle}
                      year={heroItem.movie.release_year}
                      posterUrl={heroItem.movie.poster_url}
                      genres={heroItem.movie.genres}
                      isCharging={isCharging}
                      isDwelling={isDwelling}
                      dwellDurationMs={DWELL_MS}
                    />
                  </Link>
                </div>

                <div className="mt-4 flex flex-col items-center gap-2">
                  <AnimatePresence mode="wait">
                    {isDwelling && fanSimilar.length > 0 ? (
                      <motion.span
                        key="dwell-label"
                        initial={{ opacity: 0, y: 4 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: -4 }}
                        className="text-[11px] text-[#E5A93C] font-medium"
                      >
                        Similar picks · click either poster to explore
                      </motion.span>
                    ) : (
                      <motion.span
                        key="idle-hint"
                        initial={{ opacity: 0 }}
                        animate={{ opacity: 0.85 }}
                        exit={{ opacity: 0 }}
                        className="hidden sm:inline text-[11px] text-[#848E9C]"
                      >
                        Two-finger swipe to switch · hold poster for similar films
                      </motion.span>
                    )}
                  </AnimatePresence>

                  {spotlightCandidates.length > 1 && (
                    <div
                      role="tablist"
                      aria-label="Switch spotlight film"
                      onKeyDown={handleSwitcherKeyDown}
                      className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-full glass-hud"
                    >
                      {spotlightCandidates.map((cand, idx) => {
                        const title = normalizeTitle(cand.movie.title);
                        const active = idx === heroIdx;
                        return (
                          <button
                            key={cand.movie.id}
                            type="button"
                            role="tab"
                            aria-selected={active}
                            aria-label={`Spotlight ${idx + 1}: ${title}`}
                            title={title}
                            onClick={() => {
                              setSwipeDir(idx >= heroIdx ? 1 : -1);
                              setHeroIdx(idx);
                            }}
                            className={`px-2.5 py-1 rounded-full font-mono text-[11px] tabular-nums transition-all cursor-pointer focus:outline-none focus-visible:ring-1 focus-visible:ring-[#E5A93C] ${
                              active
                                ? "bg-[#E5A93C] text-[#08090C] font-semibold"
                                : "text-[#9CA3AF] hover:text-[#F4F2ED] hover:bg-white/10"
                            }`}
                          >
                            0{idx + 1}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              </motion.div>

              {/* RIGHT: Mini-Bento Editorial Column */}
              <motion.aside
                key={`right-${heroItem.movie.id}`}
                initial={{ opacity: 0, x: swipeDir * 18 }}
                animate={{
                  opacity: isDwelling ? 0.28 : 1,
                  scale: isDwelling ? 0.985 : 1,
                  x: 0,
                }}
                transition={{ duration: 0.34, ease: [0.16, 1, 0.3, 1] }}
                className="lg:col-span-4 order-3 space-y-3"
              >
                <div className="bento-tile rounded-[14px] p-4 space-y-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-medium text-[#E5A93C]">
                      Why it's in your feed
                    </span>
                    {heroMatchPct !== null && (
                      <span className="font-mono text-[11px] tabular-nums px-2 py-0.5 rounded-full bg-[#5BA882]/15 border border-[#5BA882]/35 text-[#8EE0B5]">
                        {heroMatchPct}% match
                      </span>
                    )}
                  </div>

                  <div className="flex items-center gap-3.5">
                    {anchorRating && (
                      <Link
                        to={`/movies/${anchorRating.movie_id}`}
                        title={`Open ${normalizeTitle(anchorRating.movie.title)}`}
                        className="w-11 shrink-0 rounded-[5px] overflow-hidden border border-white/15 hover:border-[#E5A93C] transition-colors"
                      >
                        <PosterPlate
                          movieId={anchorRating.movie.id}
                          title={normalizeTitle(anchorRating.movie.title)}
                          year={anchorRating.movie.release_year}
                          posterUrl={anchorRating.movie.poster_url}
                          genres={anchorRating.movie.genres}
                          className="border-0 rounded-none"
                        />
                      </Link>
                    )}

                    <div className="min-w-0 space-y-1">
                      <p className="text-[13px] text-[#F4F2ED] leading-snug">
                        {humanizeReason(heroItem.reason)}
                      </p>
                      {anchorRating && (
                        <Link
                          to={`/movies/${anchorRating.movie_id}`}
                          className="inline-flex items-center gap-1 text-[11px] text-[#9CA3AF] hover:text-[#E5A93C] transition-colors"
                        >
                          You rated it {anchorRating.rating.toFixed(0)}★
                          <ArrowUpRight className="h-3 w-3" />
                        </Link>
                      )}
                    </div>
                  </div>
                </div>

                {(directors.length > 0 || castChips.length > 0) && (
                  <div className="bento-tile rounded-[14px] p-4 space-y-3">
                    <div className="flex items-center justify-between">
                      <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#9CA3AF]">
                        <Clapperboard className="h-3.5 w-3.5 text-[#E5A93C]" strokeWidth={1.6} />
                        Cast &amp; crew
                      </span>
                      <span className="text-[10px] text-[#848E9C]">Click to explore</span>
                    </div>

                    <div className="flex flex-wrap gap-1.5">
                      {directors.map((name) => (
                        <Link
                          key={`dir-${name}`}
                          to={`/explore?q=${encodeURIComponent(name)}`}
                          className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#E5A93C]/12 border border-[#E5A93C]/35 text-[11px] font-medium text-[#F4F2ED] hover:bg-[#E5A93C]/22 transition-colors"
                          title={`Explore films directed by ${name}`}
                        >
                          <span className="h-1.5 w-1.5 rounded-full bg-[#E5A93C]" />
                          {name}
                        </Link>
                      ))}
                      {castChips.map((name) => (
                        <Link
                          key={`cast-${name}`}
                          to={`/explore?q=${encodeURIComponent(name)}`}
                          className="px-2.5 py-1 rounded-full bg-white/[0.05] border border-white/10 text-[11px] text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25 transition-colors"
                          title={`Explore films starring ${name}`}
                        >
                          {name}
                        </Link>
                      ))}
                    </div>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-3">
                  <div className="bento-tile rounded-[14px] p-3.5 flex items-center gap-3">
                    {ringVal > 0 ? (
                      <AudienceRing value={ringVal} max={ringMax} />
                    ) : (
                      <div className="h-12 w-12 rounded-full border border-white/10 flex items-center justify-center font-mono text-[10px] text-[#9CA3AF]">
                        New
                      </div>
                    )}
                    <div className="min-w-0">
                      <span className="text-[11px] text-[#F4F2ED] font-medium block">
                        Audience
                      </span>
                      <span className="text-[10px] text-[#9CA3AF] block truncate">
                        {hasTmdbScore
                          ? `${heroItem.movie.tmdb_vote_count!.toLocaleString()} votes`
                          : heroItem.movie.train_rating_count > 0
                          ? `${heroItem.movie.train_rating_count.toLocaleString()} ratings`
                          : "Fresh release"}
                      </span>
                    </div>
                  </div>

                  <Link
                    to="/lab"
                    className="group/lab bento-tile rounded-[14px] p-3.5 flex flex-col justify-between hover:border-[#E5A93C]/45 transition-colors"
                  >
                    <div className="flex items-center justify-between text-[#E5A93C]">
                      <FlaskConical className="h-4 w-4" strokeWidth={1.6} />
                      <ArrowUpRight className="h-3.5 w-3.5 text-[#848E9C] group-hover/lab:text-[#E5A93C] group-hover/lab:translate-x-0.5 group-hover/lab:-translate-y-0.5 transition-all" />
                    </div>
                    <div className="mt-2">
                      <span className="text-[11px] font-medium text-[#F4F2ED] block">
                        Discovery Studio
                      </span>
                      <span className="text-[10px] text-[#9CA3AF] block">
                        Tune your mix live
                      </span>
                    </div>
                  </Link>
                </div>
              </motion.aside>
            </div>
          )}
        </div>
      </section>

      {/* RANKED FOR YOU — FULL-BLEED 3D SPATIAL STAGE (OR GRID) */}
      <section className="space-y-6">
        <div className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 flex flex-col gap-4">
          <div className="flex flex-wrap items-end justify-between gap-4">
            <div>
              <h2 className="text-2xl font-semibold text-[#F4F2ED]">Ranked for you</h2>
              <p className="text-xs text-[#9CA3AF] mt-0.5">
                {viewMode === "reel"
                  ? "Glide through your ranked picks in 3D space — drag, two-finger swipe, or scrub the bezel."
                  : "Hold on any poster to pop it into focus — your feed updates as you rate."}
              </p>
            </div>

            <div className="flex items-center gap-2.5">
              <div className="inline-flex items-center p-1 rounded-full glass-hud text-xs">
                {([10, 20] as const).map((n) => (
                  <button
                    key={n}
                    type="button"
                    onClick={() => setTopN(n)}
                    className={`px-3 py-1 rounded-full font-mono text-[11px] tabular-nums transition-colors cursor-pointer ${
                      topN === n
                        ? "bg-[#E5A93C] text-[#08090C] font-semibold"
                        : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                    }`}
                  >
                    Top {n}
                  </button>
                ))}
              </div>

              <div className="inline-flex items-center p-1 rounded-full glass-hud text-xs">
                <button
                  type="button"
                  onClick={() => setViewMode("reel")}
                  className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-[11px] transition-colors cursor-pointer ${
                    viewMode === "reel"
                      ? "bg-white/14 text-[#F4F2ED] font-medium"
                      : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                  }`}
                >
                  <Film className="h-3.5 w-3.5 text-[#E5A93C]" strokeWidth={1.6} />
                  Stage
                </button>
                <button
                  type="button"
                  onClick={() => setViewMode("grid")}
                  className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-[11px] transition-colors cursor-pointer ${
                    viewMode === "grid"
                      ? "bg-white/14 text-[#F4F2ED] font-medium"
                      : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                  }`}
                >
                  <LayoutGrid className="h-3.5 w-3.5" strokeWidth={1.6} />
                  Grid
                </button>
              </div>
            </div>
          </div>

          {/* Feed Variety Bar */}
          <div className="glass-dock rounded-[14px] px-5 py-3.5 flex flex-wrap items-center justify-between gap-6">
            <div className="flex items-center gap-3.5 flex-1 min-w-[260px] max-w-md">
              <SlidersHorizontal className="h-4 w-4 text-[#E5A93C] shrink-0" strokeWidth={1.6} />
              <div className="flex-1 space-y-1.5">
                <div className="flex items-center justify-between text-xs">
                  <div className="relative flex items-center gap-1.5">
                    <label htmlFor="variety-slider" className="font-medium text-[#F4F2ED]">
                      Feed variety
                    </label>
                    <button
                      type="button"
                      onClick={() => setShowVarietyTip((v) => !v)}
                      onMouseEnter={() => setShowVarietyTip(true)}
                      onMouseLeave={() => setShowVarietyTip(false)}
                      className="text-[#848E9C] hover:text-[#F4F2ED] cursor-pointer"
                      aria-label="What does Feed variety do?"
                    >
                      <HelpCircle className="h-3.5 w-3.5" strokeWidth={1.6} />
                    </button>
                    {showVarietyTip && (
                      <div className="absolute left-0 bottom-6 z-40 w-64 p-3 rounded-[8px] bg-[#181C26] border border-white/15 text-[11px] text-[#9CA3AF] shadow-xl">
                        <p className="text-[#F4F2ED] font-medium mb-1">
                          Balance familiarity and surprises
                        </p>
                        Slide left to stay close to your exact favorites, or right to widen genres
                        and surface fresh discoveries.
                      </div>
                    )}
                  </div>
                  <span className="text-[11px] font-medium text-[#E5A93C]">{varietyLabel}</span>
                </div>

                <input
                  id="variety-slider"
                  type="range"
                  min={0}
                  max={100}
                  step={10}
                  value={varietyLevel}
                  onChange={(e) => setVarietyLevel(Number(e.target.value))}
                  className="sieve-slider w-full"
                />

                <div className="flex items-center justify-between text-[10px] text-[#848E9C]">
                  <span>Closer to my taste</span>
                  <span>More adventurous</span>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-4">
              <label
                className="inline-flex items-center gap-2 text-xs text-[#9CA3AF] hover:text-[#F4F2ED] cursor-pointer select-none"
                title="Skip films already saved in your Planned or Watched list"
              >
                <input
                  type="checkbox"
                  checked={excludeWatchlist}
                  onChange={(e) => setExcludeWatchlist(e.target.checked)}
                  className="accent-[#E5A93C]"
                />
                Exclude saved watchlist
              </label>

              <button
                type="button"
                onClick={() => void fetchFeed(mmrLambda, excludeWatchlist, topN)}
                disabled={refreshing}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full border border-white/12 text-xs text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25 transition-colors cursor-pointer"
                title="Refresh recommendations"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${refreshing ? "animate-spin text-[#E5A93C]" : ""}`}
                  strokeWidth={1.6}
                />
                Refresh
              </button>
            </div>
          </div>

          {feed?.fallback_used && (
            <div className="px-4 py-2.5 rounded-[10px] glass-hud border-[#E5A93C]/35 text-xs text-[#E5A93C]">
              Discovery engine (:8001) is offline — showing catalog favorites fallback.
            </div>
          )}

          {feed && feed.strategy === "cold_start_popularity" && !feed.fallback_used && (
            <div className="px-4 py-3 rounded-[10px] glass-hud flex flex-wrap items-center justify-between gap-2 text-xs text-[#9CA3AF]">
              <span>Rate 5 films so Sieve can personalize your feed beyond popular highlights.</span>
              <Link to="/onboarding" className="text-[#E5A93C] hover:underline font-medium">
                Rate starter films →
              </Link>
            </div>
          )}
        </div>

        {!loading && !error && feed && viewMode === "reel" && (
          <CinemaReelDeck
            items={feed.items}
            ratingsMap={ratingsMap}
            watchlistMap={watchlistMap}
            refreshing={refreshing}
            onRate={(id, r) => void handleRate(id, r)}
            onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
          />
        )}

        {!loading && !error && feed && viewMode === "grid" && (
          <div className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12">
            <motion.div
              layout
              className={`grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-x-5 gap-y-8 transition-opacity duration-200 ${
                refreshing ? "opacity-65" : "opacity-100"
              }`}
            >
              {feed.items.map((item) => (
                <MovieCard
                  key={item.movie.id}
                  movie={item.movie}
                  userRating={ratingsMap[item.movie.id] ?? null}
                  watchlistStatus={watchlistMap[item.movie.id] ?? null}
                  recMeta={{
                    rank: item.rank,
                    score: item.score,
                    cf_score: item.cf_score,
                    content_score: item.content_score,
                    badge: item.badge,
                    reason: item.reason,
                  }}
                  sourceView="for_you"
                  onRate={(id, r) => void handleRate(id, r)}
                  onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                />
              ))}
            </motion.div>
          </div>
        )}
      </section>

      {/* MOOD SHELVES — WIDESCREEN CURATED ROWS */}
      <div className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 space-y-12 pb-6">
        {/* Shelf 1: 2024–26 Releases */}
        {freshReleases.length > 0 && (
          <section className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-2">
              <div>
                <h2 className="text-xl sm:text-2xl font-semibold text-[#F4F2ED] inline-flex items-center gap-2">
                  <Flame className="h-5 w-5 text-[#E5A93C]" strokeWidth={1.7} />
                  2024–26 releases
                </h2>
                <p className="text-xs text-[#9CA3AF] mt-0.5">
                  Trending new theatrical and streaming cinema.
                </p>
              </div>
              <Link
                to="/explore"
                className="inline-flex items-center gap-1 text-xs text-[#9CA3AF] hover:text-[#E5A93C] transition-colors"
              >
                Explore all
                <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.8} />
              </Link>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-x-5 gap-y-8">
              {freshReleases.map((m) => (
                <MovieCard
                  key={`fresh-${m.id}`}
                  movie={m}
                  userRating={ratingsMap[m.id] ?? null}
                  watchlistStatus={watchlistMap[m.id] ?? null}
                  sourceView="for_you_fresh"
                  onRate={(id, r) => void handleRate(id, r)}
                  onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                />
              ))}
            </div>
          </section>
        )}

        {/* Shelf 2: Under 2 Hours */}
        {quickWatches.length > 0 && (
          <section className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-2">
              <div>
                <h2 className="text-xl sm:text-2xl font-semibold text-[#F4F2ED] inline-flex items-center gap-2">
                  <Clock className="h-5 w-5 text-[#E5A93C]" strokeWidth={1.7} />
                  Under 2 hours
                </h2>
                <p className="text-xs text-[#9CA3AF] mt-0.5">
                  Tightly paced picks for a weeknight watch.
                </p>
              </div>
              <Link
                to="/explore"
                className="inline-flex items-center gap-1 text-xs text-[#9CA3AF] hover:text-[#E5A93C] transition-colors"
              >
                Browse catalog
                <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.8} />
              </Link>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-x-5 gap-y-8">
              {quickWatches.map((m) => (
                <MovieCard
                  key={`short-${m.id}`}
                  movie={m}
                  userRating={ratingsMap[m.id] ?? null}
                  watchlistStatus={watchlistMap[m.id] ?? null}
                  sourceView="for_you_under_2h"
                  onRate={(id, r) => void handleRate(id, r)}
                  onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                />
              ))}
            </div>
          </section>
        )}

        {/* Shelf 3: From Directors You Like (or Timeless Essentials for blank profiles) */}
        {directorPicks.length > 0 && (
          <section className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-2">
              <div>
                <h2 className="text-xl sm:text-2xl font-semibold text-[#F4F2ED] inline-flex items-center gap-2">
                  <Clapperboard className="h-5 w-5 text-[#E5A93C]" strokeWidth={1.7} />
                  {directorShelfLabel}
                </h2>
                <p className="text-xs text-[#9CA3AF] mt-0.5">
                  {directorShelfLabel === "Timeless essentials"
                    ? "Acclaimed classics to anchor your first ratings."
                    : "Unseen films directed by filmmakers you rated 4★ or higher."}
                </p>
              </div>
              <Link
                to={directorQueryLink}
                className="inline-flex items-center gap-1 text-xs text-[#9CA3AF] hover:text-[#E5A93C] transition-colors"
              >
                See more
                <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={1.8} />
              </Link>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-x-5 gap-y-8">
              {directorPicks.map((m) => (
                <MovieCard
                  key={`dir-shelf-${m.id}`}
                  movie={m}
                  userRating={ratingsMap[m.id] ?? null}
                  watchlistStatus={watchlistMap[m.id] ?? null}
                  sourceView="for_you_directors"
                  onRate={(id, r) => void handleRate(id, r)}
                  onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                />
              ))}
            </div>
          </section>
        )}
      </div>
    </div>
  );
};
