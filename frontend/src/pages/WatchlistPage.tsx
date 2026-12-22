import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowUpRight,
  Bookmark,
  Check,
  Clock,
  Compass,
  Dices,
  LayoutGrid,
  List,
  Search,
  Sparkles,
  Star,
  Trash2,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { api, ApiError } from "../api/client";
import { ApiErrorPanel } from "../components/ApiErrorPanel";
import { PosterPlate } from "../components/PosterPlate";
import { StarRating } from "../components/StarRating";
import { DwellChargeBar } from "../components/DwellChargeBar";
import { useQuickPeekDwell } from "../hooks/useQuickPeekDwell";
import { useToast } from "../context/ToastContext";
import type { WatchlistItemPublic } from "../types/api";
import { formatRuntime, normalizeTitle } from "../utils/format";

type Tab = "all" | "planned" | "watched";
type QueueSort = "added" | "rating" | "shortest" | "year" | "title";
type ViewMode = "grid" | "list";


function formatTotalRuntime(totalMins: number): string {
  if (totalMins <= 0) return "0m";
  const h = Math.floor(totalMins / 60);
  const m = totalMins % 60;
  if (h === 0) return `${m}m`;
  return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

function formatAddedDate(iso: string): string {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleDateString("en-US", { month: "short", day: "numeric" });
}

interface WatchlistPosterCardProps {
  item: WatchlistItemPublic;
  userRating: number | null;
  onHoverItem: (item: WatchlistItemPublic) => void;
  onToggleStatus: (item: WatchlistItemPublic) => void;
  onRemove: (movieId: number) => void;
  onRate: (movieId: number, rating: number) => void;
  onQuickPeekToggleWatchlist: (movieId: number) => void;
}

const WatchlistPosterCard: React.FC<WatchlistPosterCardProps> = ({
  item,
  userRating,
  onHoverItem,
  onToggleStatus,
  onRemove,
  onRate,
  onQuickPeekToggleWatchlist,
}) => {
  const movie = item.movie;
  const cleanTitle = normalizeTitle(movie.title);
  const runtime = formatRuntime(movie.runtime_mins);
  const isWatched = item.status === "watched";

  const dwell = useQuickPeekDwell({
    movie,
    userRating,
    watchlistStatus: item.status,
    onRate,
    onToggleWatchlist: onQuickPeekToggleWatchlist,
    onEnter: () => onHoverItem(item),
  });

  return (
    <motion.article
      layout
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.94 }}
      transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
      whileHover={{ y: -5 }}
      onMouseEnter={dwell.startDwell}
      onMouseLeave={dwell.cancelDwell}
      className="group flex flex-col"
    >
      <div
        className={`relative rounded-[10px] overflow-hidden border transition-all duration-200 shadow-[0_16px_38px_-18px_rgba(0,0,0,0.92)] ${
          dwell.isPeekActive
            ? "border-[#E5A93C]/75 shadow-[0_22px_48px_-14px_rgba(229,169,60,0.32)]"
            : isWatched
            ? "border-[#5BA882]/25 group-hover:border-[#5BA882]/60"
            : "border-white/10 group-hover:border-[#E5A93C]/50"
        }`}
      >
        <Link
          to={`/movies/${movie.id}`}
          onClick={() => {
            dwell.closePeek();
          }}
          className="block focus:outline-none focus-visible:ring-1 focus-visible:ring-[#E5A93C]"
        >
          <PosterPlate
            movieId={movie.id}
            title={cleanTitle}
            year={movie.release_year}
            posterUrl={movie.poster_url}
            genres={movie.genres}
            className="border-0 rounded-none transition-transform duration-500 group-hover:scale-[1.03]"
          />
        </Link>

        {/* Top-Left Clickable Status Pill */}
        <button
          type="button"
          onClick={(e) => {
            e.preventDefault();
            e.stopPropagation();
            dwell.cancelDwell();
            onToggleStatus(item);
          }}
          title={isWatched ? "Move back to planned" : "Mark as watched"}
          className={`absolute top-2.5 left-2.5 z-10 inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full backdrop-blur-md border text-[10px] font-medium transition-colors cursor-pointer ${
            isWatched
              ? "bg-[#5BA882]/25 border-[#5BA882]/55 text-[#8EE0B5] hover:bg-[#5BA882]/35"
              : "bg-[#08090C]/78 border-white/15 text-[#F4F2ED] hover:border-[#E5A93C] hover:text-[#E5A93C]"
          }`}
        >
          {isWatched ? (
            <>
              <Check className="h-2.5 w-2.5" strokeWidth={2.4} />
              Watched
            </>
          ) : (
            <>
              <Bookmark className="h-2.5 w-2.5 fill-[#E5A93C] text-[#E5A93C]" strokeWidth={1.6} />
              Planned
            </>
          )}
        </button>

        {/* Top-Right Remove Pill (Revealed on hover) */}
        <button
          type="button"
          onClick={(e) => {
            e.preventDefault();
            e.stopPropagation();
            dwell.cancelDwell();
            onRemove(movie.id);
          }}
          title="Remove from watchlist"
          aria-label={`Remove ${cleanTitle} from watchlist`}
          className="opacity-0 group-hover:opacity-100 focus:opacity-100 absolute top-2.5 right-2.5 z-10 p-1.5 rounded-full bg-[#08090C]/80 backdrop-blur-md border border-white/15 text-[#9CA3AF] hover:text-[#E05A52] hover:border-[#E05A52]/50 transition-all cursor-pointer"
        >
          <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} />
        </button>

        {/* Bottom Hover Rating Drawer */}
        <div className="pointer-events-none opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity duration-200 absolute inset-x-0 bottom-0 pt-14 pb-3 px-2.5 bg-gradient-to-t from-[#08090C] via-[#08090C]/80 to-transparent flex flex-col gap-1.5">
          <div className="pointer-events-auto flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-[8px] bg-[#11141B]/90 backdrop-blur-xl border border-white/12">
            <span className="text-[10px] text-[#9CA3AF]">
              {userRating !== null ? `${userRating.toFixed(0)}★` : "Rate"}
            </span>
            <StarRating
              value={userRating}
              onChange={(r) => {
                dwell.cancelDwell();
                onRate(movie.id, r);
              }}
              size="sm"
            />
          </div>
          <div className="flex items-center justify-between text-[9px] font-mono uppercase tracking-wider px-1 text-[#9CA3AF]">
            <span className="text-[#E5A93C]/90">Hold to peek</span>
            {runtime && <span>{runtime}</span>}
          </div>
        </div>

        <DwellChargeBar
          isCharging={dwell.isCharging}
          isActive={dwell.isPeekActive}
          durationMs={dwell.chargeDurationMs}
        />
      </div>

      {/* Resting Metadata */}
      <div className="mt-2.5 flex items-baseline justify-between gap-2 px-0.5">
        <Link
          to={`/movies/${movie.id}`}
          onClick={dwell.closePeek}
          className="text-[13.5px] font-medium text-[#F4F2ED] group-hover:text-[#E5A93C] transition-colors truncate"
          title={cleanTitle}
        >
          {cleanTitle}
        </Link>
        <span className="font-mono text-[11px] tabular-nums text-[#636B78] shrink-0">
          {movie.release_year || ""}
        </span>
      </div>

      <div className="flex items-center justify-between gap-2 mt-0.5 px-0.5">
        <span className="text-[11px] text-[#9CA3AF] truncate">
          {movie.genres.slice(0, 2).join(" · ") || "—"}
        </span>
        <span className="font-mono text-[10px] tabular-nums shrink-0 text-[#636B78]">
          {userRating !== null ? (
            <span className="text-[#E5A93C]">★ {userRating.toFixed(0)}</span>
          ) : (
            runtime || formatAddedDate(item.added_at)
          )}
        </span>
      </div>
    </motion.article>
  );
};

export const WatchlistPage: React.FC = () => {
  const { pushToast } = useToast();

  const [tab, setTab] = useState<Tab>("all");
  const [sortBy, setSortBy] = useState<QueueSort>("added");
  const [viewMode, setViewMode] = useState<ViewMode>("grid");
  const [query, setQuery] = useState("");
  const [underTwoHours, setUnderTwoHours] = useState(false);

  const [items, setItems] = useState<WatchlistItemPublic[]>([]);
  const [ratingsMap, setRatingsMap] = useState<Record<number, number>>({});
  const [ambientBackdrop, setAmbientBackdrop] = useState<string | null>(null);
  const [tonightPick, setTonightPick] = useState<WatchlistItemPublic | null>(null);
  const [isSpinning, setIsSpinning] = useState(false);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const spinTimersRef = useRef<number[]>([]);

  const clearSpinTimers = () => {
    spinTimersRef.current.forEach((id) => window.clearTimeout(id));
    spinTimersRef.current = [];
  };

  useEffect(() => {
    return () => clearSpinTimers();
  }, []);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [wl, rats] = await Promise.all([api.myWatchlist(), api.myRatings()]);
      setItems(wl);
      const rMap: Record<number, number> = {};
      rats.forEach((r) => {
        rMap[r.movie_id] = r.rating;
      });
      setRatingsMap(rMap);

      const firstBg = wl.find((w) => Boolean(w.movie.backdrop_url))?.movie.backdrop_url ?? null;
      setAmbientBackdrop((prev) => prev ?? firstBg);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not load watchlist.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const toggleStatus = async (item: WatchlistItemPublic) => {
    const nextStatus: "planned" | "watched" = item.status === "planned" ? "watched" : "planned";
    setItems((prev) =>
      prev.map((w) => (w.movie_id === item.movie_id ? { ...w, status: nextStatus } : w))
    );
    if (tonightPick?.movie_id === item.movie_id) {
      setTonightPick((prev) => (prev ? { ...prev, status: nextStatus } : null));
    }
    try {
      await api.upsertWatchlist(item.movie_id, nextStatus);
      pushToast(
        nextStatus === "watched"
          ? `Marked "${normalizeTitle(item.movie.title)}" as watched`
          : `Moved "${normalizeTitle(item.movie.title)}" back to planned`,
        "success"
      );
    } catch (err) {
      void load();
      pushToast(err instanceof ApiError ? err.detail : "Update failed.", "error");
    }
  };

  const remove = async (movieId: number) => {
    setItems((prev) => prev.filter((w) => w.movie_id !== movieId));
    if (tonightPick?.movie_id === movieId) {
      setTonightPick(null);
    }
    try {
      await api.deleteWatchlist(movieId);
      pushToast("Removed from watchlist", "info");
    } catch (err) {
      void load();
      pushToast(err instanceof ApiError ? err.detail : "Remove failed.", "error");
    }
  };

  const handleQuickPeekToggleWatchlist = (movieId: number) => {
    const exists = items.some((w) => w.movie_id === movieId);
    if (exists) {
      void remove(movieId);
    } else {
      void api.upsertWatchlist(movieId, "planned").then(() => void load());
    }
  };

  const handleRate = async (movieId: number, rating: number) => {
    const prev = ratingsMap[movieId];
    setRatingsMap((m) => ({ ...m, [movieId]: rating }));
    try {
      await api.upsertRating(movieId, rating);
      pushToast(`Rated ${rating.toFixed(0)}★`, "success");
    } catch (err) {
      setRatingsMap((m) => {
        const next = { ...m };
        if (prev === undefined) delete next[movieId];
        else next[movieId] = prev;
        return next;
      });
      pushToast(err instanceof ApiError ? err.detail : "Rating failed.", "error");
    }
  };

  const plannedItems = useMemo(() => items.filter((i) => i.status === "planned"), [items]);
  const watchedItems = useMemo(() => items.filter((i) => i.status === "watched"), [items]);

  const plannedRuntimeMins = useMemo(
    () => plannedItems.reduce((sum, i) => sum + (i.movie.runtime_mins ?? 0), 0),
    [plannedItems]
  );

  const completionPct = items.length > 0 ? Math.round((watchedItems.length / items.length) * 100) : 0;

  // "Pick for Tonight" roulette across your Planned queue
  const handlePickForTonight = () => {
    let pool = plannedItems;
    if (underTwoHours) {
      const shortPool = plannedItems.filter(
        (i) => i.movie.runtime_mins && i.movie.runtime_mins <= 120
      );
      if (shortPool.length > 0) pool = shortPool;
    }
    if (pool.length === 0) {
      pushToast("Add a movie to Planned first to spin Tonight's Pick.", "info");
      return;
    }

    clearSpinTimers();

    if (pool.length === 1) {
      setTonightPick(pool[0]);
      if (pool[0].movie.backdrop_url) setAmbientBackdrop(pool[0].movie.backdrop_url);
      return;
    }

    // Avoid picking the exact same film twice in a row
    const candidates = pool.filter((p) => p.movie_id !== tonightPick?.movie_id);
    const winner = candidates[Math.floor(Math.random() * candidates.length)] ?? pool[0];

    setIsSpinning(true);
    const steps = 6;
    for (let s = 0; s < steps; s++) {
      const tid = window.setTimeout(() => {
        const sample = pool[Math.floor(Math.random() * pool.length)];
        setTonightPick(sample);
      }, s * 65);
      spinTimersRef.current.push(tid);
    }
    const finalTid = window.setTimeout(() => {
      setTonightPick(winner);
      if (winner.movie.backdrop_url) setAmbientBackdrop(winner.movie.backdrop_url);
      setIsSpinning(false);
    }, steps * 65 + 40);
    spinTimersRef.current.push(finalTid);
  };

  const visible = useMemo(() => {
    const qLower = query.trim().toLowerCase();
    let list = tab === "all" ? items : items.filter((i) => i.status === tab);

    if (underTwoHours) {
      list = list.filter((i) => (i.movie.runtime_mins ?? 0) > 0 && (i.movie.runtime_mins ?? 999) <= 120);
    }

    if (qLower) {
      list = list.filter((i) => {
        const m = i.movie;
        return (
          normalizeTitle(m.title).toLowerCase().includes(qLower) ||
          (m.director ?? "").toLowerCase().includes(qLower) ||
          (m.top_cast ?? "").toLowerCase().includes(qLower) ||
          m.genres.some((g) => g.toLowerCase().includes(qLower))
        );
      });
    }

    const sorted = [...list];
    if (sortBy === "added") {
      sorted.sort((a, b) => new Date(b.added_at).getTime() - new Date(a.added_at).getTime());
    } else if (sortBy === "rating") {
      sorted.sort((a, b) => {
        const sa = ratingsMap[a.movie_id]
          ? ratingsMap[a.movie_id] * 2
          : a.movie.tmdb_vote_avg || a.movie.avg_rating * 2;
        const sb = ratingsMap[b.movie_id]
          ? ratingsMap[b.movie_id] * 2
          : b.movie.tmdb_vote_avg || b.movie.avg_rating * 2;
        return sb - sa;
      });
    } else if (sortBy === "shortest") {
      sorted.sort(
        (a, b) => (a.movie.runtime_mins ?? 9999) - (b.movie.runtime_mins ?? 9999)
      );
    } else if (sortBy === "year") {
      sorted.sort((a, b) => (b.movie.release_year ?? 0) - (a.movie.release_year ?? 0));
    } else if (sortBy === "title") {
      sorted.sort((a, b) =>
        normalizeTitle(a.movie.title).localeCompare(normalizeTitle(b.movie.title))
      );
    }
    return sorted;
  }, [items, tab, underTwoHours, query, sortBy, ratingsMap]);

  return (
    <div className="relative -mt-20 pt-24 pb-16">
      {/* AMBIENT REACTIVE CANVAS */}
      <div className="pointer-events-none fixed inset-x-0 top-0 h-[560px] z-0 overflow-hidden">
        <AnimatePresence mode="wait">
          {ambientBackdrop && (
            <motion.img
              key={ambientBackdrop}
              src={ambientBackdrop}
              alt=""
              initial={{ opacity: 0, scale: 1.05 }}
              animate={{ opacity: 0.2, scale: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.65, ease: [0.16, 1, 0.3, 1] }}
              className="h-full w-full object-cover blur-[22px]"
            />
          )}
        </AnimatePresence>
        <div className="absolute inset-0 bg-gradient-to-b from-[#08090C]/60 via-[#08090C]/85 to-[#08090C]" />
      </div>

      {/* WIDESCREEN SCREENING QUEUE */}
      <div className="relative z-10 max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 space-y-7">
        {/* 1. EDITORIAL HEADER + PROGRESS + "PICK FOR TONIGHT" */}
        <div className="flex flex-wrap items-end justify-between gap-6">
          <div className="space-y-2">
            <div className="flex flex-wrap items-baseline gap-4">
              <h1 className="text-2xl sm:text-3xl font-semibold text-[#F4F2ED] tracking-tight">
                Watchlist
              </h1>
              {!loading && items.length > 0 && (
                <div className="flex flex-wrap items-center gap-3 font-mono text-xs tabular-nums text-[#9CA3AF]">
                  <span>{plannedItems.length} planned</span>
                  {plannedRuntimeMins > 0 && (
                    <>
                      <span className="text-white/20">·</span>
                      <span className="inline-flex items-center gap-1">
                        <Clock className="h-3 w-3 text-[#E5A93C]" strokeWidth={1.7} />
                        {formatTotalRuntime(plannedRuntimeMins)} queued
                      </span>
                    </>
                  )}
                  <span className="text-white/20">·</span>
                  <span className="text-[#5BA882]">{watchedItems.length} watched</span>
                </div>
              )}
            </div>

            {/* Subtle Completion Progress Strip */}
            {!loading && items.length > 0 && (
              <div className="flex items-center gap-3 max-w-sm">
                <div className="h-1.5 flex-1 rounded-full bg-white/10 overflow-hidden">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-[#E5A93C] to-[#5BA882] transition-all duration-500"
                    style={{ width: `${completionPct}%` }}
                  />
                </div>
                <span className="font-mono text-[10px] tabular-nums text-[#636B78]">
                  {completionPct}% seen
                </span>
              </div>
            )}
          </div>

          {/* Action CTA: Pick Tonight's Film */}
          {!loading && plannedItems.length > 0 && (
            <button
              type="button"
              onClick={handlePickForTonight}
              disabled={isSpinning}
              className="inline-flex items-center gap-2 px-4 py-2.5 rounded-full bg-[#E5A93C] text-[#08090C] text-xs font-semibold hover:bg-[#eab44f] shadow-[0_14px_34px_-12px_rgba(229,169,60,0.65)] transition-all cursor-pointer disabled:opacity-75"
            >
              <Dices
                className={`h-4 w-4 ${isSpinning ? "animate-spin" : ""}`}
                strokeWidth={2}
              />
              {tonightPick ? "Shuffle another pick" : "Pick for tonight"}
            </button>
          )}
        </div>

        {/* 2. ON-DEMAND "TONIGHT'S SCREENING" ROULETTE SPOTLIGHT */}
        <AnimatePresence>
          {tonightPick && (
            <motion.section
              initial={{ opacity: 0, y: -10, scale: 0.985 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: -10, scale: 0.985 }}
              transition={{ duration: 0.28, ease: [0.16, 1, 0.3, 1] }}
              className="relative rounded-[18px] overflow-hidden glass-dock border-[#E5A93C]/45 shadow-[0_28px_72px_-22px_rgba(0,0,0,0.96)]"
            >
              {tonightPick.movie.backdrop_url && (
                <img
                  src={tonightPick.movie.backdrop_url}
                  alt=""
                  className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-35 blur-[1px]"
                />
              )}
              <div className="pointer-events-none absolute inset-0 bg-gradient-to-r from-[#08090C]/95 via-[#08090C]/80 to-[#08090C]/55" />

              <button
                type="button"
                onClick={() => setTonightPick(null)}
                aria-label="Dismiss tonight's pick"
                className="absolute top-3.5 right-3.5 z-20 p-1.5 rounded-full bg-black/50 border border-white/12 text-[#9CA3AF] hover:text-[#F4F2ED] cursor-pointer"
              >
                <X className="h-3.5 w-3.5" strokeWidth={1.8} />
              </button>

              <div className="relative z-10 p-5 sm:p-6 flex flex-col sm:flex-row items-start sm:items-center gap-5">
                <Link
                  to={`/movies/${tonightPick.movie_id}`}
                  className="hidden sm:block w-[94px] shrink-0 rounded-[8px] overflow-hidden border border-white/15 shadow-lg hover:border-[#E5A93C] transition-colors"
                >
                  <PosterPlate
                    movieId={tonightPick.movie.id}
                    title={normalizeTitle(tonightPick.movie.title)}
                    year={tonightPick.movie.release_year}
                    posterUrl={tonightPick.movie.poster_url}
                    genres={tonightPick.movie.genres}
                    className="border-0 rounded-none"
                  />
                </Link>

                <div className="flex-1 min-w-0 space-y-2 pr-6">
                  <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#E5A93C]/16 border border-[#E5A93C]/40 text-[10px] font-medium text-[#E5A93C]">
                    <Sparkles className="h-3 w-3" strokeWidth={1.8} />
                    {isSpinning ? "Picking from your queue..." : "Tonight's screening"}
                  </span>

                  <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                    <h2 className="text-xl sm:text-2xl font-semibold text-[#F4F2ED]">
                      {normalizeTitle(tonightPick.movie.title)}
                    </h2>
                    <span className="font-mono text-xs text-[#9CA3AF] tabular-nums">
                      {tonightPick.movie.release_year || ""}
                      {formatRuntime(tonightPick.movie.runtime_mins)
                        ? ` · ${formatRuntime(tonightPick.movie.runtime_mins)}`
                        : ""}
                    </span>
                    {tonightPick.movie.tmdb_vote_avg ? (
                      <span className="inline-flex items-center gap-1 font-mono text-xs text-[#E5A93C]">
                        <Star className="h-3 w-3 fill-[#E5A93C]" />
                        {tonightPick.movie.tmdb_vote_avg.toFixed(1)}
                      </span>
                    ) : null}
                  </div>

                  {tonightPick.movie.overview && (
                    <p className="text-xs sm:text-[13px] text-[#F4F2ED]/80 max-w-2xl line-clamp-2">
                      {tonightPick.movie.overview}
                    </p>
                  )}

                  <div className="flex flex-wrap items-center gap-2.5 pt-1.5">
                    <Link
                      to={`/movies/${tonightPick.movie_id}`}
                      className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-full bg-[#E5A93C] text-[#08090C] hover:bg-[#eab44f] transition-colors"
                    >
                      Open film &amp; streaming
                      <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={2} />
                    </Link>

                    <button
                      type="button"
                      onClick={() => void toggleStatus(tonightPick)}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs rounded-full bg-white/[0.07] border border-white/14 text-[#F4F2ED] hover:border-[#5BA882]/60 transition-colors cursor-pointer"
                    >
                      <Check className="h-3.5 w-3.5 text-[#5BA882]" strokeWidth={2} />
                      {tonightPick.status === "watched" ? "Marked watched" : "Mark watched"}
                    </button>

                    <button
                      type="button"
                      onClick={handlePickForTonight}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs rounded-full bg-black/40 border border-white/10 text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25 transition-colors cursor-pointer"
                    >
                      <Dices className="h-3.5 w-3.5" strokeWidth={1.7} />
                      Spin again
                    </button>
                  </div>
                </div>
              </div>
            </motion.section>
          )}
        </AnimatePresence>

        {/* 3. ONE-LINE WHISPER COMMAND BAR */}
        <div className="flex flex-wrap items-center justify-between gap-3 py-1">
          {/* Left: Spring-Gliding Status Tabs */}
          <div className="inline-flex items-center p-1 rounded-full bg-white/[0.04] border border-white/10">
            {(
              [
                ["all", "All", items.length],
                ["planned", "Planned", plannedItems.length],
                ["watched", "Watched", watchedItems.length],
              ] as [Tab, string, number][]
            ).map(([key, label, count]) => {
              const active = tab === key;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setTab(key)}
                  className={`relative px-3.5 py-1.5 rounded-full text-xs transition-colors cursor-pointer flex items-center gap-1.5 ${
                    active ? "text-[#08090C] font-semibold" : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="watchlist-tab-pill"
                      transition={{ type: "spring", stiffness: 380, damping: 30 }}
                      className="absolute inset-0 rounded-full bg-[#E5A93C]"
                    />
                  )}
                  <span className="relative z-10">{label}</span>
                  <span
                    className={`relative z-10 font-mono text-[10px] tabular-nums ${
                      active ? "text-[#08090C]/75" : "text-[#636B78]"
                    }`}
                  >
                    {count}
                  </span>
                </button>
              );
            })}
          </div>

          {/* Right: Search + Under-2h Quick Fit + Sort + Grid/List */}
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative w-52 sm:w-64">
              <Search
                className="h-3.5 w-3.5 text-[#E5A93C] absolute left-3.5 top-1/2 -translate-y-1/2"
                strokeWidth={1.7}
              />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter queue..."
                className="w-full pl-9 pr-8 py-2 text-xs bg-white/[0.04] border border-white/10 rounded-full text-[#F4F2ED] placeholder-[#636B78] focus:outline-none focus:border-[#E5A93C]/70 focus:bg-black/45 transition-colors"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery("")}
                  aria-label="Clear filter"
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-[#636B78] hover:text-[#F4F2ED] cursor-pointer"
                >
                  <X className="h-3.5 w-3.5" strokeWidth={1.6} />
                </button>
              )}
            </div>

            <button
              type="button"
              onClick={() => setUnderTwoHours((v) => !v)}
              className={`inline-flex items-center gap-1.5 px-3 py-2 text-xs rounded-full border transition-colors cursor-pointer ${
                underTwoHours
                  ? "bg-[#E5A93C]/16 border-[#E5A93C]/50 text-[#E5A93C] font-medium"
                  : "bg-white/[0.04] border-white/10 text-[#9CA3AF] hover:text-[#F4F2ED]"
              }`}
              title="Only show films 2 hours or shorter"
            >
              <Clock className="h-3.5 w-3.5" strokeWidth={1.7} />
              &le; 2h
            </button>

            <select
              value={sortBy}
              onChange={(e) => setSortBy(e.target.value as QueueSort)}
              aria-label="Sort watchlist"
              className="px-3.5 py-2 text-xs bg-white/[0.04] border border-white/10 rounded-full text-[#F4F2ED] focus:outline-none focus:border-[#E5A93C]/70 cursor-pointer"
            >
              <option value="added">Recently added</option>
              <option value="rating">Highest rated</option>
              <option value="shortest">Shortest first</option>
              <option value="year">Newest release</option>
              <option value="title">Title A–Z</option>
            </select>

            <div className="inline-flex items-center p-1 rounded-full bg-white/[0.04] border border-white/10">
              <button
                type="button"
                onClick={() => setViewMode("grid")}
                aria-label="Poster grid view"
                className={`p-1.5 rounded-full transition-colors cursor-pointer ${
                  viewMode === "grid"
                    ? "bg-white/16 text-[#F4F2ED]"
                    : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                }`}
              >
                <LayoutGrid className="h-3.5 w-3.5" strokeWidth={1.7} />
              </button>
              <button
                type="button"
                onClick={() => setViewMode("list")}
                aria-label="Editorial list view"
                className={`p-1.5 rounded-full transition-colors cursor-pointer ${
                  viewMode === "list"
                    ? "bg-white/16 text-[#F4F2ED]"
                    : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                }`}
              >
                <List className="h-3.5 w-3.5" strokeWidth={1.7} />
              </button>
            </div>
          </div>
        </div>

        {error && <ApiErrorPanel message={error} onRetry={() => void load()} />}

        {loading && !error && (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-x-5 gap-y-8">
            {Array.from({ length: 6 }).map((_, i) => (
              <div key={i} className="space-y-2">
                <div className="aspect-[2/3] rounded-[10px] bg-[#11141B] border border-white/8 animate-pulse" />
                <div className="h-3.5 w-3/4 bg-[#11141B] rounded-[4px] animate-pulse" />
              </div>
            ))}
          </div>
        )}

        {/* EMPTY STATES */}
        {!loading && !error && visible.length === 0 && (
          <div className="bento-tile rounded-[18px] p-12 text-center space-y-3">
            <p className="text-base font-medium text-[#F4F2ED]">
              {items.length === 0
                ? "Your screening queue is empty"
                : "No queued films match your current filters"}
            </p>
            <p className="text-xs text-[#9CA3AF] max-w-md mx-auto">
              {items.length === 0
                ? "Bookmark films from For You or Explore to build your personal queue and spin Tonight's Pick anytime."
                : "Clear your search query or runtime filter to see the rest of your watchlist."}
            </p>
            {items.length === 0 ? (
              <Link
                to="/explore"
                className="inline-flex items-center gap-1.5 mt-2 px-5 py-2.5 text-xs font-semibold bg-[#E5A93C] text-[#08090C] rounded-full hover:bg-[#eab44f] transition-colors"
              >
                <Compass className="h-3.5 w-3.5" strokeWidth={1.8} />
                Explore cinema
              </Link>
            ) : (
              <button
                type="button"
                onClick={() => {
                  setQuery("");
                  setUnderTwoHours(false);
                  setTab("all");
                }}
                className="mt-2 px-4 py-2 text-xs font-semibold bg-[#E5A93C] text-[#08090C] rounded-full cursor-pointer"
              >
                Show all queued films
              </button>
            )}
          </div>
        )}

        {/* 4A. WIDESCREEN POSTER GRID VIEW */}
        {!loading && !error && visible.length > 0 && viewMode === "grid" && (
          <motion.div
            layout
            className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-x-5 gap-y-8"
          >
            <AnimatePresence>
              {visible.map((item) => (
                <WatchlistPosterCard
                  key={item.movie_id}
                  item={item}
                  userRating={ratingsMap[item.movie_id] ?? null}
                  onHoverItem={(hovered) => {
                    if (hovered.movie.backdrop_url) {
                      setAmbientBackdrop(hovered.movie.backdrop_url);
                    }
                  }}
                  onToggleStatus={(it) => void toggleStatus(it)}
                  onRemove={(id) => void remove(id)}
                  onRate={(id, r) => void handleRate(id, r)}
                  onQuickPeekToggleWatchlist={handleQuickPeekToggleWatchlist}
                />
              ))}
            </AnimatePresence>
          </motion.div>
        )}

        {/* 4B. EDITORIAL QUEUE LIST VIEW */}
        {!loading && !error && visible.length > 0 && viewMode === "list" && (
          <div className="space-y-3">
            <AnimatePresence>
              {visible.map((item) => {
                const m = item.movie;
                const cleanTitle = normalizeTitle(m.title);
                const runtime = formatRuntime(m.runtime_mins);
                const isWatched = item.status === "watched";
                const rated = ratingsMap[item.movie_id] ?? null;

                return (
                  <motion.article
                    layout
                    key={item.movie_id}
                    initial={{ opacity: 0, y: 10 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -8 }}
                    transition={{ duration: 0.2 }}
                    onMouseEnter={() => {
                      if (m.backdrop_url) setAmbientBackdrop(m.backdrop_url);
                    }}
                    className="group bento-tile rounded-[16px] p-4 flex flex-col md:flex-row items-start md:items-center gap-4 hover:border-[#E5A93C]/40 transition-colors"
                  >
                    {/* 16:9 Thumbnail or Poster */}
                    <Link
                      to={`/movies/${m.id}`}
                      className="w-full md:w-44 aspect-[16/9] shrink-0 rounded-[10px] overflow-hidden border border-white/10 bg-[#0D1016] relative"
                    >
                      {m.backdrop_url || m.poster_url ? (
                        <img
                          src={m.backdrop_url || m.poster_url || ""}
                          alt={cleanTitle}
                          className="h-full w-full object-cover group-hover:scale-105 transition-transform duration-500"
                        />
                      ) : (
                        <div className="h-full w-full flex items-center justify-center text-xs text-[#636B78]">
                          {cleanTitle}
                        </div>
                      )}
                      <span
                        className={`absolute top-2 left-2 px-2 py-0.5 rounded-full backdrop-blur-md text-[10px] font-medium border ${
                          isWatched
                            ? "bg-[#5BA882]/25 border-[#5BA882]/55 text-[#8EE0B5]"
                            : "bg-[#08090C]/80 border-white/15 text-[#F4F2ED]"
                        }`}
                      >
                        {isWatched ? "Watched" : "Planned"}
                      </span>
                    </Link>

                    {/* Copy */}
                    <div className="flex-1 min-w-0 space-y-1.5">
                      <div className="flex flex-wrap items-baseline gap-x-2.5 gap-y-1">
                        <Link
                          to={`/movies/${m.id}`}
                          className="text-base font-semibold text-[#F4F2ED] group-hover:text-[#E5A93C] transition-colors truncate"
                        >
                          {cleanTitle}
                        </Link>
                        {m.release_year && (
                          <span className="font-mono text-xs text-[#636B78] tabular-nums">
                            {m.release_year}
                          </span>
                        )}
                        {runtime && (
                          <span className="text-xs text-[#9CA3AF]">· {runtime}</span>
                        )}
                        {m.tmdb_vote_avg ? (
                          <span className="inline-flex items-center gap-1 font-mono text-xs text-[#E5A93C]">
                            <Star className="h-3 w-3 fill-[#E5A93C]" />
                            {m.tmdb_vote_avg.toFixed(1)}
                          </span>
                        ) : null}
                      </div>

                      <p className="text-[11px] text-[#9CA3AF]">
                        {m.genres.slice(0, 3).join(" · ")}
                        {m.director ? ` · Dir. ${m.director.split(",")[0]}` : ""}
                      </p>

                      {m.overview && (
                        <p className="text-xs text-[#F4F2ED]/75 line-clamp-2 max-w-3xl">
                          {m.overview}
                        </p>
                      )}
                    </div>

                    {/* Right Action Cluster */}
                    <div className="flex flex-wrap items-center gap-2.5 shrink-0 w-full md:w-auto justify-between md:justify-end pt-2 md:pt-0 border-t md:border-t-0 border-white/8">
                      <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-black/40 border border-white/10">
                        <span className="text-[11px] text-[#9CA3AF]">
                          {rated !== null ? `${rated.toFixed(0)}★` : "Rate"}
                        </span>
                        <StarRating
                          value={rated}
                          onChange={(r) => void handleRate(m.id, r)}
                          size="sm"
                        />
                      </div>

                      <button
                        type="button"
                        onClick={() => void toggleStatus(item)}
                        className={`inline-flex items-center gap-1.5 px-3.5 py-2 text-xs rounded-full border transition-colors cursor-pointer ${
                          isWatched
                            ? "bg-[#5BA882]/18 border-[#5BA882]/50 text-[#8EE0B5]"
                            : "bg-white/[0.05] border-white/12 text-[#F4F2ED] hover:border-[#5BA882]/50"
                        }`}
                      >
                        <Check className="h-3.5 w-3.5" strokeWidth={2} />
                        {isWatched ? "Watched" : "Mark watched"}
                      </button>

                      <button
                        type="button"
                        onClick={() => void remove(m.id)}
                        aria-label={`Remove ${cleanTitle}`}
                        title="Remove from watchlist"
                        className="p-2 rounded-full bg-white/[0.04] border border-white/10 text-[#636B78] hover:text-[#E05A52] hover:border-[#E05A52]/40 transition-colors cursor-pointer"
                      >
                        <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} />
                      </button>
                    </div>
                  </motion.article>
                );
              })}
            </AnimatePresence>
          </div>
        )}
      </div>
    </div>
  );
};
