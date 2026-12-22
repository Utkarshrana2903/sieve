import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  Award,
  Bookmark,
  Clapperboard,
  Clock,
  Compass,
  Film,
  Search,
  ShieldCheck,
  SlidersHorizontal,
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
import { useAuth } from "../context/AuthContext";
import { DwellChargeBar } from "../components/DwellChargeBar";
import { useQuickPeekDwell } from "../hooks/useQuickPeekDwell";
import { useToast } from "../context/ToastContext";
import type { RatingPublic, TasteProfileSummary } from "../types/api";
import { formatRuntime, normalizeTitle } from "../utils/format";

type StarFilter = "all" | "5" | "4" | "3orLess";
type RatingSort = "recent" | "highest" | "lowest" | "newest_film" | "title";


function formatHours(totalMins: number): string {
  if (totalMins <= 0) return "0h";
  const h = Math.floor(totalMins / 60);
  const m = totalMins % 60;
  if (h === 0) return `${m}m`;
  return m > 0 ? `${h}h ${m}m` : `${h}h`;
}

function formatDateShort(iso: string): string {
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

const TIER_STEPS = [
  { label: "Starting", threshold: "0+" },
  { label: "Warming Up", threshold: "5+" },
  { label: "Tuned In", threshold: "10+" },
  { label: "Film Buff", threshold: "20+" },
  { label: "Cinephile", threshold: "50+" },
] as const;

function describePersonalizationTier(
  totalRatings: number
): { label: string; subtitle: string; progressPct: number; stageIndex: number } {
  if (totalRatings >= 50) {
    return {
      label: "Cinephile",
      subtitle: "Deep personal taste locked in across eras, directors, and moods.",
      progressPct: 100,
      stageIndex: 4,
    };
  }
  if (totalRatings >= 20) {
    const remaining = 50 - totalRatings;
    return {
      label: "Film Buff",
      subtitle: `Your profile is dialed in ? rate ${remaining} more ${
        remaining === 1 ? "film" : "films"
      } to earn Cinephile status.`,
      progressPct: 75 + Math.round(((totalRatings - 20) / 30) * 25),
      stageIndex: 3,
    };
  }
  if (totalRatings >= 10) {
    const remaining = 20 - totalRatings;
    return {
      label: "Tuned In",
      subtitle: `Sieve knows your vibe well ? rate ${remaining} more ${
        remaining === 1 ? "film" : "films"
      } to reach Film Buff.`,
      progressPct: 50 + Math.round(((totalRatings - 10) / 10) * 25),
      stageIndex: 2,
    };
  }
  if (totalRatings >= 5) {
    const remaining = 10 - totalRatings;
    return {
      label: "Warming Up",
      subtitle: `Rate ${remaining} more ${
        remaining === 1 ? "film" : "films"
      } to reach Tuned In and sharpen your feed.`,
      progressPct: 25 + Math.round(((totalRatings - 5) / 5) * 25),
      stageIndex: 1,
    };
  }
  const remaining = 5 - totalRatings;
  return {
    label: "Starting",
    subtitle: `Rate ${remaining} more ${
      remaining === 1 ? "film" : "films"
    } to reach Warming Up and start personalizing your picks.`,
    progressPct: totalRatings === 0 ? 4 : Math.round(4 + (totalRatings / 5) * 21),
    stageIndex: 0,
  };
}

function buildTastePersona(profile: TasteProfileSummary): string {
  const top = profile.top_genres.map((g) => g.genre);
  if (profile.total_ratings === 0 || top.length === 0) {
    return "Blank Canvas Viewer";
  }
  if (top.length === 1) {
    return `${top[0]} Enthusiast`;
  }
  const lead = `${top[0]} & ${top[1]}`;
  if (profile.avg_rating >= 4.2) return `${lead} Devotee`;
  if (profile.avg_rating <= 3.1) return `Discerning ${lead} Critic`;
  return `${lead} Explorer`;
}

function describeCriticStyle(avg: number, std: number, count: number): { label: string; note: string } {
  if (count === 0) {
    return { label: "Uncharted", note: "Rate films to reveal your scoring style" };
  }
  if (avg >= 4.25) {
    return { label: "Generous fan", note: "You gravitate toward films you love" };
  }
  if (avg <= 3.15) {
    return { label: "Tough critic", note: "Five stars are rare and hard-earned" };
  }
  if (std >= 1.05) {
    return { label: "Bold rater", note: "Strong opinions — love it or leave it" };
  }
  return { label: "Balanced critic", note: "Thoughtful, steady scoring across genres" };
}

function getDecadeLabel(year: number | null): string | null {
  if (!year || year < 1900) return null;
  if (year < 1980) return "Classic (<80s)";
  const dec = Math.floor(year / 10) * 10;
  return `${dec}s`;
}

interface FavoritePosterTileProps {
  entry: RatingPublic;
  watchlistStatus: "planned" | "watched" | null;
  onHoverBackdrop: (url: string | null) => void;
  onUpdateRating: (movieId: number, rating: number) => void;
  onToggleWatchlist: (movieId: number) => void;
}

const FavoritePosterTile: React.FC<FavoritePosterTileProps> = ({
  entry,
  watchlistStatus,
  onHoverBackdrop,
  onUpdateRating,
  onToggleWatchlist,
}) => {
  const m = entry.movie;
  const cleanTitle = normalizeTitle(m.title);

  const dwell = useQuickPeekDwell({
    movie: m,
    userRating: entry.rating,
    watchlistStatus,
    onRate: onUpdateRating,
    onToggleWatchlist,
    onEnter: () => {
      if (m.backdrop_url) onHoverBackdrop(m.backdrop_url);
    },
  });

  return (
    <motion.div
      whileHover={{ y: -5 }}
      transition={{ duration: 0.2 }}
      onMouseEnter={dwell.startDwell}
      onMouseLeave={dwell.cancelDwell}
      className="group flex flex-col"
    >
      <div className="relative rounded-[10px] overflow-hidden border border-white/12 group-hover:border-[#E5A93C]/55 transition-colors shadow-[0_18px_40px_-18px_rgba(0,0,0,0.92)]">
        <Link
          to={`/movies/${m.id}`}
          onClick={() => {
            dwell.closePeek();
          }}
          className="block"
        >
          <PosterPlate
            movieId={m.id}
            title={cleanTitle}
            year={m.release_year}
            posterUrl={m.poster_url}
            genres={m.genres}
            className="border-0 rounded-none transition-transform duration-500 group-hover:scale-[1.03]"
          />
        </Link>

        {/* Gold User Star Badge */}
        <span className="pointer-events-none absolute top-2 left-2 inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-[#08090C]/82 backdrop-blur-md border border-[#E5A93C]/45 font-mono text-[10px] font-semibold text-[#E5A93C]">
          <Star className="h-2.5 w-2.5 fill-[#E5A93C]" />
          {entry.rating.toFixed(0)}
        </span>

        <DwellChargeBar
          isCharging={dwell.isCharging}
          isActive={dwell.isPeekActive}
          durationMs={dwell.chargeDurationMs}
        />
      </div>

      <Link
        to={`/movies/${m.id}`}
        onClick={dwell.closePeek}
        className="mt-2 text-xs font-medium text-[#F4F2ED] group-hover:text-[#E5A93C] transition-colors truncate px-0.5"
        title={cleanTitle}
      >
        {cleanTitle}
      </Link>
      <span className="text-[11px] text-[#636B78] font-mono tabular-nums px-0.5">
        {m.release_year || "—"}
      </span>
    </motion.div>
  );
};

interface RatedFilmRowProps {
  entry: RatingPublic;
  watchlistStatus: "planned" | "watched" | null;
  onHoverBackdrop: (url: string | null) => void;
  onUpdateRating: (movieId: number, rating: number) => void;
  onDeleteRating: (movieId: number) => void;
  onToggleWatchlist: (movieId: number) => void;
}

const RatedFilmRow: React.FC<RatedFilmRowProps> = ({
  entry,
  watchlistStatus,
  onHoverBackdrop,
  onUpdateRating,
  onDeleteRating,
  onToggleWatchlist,
}) => {
  const m = entry.movie;
  const cleanTitle = normalizeTitle(m.title);
  const runtime = formatRuntime(m.runtime_mins);
  const ratedDate = formatDateShort(entry.updated_at || entry.created_at);

  const dwell = useQuickPeekDwell({
    movie: m,
    userRating: entry.rating,
    watchlistStatus,
    onRate: onUpdateRating,
    onToggleWatchlist,
    onEnter: () => {
      if (m.backdrop_url) onHoverBackdrop(m.backdrop_url);
    },
  });

  return (
    <motion.div
      layout="position"
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.97 }}
      transition={{ duration: 0.2 }}
      onMouseEnter={dwell.startDwell}
      onMouseLeave={dwell.cancelDwell}
      className="group relative overflow-hidden rounded-[14px] px-4 py-3 flex flex-col sm:flex-row sm:items-center gap-3.5 bg-white/[0.025] border border-white/[0.08] hover:bg-white/[0.05] hover:border-white/20 transition-colors"
    >
      <div className="flex items-center gap-3.5 flex-1 min-w-0">
        <Link
          to={`/movies/${m.id}`}
          onClick={() => {
            dwell.closePeek();
          }}
          className="w-11 shrink-0 rounded-[6px] overflow-hidden border border-white/12 shadow-md group-hover:border-[#E5A93C]/55 transition-colors"
        >
          <PosterPlate
            movieId={m.id}
            title={cleanTitle}
            year={m.release_year}
            posterUrl={m.poster_url}
            genres={m.genres}
            className="border-0 rounded-none"
          />
        </Link>

        <div className="min-w-0 space-y-1">
          <div className="flex items-baseline gap-2 min-w-0">
            <Link
              to={`/movies/${m.id}`}
              onClick={() => {
                dwell.closePeek();
              }}
              className="text-[15px] font-semibold text-[#F4F2ED] group-hover:text-[#E5A93C] transition-colors truncate"
            >
              {cleanTitle}
            </Link>
            {m.release_year && (
              <span className="font-mono text-xs text-[#636B78] tabular-nums shrink-0">
                {m.release_year}
              </span>
            )}
          </div>

          <p className="text-xs text-[#9CA3AF] truncate">
            {m.genres.slice(0, 3).join(" · ") || "Cinema"}
            {runtime ? ` · ${runtime}` : ""}
            {m.director ? ` · Dir. ${m.director.split(",")[0]}` : ""}
          </p>
        </div>
      </div>

      {/* Right Controls: Live Star Rating + Date + Remove */}
      <div className="flex items-center justify-between sm:justify-end gap-3 shrink-0 pl-14 sm:pl-0">
        {ratedDate && (
          <span className="hidden xl:inline text-[11px] text-[#636B78]">{ratedDate}</span>
        )}

        <div
          onMouseEnter={dwell.cancelDwell}
          className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-black/45 border border-white/10"
        >
          <StarRating
            value={entry.rating}
            onChange={(val) => {
              dwell.cancelDwell();
              onUpdateRating(m.id, val);
            }}
            size="sm"
          />
          <span className="font-mono text-xs tabular-nums text-[#E5A93C] w-5 text-right">
            {entry.rating.toFixed(0)}★
          </span>
        </div>

        <button
          type="button"
          onClick={() => {
            dwell.cancelDwell();
            onDeleteRating(m.id);
          }}
          aria-label={`Remove rating for ${cleanTitle}`}
          title="Remove rating"
          className="p-2 rounded-full bg-white/[0.04] border border-white/10 text-[#636B78] hover:text-[#E05A52] hover:border-[#E05A52]/40 transition-colors cursor-pointer"
        >
          <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} />
        </button>
      </div>

      <DwellChargeBar
        isCharging={dwell.isCharging}
        isActive={dwell.isPeekActive}
        durationMs={dwell.chargeDurationMs}
      />
    </motion.div>
  );
};

export const ProfilePage: React.FC = () => {
  const { user } = useAuth();
  const { pushToast } = useToast();

  const [profile, setProfile] = useState<TasteProfileSummary | null>(null);
  const [ratings, setRatings] = useState<RatingPublic[]>([]);
  const [watchlistMap, setWatchlistMap] = useState<Record<number, "planned" | "watched">>({});
  const [ambientBackdrop, setAmbientBackdrop] = useState<string | null>(null);

  const [searchQuery, setSearchQuery] = useState("");
  const [starFilter, setStarFilter] = useState<StarFilter>("all");
  const [sortBy, setSortBy] = useState<RatingSort>("recent");
  const [showSignalDetail, setShowSignalDetail] = useState(false);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [p, r, wl] = await Promise.all([
        api.tasteProfile(),
        api.myRatings(),
        api.myWatchlist().catch(() => []),
      ]);
      setProfile(p);
      setRatings(r);

      const wMap: Record<number, "planned" | "watched"> = {};
      wl.forEach((item) => {
        wMap[item.movie_id] = item.status;
      });
      setWatchlistMap(wMap);

      // Pick the highest-rated film's backdrop for the initial ambient room wash
      const topBacked = [...r]
        .sort((a, b) => b.rating - a.rating)
        .find((entry) => Boolean(entry.movie.backdrop_url));
      setAmbientBackdrop((prev) => prev ?? topBacked?.movie.backdrop_url ?? null);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not load your profile.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleUpdateRating = async (movieId: number, rating: number) => {
    setRatings((prev) =>
      prev.map((r) =>
        r.movie_id === movieId ? { ...r, rating, updated_at: new Date().toISOString() } : r
      )
    );
    try {
      await api.upsertRating(movieId, rating);
      const updated = await api.tasteProfile();
      setProfile(updated);
      pushToast(`Updated rating to ${rating.toFixed(0)}★`, "success");
    } catch (err) {
      void load();
      pushToast(err instanceof ApiError ? err.detail : "Update failed.", "error");
    }
  };

  const handleDeleteRating = async (movieId: number) => {
    setRatings((prev) => prev.filter((r) => r.movie_id !== movieId));
    try {
      await api.deleteRating(movieId);
      const updated = await api.tasteProfile();
      setProfile(updated);
      pushToast("Rating removed", "info");
    } catch (err) {
      void load();
      pushToast(err instanceof ApiError ? err.detail : "Delete failed.", "error");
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
        pushToast("Added to watchlist", "success");
      }
      const updated = await api.tasteProfile().catch(() => null);
      if (updated) setProfile(updated);
    } catch (err) {
      if (prev) setWatchlistMap((m) => ({ ...m, [movieId]: prev }));
      pushToast(err instanceof ApiError ? err.detail : "Watchlist update failed.", "error");
    }
  };

  // Rich client-side insights derived from user's ratings
  const totalRuntimeMins = useMemo(
    () => ratings.reduce((sum, r) => sum + (r.movie.runtime_mins ?? 0), 0),
    [ratings]
  );

  const ratingHistogram = useMemo(() => {
    const buckets = [5, 4, 3, 2, 1].map((star) => ({ star, count: 0 }));
    ratings.forEach((r) => {
      const rounded = Math.max(1, Math.min(5, Math.round(r.rating)));
      const found = buckets.find((b) => b.star === rounded);
      if (found) found.count += 1;
    });
    const maxCount = Math.max(1, ...buckets.map((b) => b.count));
    return { buckets, maxCount };
  }, [ratings]);

  const topFavorites = useMemo(() => {
    return [...ratings]
      .filter((r) => r.rating >= 4)
      .sort((a, b) => {
        if (b.rating !== a.rating) return b.rating - a.rating;
        return (b.movie.tmdb_vote_avg ?? 0) - (a.movie.tmdb_vote_avg ?? 0);
      })
      .slice(0, 6);
  }, [ratings]);

  const favoriteDirectors = useMemo(() => {
    const pool = ratings.filter((r) => r.rating >= 4);
    const source = pool.length > 0 ? pool : ratings;
    const counts = new Map<string, number>();
    source.forEach((r) => {
      (r.movie.director ?? "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
        .forEach((d) => counts.set(d, (counts.get(d) ?? 0) + 1));
    });
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6);
  }, [ratings]);

  const eraBreakdown = useMemo(() => {
    const pool = ratings.filter((r) => r.rating >= 4);
    const source = pool.length > 0 ? pool : ratings;
    const counts = new Map<string, number>();
    source.forEach((r) => {
      const label = getDecadeLabel(r.movie.release_year);
      if (label) counts.set(label, (counts.get(label) ?? 0) + 1);
    });
    const sorted = Array.from(counts.entries()).sort((a, b) => b[1] - a[1]);
    return {
      topEra: sorted[0]?.[0] ?? "—",
      entries: sorted.slice(0, 5),
      maxCount: Math.max(1, sorted[0]?.[1] ?? 1),
    };
  }, [ratings]);

  const filteredRatings = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    let list = ratings;

    if (starFilter === "5") {
      list = list.filter((r) => r.rating >= 4.5);
    } else if (starFilter === "4") {
      list = list.filter((r) => r.rating >= 3.5 && r.rating < 4.5);
    } else if (starFilter === "3orLess") {
      list = list.filter((r) => r.rating < 3.5);
    }

    if (q) {
      list = list.filter((r) => {
        const m = r.movie;
        return (
          normalizeTitle(m.title).toLowerCase().includes(q) ||
          (m.director ?? "").toLowerCase().includes(q) ||
          m.genres.some((g) => g.toLowerCase().includes(q))
        );
      });
    }

    const sorted = [...list];
    if (sortBy === "recent") {
      sorted.sort(
        (a, b) =>
          new Date(b.updated_at || b.created_at).getTime() -
          new Date(a.updated_at || a.created_at).getTime()
      );
    } else if (sortBy === "highest") {
      sorted.sort((a, b) => b.rating - a.rating);
    } else if (sortBy === "lowest") {
      sorted.sort((a, b) => a.rating - b.rating);
    } else if (sortBy === "newest_film") {
      sorted.sort((a, b) => (b.movie.release_year ?? 0) - (a.movie.release_year ?? 0));
    } else if (sortBy === "title") {
      sorted.sort((a, b) =>
        normalizeTitle(a.movie.title).localeCompare(normalizeTitle(b.movie.title))
      );
    }
    return sorted;
  }, [ratings, searchQuery, starFilter, sortBy]);

  if (loading) {
    return (
      <div className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 pt-8 space-y-6">
        <div className="h-44 rounded-[22px] glass-dock animate-pulse" />
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          {[0, 1, 2, 3].map((i) => (
            <div key={i} className="h-36 rounded-[18px] bento-tile animate-pulse" />
          ))}
        </div>
        <div className="h-80 rounded-[20px] bento-tile animate-pulse" />
      </div>
    );
  }

  if (error || !profile) {
    return (
      <div className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 pt-10">
        <ApiErrorPanel message={error ?? "Profile unavailable."} onRetry={() => void load()} />
      </div>
    );
  }

  const tier = describePersonalizationTier(profile.total_ratings);
  const persona = buildTastePersona(profile);
  const critic = describeCriticStyle(profile.avg_rating, profile.rating_std, profile.total_ratings);
  const initials = (user?.username ?? "SV").slice(0, 2).toUpperCase();
  const memberSince = user?.created_at ? formatDateShort(user.created_at) : "";
  const maxGenreCount = Math.max(1, ...profile.top_genres.map((g) => g.count));
  const totalGenreMentions = Math.max(
    1,
    profile.top_genres.reduce((sum, g) => sum + g.count, 0)
  );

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
              animate={{ opacity: 0.18, scale: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.7 }}
              className="h-full w-full object-cover blur-[24px]"
            />
          )}
        </AnimatePresence>
        <div
          className="absolute inset-0"
          style={{
            background:
              "radial-gradient(45% 45% at 15% 10%, rgba(229,169,60,0.14), transparent 70%), radial-gradient(45% 45% at 85% 15%, rgba(91,168,130,0.1), transparent 70%)",
          }}
        />
        <div className="absolute inset-0 bg-gradient-to-b from-[#08090C]/60 via-[#08090C]/85 to-[#08090C]" />
      </div>

      <div className="relative z-10 max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 space-y-8">
        {/* 1. CINEMA IDENTITY HERO */}
        <section className="glass-dock rounded-[22px] p-6 sm:p-8 border-white/12 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-6">
            <div className="flex items-center gap-5 min-w-0">
              {/* Glowing Monogram Avatar */}
              <div className="h-16 w-16 sm:h-20 sm:w-20 rounded-full bg-gradient-to-br from-[#E5A93C]/30 via-[#E5A93C]/12 to-black/60 border border-[#E5A93C]/50 flex items-center justify-center shadow-[0_0_32px_-8px_rgba(229,169,60,0.55)] shrink-0">
                <span className="font-mono text-xl sm:text-2xl font-semibold text-[#E5A93C]">
                  {initials}
                </span>
              </div>

              <div className="min-w-0 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2.5">
                  <span className="inline-flex items-center gap-1.5 px-3 py-0.5 rounded-full bg-[#E5A93C]/16 border border-[#E5A93C]/40 text-xs font-medium text-[#E5A93C]">
                    <Sparkles className="h-3 w-3" strokeWidth={1.8} />
                    {persona}
                  </span>
                  {memberSince && (
                    <span className="text-xs text-[#636B78]">Member since {memberSince}</span>
                  )}
                </div>

                <h1 className="text-2xl sm:text-4xl font-semibold text-[#F4F2ED] tracking-tight truncate">
                  {user?.username}
                </h1>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2.5">
              <Link
                to="/onboarding"
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-full bg-[#E5A93C] text-[#08090C] text-xs font-semibold hover:bg-[#eab44f] transition-colors"
              >
                <SlidersHorizontal className="h-3.5 w-3.5" strokeWidth={2} />
                Tune taste seeds
              </Link>
              <Link
                to="/lab"
                className="inline-flex items-center gap-2 px-4 py-2.5 rounded-full bg-white/[0.06] border border-white/14 text-xs font-medium text-[#F4F2ED] hover:border-[#E5A93C]/50 hover:text-[#E5A93C] transition-colors"
              >
                <Sparkles className="h-3.5 w-3.5 text-[#E5A93C]" strokeWidth={1.8} />
                Open Discovery Studio
              </Link>
            </div>
          </div>

          {/* Plain-English Personalization Strength Bar */}
          <div className="pt-5 border-t border-white/10 grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
            <div className="lg:col-span-5 space-y-1">
              <div className="flex items-center gap-2">
                <span className="text-xs text-[#9CA3AF]">Personalization level</span>
                <span className="px-2.5 py-0.5 rounded-full bg-[#5BA882]/18 border border-[#5BA882]/40 text-[11px] font-semibold text-[#8EE0B5]">
                  {tier.label}
                </span>
              </div>
              <p className="text-xs sm:text-[13px] text-[#9CA3AF]">{tier.subtitle}</p>
            </div>

            <div className="lg:col-span-7 space-y-2.5">
              <div className="relative h-2.5 w-full rounded-full bg-black/50 p-0.5 border border-white/10 overflow-hidden">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${tier.progressPct}%` }}
                  transition={{ duration: 0.65, ease: [0.16, 1, 0.3, 1] }}
                  className="h-full rounded-full bg-gradient-to-r from-[#B4841E] via-[#E5A93C] to-[#5BA882]"
                />
                {[25, 50, 75].map((tick) => (
                  <span
                    key={tick}
                    aria-hidden="true"
                    className="pointer-events-none absolute top-0 bottom-0 w-px bg-black/65"
                    style={{ left: `${tick}%` }}
                  />
                ))}
              </div>
              <div className="grid grid-cols-5 text-[11px] font-mono gap-1">
                {TIER_STEPS.map((step, idx) => (
                  <div
                    key={step.label}
                    className={`flex flex-col ${
                      idx === 4
                        ? "items-end text-right"
                        : idx === 0
                        ? "items-start text-left"
                        : "items-center text-center"
                    } ${idx <= tier.stageIndex ? "text-[#F4F2ED]" : "text-[#636B78]"}`}
                  >
                    <span className="leading-tight">{step.label}</span>
                    <span
                      className={`text-[10px] tabular-nums ${
                        idx === tier.stageIndex ? "text-[#E5A93C]" : "text-[#636B78]"
                      }`}
                    >
                      {step.threshold}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        {/* 2. SIGNATURE BENTO INSIGHTS ROW */}
        <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          {/* Card 1: Films Rated & Loved */}
          <div className="bento-tile rounded-[18px] p-5 flex flex-col justify-between gap-4">
            <div className="flex items-center justify-between text-xs text-[#9CA3AF]">
              <span>Films rated</span>
              <Film className="h-4 w-4 text-[#E5A93C]" strokeWidth={1.7} />
            </div>
            <div>
              <p className="text-3xl font-semibold text-[#F4F2ED] tabular-nums">
                {profile.total_ratings}
              </p>
              <p className="text-xs text-[#9CA3AF] mt-1">
                <span className="text-[#8EE0B5] font-medium">{profile.positive_count} favorites</span>{" "}
                rated 4★ or higher
              </p>
            </div>
          </div>

          {/* Card 2: Critic Style + Mini 1-5★ Distribution */}
          <div className="bento-tile rounded-[18px] p-5 flex flex-col justify-between gap-3">
            <div className="flex items-center justify-between text-xs text-[#9CA3AF]">
              <span>Your scoring style</span>
              <span className="font-mono text-xs text-[#E5A93C] font-semibold">
                {profile.total_ratings > 0 ? `${profile.avg_rating.toFixed(1)}★ avg` : "—"}
              </span>
            </div>

            <div>
              <p className="text-xl font-semibold text-[#F4F2ED]">{critic.label}</p>
              <p className="text-xs text-[#9CA3AF] mt-0.5">{critic.note}</p>
            </div>

            {profile.total_ratings > 0 && (
              <div className="flex items-end gap-1.5 h-8 pt-1">
                {[1, 2, 3, 4, 5].map((star) => {
                  const entry = ratingHistogram.buckets.find((b) => b.star === star);
                  const count = entry?.count ?? 0;
                  const heightPct = Math.max(12, Math.round((count / ratingHistogram.maxCount) * 100));
                  return (
                    <div key={star} className="flex-1 flex flex-col items-center gap-1 h-full justify-end">
                      <div
                        title={`${star}★: ${count} ${count === 1 ? "film" : "films"}`}
                        className={`w-full rounded-t-[4px] transition-all ${
                          star >= 4 ? "bg-[#E5A93C]" : "bg-white/25"
                        }`}
                        style={{ height: `${heightPct}%` }}
                      />
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Card 3: Cinema Time Logged */}
          <div className="bento-tile rounded-[18px] p-5 flex flex-col justify-between gap-4">
            <div className="flex items-center justify-between text-xs text-[#9CA3AF]">
              <span>Cinema time logged</span>
              <Clock className="h-4 w-4 text-[#E5A93C]" strokeWidth={1.7} />
            </div>
            <div>
              <p className="text-3xl font-semibold text-[#F4F2ED] tabular-nums">
                {formatHours(totalRuntimeMins)}
              </p>
              <p className="text-xs text-[#9CA3AF] mt-1">
                Favorite era:{" "}
                <span className="text-[#F4F2ED] font-medium">{eraBreakdown.topEra}</span>
              </p>
            </div>
          </div>

          {/* Card 4: Watchlist Snapshot */}
          <Link
            to="/watchlist"
            className="group bento-tile rounded-[18px] p-5 flex flex-col justify-between gap-4 hover:border-[#E5A93C]/45 transition-colors"
          >
            <div className="flex items-center justify-between text-xs text-[#9CA3AF]">
              <span>Screening queue</span>
              <Bookmark className="h-4 w-4 text-[#E5A93C]" strokeWidth={1.7} />
            </div>
            <div>
              <p className="text-3xl font-semibold text-[#F4F2ED] group-hover:text-[#E5A93C] transition-colors tabular-nums">
                {profile.watchlist_count}
              </p>
              <p className="text-xs text-[#9CA3AF] mt-1">
                {profile.watchlist_count === 1 ? "Film saved" : "Films saved"} in your watchlist &rarr;
              </p>
            </div>
          </Link>
        </section>

        {/* 3. YOUR TOP FAVORITES SHOWCASE (4★–5★ POSTER STRIP) */}
        {topFavorites.length > 0 && (
          <section className="space-y-4">
            <div className="flex flex-wrap items-end justify-between gap-2">
              <div>
                <h2 className="text-lg sm:text-xl font-semibold text-[#F4F2ED] inline-flex items-center gap-2">
                  <Award className="h-5 w-5 text-[#E5A93C]" strokeWidth={1.7} />
                  Your all-time favorites
                </h2>
                <p className="text-xs sm:text-[13px] text-[#9CA3AF] mt-0.5">
                  The highest-rated films anchoring your Sieve recommendations — hold any poster to peek inside.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-4 sm:gap-5">
              {topFavorites.map((entry) => (
                <FavoritePosterTile
                  key={`fav-${entry.movie_id}`}
                  entry={entry}
                  watchlistStatus={watchlistMap[entry.movie_id] ?? null}
                  onHoverBackdrop={(url) => {
                    if (url) setAmbientBackdrop(url);
                  }}
                  onUpdateRating={(id, r) => void handleUpdateRating(id, r)}
                  onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                />
              ))}
            </div>
          </section>
        )}

        {/* 4. TWO-COLUMN TASTE DNA (LEFT) + INTERACTIVE RATED FILMS LIBRARY (RIGHT) */}
        <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* LEFT: TASTE DNA */}
          <aside className="lg:col-span-4 space-y-5">
            {/* Top Genres */}
            <div className="bento-tile rounded-[20px] p-6 space-y-4">
              <div>
                <h2 className="text-base font-semibold text-[#F4F2ED]">Favorite genres</h2>
                <p className="text-xs text-[#9CA3AF] mt-0.5">
                  Click any genre to explore more like it.
                </p>
              </div>

              {profile.top_genres.length === 0 ? (
                <p className="text-xs text-[#636B78]">
                  Rate a few films to paint your genre profile.
                </p>
              ) : (
                <div className="space-y-3">
                  {profile.top_genres.slice(0, 7).map((g) => {
                    const widthPct = Math.round((g.count / maxGenreCount) * 100);
                    const sharePct = Math.round((g.count / totalGenreMentions) * 100);
                    return (
                      <Link
                        key={g.genre}
                        to={`/explore?genre=${encodeURIComponent(g.genre)}`}
                        className="group block space-y-1.5"
                      >
                        <div className="flex items-center justify-between text-xs sm:text-[13px]">
                          <span className="text-[#F4F2ED] group-hover:text-[#E5A93C] transition-colors font-medium">
                            {g.genre}
                          </span>
                          <span className="font-mono text-xs tabular-nums text-[#9CA3AF]">
                            {g.count} {g.count === 1 ? "film" : "films"}{" "}
                            <span className="text-[#636B78]">({sharePct}%)</span>
                          </span>
                        </div>
                        <div className="h-2 rounded-full bg-black/45 border border-white/8 overflow-hidden">
                          <motion.div
                            initial={{ width: 0 }}
                            animate={{ width: `${widthPct}%` }}
                            transition={{ duration: 0.5, ease: [0.16, 1, 0.3, 1] }}
                            className="h-full rounded-full bg-gradient-to-r from-[#B4841E] to-[#E5A93C] group-hover:brightness-110 transition-all"
                          />
                        </div>
                      </Link>
                    );
                  })}
                </div>
              )}
            </div>

            {/* Favorite Directors */}
            {favoriteDirectors.length > 0 && (
              <div className="bento-tile rounded-[20px] p-6 space-y-3.5">
                <div className="flex items-center gap-2">
                  <Clapperboard className="h-4 w-4 text-[#E5A93C]" strokeWidth={1.7} />
                  <h2 className="text-base font-semibold text-[#F4F2ED]">Filmmakers you enjoy</h2>
                </div>
                <div className="flex flex-wrap gap-2">
                  {favoriteDirectors.map(([director, count]) => (
                    <Link
                      key={director}
                      to={`/explore?q=${encodeURIComponent(director)}`}
                      className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/[0.05] border border-white/10 text-xs text-[#F4F2ED] hover:border-[#E5A93C]/50 hover:text-[#E5A93C] transition-colors"
                    >
                      <span>{director}</span>
                      {count > 1 && (
                        <span className="font-mono text-[10px] text-[#E5A93C]">×{count}</span>
                      )}
                    </Link>
                  ))}
                </div>
              </div>
            )}

            {/* Era Footprint */}
            {eraBreakdown.entries.length > 0 && (
              <div className="bento-tile rounded-[20px] p-6 space-y-3.5">
                <h2 className="text-base font-semibold text-[#F4F2ED]">Decades you gravitate to</h2>
                <div className="space-y-2.5">
                  {eraBreakdown.entries.map(([eraLabel, count]) => (
                    <div key={eraLabel} className="flex items-center gap-3 text-xs">
                      <span className="font-mono text-[#9CA3AF] w-24 shrink-0">{eraLabel}</span>
                      <div className="flex-1 h-2 rounded-full bg-black/45 border border-white/8 overflow-hidden">
                        <div
                          className="h-full rounded-full bg-gradient-to-r from-[#5D87BE] to-[#A8C7EE]"
                          style={{
                            width: `${Math.round((count / eraBreakdown.maxCount) * 100)}%`,
                          }}
                        />
                      </div>
                      <span className="font-mono text-[#F4F2ED] tabular-nums w-6 text-right">
                        {count}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Plain-English Signal Trust Card */}
            <div className="bento-tile rounded-[20px] p-5 space-y-3 border-[#5BA882]/25 bg-[#5BA882]/[0.03]">
              <div className="flex items-start gap-3">
                <ShieldCheck className="h-5 w-5 text-[#8EE0B5] mt-0.5 shrink-0" strokeWidth={1.7} />
                <div className="space-y-1">
                  <p className="text-sm font-semibold text-[#F4F2ED]">
                    Only your stars shape your feed
                  </p>
                  <p className="text-xs text-[#9CA3AF] leading-relaxed">
                    Casual browsing, hovering, and peeking at films never skew your taste profile.
                    Only the movies you intentionally rate steer your recommendations.
                  </p>
                </div>
              </div>

              <div className="pl-8">
                <button
                  type="button"
                  onClick={() => setShowSignalDetail((v) => !v)}
                  className="text-[11px] font-medium text-[#8EE0B5] hover:underline cursor-pointer"
                >
                  {showSignalDetail ? "Hide activity counts" : "See under-the-hood counts"}
                </button>
                {showSignalDetail && (
                  <p className="mt-2 font-mono text-[11px] text-[#9CA3AF] bg-black/40 border border-white/8 rounded-[10px] px-3 py-2">
                    Explicit ratings: <span className="text-[#E5A93C]">{profile.total_ratings}</span>{" "}
                    · Isolated browsing events:{" "}
                    <span className="text-[#A8C7EE]">{profile.implicit_event_count}</span>
                  </p>
                )}
              </div>
            </div>
          </aside>

          {/* RIGHT: SEARCHABLE, EDITABLE RATED FILMS LIBRARY */}
          <section className="lg:col-span-8 bento-tile rounded-[22px] p-5 sm:p-6 space-y-5">
            <div className="flex flex-wrap items-end justify-between gap-3 pb-4 border-b border-white/10">
              <div>
                <h2 className="text-lg sm:text-xl font-semibold text-[#F4F2ED]">
                  Your rated films
                </h2>
                <p className="text-xs sm:text-[13px] text-[#9CA3AF] mt-0.5">
                  Adjust any star score right here — your Taste DNA and For You picks update immediately.
                </p>
              </div>
              <span className="font-mono text-xs tabular-nums px-3 py-1 rounded-full bg-white/[0.06] border border-white/10 text-[#9CA3AF]">
                {filteredRatings.length} of {ratings.length}
              </span>
            </div>

            {/* Filter & Sort Row */}
            {ratings.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-3">
                {/* Star Filter Pills */}
                <div className="inline-flex items-center p-1 rounded-full bg-black/45 border border-white/10">
                  {(
                    [
                      ["all", "All"],
                      ["5", "5★"],
                      ["4", "4★"],
                      ["3orLess", "≤ 3★"],
                    ] as [StarFilter, string][]
                  ).map(([key, label]) => {
                    const active = starFilter === key;
                    return (
                      <button
                        key={key}
                        type="button"
                        onClick={() => setStarFilter(key)}
                        className={`relative px-3 py-1 rounded-full text-xs transition-colors cursor-pointer ${
                          active ? "text-[#08090C] font-semibold" : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                        }`}
                      >
                        {active && (
                          <motion.span
                            layoutId="profile-star-filter"
                            transition={{ type: "spring", stiffness: 380, damping: 30 }}
                            className="absolute inset-0 rounded-full bg-[#E5A93C]"
                          />
                        )}
                        <span className="relative z-10">{label}</span>
                      </button>
                    );
                  })}
                </div>

                {/* Search + Sort */}
                <div className="flex flex-wrap items-center gap-2.5 flex-1 sm:flex-initial justify-end">
                  <div className="relative w-full sm:w-56">
                    <Search
                      className="h-3.5 w-3.5 text-[#E5A93C] absolute left-3.5 top-1/2 -translate-y-1/2"
                      strokeWidth={1.7}
                    />
                    <input
                      value={searchQuery}
                      onChange={(e) => setSearchQuery(e.target.value)}
                      placeholder="Filter rated films..."
                      className="w-full pl-9 pr-8 py-2 text-xs bg-black/45 border border-white/10 rounded-full text-[#F4F2ED] placeholder-[#636B78] focus:outline-none focus:border-[#E5A93C]/70"
                    />
                    {searchQuery && (
                      <button
                        type="button"
                        onClick={() => setSearchQuery("")}
                        aria-label="Clear filter"
                        className="absolute right-3 top-1/2 -translate-y-1/2 text-[#636B78] hover:text-[#F4F2ED] cursor-pointer"
                      >
                        <X className="h-3.5 w-3.5" strokeWidth={1.6} />
                      </button>
                    )}
                  </div>

                  <select
                    value={sortBy}
                    onChange={(e) => setSortBy(e.target.value as RatingSort)}
                    aria-label="Sort rated films"
                    className="px-3.5 py-2 text-xs bg-black/45 border border-white/10 rounded-full text-[#F4F2ED] focus:outline-none focus:border-[#E5A93C]/70 cursor-pointer"
                  >
                    <option value="recent">Recently rated</option>
                    <option value="highest">Highest rated</option>
                    <option value="lowest">Lowest rated</option>
                    <option value="newest_film">Newest release</option>
                    <option value="title">Title A–Z</option>
                  </select>
                </div>
              </div>
            )}

            {/* Empty States */}
            {ratings.length === 0 ? (
              <div className="rounded-[16px] bg-white/[0.02] border border-white/8 p-10 text-center space-y-3">
                <p className="text-base font-medium text-[#F4F2ED]">
                  You haven't rated any films yet
                </p>
                <p className="text-xs text-[#9CA3AF] max-w-md mx-auto">
                  Start with 5 quick picks in onboarding or browse Explore — every star immediately
                  sharpens your personal recommendations.
                </p>
                <div className="flex flex-wrap justify-center gap-2.5 pt-2">
                  <Link
                    to="/onboarding"
                    className="inline-flex items-center gap-1.5 px-5 py-2.5 rounded-full bg-[#E5A93C] text-[#08090C] text-xs font-semibold hover:bg-[#eab44f] transition-colors"
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" strokeWidth={2} />
                    Rate starter films
                  </Link>
                  <Link
                    to="/explore"
                    className="inline-flex items-center gap-1.5 px-4 py-2.5 rounded-full bg-white/[0.06] border border-white/12 text-xs text-[#F4F2ED] hover:border-[#E5A93C]/50 transition-colors"
                  >
                    <Compass className="h-3.5 w-3.5" strokeWidth={1.8} />
                    Explore cinema
                  </Link>
                </div>
              </div>
            ) : filteredRatings.length === 0 ? (
              <div className="rounded-[16px] bg-white/[0.02] border border-white/8 p-8 text-center space-y-2.5">
                <p className="text-sm text-[#F4F2ED]">No rated films match this filter.</p>
                <button
                  type="button"
                  onClick={() => {
                    setSearchQuery("");
                    setStarFilter("all");
                  }}
                  className="px-4 py-1.5 rounded-full bg-[#E5A93C] text-[#08090C] text-xs font-semibold cursor-pointer"
                >
                  Show all ratings
                </button>
              </div>
            ) : (
              <div className="space-y-2.5 max-h-[680px] overflow-y-auto pr-1 no-scrollbar">
                <AnimatePresence mode="popLayout">
                  {filteredRatings.map((entry) => (
                    <RatedFilmRow
                      key={entry.movie_id}
                      entry={entry}
                      watchlistStatus={watchlistMap[entry.movie_id] ?? null}
                      onHoverBackdrop={(url) => {
                        if (url) setAmbientBackdrop(url);
                      }}
                      onUpdateRating={(id, val) => void handleUpdateRating(id, val)}
                      onDeleteRating={(id) => void handleDeleteRating(id)}
                      onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                    />
                  ))}
                </AnimatePresence>
              </div>
            )}
          </section>
        </section>
      </div>
    </div>
  );
};
