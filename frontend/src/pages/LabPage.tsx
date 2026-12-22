import React, { useCallback, useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowDown,
  ArrowLeftRight,
  ArrowRight,
  ArrowUp,
  Cpu,
  LayoutList,
  RefreshCw,
  Sliders,
  Sparkles,
  Zap,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { api, ApiError } from "../api/client";
import { ApiErrorPanel } from "../components/ApiErrorPanel";
import { PosterPlate } from "../components/PosterPlate";
import { DwellChargeBar } from "../components/DwellChargeBar";
import { useQuickPeekDwell } from "../hooks/useQuickPeekDwell";
import { useToast } from "../context/ToastContext";
import type {
  RecommendationMode,
  RecommendationsResponse,
  RecommendedMoviePublic,
} from "../types/api";
import { normalizeTitle } from "../utils/format";

interface ModeOption {
  id: RecommendationMode;
  label: string;
  summary: string;
}

const MODE_OPTIONS: ModeOption[] = [
  {
    id: "auto",
    label: "Smart Blend",
    summary: "Automatically balances similar viewers with story themes as you rate more films.",
  },
  {
    id: "inductive_a5",
    label: "Taste & Vibe",
    summary: "Blends viewers who share your ratings with genres, directors, and film atmosphere.",
  },
  {
    id: "transductive_e06b",
    label: "Crowd Match",
    summary: "Leans heavily on patterns from moviegoers with matching watch histories.",
  },
];

interface VarietyPreset {
  label: string;
  level: number; // 0 = pure relevance (lambda 1.00), 100 = wildcard (lambda 0.45)
  hint: string;
}

const VARIETY_PRESETS: VarietyPreset[] = [
  { label: "Focused", level: 0, hint: "Closest matches to your exact taste" },
  { label: "Balanced", level: 45, hint: "Everyday mix of favorites and fresh picks" },
  { label: "Fresh Mix", level: 75, hint: "Breaks up repeat franchises & widens genres" },
  { label: "Wildcard", level: 100, hint: "Maximum variety across eras and moods" },
];

const EVOLUTION_STAGES = [
  {
    step: "01",
    name: "Most Popular",
    plainSummary: "Shows what everyone else watches — safe crowd-pleasers, zero personalization.",
    accuracyPct: 58,
    varietyPct: 12,
    speedLabel: "Instant",
    techModel: "E01a Popularity (Count)",
    techSplit: "ML-1M Locked Test",
    ndcg: "0.0569",
    recall: "0.0469",
    extra: "Cov 4.01% · ARP 2,290",
  },
  {
    step: "02",
    name: "Shared Taste",
    plainSummary: "Learns which films pair together based on millions of audience ratings.",
    accuracyPct: 78,
    varietyPct: 48,
    speedLabel: "0.1 ms",
    techModel: "E04b BPR-MF (d=64)",
    techSplit: "ML-1M Locked Test",
    ndcg: "0.0757",
    recall: "0.0664",
    extra: "Cov 24.16% · 0.11 ms",
  },
  {
    step: "03",
    name: "Deep Match + Variety",
    plainSummary: "Combines neural matching with smart re-ordering so feeds never feel repetitive.",
    accuracyPct: 86,
    varietyPct: 84,
    speedLabel: "< 1 ms",
    techModel: "A5 Full Sieve (E07c + MMR 0.75)",
    techSplit: "ML-1M Locked Test",
    ndcg: "0.0759",
    recall: "0.0764",
    extra: "ILD +12.0% · Cov 44.0%",
  },
  {
    step: "04",
    name: "Sieve Live Engine",
    plainSummary: "Understands stories, directors, and brand-new 2024–2026 releases on day one.",
    accuracyPct: 96,
    varietyPct: 95,
    speedLabel: "~5 ms",
    active: true,
    techModel: "E06c Inductive Two-Tower + BGE-Small",
    techSplit: "ML-32M Dual HNSW",
    ndcg: "0.0842",
    recall: "0.0971",
    extra: "98,758-item Unified Index",
  },
];


function levelToLambda(level: number): number {
  const clamped = Math.max(0, Math.min(100, level));
  return Number((1.0 - (clamped / 100) * 0.55).toFixed(2));
}

function describeBalance(crowdPct: number): string {
  if (crowdPct >= 68) return "Leaning toward viewers with similar watch histories.";
  if (crowdPct <= 35) return "Leaning toward story themes, directors, and film atmosphere.";
  return "Balanced between similar viewers and story vibe.";
}

function describeEngineRoute(strategy: string | undefined): { label: string; detail: string } {
  if (!strategy) {
    return { label: "Warming up", detail: "Connecting to live discovery engine" };
  }
  if (strategy.includes("cold_start")) {
    return {
      label: "Starter Mode",
      detail: "Rate a few more films to unlock deeper personalization",
    };
  }
  if (strategy.includes("transductive")) {
    return {
      label: "Crowd Match Engine",
      detail: "Scanning 98,758 films by audience taste clusters",
    };
  }
  return {
    label: "Live Hybrid Engine",
    detail: "Scanning 98,758 films across ratings, plots & new releases",
  };
}

function humanizeMatchTag(item: RecommendedMoviePublic): { label: string; tone: "amber" | "blue" } {
  const b = (item.badge || "").toLowerCase();
  if (
    b.includes("semantic") ||
    b.includes("content") ||
    b.includes("cold") ||
    item.content_score > item.cf_score
  ) {
    return { label: "Story & vibe", tone: "blue" };
  }
  return { label: "Similar viewers", tone: "amber" };
}

function formatMatchPct(score: number): number {
  if (score <= 0) return 55;
  return Math.max(55, Math.min(99, Math.round(score * 100)));
}

interface LivingMovieRowProps {
  item: RecommendedMoviePublic;
  mode: "living" | "baseline" | "after";
  showShiftBadge: boolean;
  rankDelta?: number | null; // null => brand-new entry vs Focused baseline
  userRating: number | null;
  watchlistStatus: "planned" | "watched" | null;
  onHoverMovie: (item: RecommendedMoviePublic) => void;
  onRate: (movieId: number, rating: number) => void;
  onToggleWatchlist: (movieId: number) => void;
}

const LivingMovieRow: React.FC<LivingMovieRowProps> = ({
  item,
  mode,
  showShiftBadge,
  rankDelta,
  userRating,
  watchlistStatus,
  onHoverMovie,
  onRate,
  onToggleWatchlist,
}) => {
  const m = item.movie;
  const cleanTitle = normalizeTitle(m.title);
  const tag = humanizeMatchTag(item);
  const matchPct = formatMatchPct(item.score);
  const isNewEntry = showShiftBadge && rankDelta === null;
  const isBoosted = showShiftBadge && typeof rankDelta === "number" && rankDelta > 0;

  const dwell = useQuickPeekDwell({
    movie: m,
    userRating,
    watchlistStatus,
    reason: item.reason,
    onRate,
    onToggleWatchlist,
    onEnter: () => onHoverMovie(item),
  });

  return (
    <motion.div
      layout="position"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, scale: 0.97 }}
      transition={{
        layout: { type: "spring", stiffness: 360, damping: 32 },
        opacity: { duration: 0.2 },
      }}
      onMouseEnter={dwell.startDwell}
      onMouseLeave={dwell.cancelDwell}
      className={`group relative overflow-hidden rounded-[15px] px-4 py-3 flex items-center gap-4 border transition-colors duration-200 ${
        isNewEntry
          ? "bg-[#5BA882]/[0.08] border-[#5BA882]/40 hover:border-[#5BA882]/70"
          : isBoosted
          ? "bg-[#E5A93C]/[0.05] border-[#E5A93C]/22 hover:border-[#E5A93C]/50"
          : "bg-white/[0.025] border-white/[0.08] hover:bg-white/[0.05] hover:border-white/20"
      }`}
    >
      {/* Rank Numeral */}
      <span
        className={`font-mono text-sm font-semibold tabular-nums w-6 text-center shrink-0 ${
          mode === "baseline"
            ? "text-[#636B78]"
            : isNewEntry
            ? "text-[#8EE0B5]"
            : "text-[#E5A93C]"
        }`}
      >
        {String(item.rank).padStart(2, "0")}
      </span>

      {/* Mini Poster */}
      <Link
        to={`/movies/${m.id}`}
        onClick={() => {
          dwell.closePeek();
        }}
        className="w-11 sm:w-12 shrink-0 rounded-[7px] overflow-hidden border border-white/12 shadow-md group-hover:border-[#E5A93C]/55 transition-colors"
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

      {/* Film Copy */}
      <div className="flex-1 min-w-0 space-y-1">
        <div className="flex items-baseline gap-2 min-w-0">
          <Link
            to={`/movies/${m.id}`}
            onClick={() => {
              dwell.closePeek();
            }}
            className="text-[15px] sm:text-base font-semibold text-[#F4F2ED] group-hover:text-[#E5A93C] transition-colors truncate"
          >
            {cleanTitle}
          </Link>
          {m.release_year && (
            <span className="font-mono text-xs text-[#636B78] tabular-nums shrink-0">
              {m.release_year}
            </span>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs text-[#9CA3AF]">
          <span
            className={`inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium border ${
              tag.tone === "amber"
                ? "bg-[#E5A93C]/12 border-[#E5A93C]/30 text-[#F2C36B]"
                : "bg-[#7BA4D9]/12 border-[#7BA4D9]/30 text-[#A8C7EE]"
            }`}
          >
            {tag.label}
          </span>
          <span className="truncate">
            {m.genres.slice(0, 2).join(" · ") || "Cinema"}
            {m.director && mode === "living" ? ` · Dir. ${m.director.split(",")[0]}` : ""}
          </span>
        </div>
      </div>

      {/* Right Readout: Shift Pill (when variety moved it) + Match % */}
      <div className="flex items-center gap-3 shrink-0">
        {showShiftBadge && (
          <div>
            {rankDelta === null ? (
              <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-[#5BA882]/20 border border-[#5BA882]/45 text-xs font-semibold text-[#8EE0B5]">
                <Sparkles className="h-3 w-3" strokeWidth={2} />
                New surprise
              </span>
            ) : typeof rankDelta === "number" && rankDelta > 0 ? (
              <span className="inline-flex items-center gap-0.5 px-2.5 py-1 rounded-full bg-[#E5A93C]/16 border border-[#E5A93C]/40 font-mono text-xs font-semibold text-[#E5A93C]">
                <ArrowUp className="h-3.5 w-3.5" strokeWidth={2.2} />
                +{rankDelta}
              </span>
            ) : typeof rankDelta === "number" && rankDelta < 0 ? (
              <span className="inline-flex items-center gap-0.5 px-2 py-1 rounded-full bg-white/[0.05] border border-white/10 font-mono text-xs text-[#9CA3AF]">
                <ArrowDown className="h-3 w-3" strokeWidth={2} />
                {rankDelta}
              </span>
            ) : null}
          </div>
        )}

        <div className="text-right min-w-[44px]">
          <span className="font-mono text-sm font-semibold tabular-nums text-[#F4F2ED] block leading-none">
            {matchPct}%
          </span>
          <span className="text-[10px] text-[#636B78]">match</span>
        </div>
      </div>

      <DwellChargeBar
        isCharging={dwell.isCharging}
        isActive={dwell.isPeekActive}
        durationMs={dwell.chargeDurationMs}
      />
    </motion.div>
  );
};

export const LabPage: React.FC = () => {
  const { pushToast } = useToast();

  const [mode, setMode] = useState<RecommendationMode>("auto");
  const [varietyLevel, setVarietyLevel] = useState(75); // Starts at "Fresh Mix" so users see live variety immediately
  const [compareOpen, setCompareOpen] = useState(false);
  const [showResearchMetrics, setShowResearchMetrics] = useState(false);

  const [baseline, setBaseline] = useState<RecommendationsResponse | null>(null);
  const [tuned, setTuned] = useState<RecommendationsResponse | null>(null);
  const [ratingsMap, setRatingsMap] = useState<Record<number, number>>({});
  const [watchlistMap, setWatchlistMap] = useState<Record<number, "planned" | "watched">>({});
  const [ambientBackdrop, setAmbientBackdrop] = useState<string | null>(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const varietyLambda = useMemo(() => levelToLambda(varietyLevel), [varietyLevel]);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [rats, wl] = await Promise.all([
          api.myRatings().catch(() => []),
          api.myWatchlist().catch(() => []),
        ]);
        if (!active) return;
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
    })();
    return () => {
      active = false;
    };
  }, []);

  const runLiveTune = useCallback(
    async (lam: number, activeMode: RecommendationMode) => {
      setLoading(true);
      setError(null);
      try {
        if (lam >= 0.99) {
          const pureRes = await api.recommendations({
            k: 10,
            mmr_lambda: 1.0,
            exclude_watchlist: true,
            mode: activeMode,
          });
          setBaseline(pureRes);
          setTuned(pureRes);
          const bg =
            pureRes.items.find((i) => Boolean(i.movie.backdrop_url))?.movie.backdrop_url ?? null;
          if (bg) setAmbientBackdrop((prev) => prev ?? bg);
        } else {
          const [baseRes, tunedRes] = await Promise.all([
            api.recommendations({
              k: 10,
              mmr_lambda: 1.0,
              exclude_watchlist: true,
              mode: activeMode,
            }),
            api.recommendations({
              k: 10,
              mmr_lambda: lam,
              exclude_watchlist: true,
              mode: activeMode,
            }),
          ]);
          setBaseline(baseRes);
          setTuned(tunedRes);
          const bg =
            tunedRes.items.find((i) => Boolean(i.movie.backdrop_url))?.movie.backdrop_url ??
            baseRes.items.find((i) => Boolean(i.movie.backdrop_url))?.movie.backdrop_url ??
            null;
          if (bg) setAmbientBackdrop((prev) => prev ?? bg);
        }
      } catch (err) {
        setError(
          err instanceof ApiError
            ? err.detail
            : "Could not reach the discovery engine right now."
        );
      } finally {
        setLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    const t = window.setTimeout(() => void runLiveTune(varietyLambda, mode), 130);
    return () => window.clearTimeout(t);
  }, [varietyLambda, mode, runLiveTune]);

  const handleRate = async (movieId: number, rating: number) => {
    const prev = ratingsMap[movieId];
    setRatingsMap((m) => ({ ...m, [movieId]: rating }));
    try {
      await api.upsertRating(movieId, rating);
      pushToast(`Rated ${rating.toFixed(0)}★ — updating live picks`, "success");
      void runLiveTune(varietyLambda, mode);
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
    } catch (err) {
      if (prev) setWatchlistMap((m) => ({ ...m, [movieId]: prev }));
      pushToast(err instanceof ApiError ? err.detail : "Watchlist update failed.", "error");
    }
  };

  // Derived plain-English state
  const baselineRankMap = useMemo(() => {
    const map = new Map<number, number>();
    baseline?.items.forEach((it) => map.set(it.movie.id, it.rank));
    return map;
  }, [baseline]);

  const countGenres = (res: RecommendationsResponse | null) => {
    const s = new Set<string>();
    res?.items.forEach((it) => it.movie.genres.forEach((g) => s.add(g)));
    return s.size;
  };

  const baselineGenres = countGenres(baseline);
  const tunedGenres = countGenres(tuned);

  const newlySurfaced = useMemo(() => {
    if (!tuned || !baseline || varietyLevel === 0) return [];
    return tuned.items.filter((it) => !baselineRankMap.has(it.movie.id));
  }, [tuned, baseline, baselineRankMap, varietyLevel]);

  const movedCount = useMemo(() => {
    if (!tuned || !baseline || varietyLevel === 0) return 0;
    return tuned.items.filter((it) => {
      const prev = baselineRankMap.get(it.movie.id);
      return prev !== undefined && prev !== it.rank;
    }).length;
  }, [tuned, baseline, baselineRankMap, varietyLevel]);

  const crowdPct = Math.round((tuned?.alpha_u ?? 0.5) * 100);
  const vibePct = Math.max(0, 100 - crowdPct);
  const routeInfo = describeEngineRoute(tuned?.strategy);
  const latencyLabel = tuned ? `${Math.max(1, Math.round(tuned.engine_latency_ms))} ms` : "—";

  const activePreset =
    VARIETY_PRESETS.reduce((best, p) =>
      Math.abs(p.level - varietyLevel) < Math.abs(best.level - varietyLevel) ? p : best
    ) ?? VARIETY_PRESETS[2];
  const activeModeInfo = MODE_OPTIONS.find((m) => m.id === mode) ?? MODE_OPTIONS[0];
  const isPureFocused = varietyLevel === 0;

  // Dynamic plain-English explanation of what the dial just did
  const liveChangeSummary = useMemo(() => {
    if (isPureFocused) {
      return "Showing your purest, closest matches. Slide toward Fresh Mix or Wildcard to break up repeat franchises.";
    }
    if (newlySurfaced.length > 0) {
      const names = newlySurfaced
        .slice(0, 2)
        .map((it) => normalizeTitle(it.movie.title))
        .join(" & ");
      const extra = newlySurfaced.length > 2 ? ` (+${newlySurfaced.length - 2} more)` : "";
      return `At ${activePreset.label}, Sieve surfaced ${names}${extra} and reshuffled ${movedCount} ${
        movedCount === 1 ? "spot" : "spots"
      } to keep your queue fresh.`;
    }
    if (movedCount > 0) {
      return `At ${activePreset.label}, Sieve re-ordered ${movedCount} ${
        movedCount === 1 ? "film" : "films"
      } to space out similar titles. Try Wildcard to pull in brand-new picks.`;
    }
    return "Your top picks already span diverse genres — slide toward Wildcard for bolder surprises.";
  }, [isPureFocused, newlySurfaced, movedCount, activePreset.label]);

  // Shared Control Panel content (used in Left Sticky Cockpit OR Compact Top Bar in Compare mode)
  const renderControls = (compact = false) => (
    <div className={compact ? "grid grid-cols-1 lg:grid-cols-12 gap-5" : "space-y-6"}>
      {/* Discovery Style */}
      <div className={compact ? "lg:col-span-5 space-y-2.5" : "space-y-3"}>
        <div className="flex items-center justify-between">
          <span className="inline-flex items-center gap-2 text-xs font-medium text-[#9CA3AF]">
            <Cpu className="h-3.5 w-3.5 text-[#E5A93C]" strokeWidth={1.7} />
            Discovery style
          </span>
          <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-[#8EE0B5]">
            <Zap className="h-3 w-3" strokeWidth={2} />
            {latencyLabel}
          </span>
        </div>

        <div className="inline-flex flex-wrap items-center p-1 rounded-full bg-black/45 border border-white/10">
          {MODE_OPTIONS.map((opt) => {
            const active = mode === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => setMode(opt.id)}
                className={`relative px-3.5 py-1.5 rounded-full text-xs transition-colors cursor-pointer ${
                  active ? "text-[#08090C] font-semibold" : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                }`}
              >
                {active && (
                  <motion.span
                    layoutId="lab-mode-pill"
                    transition={{ type: "spring", stiffness: 360, damping: 28 }}
                    className="absolute inset-0 rounded-full bg-[#E5A93C]"
                  />
                )}
                <span className="relative z-10">{opt.label}</span>
              </button>
            );
          })}
        </div>

        <p className="text-xs text-[#9CA3AF] leading-relaxed">{activeModeInfo.summary}</p>
      </div>

      {/* Variety Dial */}
      <div
        className={
          compact
            ? "lg:col-span-7 space-y-2.5"
            : "space-y-3 pt-5 border-t border-white/10"
        }
      >
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-2 text-xs font-medium text-[#9CA3AF]">
            <Sliders className="h-3.5 w-3.5 text-[#E5A93C]" strokeWidth={1.7} />
            Variety dial
          </span>
          <span className="text-xs font-semibold text-[#E5A93C]">{activePreset.label}</span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {VARIETY_PRESETS.map((preset) => {
            const isCurrent = Math.abs(varietyLevel - preset.level) <= 12;
            return (
              <button
                key={preset.label}
                type="button"
                onClick={() => setVarietyLevel(preset.level)}
                className={`px-3 py-1.5 rounded-full text-xs border transition-all cursor-pointer ${
                  isCurrent
                    ? "bg-[#E5A93C]/18 border-[#E5A93C]/55 text-[#F4F2ED] font-semibold"
                    : "bg-white/[0.04] border-white/10 text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25"
                }`}
              >
                {preset.label}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3 pt-1">
          <span className="text-[11px] text-[#636B78] shrink-0">Familiar</span>
          <input
            type="range"
            aria-label="Variety level"
            min={0}
            max={100}
            step={5}
            value={varietyLevel}
            onChange={(e) => setVarietyLevel(parseInt(e.target.value, 10))}
            className="sieve-slider flex-1"
          />
          <span className="text-[11px] text-[#E5A93C] shrink-0">Surprises</span>
        </div>
      </div>
    </div>
  );

  return (
    <div className="relative -mt-20 pt-24 pb-16">
      {/* FUTURISTIC AMBIENT HORIZON WASH */}
      <div className="pointer-events-none fixed inset-x-0 top-0 h-[580px] z-0 overflow-hidden">
        <AnimatePresence mode="wait">
          {ambientBackdrop && (
            <motion.img
              key={ambientBackdrop}
              src={ambientBackdrop}
              alt=""
              initial={{ opacity: 0, scale: 1.05 }}
              animate={{ opacity: 0.16, scale: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.7 }}
              className="h-full w-full object-cover blur-[26px]"
            />
          )}
        </AnimatePresence>
        <div
          className="absolute inset-0"
          style={{
            background:
              "radial-gradient(50% 45% at 18% 12%, rgba(229,169,60,0.14), transparent 70%), radial-gradient(45% 45% at 84% 14%, rgba(123,164,217,0.14), transparent 70%)",
          }}
        />
        <div className="absolute inset-0 bg-gradient-to-b from-[#08090C]/55 via-[#08090C]/85 to-[#08090C]" />
      </div>

      <div className="relative z-10 max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 space-y-8">
        {/* 1. CLEAN STUDIO HEADER */}
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div className="space-y-1.5">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#E5A93C]/14 border border-[#E5A93C]/35 text-xs font-medium text-[#E5A93C]">
              <Sparkles className="h-3.5 w-3.5" strokeWidth={1.8} />
              Discovery Studio
            </div>
            <h1 className="text-3xl sm:text-4xl font-semibold text-[#F4F2ED] tracking-tight">
              Tune how Sieve picks movies for you
            </h1>
            <p className="text-sm text-[#9CA3AF]">
              Adjust the dial and watch your Top 10 adapt in real time — hold on any film to pop it into focus.
            </p>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={() => setCompareOpen((v) => !v)}
              className={`inline-flex items-center gap-2 px-4 py-2.5 rounded-full text-xs font-medium border transition-colors cursor-pointer ${
                compareOpen
                  ? "bg-[#E5A93C] border-[#E5A93C] text-[#08090C] font-semibold"
                  : "bg-white/[0.05] border-white/14 text-[#F4F2ED] hover:border-[#E5A93C]/50 hover:text-[#E5A93C]"
              }`}
            >
              {compareOpen ? (
                <>
                  <LayoutList className="h-3.5 w-3.5" strokeWidth={1.9} />
                  Back to single live list
                </>
              ) : (
                <>
                  <ArrowLeftRight className="h-3.5 w-3.5" strokeWidth={1.8} />
                  Compare before &amp; after
                </>
              )}
            </button>

            <button
              type="button"
              onClick={() => void runLiveTune(varietyLambda, mode)}
              disabled={loading}
              aria-label="Refresh live picks"
              title="Refresh live picks"
              className="p-2.5 rounded-full bg-white/[0.05] border border-white/14 text-[#9CA3AF] hover:text-[#E5A93C] hover:border-[#E5A93C]/50 transition-colors cursor-pointer"
            >
              <RefreshCw
                className={`h-4 w-4 ${loading ? "animate-spin text-[#E5A93C]" : ""}`}
                strokeWidth={1.8}
              />
            </button>
          </div>
        </div>

        {error && (
          <ApiErrorPanel
            message={error}
            onRetry={() => void runLiveTune(varietyLambda, mode)}
          />
        )}

        {/* 2A. DEFAULT VIEW: STICKY COCKPIT (LEFT) + ONE LIVING MORPHING LIST (RIGHT) */}
        {!error && !compareOpen && (
          <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            {/* LEFT STICKY COCKPIT (4 cols) */}
            <aside className="lg:col-span-4 lg:sticky lg:top-24 space-y-4">
              {/* Interactive Controls */}
              <div className="glass-dock rounded-[20px] p-6 border-white/12">
                {renderControls(false)}
              </div>

              {/* Live "What Changed" Plain-English Callout */}
              <div className="bento-tile rounded-[18px] p-5 space-y-3 border-[#E5A93C]/25">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[#E5A93C]">What just changed</span>
                  <span className="font-mono text-xs text-[#9CA3AF]">
                    {tunedGenres} {tunedGenres === 1 ? "genre" : "genres"}
                  </span>
                </div>
                <p className="text-[13px] text-[#F4F2ED]/88 leading-relaxed">
                  {liveChangeSummary}
                </p>
                {isPureFocused && (
                  <button
                    type="button"
                    onClick={() => setVarietyLevel(75)}
                    className="inline-flex items-center gap-1.5 text-xs font-semibold text-[#E5A93C] hover:underline cursor-pointer"
                  >
                    Try Fresh Mix
                    <ArrowRight className="h-3.5 w-3.5" strokeWidth={2} />
                  </button>
                )}
              </div>

              {/* Dual-Beam Taste Blend HUD */}
              <div className="bento-tile rounded-[18px] p-5 space-y-3.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-sm font-semibold text-[#F4F2ED]">
                    How Sieve reads your taste
                  </span>
                  <span className="inline-flex items-center gap-1.5 text-[11px] text-[#8EE0B5]">
                    <span className="h-2 w-2 rounded-full bg-[#5BA882] shadow-[0_0_8px_#5BA882]" />
                    {routeInfo.label}
                  </span>
                </div>

                <div className="flex items-end justify-between gap-4">
                  <div>
                    <p className="text-2xl font-semibold tabular-nums text-[#E5A93C]">
                      {crowdPct}%
                    </p>
                    <p className="text-xs text-[#9CA3AF]">People like you</p>
                  </div>
                  <div className="text-right">
                    <p className="text-2xl font-semibold tabular-nums text-[#A8C7EE]">
                      {vibePct}%
                    </p>
                    <p className="text-xs text-[#9CA3AF]">Story &amp; vibe</p>
                  </div>
                </div>

                <div className="h-2.5 w-full rounded-full bg-black/50 p-0.5 border border-white/10 overflow-hidden flex gap-1">
                  <motion.div
                    animate={{ width: `${crowdPct}%` }}
                    transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
                    className="h-full rounded-full bg-gradient-to-r from-[#B4841E] to-[#F2C36B]"
                  />
                  <motion.div
                    animate={{ width: `${vibePct}%` }}
                    transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
                    className="h-full rounded-full bg-gradient-to-r from-[#5D87BE] to-[#A8C7EE]"
                  />
                </div>

                <p className="text-xs text-[#9CA3AF]">{describeBalance(crowdPct)}</p>
              </div>
            </aside>

            {/* RIGHT LIVING TOP 10 LIST (8 cols) */}
            <div className="lg:col-span-8 bento-tile rounded-[22px] p-5 sm:p-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-3.5 border-b border-white/10">
                <div>
                  <h2 className="text-lg sm:text-xl font-semibold text-[#F4F2ED]">
                    Your live Top 10{" "}
                    <span className="text-[#E5A93C] font-medium">· {activePreset.label}</span>
                  </h2>
                  <p className="text-xs sm:text-[13px] text-[#9CA3AF] mt-0.5">
                    {activePreset.hint}
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  {newlySurfaced.length > 0 && (
                    <span className="px-3 py-1 rounded-full bg-[#5BA882]/16 border border-[#5BA882]/40 text-xs font-medium text-[#8EE0B5]">
                      +{newlySurfaced.length} new {newlySurfaced.length === 1 ? "surprise" : "surprises"}
                    </span>
                  )}
                  <span className="px-3 py-1 rounded-full bg-white/[0.06] border border-white/10 text-xs text-[#9CA3AF]">
                    {tunedGenres} genres
                  </span>
                </div>
              </div>

              {loading && !tuned ? (
                <div className="space-y-3">
                  {Array.from({ length: 7 }).map((_, i) => (
                    <div key={i} className="h-20 rounded-[15px] bg-white/[0.03] animate-pulse" />
                  ))}
                </div>
              ) : (
                <div className={`space-y-2.5 transition-opacity duration-150 ${loading ? "opacity-70" : "opacity-100"}`}>
                  <AnimatePresence mode="popLayout">
                    {(tuned?.items ?? []).map((item) => {
                      const prevRank = baselineRankMap.get(item.movie.id);
                      const delta = prevRank !== undefined ? prevRank - item.rank : null;
                      return (
                        <LivingMovieRow
                          key={item.movie.id}
                          item={item}
                          mode="living"
                          showShiftBadge={!isPureFocused}
                          rankDelta={delta}
                          userRating={ratingsMap[item.movie.id] ?? null}
                          watchlistStatus={watchlistMap[item.movie.id] ?? null}
                          onHoverMovie={(hovered) => {
                            if (hovered.movie.backdrop_url) {
                              setAmbientBackdrop(hovered.movie.backdrop_url);
                            }
                          }}
                          onRate={(id, r) => void handleRate(id, r)}
                          onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                        />
                      );
                    })}
                  </AnimatePresence>
                </div>
              )}
            </div>
          </section>
        )}

        {/* 2B. ON-DEMAND "COMPARE BEFORE & AFTER" VIEW */}
        {!error && compareOpen && (
          <div className="space-y-5">
            {/* Compact Top Control Bar */}
            <div className="glass-dock rounded-[20px] p-5 sm:p-6 border-white/12 space-y-4">
              {renderControls(true)}
              <div className="pt-3 border-t border-white/10 flex flex-wrap items-center justify-between gap-3 text-xs sm:text-[13px]">
                <p className="text-[#F4F2ED]/88">{liveChangeSummary}</p>
                {isPureFocused && (
                  <button
                    type="button"
                    onClick={() => setVarietyLevel(75)}
                    className="inline-flex items-center gap-1.5 font-semibold text-[#E5A93C] hover:underline cursor-pointer shrink-0"
                  >
                    Switch right side to Fresh Mix
                    <ArrowRight className="h-3.5 w-3.5" strokeWidth={2} />
                  </button>
                )}
              </div>
            </div>

            <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
              {/* Column 1: Before (Without Variety) */}
              <div className="bento-tile rounded-[20px] p-5 sm:p-6 space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-white/10">
                  <div>
                    <span className="font-mono text-[11px] uppercase tracking-wider text-[#636B78]">
                      Step 1 · Before
                    </span>
                    <h2 className="text-lg font-semibold text-[#F4F2ED]">
                      Without variety (closest matches)
                    </h2>
                  </div>
                  <span className="px-3 py-1 rounded-full bg-white/[0.06] border border-white/10 text-xs text-[#9CA3AF]">
                    {baselineGenres} genres
                  </span>
                </div>

                <div className="space-y-2.5">
                  {(baseline?.items ?? []).map((item) => (
                    <LivingMovieRow
                      key={`base-${item.movie.id}`}
                      item={item}
                      mode="baseline"
                      showShiftBadge={false}
                      userRating={ratingsMap[item.movie.id] ?? null}
                      watchlistStatus={watchlistMap[item.movie.id] ?? null}
                      onHoverMovie={(hovered) => {
                        if (hovered.movie.backdrop_url) {
                          setAmbientBackdrop(hovered.movie.backdrop_url);
                        }
                      }}
                      onRate={(id, r) => void handleRate(id, r)}
                      onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                    />
                  ))}
                </div>
              </div>

              {/* Column 2: After (With Your Variety Dial) */}
              <div className="bento-tile rounded-[20px] p-5 sm:p-6 space-y-4 border-[#E5A93C]/28">
                <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-white/10">
                  <div>
                    <span className="font-mono text-[11px] uppercase tracking-wider text-[#E5A93C]">
                      Step 2 · After
                    </span>
                    <h2 className="text-lg font-semibold text-[#F4F2ED]">
                      With your dial · <span className="text-[#E5A93C]">{activePreset.label}</span>
                    </h2>
                  </div>
                  <span className="px-3 py-1 rounded-full bg-[#E5A93C]/14 border border-[#E5A93C]/35 text-xs font-medium text-[#E5A93C]">
                    {tunedGenres} genres
                  </span>
                </div>

                <div className="space-y-2.5">
                  {(tuned?.items ?? []).map((item) => {
                    const prevRank = baselineRankMap.get(item.movie.id);
                    const delta = prevRank !== undefined ? prevRank - item.rank : null;
                    return (
                      <LivingMovieRow
                        key={`after-${item.movie.id}`}
                        item={item}
                        mode="after"
                        showShiftBadge={!isPureFocused}
                        rankDelta={delta}
                        userRating={ratingsMap[item.movie.id] ?? null}
                        watchlistStatus={watchlistMap[item.movie.id] ?? null}
                        onHoverMovie={(hovered) => {
                          if (hovered.movie.backdrop_url) {
                            setAmbientBackdrop(hovered.movie.backdrop_url);
                          }
                        }}
                        onRate={(id, r) => void handleRate(id, r)}
                        onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                      />
                    );
                  })}
                </div>
              </div>
            </section>
          </div>
        )}

        {/* 3. HOW SIEVE EVOLVED (PLAIN ENGLISH CARDS + OPTIONAL RESEARCH METRICS) */}
        <section className="bento-tile rounded-[20px] p-6 sm:p-7 space-y-6">
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="space-y-1">
              <h2 className="text-lg sm:text-xl font-semibold text-[#F4F2ED]">
                How Sieve evolved
              </h2>
              <p className="text-sm text-[#9CA3AF]">
                From basic popularity lists to a real-time engine that understands stories and new releases.
              </p>
            </div>

            <div className="inline-flex items-center p-1 rounded-full bg-black/45 border border-white/10 text-xs">
              <button
                type="button"
                onClick={() => setShowResearchMetrics(false)}
                className={`px-3.5 py-1.5 rounded-full transition-colors cursor-pointer ${
                  !showResearchMetrics
                    ? "bg-white/15 text-[#F4F2ED] font-medium"
                    : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                }`}
              >
                Plain English
              </button>
              <button
                type="button"
                onClick={() => setShowResearchMetrics(true)}
                className={`px-3.5 py-1.5 rounded-full transition-colors cursor-pointer ${
                  showResearchMetrics
                    ? "bg-[#E5A93C] text-[#08090C] font-semibold"
                    : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                }`}
              >
                Research metrics
              </button>
            </div>
          </div>

          {!showResearchMetrics ? (
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 gap-4">
              {EVOLUTION_STAGES.map((stage) => (
                <div
                  key={stage.step}
                  className={`rounded-[16px] p-5 flex flex-col justify-between gap-5 border transition-colors ${
                    stage.active
                      ? "bg-[#E5A93C]/[0.07] border-[#E5A93C]/45 shadow-[0_18px_45px_-22px_rgba(229,169,60,0.4)]"
                      : "bg-white/[0.025] border-white/10"
                  }`}
                >
                  <div className="space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs text-[#636B78]">
                        Stage {stage.step}
                      </span>
                      {stage.active ? (
                        <span className="px-2.5 py-0.5 rounded-full bg-[#E5A93C] text-[#08090C] text-[11px] font-semibold">
                          Active now
                        </span>
                      ) : (
                        <span className="font-mono text-xs text-[#9CA3AF]">
                          {stage.speedLabel}
                        </span>
                      )}
                    </div>

                    <h3 className="text-base font-semibold text-[#F4F2ED]">
                      {stage.name}
                    </h3>
                    <p className="text-xs sm:text-[13px] text-[#9CA3AF] leading-relaxed">
                      {stage.plainSummary}
                    </p>
                  </div>

                  <div className="space-y-3 pt-3 border-t border-white/8">
                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-[#9CA3AF]">Match quality</span>
                        <span className="font-mono text-[#F4F2ED]">{stage.accuracyPct}%</span>
                      </div>
                      <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            stage.active ? "bg-[#E5A93C]" : "bg-white/45"
                          }`}
                          style={{ width: `${stage.accuracyPct}%` }}
                        />
                      </div>
                    </div>

                    <div className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-[#9CA3AF]">Catalog variety</span>
                        <span className="font-mono text-[#F4F2ED]">{stage.varietyPct}%</span>
                      </div>
                      <div className="h-1.5 rounded-full bg-white/10 overflow-hidden">
                        <div
                          className={`h-full rounded-full ${
                            stage.active ? "bg-[#5BA882]" : "bg-[#7BA4D9]/60"
                          }`}
                          style={{ width: `${stage.varietyPct}%` }}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="overflow-x-auto rounded-[14px] border border-white/10 bg-black/30">
              <table className="w-full text-left text-sm">
                <thead className="bg-white/[0.04] text-xs text-[#9CA3AF] border-b border-white/10">
                  <tr>
                    <th className="px-5 py-3 font-medium">Model</th>
                    <th className="px-5 py-3 font-medium">Evaluation Split</th>
                    <th className="px-5 py-3 font-medium">NDCG@10</th>
                    <th className="px-5 py-3 font-medium">Recall@10</th>
                    <th className="px-5 py-3 font-medium">Coverage &amp; Speed</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-white/8">
                  {EVOLUTION_STAGES.map((stage) => (
                    <tr
                      key={stage.step}
                      className={stage.active ? "bg-[#E5A93C]/[0.06]" : "hover:bg-white/[0.02]"}
                    >
                      <td className="px-5 py-3.5 font-medium text-[#F4F2ED]">
                        {stage.techModel}
                      </td>
                      <td className="px-5 py-3.5 text-[#9CA3AF]">{stage.techSplit}</td>
                      <td className="px-5 py-3.5 font-mono tabular-nums text-[#E5A93C] font-semibold">
                        {stage.ndcg}
                      </td>
                      <td className="px-5 py-3.5 font-mono tabular-nums text-[#F4F2ED]">
                        {stage.recall}
                      </td>
                      <td className="px-5 py-3.5 font-mono text-xs tabular-nums text-[#A8C7EE]">
                        {stage.extra}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
