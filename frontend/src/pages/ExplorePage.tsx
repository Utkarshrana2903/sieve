import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  ArrowUpRight,
  ChevronLeft,
  ChevronRight,
  Clapperboard,
  Search,
  Users,
  SlidersHorizontal,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { api, ApiError } from "../api/client";
import { ApiErrorPanel } from "../components/ApiErrorPanel";
import { MovieCard } from "../components/MovieCard";
import { useToast } from "../context/ToastContext";
import type { GenreCount, MoviePublic, MovieSort, MovieSourceFilter } from "../types/api";
import { normalizeTitle } from "../utils/format";
import { tryTmdbProxyFallback } from "../utils/media";

const PAGE_SIZE = 24;

interface EraOption {
  id: string;
  label: string;
  min?: number;
  max?: number;
}

const ERA_OPTIONS: EraOption[] = [
  { id: "all", label: "All eras" },
  { id: "classic", label: "<1990", min: 1880, max: 1989 },
  { id: "90s", label: "90s", min: 1990, max: 1999 },
  { id: "2000s", label: "2000s", min: 2000, max: 2009 },
  { id: "2010s", label: "2010s", min: 2010, max: 2019 },
  { id: "fresh", label: "2024–26", min: 2024, max: 2026 },
];

interface BladeConfig {
  id: string;
  indexLabel: string;
  title: string;
  tagline: string;
  query: {
    source?: MovieSourceFilter;
    sort: MovieSort;
    genreCandidates?: string[];
    eraId?: string;
  };
}

const BLADE_CONFIGS: BladeConfig[] = [
  {
    id: "fresh",
    indexLabel: "01",
    title: "Fresh Cinema",
    tagline: "Trending 2024–2026 theatrical & streaming releases",
    query: { source: "tmdb_live", sort: "trending", eraId: "fresh" },
  },
  {
    id: "acclaimed",
    indexLabel: "02",
    title: "Hall of Fame",
    tagline: "Highest-rated masterpieces across cinema history",
    query: { source: "", sort: "rating", eraId: "all" },
  },
  {
    id: "scifi",
    indexLabel: "03",
    title: "Sci-Fi Worlds",
    tagline: "Speculative futures, dystopias & cosmic odysseys",
    query: {
      source: "",
      sort: "popular",
      genreCandidates: ["Science Fiction", "Sci-Fi"],
      eraId: "all",
    },
  },
  {
    id: "thriller",
    indexLabel: "04",
    title: "Midnight Thrillers",
    tagline: "Psychological tension, crime & razor-sharp twists",
    query: { source: "", sort: "popular", genreCandidates: ["Thriller"], eraId: "all" },
  },
  {
    id: "animation",
    indexLabel: "05",
    title: "Animated Realms",
    tagline: "Hand-crafted classics & modern animated epics",
    query: { source: "", sort: "popular", genreCandidates: ["Animation"], eraId: "all" },
  },
];

export const ExplorePage: React.FC = () => {
  const { pushToast } = useToast();
  const [searchParams, setSearchParams] = useSearchParams();
  const genreRailRef = useRef<HTMLDivElement | null>(null);
  const vaultAnchorRef = useRef<HTMLDivElement | null>(null);

  const initialQ = searchParams.get("q") ?? "";
  const initialGenre = searchParams.get("genre") ?? "";

  const [q, setQ] = useState(initialQ);
  const [debouncedQ, setDebouncedQ] = useState(initialQ.trim());
  const [genre, setGenre] = useState(initialGenre);
  const [source, setSource] = useState<MovieSourceFilter>("");
  const [sort, setSort] = useState<MovieSort>("popular");
  const [eraId, setEraId] = useState<string>("all");
  const [filtersOpen, setFiltersOpen] = useState(false);
  const [page, setPage] = useState(1);

  const [genres, setGenres] = useState<GenreCount[]>([]);
  const [bladeMovies, setBladeMovies] = useState<Record<string, MoviePublic>>({});
  const [bladeResolvedGenre, setBladeResolvedGenre] = useState<Record<string, string>>({});
  const [activeBladeIdx, setActiveBladeIdx] = useState(0);
  const [ambientBackdrop, setAmbientBackdrop] = useState<string | null>(null);

  const [items, setItems] = useState<MoviePublic[]>([]);
  const [total, setTotal] = useState(0);
  const [ratingsMap, setRatingsMap] = useState<Record<number, number>>({});
  const [watchlistMap, setWatchlistMap] = useState<Record<number, "planned" | "watched">>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const paramQ = searchParams.get("q") ?? "";
    const paramGenre = searchParams.get("genre") ?? "";
    if (paramQ !== q) {
      setQ(paramQ);
      setDebouncedQ(paramQ.trim());
      setPage(1);
    }
    if (paramGenre !== genre) {
      setGenre(paramGenre);
      setPage(1);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams]);

  useEffect(() => {
    const t = window.setTimeout(() => {
      setDebouncedQ(q.trim());
      setPage(1);
    }, 220);
    return () => window.clearTimeout(t);
  }, [q]);

  // Load genres, user maps, and 5 live cinema blade backdrops
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [gList, rats, wl] = await Promise.all([
          api.genres(),
          api.myRatings().catch(() => []),
          api.myWatchlist().catch(() => []),
        ]);
        if (!active) return;

        const cleanGenres = gList.filter((g) => g.genre !== "(no genres listed)").slice(0, 20);
        setGenres(cleanGenres);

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

        const availableSet = new Set(gList.map((g) => g.genre));
        const resolvedMap: Record<string, string> = {};
        BLADE_CONFIGS.forEach((b) => {
          if (b.query.genreCandidates) {
            resolvedMap[b.id] =
              b.query.genreCandidates.find((c) => availableSet.has(c)) ??
              b.query.genreCandidates[0];
          }
        });
        setBladeResolvedGenre(resolvedMap);

        const bladeResults = await Promise.all(
          BLADE_CONFIGS.map((b) =>
            api
              .browseMovies({
                source: b.query.source ?? "",
                sort: b.query.sort,
                genre: resolvedMap[b.id] || undefined,
                page_size: 6,
              })
              .catch(() => null)
          )
        );
        if (!active) return;

        const usedIds = new Set<number>();
        const nextBlades: Record<string, MoviePublic> = {};
        BLADE_CONFIGS.forEach((b, idx) => {
          const list = bladeResults[idx]?.items ?? [];
          const picked =
            list.find((m) => Boolean(m.backdrop_url) && !usedIds.has(m.id)) ??
            list.find((m) => Boolean(m.backdrop_url)) ??
            list[0];
          if (picked) {
            usedIds.add(picked.id);
            nextBlades[b.id] = picked;
          }
        });
        setBladeMovies(nextBlades);

        const firstBladeBg = nextBlades[BLADE_CONFIGS[0].id]?.backdrop_url ?? null;
        if (firstBladeBg) {
          setAmbientBackdrop((prev) => prev ?? firstBladeBg);
        }
      } catch {
        // non-fatal
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const activeEra = ERA_OPTIONS.find((e) => e.id === eraId) ?? ERA_OPTIONS[0];

  const loadCatalog = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.browseMovies({
        q: debouncedQ || undefined,
        genre: genre || undefined,
        source,
        year_min: activeEra.min,
        year_max: activeEra.max,
        sort,
        page,
        page_size: PAGE_SIZE,
      });
      setItems(res.items);
      setTotal(res.total);
      if (res.items[0]?.backdrop_url) {
        setAmbientBackdrop((prev) => prev ?? res.items[0].backdrop_url ?? null);
      }
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not load catalog.");
    } finally {
      setLoading(false);
    }
  }, [debouncedQ, genre, source, activeEra.min, activeEra.max, sort, page]);

  useEffect(() => {
    void loadCatalog();
  }, [loadCatalog]);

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

  const enterBladeWorld = (blade: BladeConfig) => {
    setQ("");
    setDebouncedQ("");
    setSource(blade.query.source ?? "");
    setSort(blade.query.sort);
    setGenre(bladeResolvedGenre[blade.id] ?? "");
    setEraId(blade.query.eraId ?? "all");
    setPage(1);
    setSearchParams({});
    window.setTimeout(() => {
      vaultAnchorRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 80);
  };

  const scrollGenres = (dir: -1 | 1) => {
    genreRailRef.current?.scrollBy({ left: dir * 320, behavior: "smooth" });
  };

  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));
  const extraFilterCount = (eraId !== "all" ? 1 : 0) + (source !== "" ? 1 : 0);
  const hasFilters = Boolean(debouncedQ || genre || source || eraId !== "all" || sort !== "popular");
  const showBlades = !hasFilters && page === 1 && Object.keys(bladeMovies).length > 0;

  const personMatch = useMemo(() => {
    const query = debouncedQ.trim().toLowerCase();
    if (query.length < 3 || items.length === 0) return null;

    const dirCounts = new Map<string, number>();
    const castCounts = new Map<string, number>();

    items.forEach((m) => {
      (m.director ?? "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
        .forEach((name) => {
          if (name.toLowerCase().includes(query)) {
            dirCounts.set(name, (dirCounts.get(name) ?? 0) + 1);
          }
        });
      (m.top_cast ?? "")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
        .forEach((name) => {
          if (name.toLowerCase().includes(query)) {
            castCounts.set(name, (castCounts.get(name) ?? 0) + 1);
          }
        });
    });

    const topDir = Array.from(dirCounts.entries()).sort((a, b) => b[1] - a[1])[0];
    const topCast = Array.from(castCounts.entries()).sort((a, b) => b[1] - a[1])[0];

    if (!topDir && !topCast) return null;

    const canonicalName =
      topDir && topCast
        ? topDir[1] >= topCast[1]
          ? topDir[0]
          : topCast[0]
        : (topDir ?? topCast)![0];

    const isDirector = (dirCounts.get(canonicalName) ?? 0) > 0;
    const isCast = (castCounts.get(canonicalName) ?? 0) > 0;
    const roleLabel =
      isDirector && isCast ? "Director & Cast" : isDirector ? "Director" : "Cast";

    return { name: canonicalName, roleLabel, isDirector };
  }, [debouncedQ, items]);

  const clearFilters = () => {
    setQ("");
    setDebouncedQ("");
    setGenre("");
    setSource("");
    setEraId("all");
    setSort("popular");
    setPage(1);
    setSearchParams({});
  };

  const turnPage = (nextPage: number) => {
    setPage(nextPage);
    vaultAnchorRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  return (
    <div className="relative -mt-20 pt-24 pb-14">
      {/* AMBIENT REACTIVE CANVAS */}
      <div className="pointer-events-none fixed inset-x-0 top-0 h-[580px] z-0 overflow-hidden">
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
              onError={(e: React.SyntheticEvent<HTMLImageElement>) => { tryTmdbProxyFallback(e.currentTarget, ambientBackdrop); }}
            />
          )}
        </AnimatePresence>
        <div className="absolute inset-0 bg-gradient-to-b from-[#08090C]/60 via-[#08090C]/85 to-[#08090C]" />
      </div>

      {/* WIDESCREEN CONTAINER — eliminates excessive left/right voids */}
      <div className="relative z-10 max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 space-y-7">
        {/* Quiet Editorial Header */}
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <div className="flex items-baseline gap-4">
            <h1 className="text-2xl sm:text-3xl font-semibold text-[#F4F2ED] tracking-tight">
              Explore
            </h1>
            <span className="font-mono text-xs tabular-nums text-[#636B78]">
              {total.toLocaleString()} {total === 1 ? "film" : "films"}
            </span>
          </div>

          {hasFilters && (
            <div className="flex flex-wrap items-center gap-2 text-xs">
              {debouncedQ && (
                <button
                  type="button"
                  onClick={() => {
                    setQ("");
                    setDebouncedQ("");
                    setSearchParams(genre ? { genre } : {});
                  }}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-white/[0.06] border border-white/12 text-[#F4F2ED] hover:border-[#E5A93C]/50 cursor-pointer"
                >
                  "{debouncedQ}"
                  <X className="h-3 w-3 text-[#9CA3AF]" />
                </button>
              )}
              {eraId !== "all" && (
                <button
                  type="button"
                  onClick={() => {
                    setEraId("all");
                    setPage(1);
                  }}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-[#E5A93C]/14 border border-[#E5A93C]/40 text-[#E5A93C] cursor-pointer"
                >
                  {activeEra.label}
                  <X className="h-3 w-3" />
                </button>
              )}
              {source !== "" && (
                <button
                  type="button"
                  onClick={() => {
                    setSource("");
                    setPage(1);
                  }}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-white/[0.06] border border-white/12 text-[#F4F2ED] cursor-pointer"
                >
                  {source === "tmdb_live" ? "New releases" : "Classic archive"}
                  <X className="h-3 w-3 text-[#9CA3AF]" />
                </button>
              )}
              <button
                type="button"
                onClick={clearFilters}
                className="text-[#9CA3AF] hover:text-[#E5A93C] transition-colors cursor-pointer px-1"
              >
                Clear all
              </button>
            </div>
          )}
        </div>

        {/* EXPANDING CINEMA BLADES — SOLE WIDESCREEN SHOWCASE */}
        <AnimatePresence>
          {showBlades && (
            <motion.section
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, height: 0, marginBottom: 0 }}
              transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
              aria-label="Curated cinema worlds"
              className="flex flex-col md:flex-row gap-3 h-auto md:h-[360px] overflow-hidden"
            >
              {BLADE_CONFIGS.map((blade, idx) => {
                const isExpanded = idx === activeBladeIdx;
                const leadMovie = bladeMovies[blade.id];
                const leadBg = leadMovie?.backdrop_url || leadMovie?.poster_url || null;

                return (
                  <div
                    key={blade.id}
                    onMouseEnter={() => {
                      setActiveBladeIdx(idx);
                      if (leadMovie?.backdrop_url) setAmbientBackdrop(leadMovie.backdrop_url);
                    }}
                    onClick={() => enterBladeWorld(blade)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        enterBladeWorld(blade);
                      }
                    }}
                    style={{ flexGrow: isExpanded ? 3.8 : 0.78 }}
                    className={`relative min-h-[110px] md:min-h-0 md:basis-0 rounded-[18px] overflow-hidden border cursor-pointer transition-[flex-grow,border-color,box-shadow] duration-500 ease-[cubic-bezier(0.16,1,0.3,1)] ${
                      isExpanded
                        ? "border-[#E5A93C]/50 shadow-[0_28px_70px_-22px_rgba(0,0,0,0.96),0_0_42px_-18px_rgba(229,169,60,0.24)]"
                        : "border-white/10 hover:border-white/25"
                    }`}
                  >
                    {leadBg && (
                      <img
                        src={leadBg}
                        alt=""
                        className={`absolute inset-0 h-full w-full object-cover transition-all duration-700 ${
                          isExpanded
                            ? "opacity-70 scale-105 saturate-110"
                            : "opacity-32 scale-100 saturate-50"
                        }`}
                      />
                    )}
                    <div
                      className={`absolute inset-0 transition-opacity duration-500 ${
                        isExpanded
                          ? "bg-gradient-to-t from-[#08090C] via-[#08090C]/45 to-transparent"
                          : "bg-gradient-to-t from-[#08090C]/95 via-[#08090C]/65 to-[#08090C]/55"
                      }`}
                    />

                    {/* Subtle index numeral */}
                    <span
                      className={`pointer-events-none absolute top-4 right-5 font-display font-bold tracking-tighter select-none transition-all duration-500 ${
                        isExpanded
                          ? "text-6xl text-[#F4F2ED]/12"
                          : "text-xl text-[#F4F2ED]/20"
                      }`}
                    >
                      {blade.indexLabel}
                    </span>

                    {/* Collapsed Vertical Spine */}
                    {!isExpanded && (
                      <div className="hidden md:flex absolute inset-0 flex-col justify-end items-center pb-7 px-2">
                        <span
                          className="text-xs font-medium tracking-[0.16em] uppercase text-[#F4F2ED]/80 whitespace-nowrap"
                          style={{ writingMode: "vertical-rl", transform: "rotate(180deg)" }}
                        >
                          {blade.title}
                        </span>
                      </div>
                    )}

                    {/* Expanded Editorial Copy */}
                    <div
                      className={`relative z-10 h-full flex flex-col justify-end p-6 sm:p-7 transition-opacity duration-300 ${
                        isExpanded
                          ? "opacity-100"
                          : "opacity-100 md:opacity-0 md:pointer-events-none"
                      }`}
                    >
                      <div className="space-y-1.5 max-w-lg">
                        <h2 className="text-2xl sm:text-3xl font-semibold text-[#F4F2ED]">
                          {blade.title}
                        </h2>
                        <p className="text-xs sm:text-[13px] text-[#F4F2ED]/75 line-clamp-2">
                          {blade.tagline}
                        </p>
                        <div className="pt-2 flex items-center gap-4 text-xs">
                          <span className="inline-flex items-center gap-1 font-medium text-[#E5A93C]">
                            Explore collection
                            <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={2} />
                          </span>
                          {leadMovie && (
                            <span className="text-[11px] text-[#9CA3AF] truncate">
                              Featuring {normalizeTitle(leadMovie.title)}
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </motion.section>
          )}
        </AnimatePresence>

        {/* ONE-LINE WHISPER DISCOVERY BAR + COLLAPSIBLE FILTER DRAWER */}
        <div ref={vaultAnchorRef} className="scroll-mt-24 space-y-2.5">
          <div className="flex flex-wrap lg:flex-nowrap items-center gap-3 py-1">
            {/* Compact Search */}
            <div className="relative w-full sm:w-64 lg:w-72 shrink-0">
              <Search
                className="h-3.5 w-3.5 text-[#E5A93C] absolute left-3.5 top-1/2 -translate-y-1/2"
                strokeWidth={1.7}
              />
              <input
                value={q}
                onChange={(e) => setQ(e.target.value)}
                placeholder="Search title, director, cast..."
                className="w-full pl-9 pr-8 py-2 text-xs bg-white/[0.04] border border-white/10 rounded-full text-[#F4F2ED] placeholder-[#636B78] focus:outline-none focus:border-[#E5A93C]/70 focus:bg-black/45 transition-colors"
              />
              {q && (
                <button
                  type="button"
                  onClick={() => {
                    setQ("");
                    setSearchParams(genre ? { genre } : {});
                  }}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-[#636B78] hover:text-[#F4F2ED] cursor-pointer"
                  aria-label="Clear search"
                >
                  <X className="h-3.5 w-3.5" strokeWidth={1.6} />
                </button>
              )}
            </div>

            {/* Clean Scrollbar-Free Genre Ribbon */}
            <div className="flex-1 min-w-0 flex items-center gap-1">
              <button
                type="button"
                onClick={() => scrollGenres(-1)}
                aria-label="Scroll genres left"
                className="hidden sm:flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-[#636B78] hover:text-[#F4F2ED] hover:bg-white/[0.06] cursor-pointer transition-colors"
              >
                <ChevronLeft className="h-3.5 w-3.5" strokeWidth={1.7} />
              </button>

              <div
                ref={genreRailRef}
                className="flex-1 flex items-center gap-1 overflow-x-auto no-scrollbar py-0.5"
              >
                <button
                  type="button"
                  onClick={() => {
                    setGenre("");
                    setPage(1);
                  }}
                  className={`px-3 py-1.5 text-xs rounded-full shrink-0 border transition-colors cursor-pointer ${
                    genre === ""
                      ? "bg-[#E5A93C]/16 border-[#E5A93C]/50 text-[#F4F2ED] font-medium"
                      : "border-transparent text-[#9CA3AF] hover:text-[#F4F2ED] hover:bg-white/[0.05]"
                  }`}
                >
                  All genres
                </button>
                {genres.map((g) => (
                  <button
                    key={g.genre}
                    type="button"
                    onClick={() => {
                      setGenre(g.genre);
                      setPage(1);
                    }}
                    className={`px-3 py-1.5 text-xs rounded-full shrink-0 border transition-colors cursor-pointer ${
                      genre === g.genre
                        ? "bg-[#E5A93C]/16 border-[#E5A93C]/50 text-[#F4F2ED] font-medium"
                        : "border-transparent text-[#9CA3AF] hover:text-[#F4F2ED] hover:bg-white/[0.05]"
                    }`}
                  >
                    {g.genre}
                  </button>
                ))}
              </div>

              <button
                type="button"
                onClick={() => scrollGenres(1)}
                aria-label="Scroll genres right"
                className="hidden sm:flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-[#636B78] hover:text-[#F4F2ED] hover:bg-white/[0.06] cursor-pointer transition-colors"
              >
                <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.7} />
              </button>
            </div>

            {/* Right Controls: Compact Filters Toggle + Sort */}
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setFiltersOpen((v) => !v)}
                className={`inline-flex items-center gap-1.5 px-3.5 py-2 text-xs rounded-full border transition-colors cursor-pointer ${
                  filtersOpen || extraFilterCount > 0
                    ? "bg-[#E5A93C]/14 border-[#E5A93C]/45 text-[#F4F2ED]"
                    : "bg-white/[0.04] border-white/10 text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25"
                }`}
              >
                <SlidersHorizontal className="h-3.5 w-3.5 text-[#E5A93C]" strokeWidth={1.7} />
                <span>Filters</span>
                {extraFilterCount > 0 && (
                  <span className="font-mono text-[10px] px-1.5 py-0.2 rounded-full bg-[#E5A93C] text-[#08090C] font-semibold">
                    {extraFilterCount}
                  </span>
                )}
              </button>

              <select
                value={sort}
                onChange={(e) => {
                  setSort(e.target.value as MovieSort);
                  setPage(1);
                }}
                aria-label="Sort catalog"
                className="px-3.5 py-2 text-xs bg-white/[0.04] border border-white/10 rounded-full text-[#F4F2ED] focus:outline-none focus:border-[#E5A93C]/70 cursor-pointer"
              >
                <option value="popular">Most popular</option>
                <option value="trending">Trending now</option>
                <option value="rating">Highest rated</option>
                <option value="year">Newest release</option>
                <option value="title">Title A–Z</option>
              </select>
            </div>
          </div>

          {/* Collapsible Era & Source Drawer (Hidden until needed) */}
          <AnimatePresence>
            {filtersOpen && (
              <motion.div
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={{ duration: 0.2, ease: [0.16, 1, 0.3, 1] }}
                className="overflow-hidden"
              >
                <div className="glass-dock rounded-[14px] px-4 py-3 flex flex-wrap items-center justify-between gap-4">
                  {/* Era Timeline */}
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[11px] text-[#636B78] uppercase tracking-wider font-mono">
                      Era
                    </span>
                    <div className="inline-flex items-center p-1 rounded-full bg-black/45 border border-white/10">
                      {ERA_OPTIONS.map((era) => {
                        const active = eraId === era.id;
                        return (
                          <button
                            key={era.id}
                            type="button"
                            onClick={() => {
                              setEraId(era.id);
                              setPage(1);
                            }}
                            className={`relative px-2.5 py-1 rounded-full font-mono text-[11px] tabular-nums transition-colors cursor-pointer ${
                              active
                                ? "text-[#08090C] font-semibold"
                                : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                            }`}
                          >
                            {active && (
                              <motion.span
                                layoutId="explore-era-pill"
                                transition={{ type: "spring", stiffness: 380, damping: 30 }}
                                className="absolute inset-0 rounded-full bg-[#E5A93C]"
                              />
                            )}
                            <span className="relative z-10">{era.label}</span>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  {/* Collection Source */}
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-[11px] text-[#636B78] uppercase tracking-wider font-mono">
                      Catalog
                    </span>
                    <div className="inline-flex items-center p-1 rounded-full bg-black/45 border border-white/10">
                      {(
                        [
                          ["", "All films"],
                          ["tmdb_live", "New releases"],
                          ["ml32m", "Classic archive"],
                        ] as [MovieSourceFilter, string][]
                      ).map(([val, label]) => (
                        <button
                          key={label}
                          type="button"
                          onClick={() => {
                            setSource(val);
                            setPage(1);
                          }}
                          className={`px-3 py-1 rounded-full text-[11px] transition-colors cursor-pointer ${
                            source === val
                              ? "bg-white/16 text-[#F4F2ED] font-medium"
                              : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                          }`}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        {/* Contextual Filmmaker / Cast Discovery Banner */}
        <AnimatePresence>
          {personMatch && !loading && !error && (
            <motion.section
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.2 }}
              className="glass-dock rounded-[16px] px-5 py-4 flex flex-wrap items-center justify-between gap-4 border-[#E5A93C]/30"
            >
              <div className="flex items-center gap-3.5 min-w-0">
                <span className="h-10 w-10 rounded-full bg-[#E5A93C]/16 border border-[#E5A93C]/40 flex items-center justify-center text-[#E5A93C] shrink-0">
                  {personMatch.isDirector ? (
                    <Clapperboard className="h-4.5 w-4.5" strokeWidth={1.7} />
                  ) : (
                    <Users className="h-4.5 w-4.5" strokeWidth={1.7} />
                  )}
                </span>
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="text-base sm:text-lg font-semibold text-[#F4F2ED] truncate">
                      {personMatch.name}
                    </h2>
                    <span className="text-[10px] font-medium px-2.5 py-0.5 rounded-full bg-[#E5A93C]/15 border border-[#E5A93C]/35 text-[#E5A93C]">
                      {personMatch.roleLabel}
                    </span>
                  </div>
                  <p className="text-xs text-[#9CA3AF]">
                    Showing {total.toLocaleString()} {total === 1 ? "credit" : "credits"} across the catalog
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {(
                  [
                    ["popular", "Popular"],
                    ["rating", "Top rated"],
                    ["year", "Newest"],
                  ] as [MovieSort, string][]
                ).map(([val, label]) => (
                  <button
                    key={val}
                    type="button"
                    onClick={() => {
                      setSort(val);
                      setPage(1);
                    }}
                    className={`px-3 py-1.5 rounded-full text-xs border transition-colors cursor-pointer ${
                      sort === val
                        ? "bg-[#E5A93C] border-[#E5A93C] text-[#08090C] font-semibold"
                        : "bg-white/[0.04] border-white/10 text-[#9CA3AF] hover:text-[#F4F2ED]"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>
            </motion.section>
          )}
        </AnimatePresence>

        {error && <ApiErrorPanel message={error} onRetry={() => void loadCatalog()} />}

        {loading && !error && (
          <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-x-5 gap-y-8">
            {Array.from({ length: 12 }).map((_, i) => (
              <div key={i} className="space-y-2">
                <div className="aspect-[2/3] w-full rounded-[10px] bg-[#11141B] border border-white/8 animate-pulse" />
                <div className="h-3.5 w-3/4 bg-[#11141B] rounded-[4px] animate-pulse" />
              </div>
            ))}
          </div>
        )}

        {!loading && !error && items.length === 0 && (
          <div className="bento-tile rounded-[16px] p-10 text-center space-y-2.5">
            <p className="text-sm text-[#F4F2ED]">No films matched your current filters.</p>
            <p className="text-xs text-[#9CA3AF]">
              Try switching the era, broadening the genre, or clearing your search term.
            </p>
            {hasFilters && (
              <button
                type="button"
                onClick={clearFilters}
                className="mt-2 px-4 py-2 text-xs bg-[#E5A93C] text-[#08090C] rounded-full font-semibold cursor-pointer"
              >
                Reset all filters
              </button>
            )}
          </div>
        )}

        {/* DIRECT WIDESCREEN POSTER VAULT (scales cleanly up to 6 columns) */}
        {!loading && !error && items.length > 0 && (
          <div className="space-y-8">
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6 gap-x-5 gap-y-8">
              {items.map((m) => (
                <MovieCard
                  key={m.id}
                  movie={m}
                  userRating={ratingsMap[m.id] ?? null}
                  watchlistStatus={watchlistMap[m.id] ?? null}
                  sourceView="explore"
                  onHoverMovie={(hovered) => {
                    if (hovered.backdrop_url) setAmbientBackdrop(hovered.backdrop_url);
                  }}
                  onRate={(id, r) => void handleRate(id, r)}
                  onToggleWatchlist={(id) => void handleToggleWatchlist(id)}
                />
              ))}
            </div>

            {/* Floating Liquid Glass Pager */}
            <div className="pt-4 flex justify-center">
              <div className="inline-flex items-center gap-3 px-3 py-2 rounded-full glass-dock">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => turnPage(Math.max(1, page - 1))}
                  className="inline-flex items-center gap-1 px-3 py-1 text-xs rounded-full text-[#F4F2ED] hover:bg-white/10 disabled:opacity-30 cursor-pointer transition-colors"
                >
                  <ChevronLeft className="h-3.5 w-3.5" strokeWidth={1.7} />
                  Prev
                </button>
                <span className="font-mono text-xs tabular-nums text-[#9CA3AF] px-2">
                  Page <span className="text-[#E5A93C]">{page}</span> / {totalPages.toLocaleString()}
                </span>
                <button
                  type="button"
                  disabled={page >= totalPages}
                  onClick={() => turnPage(Math.min(totalPages, page + 1))}
                  className="inline-flex items-center gap-1 px-3 py-1 text-xs rounded-full text-[#F4F2ED] hover:bg-white/10 disabled:opacity-30 cursor-pointer transition-colors"
                >
                  Next
                  <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.7} />
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
