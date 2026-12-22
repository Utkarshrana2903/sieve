import React, { useEffect, useRef, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import {
  Bookmark,
  Check,
  Compass,
  FlaskConical,
  LogOut,
  Search,
  SlidersHorizontal,
  WifiOff,
  X,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { api } from "../api/client";
import { useAuth } from "../context/AuthContext";
import { QuickPeekProvider } from "../context/QuickPeekContext";
import { useToast } from "../context/ToastContext";
import { useQuickPeekPreferences } from "../hooks/useQuickPeekDwell";
import type { MoviePublic } from "../types/api";
import { normalizeTitle } from "../utils/format";
import { PosterPlate } from "./PosterPlate";

const QUICK_SEARCH_SUGGESTIONS = [
  "Christopher Nolan",
  "Dune: Part Two",
  "Spirited Away",
  "The Matrix",
];

const SieveMark: React.FC = () => (
  <svg width="20" height="20" viewBox="0 0 20 20" fill="none" aria-hidden="true">
    <rect x="1.5" y="2.5" width="17" height="15" rx="2" stroke="#E5A93C" strokeWidth="1.4" />
    <line x1="1.5" y1="7.5" x2="18.5" y2="7.5" stroke="#E5A93C" strokeWidth="1.2" strokeOpacity="0.6" />
    <line x1="1.5" y1="12.5" x2="18.5" y2="12.5" stroke="#E5A93C" strokeWidth="1.2" strokeOpacity="0.35" />
    <circle cx="10" cy="10" r="1.6" fill="#E5A93C" />
  </svg>
);

export const AppShell: React.FC = () => {
  const { user, logout, apiOffline, refreshUser } = useAuth();
  const { pushToast } = useToast();
  const quickPeekPrefs = useQuickPeekPreferences();
  const navigate = useNavigate();
  const location = useLocation();

  const [searchOpen, setSearchOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<MoviePublic[]>([]);
  const [watchlistMap, setWatchlistMap] = useState<Record<number, "planned" | "watched">>({});
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [searching, setSearching] = useState(false);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setSearchOpen((prev) => !prev);
      } else if (e.key === "Escape") {
        setSearchOpen(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (searchOpen) {
      window.setTimeout(() => inputRef.current?.focus(), 30);
      setSelectedIdx(0);
      if (user) {
        api
          .myWatchlist()
          .then((list) => {
            const map: Record<number, "planned" | "watched"> = {};
            list.forEach((w) => {
              map[w.movie_id] = w.status;
            });
            setWatchlistMap(map);
          })
          .catch(() => {});
      }
    } else {
      setQuery("");
      setResults([]);
      setSelectedIdx(0);
    }
  }, [searchOpen, user]);

  useEffect(() => {
    if (!searchOpen || query.trim().length < 2) {
      setResults([]);
      setSelectedIdx(0);
      return;
    }
    const timer = window.setTimeout(async () => {
      setSearching(true);
      try {
        const res = await api.browseMovies({ q: query.trim(), sort: "popular", page_size: 8 });
        setResults(res.items);
        setSelectedIdx(0);
      } catch {
        setResults([]);
      } finally {
        setSearching(false);
      }
    }, 160);
    return () => window.clearTimeout(timer);
  }, [query, searchOpen]);

  const handlePaletteWatchlist = async (e: React.MouseEvent, movieId: number) => {
    e.stopPropagation();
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
    } catch {
      if (prev) setWatchlistMap((m) => ({ ...m, [movieId]: prev }));
      pushToast("Watchlist update failed.", "error");
    }
  };

  const handleSearchKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (results.length === 0) {
      if (e.key === "Enter" && query.trim().length >= 2) {
        e.preventDefault();
        setSearchOpen(false);
        navigate(`/explore?q=${encodeURIComponent(query.trim())}`);
      }
      return;
    }
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setSelectedIdx((i) => (i + 1) % results.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setSelectedIdx((i) => (i - 1 + results.length) % results.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      const target = results[selectedIdx] ?? results[0];
      if (target) {
        setSearchOpen(false);
        navigate(`/movies/${target.id}`);
      }
    }
  };

  const navItems = [
    { to: "/", label: "For You", icon: SlidersHorizontal, end: true },
    { to: "/explore", label: "Explore", icon: Compass },
    { to: "/watchlist", label: "Watchlist", icon: Bookmark },
    { to: "/lab", label: "Lab", icon: FlaskConical },
  ];

  const isProfileActive = location.pathname.startsWith("/profile");
  const initials = user ? user.username.slice(0, 2).toUpperCase() : "";

  return (
    <QuickPeekProvider>
      <div className="min-h-screen text-[#F4F2ED] flex flex-col">
        {/* Top-edge fade scrim so scrolled content never peeks above floating pill */}
        <div className="fixed top-0 inset-x-0 h-20 z-30 pointer-events-none bg-gradient-to-b from-[#08090C] via-[#08090C]/75 to-transparent" />

        {/* Floating Liquid Glass Navbar */}
        <header className="fixed top-3 inset-x-0 z-40 px-4 sm:px-6 lg:px-8 pointer-events-none">
          <div className="max-w-[1680px] mx-auto pointer-events-auto glass-dock rounded-full px-3.5 sm:px-5 h-14 flex items-center justify-between gap-4">
            <div className="flex items-center gap-5 sm:gap-7">
              <Link to="/" className="flex items-center gap-2.5">
                <SieveMark />
                <span className="font-display text-[16px] font-semibold tracking-tight text-[#F4F2ED]">
                  Sieve
                </span>
              </Link>

              {user && (
                <nav className="hidden md:flex items-center gap-1" aria-label="Main navigation">
                  {navItems.map(({ to, label, icon: Icon, end }) => {
                    const isActive = end
                      ? location.pathname === to
                      : location.pathname.startsWith(to);
                    return (
                      <NavLink
                        key={to}
                        to={to}
                        end={end}
                        className={`relative inline-flex items-center gap-2 px-3.5 py-1.5 text-[13px] rounded-full transition-colors ${
                          isActive ? "text-[#F4F2ED]" : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                        }`}
                      >
                        {isActive && (
                          <motion.span
                            layoutId="nav-active-pill"
                            transition={{ type: "spring", stiffness: 380, damping: 32 }}
                            className="absolute inset-0 rounded-full bg-white/[0.12] border border-[#E5A93C]/40"
                          />
                        )}
                        <Icon
                          className={`relative z-10 h-3.5 w-3.5 ${isActive ? "text-[#E5A93C]" : ""}`}
                          strokeWidth={1.6}
                        />
                        <span className="relative z-10 font-medium">{label}</span>
                      </NavLink>
                    );
                  })}
                </nav>
              )}
            </div>

            <div className="flex items-center gap-2.5">
              {user && (
                <>
                  <button
                    type="button"
                    onClick={() => setSearchOpen(true)}
                    className="inline-flex items-center gap-2 px-3.5 py-1.5 text-[13px] text-[#9CA3AF] bg-white/[0.04] border border-white/10 rounded-full hover:border-white/25 hover:text-[#F4F2ED] transition-colors cursor-pointer"
                  >
                    <Search className="h-3.5 w-3.5" strokeWidth={1.6} />
                    <span className="hidden sm:inline">Search</span>
                    <kbd className="hidden sm:inline font-mono text-[10px] text-[#848E9C] border border-white/10 px-1.5 py-0.5 rounded-full">
                      Ctrl K
                    </kbd>
                  </button>

                  <Link
                    to="/profile"
                    title="Open Taste Profile"
                    className={`inline-flex items-center gap-2 pl-1.5 pr-3 py-1 rounded-full border transition-colors ${
                      isProfileActive
                        ? "bg-[#E5A93C]/15 border-[#E5A93C]/50 text-[#F4F2ED]"
                        : "bg-white/[0.04] border-white/10 text-[#F4F2ED] hover:border-[#E5A93C]/45"
                    }`}
                  >
                    <span className="h-6 w-6 rounded-full bg-[#E5A93C]/20 border border-[#E5A93C]/50 text-[#E5A93C] font-mono text-[10px] font-medium flex items-center justify-center">
                      {initials}
                    </span>
                    <span className="hidden sm:inline text-[13px] font-medium max-w-[120px] truncate">
                      {user.username}
                    </span>
                  </Link>

                  <button
                    type="button"
                    onClick={() => {
                      logout();
                      navigate("/login");
                    }}
                    className="p-2 rounded-full text-[#9CA3AF] hover:text-[#F4F2ED] hover:bg-white/8 transition-colors cursor-pointer"
                    title="Sign out"
                    aria-label="Sign out"
                  >
                    <LogOut className="h-4 w-4" strokeWidth={1.6} />
                  </button>
                </>
              )}

              {!user && (
                <div className="flex items-center gap-2">
                  <Link
                    to="/login"
                    className="px-3.5 py-1.5 text-[13px] text-[#9CA3AF] hover:text-[#F4F2ED] transition-colors"
                  >
                    Sign in
                  </Link>
                  <Link
                    to="/register"
                    className="px-4 py-1.5 text-[13px] font-semibold bg-[#E5A93C] text-[#08090C] rounded-full hover:bg-[#eab44f] transition-colors"
                  >
                    Create account
                  </Link>
                </div>
              )}
            </div>
          </div>
        </header>

        {apiOffline && (
          <div className="mt-20 mx-4 sm:mx-6 lg:mx-8">
            <div className="max-w-[1680px] mx-auto glass-hud border-[#E05A52]/40 rounded-[10px] px-4 py-2.5 text-xs text-[#F4F2ED] flex items-center justify-between gap-4">
              <div className="flex items-center gap-2">
                <WifiOff className="h-3.5 w-3.5 text-[#E05A52]" strokeWidth={1.6} />
                <span>Backend API (:8000) is unreachable. Start uvicorn to resume live data.</span>
              </div>
              <button
                type="button"
                onClick={() => void refreshUser()}
                className="underline text-[#E5A93C] cursor-pointer"
              >
                Retry
              </button>
            </div>
          </div>
        )}

        {/* Mobile Floating Glass Bottom Nav */}
        {user && (
          <nav className="md:hidden fixed bottom-3 inset-x-4 z-30 glass-dock rounded-full flex justify-around py-2 px-2">
            {navItems.map(({ to, label, icon: Icon, end }) => (
              <NavLink
                key={to}
                to={to}
                end={end}
                className={({ isActive }) =>
                  `flex flex-col items-center gap-0.5 text-[11px] px-2 ${
                    isActive ? "text-[#E5A93C]" : "text-[#9CA3AF]"
                  }`
                }
              >
                <Icon className="h-4 w-4" strokeWidth={1.6} />
                {label}
              </NavLink>
            ))}
          </nav>
        )}

        <main className="flex-1 pt-20 pb-20 md:pb-12">
          <Outlet />
        </main>

        {/* Quiet Widescreen Footer with TMDB & JustWatch Attribution */}
        <footer className="border-t border-white/[0.07] mt-auto">
          <div className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 py-6 pb-24 md:pb-6 flex flex-wrap items-center justify-between gap-4 text-xs text-[#848E9C]">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
              <span className="inline-flex items-center gap-2 text-[#F4F2ED]/85 font-medium">
                <SieveMark />
                Sieve
              </span>
              <span>
                This product uses the{" "}
                <a
                  href="https://www.themoviedb.org/"
                  target="_blank"
                  rel="noreferrer"
                  className="text-[#9CA3AF] hover:text-[#E5A93C] transition-colors"
                >
                  TMDB
                </a>{" "}
                API but is not endorsed or certified by TMDB.
              </span>
              <span className="hidden sm:inline text-white/15">·</span>
              <span>Streaming listings via JustWatch.</span>
            </div>

            {user && (
              <div className="flex items-center gap-4">
                <button
                  type="button"
                  onClick={() => quickPeekPrefs.setEnabled(!quickPeekPrefs.enabled)}
                  className="hover:text-[#F4F2ED] transition-colors cursor-pointer"
                >
                  Hold-to-peek:{" "}
                  <span className={quickPeekPrefs.enabled ? "text-[#E5A93C]" : "text-[#848E9C]"}>
                    {quickPeekPrefs.enabled ? "On" : "Off"}
                  </span>
                </button>
                <Link to="/profile" className="hover:text-[#F4F2ED] transition-colors">
                  Profile
                </Link>
                <Link to="/lab" className="hover:text-[#F4F2ED] transition-colors">
                  Discovery Studio
                </Link>
              </div>
            )}
          </div>
        </footer>

        {/* Enhanced Ctrl+K Spotlight Search Palette */}
        <AnimatePresence>
          {searchOpen && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.16 }}
              className="fixed inset-0 z-50 bg-black/72 backdrop-blur-md flex items-start justify-center pt-[10vh] px-4"
              onClick={() => setSearchOpen(false)}
            >
              <motion.div
                initial={{ opacity: 0, scale: 0.96, y: -10 }}
                animate={{ opacity: 1, scale: 1, y: 0 }}
                exit={{ opacity: 0, scale: 0.97, y: -6 }}
                transition={{ duration: 0.18, ease: [0.16, 1, 0.3, 1] }}
                className="w-full max-w-2xl glass-dock rounded-[18px] overflow-hidden border-[#E5A93C]/22 shadow-[0_38px_100px_-20px_rgba(0,0,0,0.96)]"
                onClick={(e: React.MouseEvent) => e.stopPropagation()}
              >
                <div className="flex items-center gap-3 px-4 py-3.5 border-b border-white/10">
                  <Search className="h-4 w-4 text-[#E5A93C] shrink-0" strokeWidth={1.7} />
                  <input
                    ref={inputRef}
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    onKeyDown={handleSearchKeyDown}
                    placeholder="Search title, director, or cast..."
                    className="flex-1 bg-transparent text-sm text-[#F4F2ED] placeholder-[#848E9C] focus:outline-none"
                  />
                  {query && (
                    <button
                      type="button"
                      onClick={() => setQuery("")}
                      className="text-[#848E9C] hover:text-[#F4F2ED] cursor-pointer"
                      aria-label="Clear query"
                    >
                      <X className="h-3.5 w-3.5" strokeWidth={1.7} />
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setSearchOpen(false)}
                    className="font-mono text-[10px] px-2 py-0.5 rounded-full bg-white/[0.06] border border-white/10 text-[#9CA3AF] hover:text-[#F4F2ED] cursor-pointer"
                  >
                    Esc
                  </button>
                </div>

                <div className="max-h-[420px] overflow-y-auto divide-y divide-white/[0.06]">
                  {searching && (
                    <div className="px-5 py-6 text-xs text-[#9CA3AF] font-mono">
                      Searching films...
                    </div>
                  )}

                  {!searching && query.trim().length >= 2 && results.length === 0 && (
                    <div className="px-5 py-6 space-y-2 text-xs text-[#9CA3AF]">
                      <p>No films matched "{query.trim()}".</p>
                      <button
                        type="button"
                        onClick={() => {
                          setSearchOpen(false);
                          navigate(`/explore?q=${encodeURIComponent(query.trim())}`);
                        }}
                        className="text-[#E5A93C] hover:underline font-medium cursor-pointer"
                      >
                        Search in Explore →
                      </button>
                    </div>
                  )}

                  {!searching && query.trim().length < 2 && (
                    <div className="px-5 py-5 space-y-3">
                      <p className="text-xs text-[#848E9C]">Quick searches</p>
                      <div className="flex flex-wrap gap-2">
                        {QUICK_SEARCH_SUGGESTIONS.map((term) => (
                          <button
                            key={term}
                            type="button"
                            onClick={() => setQuery(term)}
                            className="px-3 py-1.5 rounded-full bg-white/[0.05] border border-white/10 text-xs text-[#F4F2ED] hover:border-[#E5A93C]/50 hover:text-[#E5A93C] transition-colors cursor-pointer"
                          >
                            {term}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {!searching &&
                    results.map((m, idx) => {
                      const isSelected = idx === selectedIdx;
                      const status = watchlistMap[m.id] ?? null;
                      const cleanTitle = normalizeTitle(m.title);

                      return (
                        <div
                          key={m.id}
                          onMouseEnter={() => setSelectedIdx(idx)}
                          onClick={() => {
                            setSearchOpen(false);
                            navigate(`/movies/${m.id}`);
                          }}
                          className={`px-4 py-2.5 flex items-center gap-3.5 transition-colors cursor-pointer ${
                            isSelected ? "bg-white/[0.08]" : "hover:bg-white/[0.05]"
                          }`}
                        >
                          <div className="w-9 shrink-0 rounded-[5px] overflow-hidden border border-white/12">
                            <PosterPlate
                              movieId={m.id}
                              title={cleanTitle}
                              year={m.release_year}
                              posterUrl={m.poster_url}
                              genres={m.genres}
                              className="border-0 rounded-none"
                            />
                          </div>

                          <div className="flex-1 min-w-0">
                            <div className="flex items-baseline gap-2">
                              <p
                                className={`text-sm font-medium truncate ${
                                  isSelected ? "text-[#E5A93C]" : "text-[#F4F2ED]"
                                }`}
                              >
                                {cleanTitle}
                              </p>
                              {m.release_year && (
                                <span className="font-mono text-[11px] text-[#848E9C] shrink-0">
                                  {m.release_year}
                                </span>
                              )}
                            </div>
                            <p className="text-xs text-[#9CA3AF] truncate">
                              {m.director ? `Dir. ${m.director.split(",")[0]}` : ""}
                              {m.director && m.genres.length ? " · " : ""}
                              {m.genres.slice(0, 2).join(", ")}
                            </p>
                          </div>

                          <div className="flex items-center gap-2 shrink-0">
                            {m.source === "tmdb_live" && (
                              <span className="text-[10px] px-2 py-0.5 rounded-full bg-[#E5A93C]/16 border border-[#E5A93C]/35 text-[#E5A93C]">
                                New
                              </span>
                            )}
                            <button
                              type="button"
                              onClick={(e) => void handlePaletteWatchlist(e, m.id)}
                              title={status ? "Remove from watchlist" : "Save to watchlist"}
                              aria-label={status ? "Remove from watchlist" : "Save to watchlist"}
                              className={`p-1.5 rounded-full border transition-colors cursor-pointer ${
                                status
                                  ? "bg-[#E5A93C] border-[#E5A93C] text-[#08090C]"
                                  : "bg-black/40 border-white/12 text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-[#E5A93C]/50"
                              }`}
                            >
                              {status === "watched" ? (
                                <Check className="h-3.5 w-3.5" strokeWidth={2.2} />
                              ) : (
                                <Bookmark
                                  className={`h-3.5 w-3.5 ${status ? "fill-[#08090C]" : ""}`}
                                  strokeWidth={1.6}
                                />
                              )}
                            </button>
                          </div>
                        </div>
                      );
                    })}
                </div>

                {/* Palette Footer: Keyboard Hints & Hold-to-Peek Toggle */}
                <div className="px-4 py-2.5 bg-black/35 border-t border-white/10 flex flex-wrap items-center justify-between gap-3 text-[11px] text-[#848E9C]">
                  <div className="flex items-center gap-3">
                    <span>
                      <kbd className="font-mono px-1.5 py-0.5 rounded bg-white/10 text-[#F4F2ED]">↑↓</kbd>{" "}
                      navigate
                    </span>
                    <span>
                      <kbd className="font-mono px-1.5 py-0.5 rounded bg-white/10 text-[#F4F2ED]">Enter</kbd>{" "}
                      open
                    </span>
                    {query.trim().length >= 2 && (
                      <button
                        type="button"
                        onClick={() => {
                          setSearchOpen(false);
                          navigate(`/explore?q=${encodeURIComponent(query.trim())}`);
                        }}
                        className="text-[#E5A93C] hover:underline cursor-pointer"
                      >
                        See all in Explore
                      </button>
                    )}
                  </div>

                  <button
                    type="button"
                    onClick={() => quickPeekPrefs.setEnabled(!quickPeekPrefs.enabled)}
                    className="inline-flex items-center gap-1.5 hover:text-[#F4F2ED] transition-colors cursor-pointer"
                  >
                    <span>Hold-to-peek cards:</span>
                    <span
                      className={`px-2 py-0.5 rounded-full font-mono text-[10px] border ${
                        quickPeekPrefs.enabled
                          ? "bg-[#E5A93C]/16 border-[#E5A93C]/45 text-[#E5A93C]"
                          : "bg-white/[0.05] border-white/12 text-[#848E9C]"
                      }`}
                    >
                      {quickPeekPrefs.enabled ? "On" : "Off"}
                    </span>
                  </button>
                </div>
              </motion.div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </QuickPeekProvider>
  );
};
