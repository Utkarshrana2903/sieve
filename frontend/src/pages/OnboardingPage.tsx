import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { ArrowLeft, ArrowRight, Check, Loader2, Sparkles } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { api, ApiError } from "../api/client";
import { ApiErrorPanel } from "../components/ApiErrorPanel";
import { PosterPlate } from "../components/PosterPlate";
import { StarRating } from "../components/StarRating";
import { useAuth } from "../context/AuthContext";
import { useToast } from "../context/ToastContext";
import type { GenreCount, MoviePublic } from "../types/api";
import { normalizeTitle } from "../utils/format";
import { tryTmdbProxyFallback } from "../utils/media";

const WARMING_UP_TARGET = 5;
const TUNED_IN_TARGET = 10;

export const OnboardingPage: React.FC = () => {
  const { refreshUser } = useAuth();
  const { pushToast } = useToast();
  const navigate = useNavigate();

  const [step, setStep] = useState<1 | 2>(1);
  const [genres, setGenres] = useState<GenreCount[]>([]);
  const [selectedGenres, setSelectedGenres] = useState<string[]>([]);
  const [seeds, setSeeds] = useState<MoviePublic[]>([]);
  const [ratings, setRatings] = useState<Record<number, number>>({});
  const [ambientBackdrop, setAmbientBackdrop] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [list, pop] = await Promise.all([
          api.genres(),
          api.browseMovies({ sort: "popular", page_size: 4 }).catch(() => null),
        ]);
        if (!active) return;
        setGenres(list.filter((g) => g.genre !== "(no genres listed)").slice(0, 18));
        const bg = pop?.items.find((m) => Boolean(m.backdrop_url))?.backdrop_url ?? null;
        setAmbientBackdrop(bg);
      } catch (err) {
        if (active) {
          setError(err instanceof ApiError ? err.detail : "Could not load genres.");
        }
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const toggleGenre = (g: string) => {
    setSelectedGenres((prev) =>
      prev.includes(g) ? prev.filter((x) => x !== g) : prev.length < 4 ? [...prev, g] : prev
    );
  };

  const loadSeeds = async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await api.onboardingSeeds(
        selectedGenres.length ? selectedGenres : undefined,
        18
      );
      setSeeds(list);
      const firstBg = list.find((m) => Boolean(m.backdrop_url))?.backdrop_url ?? null;
      if (firstBg) setAmbientBackdrop(firstBg);
      setStep(2);
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not load seed films.");
    } finally {
      setLoading(false);
    }
  };

  const ratedCount = Object.keys(ratings).length;
  const reachedWarmingUp = ratedCount >= WARMING_UP_TARGET;
  const reachedTunedIn = ratedCount >= TUNED_IN_TARGET;
  const progressPct = Math.min(100, Math.round((ratedCount / WARMING_UP_TARGET) * 100));

  const handleFinish = async () => {
    if (ratedCount === 0) {
      navigate("/", { replace: true });
      return;
    }
    setSubmitting(true);
    try {
      const payload = Object.entries(ratings).map(([id, rating]) => ({
        movie_id: Number(id),
        rating,
      }));
      const res = await api.submitOnboarding(payload);
      await refreshUser();
      pushToast(`Saved ${res.saved_count} ratings — building your personal feed`, "success");
      navigate("/", { replace: true });
    } catch (err) {
      pushToast(err instanceof ApiError ? err.detail : "Failed to save ratings.", "error");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="relative -mt-20 pt-24 pb-16">
      {/* Ambient Cinema Wash */}
      <div className="pointer-events-none fixed inset-x-0 top-0 h-[560px] z-0 overflow-hidden">
        <AnimatePresence mode="wait">
          {ambientBackdrop && (
            <motion.img
              key={ambientBackdrop}
              src={ambientBackdrop}
              alt=""
              onError={(e: React.SyntheticEvent<HTMLImageElement>) => {
                tryTmdbProxyFallback(e.currentTarget, ambientBackdrop);
              }}
              initial={{ opacity: 0, scale: 1.05 }}
              animate={{ opacity: 0.2, scale: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.65 }}
              className="h-full w-full object-cover blur-[22px]"
            />
          )}
        </AnimatePresence>
        <div className="absolute inset-0 bg-gradient-to-b from-[#08090C]/65 via-[#08090C]/86 to-[#08090C]" />
      </div>

      <div className="relative z-10 max-w-[1440px] mx-auto px-5 sm:px-8 lg:px-12 space-y-8">
        {/* Header */}
        <div className="glass-dock rounded-[22px] p-6 sm:p-8 flex flex-wrap items-end justify-between gap-6 border-white/12">
          <div className="space-y-2 max-w-2xl">
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#E5A93C]/14 border border-[#E5A93C]/35 text-xs font-medium text-[#E5A93C]">
              <Sparkles className="h-3.5 w-3.5" strokeWidth={1.8} />
              Step {step} of 2 · Taste calibration
            </span>
            <h1 className="text-2xl sm:text-4xl font-semibold text-[#F4F2ED] tracking-tight leading-tight">
              {step === 1
                ? "Pick up to 4 genres you gravitate toward"
                : "Rate 5 films to reach Warming Up"}
            </h1>
            <p className="text-sm text-[#9CA3AF]">
              {step === 1
                ? "We use these to pull recognizable films for the next step."
                : "Five ratings unlock personal recommendations right away — hit 10 to reach Tuned In."}
            </p>
          </div>

          <button
            type="button"
            onClick={() => navigate("/", { replace: true })}
            className="text-xs text-[#9CA3AF] hover:text-[#F4F2ED] underline underline-offset-4 cursor-pointer"
          >
            Skip for now
          </button>
        </div>

        {error && (
          <ApiErrorPanel message={error} onRetry={() => window.location.reload()} />
        )}

        {step === 1 && !error && (
          <div className="space-y-6">
            {loading ? (
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3">
                {Array.from({ length: 12 }).map((_, i) => (
                  <div
                    key={i}
                    className="h-20 bento-tile rounded-[14px] animate-pulse"
                  />
                ))}
              </div>
            ) : (
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-3">
                {genres.map((g) => {
                  const active = selectedGenres.includes(g.genre);
                  return (
                    <motion.button
                      key={g.genre}
                      type="button"
                      whileHover={{ y: -2 }}
                      whileTap={{ scale: 0.98 }}
                      onClick={() => toggleGenre(g.genre)}
                      className={`p-4 text-left rounded-[14px] border transition-colors cursor-pointer ${
                        active
                          ? "bg-[#E5A93C]/16 border-[#E5A93C]/65 text-[#F4F2ED] shadow-[0_12px_28px_-14px_rgba(229,169,60,0.45)]"
                          : "bento-tile text-[#9CA3AF] hover:border-white/25 hover:text-[#F4F2ED]"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-sm font-medium truncate">{g.genre}</span>
                        {active && (
                          <Check className="h-4 w-4 text-[#E5A93C] shrink-0" strokeWidth={2.2} />
                        )}
                      </div>
                      <p className="font-mono text-[11px] tabular-nums text-[#848E9C] mt-1.5">
                        {g.count.toLocaleString()} films
                      </p>
                    </motion.button>
                  );
                })}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-4 pt-2">
              <span className="font-mono text-xs tabular-nums text-[#9CA3AF]">
                {selectedGenres.length} / 4 selected
              </span>
              <button
                type="button"
                onClick={() => void loadSeeds()}
                disabled={loading}
                className="inline-flex items-center gap-2 px-6 py-3 text-xs font-semibold bg-[#E5A93C] text-[#08090C] rounded-full hover:bg-[#eab44f] transition-colors cursor-pointer"
              >
                Continue to starter films
                <ArrowRight className="h-4 w-4" strokeWidth={2} />
              </button>
            </div>
          </div>
        )}

        {step === 2 && !error && (
          <div className="space-y-6">
            {/* Sticky Milestone Bar synced to Option C (5 = Warming Up, 10 = Tuned In) */}
            <div className="sticky top-20 z-20 glass-dock rounded-[16px] px-5 py-3.5 flex flex-wrap items-center justify-between gap-4 border-white/12">
              <div className="flex-1 min-w-[240px] space-y-2">
                <div className="flex items-center justify-between gap-3 text-xs">
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-semibold tabular-nums text-[#F4F2ED]">
                      {ratedCount} rated
                    </span>
                    {reachedTunedIn ? (
                      <span className="px-2 py-0.5 rounded-full bg-[#5BA882]/20 border border-[#5BA882]/45 text-[11px] font-medium text-[#8EE0B5]">
                        Tuned In unlocked
                      </span>
                    ) : reachedWarmingUp ? (
                      <span className="px-2 py-0.5 rounded-full bg-[#E5A93C]/20 border border-[#E5A93C]/45 text-[11px] font-medium text-[#E5A93C]">
                        Warming Up unlocked · {TUNED_IN_TARGET - ratedCount} to Tuned In
                      </span>
                    ) : (
                      <span className="text-[#9CA3AF]">
                        {WARMING_UP_TARGET - ratedCount} more to reach{" "}
                        <span className="text-[#E5A93C] font-medium">Warming Up</span>
                      </span>
                    )}
                  </div>
                  <span className="font-mono text-[11px] tabular-nums text-[#848E9C]">
                    {Math.min(ratedCount, WARMING_UP_TARGET)} / {WARMING_UP_TARGET}
                  </span>
                </div>

                <div className="h-2 rounded-full bg-black/50 p-0.5 border border-white/10 overflow-hidden">
                  <motion.div
                    initial={false}
                    animate={{ width: `${progressPct}%` }}
                    transition={{ duration: 0.3, ease: [0.16, 1, 0.3, 1] }}
                    className={`h-full rounded-full ${
                      reachedWarmingUp
                        ? "bg-gradient-to-r from-[#E5A93C] to-[#5BA882]"
                        : "bg-[#E5A93C]"
                    }`}
                  />
                </div>
              </div>

              <div className="flex items-center gap-2.5">
                <button
                  type="button"
                  onClick={() => setStep(1)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs text-[#9CA3AF] rounded-full border border-white/12 hover:text-[#F4F2ED] cursor-pointer"
                >
                  <ArrowLeft className="h-3.5 w-3.5" strokeWidth={1.7} />
                  Genres
                </button>
                <button
                  type="button"
                  disabled={submitting || ratedCount === 0}
                  onClick={() => void handleFinish()}
                  className="inline-flex items-center gap-2 px-5 py-2 text-xs font-semibold bg-[#E5A93C] text-[#08090C] rounded-full hover:bg-[#eab44f] transition-colors disabled:opacity-40 cursor-pointer"
                >
                  {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  Build my feed ({ratedCount})
                </button>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-x-5 gap-y-7">
              {seeds.map((m) => {
                const cleanTitle = normalizeTitle(m.title);
                const val = ratings[m.id] ?? null;
                return (
                  <div
                    key={m.id}
                    onMouseEnter={() => {
                      if (m.backdrop_url) setAmbientBackdrop(m.backdrop_url);
                    }}
                    className="flex flex-col"
                  >
                    <div
                      className={`rounded-[10px] overflow-hidden border transition-all ${
                        val !== null
                          ? "border-[#E5A93C] shadow-[0_14px_30px_-14px_rgba(229,169,60,0.4)]"
                          : "border-white/10"
                      }`}
                    >
                      <PosterPlate
                        movieId={m.id}
                        title={cleanTitle}
                        year={m.release_year}
                        posterUrl={m.poster_url}
                        genres={m.genres}
                        className="border-0 rounded-none"
                      />
                    </div>
                    <p
                      className="mt-2 text-xs font-medium text-[#F4F2ED] truncate px-0.5"
                      title={cleanTitle}
                    >
                      {cleanTitle}
                    </p>
                    <p className="font-mono text-[10px] tabular-nums text-[#848E9C] px-0.5">
                      {m.release_year || ""}
                    </p>
                    <div className="mt-1.5 flex items-center justify-between px-0.5">
                      <StarRating
                        value={val}
                        onChange={(r) => setRatings((prev) => ({ ...prev, [m.id]: r }))}
                        size="sm"
                      />
                      {val !== null && (
                        <button
                          type="button"
                          onClick={() =>
                            setRatings((prev) => {
                              const next = { ...prev };
                              delete next[m.id];
                              return next;
                            })
                          }
                          className="font-mono text-[10px] text-[#848E9C] hover:text-[#F4F2ED] cursor-pointer"
                        >
                          clear
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
