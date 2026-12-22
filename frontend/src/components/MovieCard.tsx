import React from "react";
import { Link } from "react-router-dom";
import { Bookmark, Check } from "lucide-react";
import { motion } from "motion/react";
import { api } from "../api/client";
import { useQuickPeekDwell } from "../hooks/useQuickPeekDwell";
import type { MoviePublic } from "../types/api";
import { normalizeTitle } from "../utils/format";
import { DwellChargeBar } from "./DwellChargeBar";
import { PosterPlate } from "./PosterPlate";

export interface RecommendationMeta {
  rank: number;
  score: number;
  cf_score: number;
  content_score: number;
  badge: string;
  reason: string;
}

interface Props {
  movie: MoviePublic;
  userRating?: number | null;
  watchlistStatus?: "planned" | "watched" | null;
  recMeta?: RecommendationMeta;
  sourceView: string;
  enableQuickPeek?: boolean;
  onHoverMovie?: (movie: MoviePublic) => void;
  onRate?: (movieId: number, rating: number) => void;
  onToggleWatchlist?: (movieId: number) => void;
}

export const MovieCard: React.FC<Props> = ({
  movie,
  userRating = null,
  watchlistStatus = null,
  recMeta,
  sourceView,
  enableQuickPeek = true,
  onHoverMovie,
  onRate,
  onToggleWatchlist,
}) => {
  const cleanTitle = normalizeTitle(movie.title);
  const yearLabel = movie.release_year ? String(movie.release_year) : "";
  const inWatchlist = watchlistStatus !== null;

  const dwell = useQuickPeekDwell({
    movie,
    userRating,
    watchlistStatus,
    reason: recMeta?.reason,
    onRate,
    onToggleWatchlist,
    disabled: !enableQuickPeek,
    onEnter: () => onHoverMovie?.(movie),
  });

  const handleOpen = () => {
    dwell.closePeek();
    void api.logEvent(movie.id, "detail_view", {
      source: sourceView,
      rank: recMeta?.rank ?? null,
    });
  };

  return (
    <motion.article
      layout
      initial={{ opacity: 0, y: 14 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.26, ease: [0.16, 1, 0.3, 1] }}
      whileHover={{ y: -5 }}
      onMouseEnter={dwell.startDwell}
      onMouseLeave={dwell.cancelDwell}
      className="group flex flex-col"
    >
      <div
        className={`relative rounded-[10px] overflow-hidden border transition-all duration-200 shadow-[0_16px_38px_-18px_rgba(0,0,0,0.92)] ${
          dwell.isPeekActive
            ? "border-[#E5A93C]/75 shadow-[0_22px_48px_-14px_rgba(229,169,60,0.32)]"
            : "border-white/10 group-hover:border-[#E5A93C]/50"
        }`}
      >
        <Link
          to={`/movies/${movie.id}`}
          onClick={handleOpen}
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

        {(recMeta || movie.source === "tmdb_live") && (
          <div className="pointer-events-none absolute top-2.5 left-2.5 flex items-center gap-1.5">
            {recMeta && (
              <span className="font-mono text-[10px] tabular-nums px-2 py-0.5 rounded-full bg-[#08090C]/78 backdrop-blur-md border border-white/15 text-[#F4F2ED]">
                #{String(recMeta.rank).padStart(2, "0")}
              </span>
            )}
            {movie.source === "tmdb_live" && (
              <span className="text-[10px] px-2 py-0.5 rounded-full bg-[#E5A93C]/22 backdrop-blur-md border border-[#E5A93C]/45 text-[#E5A93C]">
                New
              </span>
            )}
          </div>
        )}

        <div className="pointer-events-none opacity-0 group-hover:opacity-100 group-focus-within:opacity-100 transition-opacity duration-200 absolute inset-0 bg-gradient-to-t from-[#08090C]/85 via-transparent to-[#08090C]/25 flex flex-col justify-between p-2.5">
          <div className="flex justify-end">
            {onToggleWatchlist && (
              <button
                type="button"
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  dwell.cancelDwell();
                  onToggleWatchlist(movie.id);
                }}
                className={`pointer-events-auto p-1.5 rounded-full backdrop-blur-md border transition-colors cursor-pointer ${
                  inWatchlist
                    ? "bg-[#E5A93C] border-[#E5A93C] text-[#08090C]"
                    : "bg-[#08090C]/75 border-white/20 text-[#F4F2ED] hover:border-[#E5A93C]"
                }`}
                title={inWatchlist ? `In watchlist (${watchlistStatus})` : "Add to watchlist"}
                aria-label={inWatchlist ? "Remove from watchlist" : "Add to watchlist"}
              >
                {watchlistStatus === "watched" ? (
                  <Check className="h-3.5 w-3.5" strokeWidth={2} />
                ) : (
                  <Bookmark
                    className={`h-3.5 w-3.5 ${inWatchlist ? "fill-[#08090C]" : ""}`}
                    strokeWidth={1.6}
                  />
                )}
              </button>
            )}
          </div>

          {dwell.dwellEnabled && (
            <div className="flex items-center justify-between text-[10px] text-[#F4F2ED]/85 px-0.5 pb-0.5">
              <span className="font-mono tracking-wide uppercase text-[#E5A93C]/95">
                Hold to peek
              </span>
              {movie.tmdb_vote_avg ? (
                <span className="font-mono tabular-nums text-[#F4F2ED]/90">
                  ★ {movie.tmdb_vote_avg.toFixed(1)}
                </span>
              ) : null}
            </div>
          )}
        </div>

        {dwell.dwellEnabled && (
          <DwellChargeBar
            isCharging={dwell.isCharging}
            isActive={dwell.isPeekActive}
            durationMs={dwell.chargeDurationMs}
          />
        )}
      </div>

      <div className="mt-2.5 flex items-baseline justify-between gap-2 px-0.5">
        <Link
          to={`/movies/${movie.id}`}
          onClick={handleOpen}
          className="text-[13.5px] font-medium text-[#F4F2ED] group-hover:text-[#E5A93C] transition-colors truncate"
          title={cleanTitle}
        >
          {cleanTitle}
        </Link>
        <span className="font-mono text-[11px] tabular-nums text-[#848E9C] shrink-0">
          {yearLabel}
        </span>
      </div>

      <div className="flex items-center justify-between gap-2 mt-0.5 px-0.5">
        <span className="text-[11px] text-[#9CA3AF] truncate">
          {movie.genres.slice(0, 2).join(" · ") || "—"}
        </span>
        {userRating !== null && (
          <span className="font-mono text-[10px] tabular-nums text-[#E5A93C] shrink-0">
            ★ {userRating.toFixed(0)}
          </span>
        )}
      </div>
    </motion.article>
  );
};
