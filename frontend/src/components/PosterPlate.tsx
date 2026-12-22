import { tryTmdbProxyFallback } from "../utils/media";
﻿import React, { useState } from "react";

interface Props {
  movieId: number;
  title: string;
  year: number | null;
  posterUrl: string | null;
  genres?: string[];
  className?: string;
}

const PLATE_STOCKS = [
  "bg-[#171A21]",
  "bg-[#1B1917]",
  "bg-[#161C1D]",
  "bg-[#1C181C]",
  "bg-[#171B18]",
];

export function formatMovieTitle(title: string, year: number | null): { cleanTitle: string; yearLabel: string } {
  const trimmed = title.trim();
  const hasTrailingYear = /\(\d{4}\)\s*$/.test(trimmed);
  if (hasTrailingYear) {
    return { cleanTitle: trimmed.replace(/\s*\(\d{4}\)\s*$/, ""), yearLabel: year ? String(year) : "" };
  }
  return { cleanTitle: trimmed, yearLabel: year ? String(year) : "" };
}

export const PosterPlate: React.FC<Props> = ({
  movieId,
  title,
  year,
  posterUrl,
  genres = [],
  className = "",
}) => {
  const [imgFailed, setImgFailed] = useState(false);
  const { cleanTitle, yearLabel } = formatMovieTitle(title, year);
  const stock = PLATE_STOCKS[Math.abs(movieId) % PLATE_STOCKS.length];

  if (posterUrl && !imgFailed) {
    return (
      <div className={`relative aspect-[2/3] w-full overflow-hidden rounded-[2px] bg-[#15181E] border border-white/8 ${className}`}>
        <img
          src={posterUrl}
          alt={cleanTitle}
          loading="lazy"
          onError={(e) => { if (!tryTmdbProxyFallback(e.currentTarget, posterUrl)) setImgFailed(true); }}
          className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-[1.02]"
        />
      </div>
    );
  }

  return (
    <div
      className={`relative aspect-[2/3] w-full overflow-hidden rounded-[2px] ${stock} border border-white/10 p-3.5 flex flex-col justify-between select-none ${className}`}
    >
      <div className="flex items-center justify-between text-[10px] font-mono tabular-nums text-[#636B78] border-b border-white/8 pb-1.5">
        <span>#{String(movieId).padStart(6, "0")}</span>
        <span>{yearLabel || "ARCHIVE"}</span>
      </div>
      <div className="my-auto py-2">
        <p
          className="text-[19px] leading-[1.15] text-[#F1EFEA]/90 line-clamp-4"
          style={{ fontFamily: "var(--font-plate)" }}
        >
          {cleanTitle}
        </p>
      </div>
      <div className="text-[10px] text-[#9CA3AF]/70 truncate border-t border-white/8 pt-1.5">
        {genres.slice(0, 2).join(" · ") || "Catalog plate"}
      </div>
    </div>
  );
};
