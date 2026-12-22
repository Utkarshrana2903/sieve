import React, { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import {
  ArrowUpRight,
  Bookmark,
  Check,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import {
  AnimatePresence,
  motion,
  MotionValue,
  useMotionValue,
  useReducedMotion,
  useSpring,
  useTransform,
  useVelocity,
} from "motion/react";
import { api } from "../api/client";
import type { RecommendedMoviePublic } from "../types/api";
import { humanizeReason, normalizeTitle } from "../utils/format";
import { PosterPlate } from "./PosterPlate";
import { StarRating } from "./StarRating";

interface Props {
  items: RecommendedMoviePublic[];
  ratingsMap: Record<number, number>;
  watchlistMap: Record<number, "planned" | "watched">;
  refreshing: boolean;
  onRate: (movieId: number, rating: number) => void;
  onToggleWatchlist: (movieId: number) => void;
}

interface SpatialCardProps {
  item: RecommendedMoviePublic;
  index: number;
  activeIdx: number;
  smoothPos: MotionValue<number>;
  velocityLean: MotionValue<number>;
  userRating: number | null;
  reduced: boolean;
  didDragRef: React.MutableRefObject<boolean>;
  onSelect: (index: number) => void;
}

const SpatialCard: React.FC<SpatialCardProps> = ({
  item,
  index,
  activeIdx,
  smoothPos,
  velocityLean,
  userRating,
  reduced,
  didDragRef,
  onSelect,
}) => {
  const isCenter = index === activeIdx;
  const title = normalizeTitle(item.movie.title);

  // Continuous horizontal curved-arc displacement from center
  const x = useTransform(smoothPos, (pos) => {
    const d = index - pos;
    const abs = Math.abs(d);
    if (abs > 5.5) return Math.sign(d) * 1200;
    return Math.sign(d) * (abs * 276 - Math.pow(Math.min(abs, 4.5), 1.62) * 28);
  });

  // Subtle vertical cinema arch as cards recede into the wings
  const y = useTransform(smoothPos, (pos) => {
    const abs = Math.min(Math.abs(index - pos), 4.2);
    return abs * abs * 4.5;
  });

  // Curved cylindrical inward rotation + kinetic swipe-velocity lean
  const rotateY = useTransform([smoothPos, velocityLean], (values: number[]) => {
    const pos = values[0];
    const lean = reduced ? 0 : values[1];
    const d = index - pos;
    const base = Math.max(-46, Math.min(46, -d * 21));
    return base + lean;
  });

  // Subtle kinetic Z-tilt during high-velocity flicks
  const rotateZ = useTransform(velocityLean, (lean) => (reduced ? 0 : lean * 0.22));

  // Scale peak at center, smooth perspective falloff on wings
  const scale = useTransform(smoothPos, (pos) => {
    const abs = Math.min(Math.abs(index - pos), 4.2);
    return Math.max(0.56, 1.06 - Math.pow(abs, 0.8) * 0.21);
  });

  // Depth fade so distant ranks dissolve cleanly into the room
  const opacity = useTransform(smoothPos, (pos) => {
    const abs = Math.abs(index - pos);
    if (abs > 3.7) return 0;
    return Math.max(0.14, 1 - abs * 0.26);
  });

  const zIndex = useTransform(smoothPos, (pos) => Math.round(50 - Math.abs(index - pos) * 10));

  return (
    <motion.div
      style={{
        x,
        y,
        rotateY,
        rotateZ,
        scale,
        opacity,
        zIndex,
        transformStyle: "preserve-3d",
      }}
      className="absolute left-1/2 top-1/2 -ml-[115px] sm:-ml-[126px] -mt-[190px] sm:-mt-[208px] w-[230px] sm:w-[252px] will-change-transform"
    >
      <div
        onClick={() => {
          if (didDragRef.current) return;
          if (!isCenter) onSelect(index);
        }}
        className={`group relative rounded-[12px] p-1.5 transition-all duration-300 ${
          isCenter
            ? "glass-hud border-[#E5A93C]/45 shadow-[0_38px_82px_-16px_rgba(0,0,0,0.98),0_0_68px_-18px_rgba(229,169,60,0.34)]"
            : "bg-[#10131A]/70 border border-white/10 hover:border-white/25 cursor-pointer shadow-[0_24px_50px_-18px_rgba(0,0,0,0.9)]"
        }`}
      >
        {/* Quiet floating rank badge */}
        <div className="pointer-events-none absolute top-3.5 left-3.5 z-20 flex items-center gap-1.5">
          <span
            className={`font-mono text-[10px] tabular-nums px-2 py-0.5 rounded-full backdrop-blur-md border ${
              isCenter
                ? "bg-[#E5A93C] border-[#E5A93C] text-[#08090C] font-semibold"
                : "bg-[#08090C]/75 border-white/15 text-[#F4F2ED]"
            }`}
          >
            #{String(item.rank).padStart(2, "0")}
          </span>
          {userRating !== null && (
            <span className="font-mono text-[10px] tabular-nums px-2 py-0.5 rounded-full bg-[#08090C]/80 backdrop-blur-md border border-[#E5A93C]/40 text-[#E5A93C]">
              ★ {userRating.toFixed(0)}
            </span>
          )}
        </div>

        <div className="relative overflow-hidden rounded-[8px]">
          {isCenter ? (
            <Link
              to={`/movies/${item.movie.id}`}
              draggable={false}
              onClick={(e) => {
                if (didDragRef.current) {
                  e.preventDefault();
                  return;
                }
                void api.logEvent(item.movie.id, "detail_view", {
                  source: "for_you_spatial_stage",
                  rank: item.rank,
                });
              }}
              className="block"
            >
              <PosterPlate
                movieId={item.movie.id}
                title={title}
                year={item.movie.release_year}
                posterUrl={item.movie.poster_url}
                genres={item.movie.genres}
                className="border-0 rounded-none"
              />
            </Link>
          ) : (
            <div className="brightness-[0.68] saturate-[0.82] group-hover:brightness-90 group-hover:saturate-100 transition-all duration-300">
              <PosterPlate
                movieId={item.movie.id}
                title={title}
                year={item.movie.release_year}
                posterUrl={item.movie.poster_url}
                genres={item.movie.genres}
                className="border-0 rounded-none"
              />
            </div>
          )}

          {/* Subtle glass top-edge reflection */}
          <div
            className="pointer-events-none absolute inset-0"
            style={{
              background:
                "linear-gradient(155deg, rgba(255,255,255,0.14) 0%, transparent 32%, transparent 72%, rgba(0,0,0,0.45) 100%)",
            }}
          />
        </div>
      </div>

      {/* Subtle title caption beneath wings; center film uses the main glass dock */}
      <p
        className={`mt-2.5 text-center text-xs truncate px-2 transition-opacity duration-300 ${
          isCenter ? "opacity-0" : "opacity-65 text-[#9CA3AF]"
        }`}
      >
        {title}
      </p>
    </motion.div>
  );
};

export const CinemaReelDeck: React.FC<Props> = ({
  items,
  ratingsMap,
  watchlistMap,
  refreshing,
  onRate,
  onToggleWatchlist,
}) => {
  const reduced = Boolean(useReducedMotion());
  const stageRef = useRef<HTMLDivElement | null>(null);
  const bezelRef = useRef<HTMLDivElement | null>(null);

  const [activeIdx, setActiveIdx] = useState(0);
  const [isDragging, setIsDragging] = useState(false);
  const [hoveredTick, setHoveredTick] = useState<number | null>(null);

  // Continuous virtual index drives both 3D arc and kinetic velocity lean
  const rawPos = useMotionValue(0);
  const smoothPos = useSpring(rawPos, { stiffness: 210, damping: 27, mass: 0.85 });
  const posVelocity = useVelocity(smoothPos);
  const rawLean = useTransform(posVelocity, [-7, 0, 7], [13, 0, -13]);
  const velocityLean = useSpring(rawLean, { stiffness: 240, damping: 26 });

  // Giant background rank numeral parallax shift
  const numeralParallaxX = useTransform(smoothPos, (pos) => {
    const frac = Math.round(pos) - pos;
    return frac * 160;
  });

  // Gesture tracking refs
  const didDragRef = useRef(false);
  const dragStartXRef = useRef(0);
  const dragStartPosRef = useRef(0);
  const wheelSettleTimerRef = useRef<number | null>(null);
  const wheelStartIdxRef = useRef(0);
  const wheelDeltaSumRef = useRef(0);
  const touchStartXRef = useRef<number | null>(null);
  const touchStartYRef = useRef<number | null>(null);
  const touchStartPosRef = useRef(0);

  const maxIdx = Math.max(0, items.length - 1);

  const clampIdx = useCallback(
    (idx: number) => Math.max(0, Math.min(maxIdx, idx)),
    [maxIdx]
  );

  const goTo = useCallback(
    (idx: number) => {
      const target = clampIdx(idx);
      rawPos.set(target);
      setActiveIdx(target);
    },
    [clampIdx, rawPos]
  );

  // Sync activeIdx whenever the spring crosses the midpoint to a new film
  useEffect(() => {
    const unsub = smoothPos.on("change", (v) => {
      const nearest = clampIdx(Math.round(v));
      setActiveIdx((prev) => (prev === nearest ? prev : nearest));
    });
    return () => unsub();
  }, [smoothPos, clampIdx]);

  // Clamp cleanly if Top 20 switches to Top 10 or feed reloads
  useEffect(() => {
    if (items.length === 0) return;
    const current = rawPos.get();
    if (current > maxIdx) {
      rawPos.set(maxIdx);
      setActiveIdx(maxIdx);
    }
  }, [items.length, maxIdx, rawPos]);

  // Non-passive horizontal two-finger trackpad wheel handler (blocks browser back/forward)
  useEffect(() => {
    const el = stageRef.current;
    if (!el || items.length <= 1) return;

    const onWheel = (e: WheelEvent) => {
      if (Math.abs(e.deltaX) <= Math.abs(e.deltaY) || Math.abs(e.deltaX) < 2) {
        return;
      }
      e.preventDefault();

      if (wheelSettleTimerRef.current === null) {
        wheelStartIdxRef.current = clampIdx(Math.round(rawPos.get()));
        wheelDeltaSumRef.current = 0;
      } else {
        window.clearTimeout(wheelSettleTimerRef.current);
      }

      wheelDeltaSumRef.current += e.deltaX;
      const next = Math.max(-0.32, Math.min(maxIdx + 0.32, rawPos.get() + e.deltaX / 245));
      rawPos.set(next);

      wheelSettleTimerRef.current = window.setTimeout(() => {
        wheelSettleTimerRef.current = null;
        let target = Math.round(rawPos.get());
        // If user made a crisp short flick that didn't cross 0.5, advance 1 card anyway
        if (target === wheelStartIdxRef.current && Math.abs(wheelDeltaSumRef.current) > 36) {
          target += wheelDeltaSumRef.current > 0 ? 1 : -1;
        }
        rawPos.set(clampIdx(target));
      }, 125);
    };

    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      el.removeEventListener("wheel", onWheel);
      if (wheelSettleTimerRef.current !== null) {
        window.clearTimeout(wheelSettleTimerRef.current);
        wheelSettleTimerRef.current = null;
      }
    };
  }, [items.length, maxIdx, clampIdx, rawPos]);

  // Mouse drag-to-scrub with elastic bounds + velocity inertia snap
  const handleMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (e.button !== 0) return;
    setIsDragging(true);
    didDragRef.current = false;
    dragStartXRef.current = e.clientX;
    dragStartPosRef.current = rawPos.get();
  };

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!isDragging) return;
    const dx = e.clientX - dragStartXRef.current;
    if (Math.abs(dx) > 6) {
      didDragRef.current = true;
    }
    let next = dragStartPosRef.current - dx / 255;
    if (next < 0) next *= 0.25;
    else if (next > maxIdx) next = maxIdx + (next - maxIdx) * 0.25;
    rawPos.set(next);
  };

  const handleMouseEnd = () => {
    if (!isDragging) return;
    setIsDragging(false);
    const projected = rawPos.get() + posVelocity.get() * 0.13;
    rawPos.set(clampIdx(Math.round(projected)));
    window.setTimeout(() => {
      didDragRef.current = false;
    }, 40);
  };

  // Mobile touch horizontal swipe
  const handleTouchStart = (e: React.TouchEvent<HTMLDivElement>) => {
    if (e.touches.length === 0) return;
    touchStartXRef.current = e.touches[0].clientX;
    touchStartYRef.current = e.touches[0].clientY;
    touchStartPosRef.current = rawPos.get();
  };

  const handleTouchMove = (e: React.TouchEvent<HTMLDivElement>) => {
    if (touchStartXRef.current === null || touchStartYRef.current === null) return;
    const dx = e.touches[0].clientX - touchStartXRef.current;
    const dy = e.touches[0].clientY - touchStartYRef.current;
    if (Math.abs(dx) > Math.abs(dy) && Math.abs(dx) > 8) {
      let next = touchStartPosRef.current - dx / 220;
      if (next < 0) next *= 0.25;
      else if (next > maxIdx) next = maxIdx + (next - maxIdx) * 0.25;
      rawPos.set(next);
    }
  };

  const handleTouchEnd = () => {
    if (touchStartXRef.current === null) return;
    touchStartXRef.current = null;
    touchStartYRef.current = null;
    const projected = rawPos.get() + posVelocity.get() * 0.12;
    rawPos.set(clampIdx(Math.round(projected)));
  };

  // Watch-bezel hover/scrub math
  const computeBezelIndex = (clientX: number): number => {
    const el = bezelRef.current;
    if (!el || items.length <= 1) return 0;
    const rect = el.getBoundingClientRect();
    const ratio = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    return Math.round(ratio * maxIdx);
  };

  if (items.length === 0) return null;

  const safeIdx = clampIdx(activeIdx);
  const activeItem = items[safeIdx];
  const activeTitle = normalizeTitle(activeItem.movie.title);
  const activeRating = ratingsMap[activeItem.movie.id] ?? null;
  const activeWatchlist = watchlistMap[activeItem.movie.id] ?? null;
  const previewItem = hoveredTick !== null ? items[clampIdx(hoveredTick)] : null;

  return (
    <div
      className={`relative w-full overflow-hidden border-y border-white/8 transition-opacity duration-200 ${
        refreshing ? "opacity-65" : "opacity-100"
      }`}
    >
      {/* LAYER 0: FULL-BLEED LIVING 16:9 BACKDROP (crossfades smoothly with active film) */}
      <AnimatePresence mode="wait">
        {activeItem.movie.backdrop_url && (
          <motion.img
            key={`stage-bg-${activeItem.movie.id}`}
            src={activeItem.movie.backdrop_url}
            alt=""
            initial={{ opacity: 0, scale: 1.06 }}
            animate={{ opacity: 0.34, scale: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.55, ease: [0.16, 1, 0.3, 1] }}
            className="pointer-events-none absolute inset-0 h-full w-full object-cover blur-[6px]"
          />
        )}
      </AnimatePresence>

      {/* Atmospheric Darkroom Vignette + Warm Center Projection Pool */}
      <div className="pointer-events-none absolute inset-0 bg-gradient-to-b from-[#08090C] via-[#08090C]/55 to-[#08090C]" />
      <div
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            "radial-gradient(48% 58% at 50% 42%, rgba(229,169,60,0.14), transparent 72%)",
        }}
      />
      <div
        className="pointer-events-none absolute inset-0"
        style={{
          background:
            "linear-gradient(90deg, #08090C 0%, transparent 16%, transparent 84%, #08090C 100%)",
        }}
      />

      {/* LAYER 1: GIANT PARALLAX RANK NUMERAL FLOATING BEHIND CENTER POSTER */}
      <div className="pointer-events-none absolute inset-x-0 top-[40%] -translate-y-1/2 flex justify-center overflow-hidden">
        <motion.span
          style={{ x: reduced ? 0 : numeralParallaxX }}
          className="depth-wordmark text-[clamp(10rem,26vw,22rem)] text-[#F4F2ED] opacity-[0.045] tabular-nums select-none"
        >
          {String(activeItem.rank).padStart(2, "0")}
        </motion.span>
      </div>

      {/* LAYER 2: 3D CYLINDRICAL SPATIAL POSTER STAGE */}
      <div
        ref={stageRef}
        tabIndex={0}
        role="region"
        aria-label="Ranked recommendations 3D stage"
        onKeyDown={(e) => {
          if (e.key === "ArrowRight") {
            e.preventDefault();
            goTo(safeIdx + 1);
          } else if (e.key === "ArrowLeft") {
            e.preventDefault();
            goTo(safeIdx - 1);
          }
        }}
        onMouseDown={handleMouseDown}
        onMouseMove={handleMouseMove}
        onMouseUp={handleMouseEnd}
        onMouseLeave={handleMouseEnd}
        onTouchStart={handleTouchStart}
        onTouchMove={handleTouchMove}
        onTouchEnd={handleTouchEnd}
        style={{ perspective: 1350 }}
        className={`relative z-10 h-[440px] sm:h-[490px] w-full select-none overscroll-x-contain focus:outline-none ${
          isDragging ? "cursor-grabbing" : "cursor-grab"
        }`}
      >
        {items.map((item, idx) => (
          <SpatialCard
            key={item.movie.id}
            item={item}
            index={idx}
            activeIdx={safeIdx}
            smoothPos={smoothPos}
            velocityLean={velocityLean}
            userRating={ratingsMap[item.movie.id] ?? null}
            reduced={reduced}
            didDragRef={didDragRef}
            onSelect={goTo}
          />
        ))}
      </div>

      {/* LAYER 3: FLOATING WATCH-BEZEL LIQUID GLASS DOCK */}
      <div className="relative z-20 max-w-[1060px] mx-auto px-4 sm:px-6 pb-10 -mt-3">
        <div className="glass-dock rounded-[18px] px-5 py-4 space-y-4">
          {/* Precision Lens-Ring / Watch-Bezel Tick Scrubber */}
          <div className="relative pt-1">
            {/* Floating hover preview above the bezel */}
            <AnimatePresence>
              {previewItem && hoveredTick !== null && (
                <motion.div
                  initial={{ opacity: 0, y: 4 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: 4 }}
                  transition={{ duration: 0.14 }}
                  style={{
                    left: `${maxIdx > 0 ? (hoveredTick / maxIdx) * 100 : 50}%`,
                  }}
                  className="pointer-events-none absolute -top-9 -translate-x-1/2 z-30 whitespace-nowrap px-2.5 py-1 rounded-full bg-[#181C26]/95 border border-white/15 text-[11px] text-[#F4F2ED] shadow-xl"
                >
                  <span className="font-mono text-[#E5A93C] mr-1.5">
                    #{String(previewItem.rank).padStart(2, "0")}
                  </span>
                  {normalizeTitle(previewItem.movie.title)}
                </motion.div>
              )}
            </AnimatePresence>

            <div
              ref={bezelRef}
              onMouseMove={(e) => {
                const idx = computeBezelIndex(e.clientX);
                setHoveredTick(idx);
                if (e.buttons === 1) {
                  goTo(idx);
                }
              }}
              onMouseLeave={() => setHoveredTick(null)}
              onClick={(e) => goTo(computeBezelIndex(e.clientX))}
              className="h-9 flex items-end justify-between gap-1 cursor-pointer select-none px-1"
              aria-label="Scrub ranked films"
            >
              {items.map((it, idx) => {
                const isActive = idx === safeIdx;
                const distFromHover =
                  hoveredTick !== null ? Math.abs(idx - hoveredTick) : 99;
                const distFromActive = Math.abs(idx - safeIdx);

                // Smooth Gaussian magnification like a watch bezel / lens ring
                let heightPx = 10;
                if (isActive) {
                  heightPx = 28;
                } else if (distFromHover === 0) {
                  heightPx = 26;
                } else if (distFromHover === 1) {
                  heightPx = 20;
                } else if (distFromHover === 2) {
                  heightPx = 15;
                } else if (distFromActive === 1) {
                  heightPx = 16;
                }

                return (
                  <button
                    key={it.movie.id}
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      goTo(idx);
                    }}
                    aria-label={`Jump to #${it.rank} ${normalizeTitle(it.movie.title)}`}
                    className="flex-1 h-full flex items-end justify-center pb-1 cursor-pointer focus:outline-none"
                  >
                    <span
                      style={{ height: `${heightPx}px` }}
                      className={`w-[2.5px] rounded-full transition-all duration-150 ${
                        isActive
                          ? "bg-[#E5A93C] shadow-[0_0_12px_rgba(229,169,60,0.9)]"
                          : distFromHover <= 1
                          ? "bg-[#F4F2ED]/85"
                          : idx < safeIdx
                          ? "bg-[#E5A93C]/35"
                          : "bg-white/20"
                      }`}
                    />
                  </button>
                );
              })}
            </div>
          </div>

          {/* Active Film Readout + Actions */}
          <div className="pt-3 border-t border-white/10 flex flex-wrap items-center justify-between gap-4">
            <AnimatePresence mode="wait">
              <motion.div
                key={`dock-info-${activeItem.movie.id}`}
                initial={{ opacity: 0, y: 4 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: -4 }}
                transition={{ duration: 0.18 }}
                className="min-w-0 flex-1 space-y-1"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-xs tabular-nums text-[#E5A93C] font-semibold">
                    #{String(activeItem.rank).padStart(2, "0")}
                  </span>
                  <h3 className="text-base sm:text-lg font-semibold text-[#F4F2ED] truncate">
                    {activeTitle}
                  </h3>
                  {activeItem.movie.release_year && (
                    <span className="font-mono text-xs text-[#636B78] tabular-nums">
                      {activeItem.movie.release_year}
                    </span>
                  )}
                  {activeItem.movie.genres.slice(0, 3).map((g) => (
                    <span
                      key={g}
                      className="hidden md:inline px-2 py-0.5 text-[10px] rounded-full bg-white/[0.06] border border-white/10 text-[#9CA3AF]"
                    >
                      {g}
                    </span>
                  ))}
                </div>
                <p className="text-xs text-[#9CA3AF] truncate">
                  {humanizeReason(activeItem.reason)}
                </p>
              </motion.div>
            </AnimatePresence>

            <div className="flex flex-wrap items-center gap-2 shrink-0">
              {/* Step Arrows */}
              <div className="inline-flex items-center rounded-full bg-black/35 border border-white/10 p-0.5">
                <button
                  type="button"
                  onClick={() => goTo(safeIdx - 1)}
                  disabled={safeIdx === 0}
                  className="p-1.5 rounded-full text-[#F4F2ED] hover:bg-white/10 disabled:opacity-30 cursor-pointer transition-colors"
                  aria-label="Previous film"
                >
                  <ChevronLeft className="h-3.5 w-3.5" strokeWidth={1.8} />
                </button>
                <button
                  type="button"
                  onClick={() => goTo(safeIdx + 1)}
                  disabled={safeIdx >= maxIdx}
                  className="p-1.5 rounded-full text-[#F4F2ED] hover:bg-white/10 disabled:opacity-30 cursor-pointer transition-colors"
                  aria-label="Next film"
                >
                  <ChevronRight className="h-3.5 w-3.5" strokeWidth={1.8} />
                </button>
              </div>

              {/* Rate */}
              <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-black/35 border border-white/10">
                <span className="text-[11px] text-[#9CA3AF]">
                  {activeRating !== null ? `Rated ${activeRating.toFixed(0)}★` : "Rate"}
                </span>
                <StarRating
                  value={activeRating}
                  onChange={(r) => onRate(activeItem.movie.id, r)}
                  size="sm"
                />
              </div>

              {/* Watchlist */}
              <button
                type="button"
                onClick={() => onToggleWatchlist(activeItem.movie.id)}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs rounded-full bg-white/[0.06] border border-white/12 text-[#F4F2ED] hover:border-[#E5A93C]/50 transition-colors cursor-pointer"
              >
                {activeWatchlist === "watched" ? (
                  <Check className="h-3.5 w-3.5 text-[#5BA882]" strokeWidth={2} />
                ) : (
                  <Bookmark
                    className={`h-3.5 w-3.5 ${
                      activeWatchlist ? "fill-[#E5A93C] text-[#E5A93C]" : ""
                    }`}
                    strokeWidth={1.6}
                  />
                )}
                {activeWatchlist ? "Saved" : "Watchlist"}
              </button>

              {/* View film */}
              <Link
                to={`/movies/${activeItem.movie.id}`}
                className="inline-flex items-center gap-1 px-4 py-2 text-xs font-semibold bg-[#E5A93C] text-[#08090C] rounded-full hover:bg-[#eab44f] transition-colors"
              >
                View film
                <ArrowUpRight className="h-3.5 w-3.5" strokeWidth={2} />
              </Link>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
