import React, { useRef } from "react";
import { motion, useMotionTemplate, useMotionValue, useReducedMotion, useSpring } from "motion/react";
import { PosterPlate } from "./PosterPlate";

interface Props {
  movieId: number;
  title: string;
  year: number | null;
  posterUrl: string | null;
  genres?: string[];
  className?: string;
  isCharging?: boolean;
  isDwelling?: boolean;
  dwellDurationMs?: number;
}

export const TiltPoster: React.FC<Props> = ({
  movieId,
  title,
  year,
  posterUrl,
  genres,
  className = "",
  isCharging = false,
  isDwelling = false,
  dwellDurationMs = 700,
}) => {
  const ref = useRef<HTMLDivElement | null>(null);
  const reduced = useReducedMotion();

  const rawX = useMotionValue(0);
  const rawY = useMotionValue(0);
  const glareX = useMotionValue(50);
  const glareY = useMotionValue(30);

  const rotateX = useSpring(rawX, { stiffness: 220, damping: 22, mass: 0.6 });
  const rotateY = useSpring(rawY, { stiffness: 220, damping: 22, mass: 0.6 });
  const sheen = useMotionTemplate`radial-gradient(280px circle at ${glareX}% ${glareY}%, rgba(255,255,255,0.24), transparent 65%)`;

  const handleMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (reduced || !ref.current) return;
    const rect = ref.current.getBoundingClientRect();
    const px = (e.clientX - rect.left) / rect.width;
    const py = (e.clientY - rect.top) / rect.height;
    rawY.set((px - 0.5) * 14);
    rawX.set((0.5 - py) * 12);
    glareX.set(px * 100);
    glareY.set(py * 100);
  };

  const handleLeave = () => {
    rawX.set(0);
    rawY.set(0);
    glareX.set(50);
    glareY.set(30);
  };

  return (
    <div style={{ perspective: 1100 }} className={className}>
      <motion.div
        ref={ref}
        onMouseMove={handleMove}
        onMouseLeave={handleLeave}
        style={reduced ? undefined : { rotateX, rotateY, transformStyle: "preserve-3d" }}
        animate={{ scale: isDwelling ? 1.03 : 1 }}
        transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
        className={`relative rounded-[12px] p-1.5 glass-hud transition-shadow duration-300 ${
          isDwelling
            ? "border-[#E5A93C]/50 shadow-[0_42px_90px_-14px_rgba(0,0,0,0.98),0_0_70px_-16px_rgba(229,169,60,0.38)]"
            : "shadow-[0_34px_72px_-16px_rgba(0,0,0,0.96),0_14px_30px_-10px_rgba(0,0,0,0.88),0_0_55px_-20px_rgba(229,169,60,0.22)]"
        }`}
      >
        <div className="relative overflow-hidden rounded-[8px]">
          <PosterPlate
            movieId={movieId}
            title={title}
            year={year}
            posterUrl={posterUrl}
            genres={genres}
            className="border-0 rounded-[8px]"
          />

          {!reduced && (
            <motion.div
              style={{ background: sheen }}
              className="pointer-events-none absolute inset-0 opacity-70 mix-blend-overlay"
            />
          )}

          {/* Subtle 2px gold dwell-charge line along bottom edge */}
          <div className="pointer-events-none absolute inset-x-0 bottom-0 h-[2.5px] bg-black/30 overflow-hidden">
            <motion.div
              initial={false}
              animate={{
                scaleX: isDwelling ? 1 : isCharging ? 1 : 0,
                opacity: isDwelling || isCharging ? 1 : 0,
              }}
              transition={
                isDwelling
                  ? { duration: 0.12 }
                  : isCharging
                  ? { duration: dwellDurationMs / 1000, ease: "linear" }
                  : { duration: 0.16 }
              }
              style={{ transformOrigin: "left center" }}
              className="h-full w-full bg-gradient-to-r from-[#B4841E] via-[#E5A93C] to-[#F4F2ED]"
            />
          </div>
        </div>
      </motion.div>
    </div>
  );
};
