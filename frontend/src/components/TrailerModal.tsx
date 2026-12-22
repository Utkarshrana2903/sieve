import React, { useEffect, useState } from "react";
import { ExternalLink, Play, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import type { MovieVideoPublic } from "../types/api";

interface Props {
  open: boolean;
  movieTitle: string;
  videos: MovieVideoPublic[];
  initialVideo: MovieVideoPublic | null;
  onClose: () => void;
}

export const TrailerModal: React.FC<Props> = ({
  open,
  movieTitle,
  videos,
  initialVideo,
  onClose,
}) => {
  const [selected, setSelected] = useState<MovieVideoPublic | null>(initialVideo);

  useEffect(() => {
    if (open) {
      setSelected(initialVideo ?? videos[0] ?? null);
    }
  }, [open, initialVideo, videos]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const active = selected ?? initialVideo ?? videos[0] ?? null;

  return (
    <AnimatePresence>
      {open && active && (
        <motion.div
          key="trailer-lightbox"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          onClick={onClose}
          className="fixed inset-0 z-50 bg-[#050608]/84 backdrop-blur-xl flex items-center justify-center p-4 sm:p-6"
          role="dialog"
          aria-modal="true"
          aria-label={`${movieTitle} trailer`}
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.94, y: 18 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.95, y: 12 }}
            transition={{ type: "spring", stiffness: 280, damping: 26 }}
            onClick={(e: React.MouseEvent) => e.stopPropagation()}
            className="w-full max-w-[1040px] glass-dock rounded-[20px] overflow-hidden border-[#E5A93C]/30 shadow-[0_44px_110px_-20px_rgba(0,0,0,0.98)]"
          >
            {/* Header */}
            <div className="px-5 py-3.5 border-b border-white/10 flex items-center justify-between gap-4">
              <div className="min-w-0 flex items-center gap-2.5">
                <span className="h-7 w-7 rounded-full bg-[#E5A93C]/18 border border-[#E5A93C]/45 flex items-center justify-center text-[#E5A93C] shrink-0">
                  <Play className="h-3.5 w-3.5 fill-[#E5A93C]" />
                </span>
                <div className="min-w-0">
                  <p className="text-sm font-semibold text-[#F4F2ED] truncate">{movieTitle}</p>
                  <p className="text-[11px] text-[#9CA3AF] truncate">{active.name}</p>
                </div>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                <a
                  href={`https://www.youtube.com/watch?v=${active.key}`}
                  target="_blank"
                  rel="noreferrer"
                  className="hidden sm:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-white/[0.06] border border-white/12 text-[11px] text-[#F4F2ED] hover:border-[#E5A93C]/50 hover:text-[#E5A93C] transition-colors"
                >
                  Open on YouTube
                  <ExternalLink className="h-3 w-3" strokeWidth={1.7} />
                </a>
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Close trailer"
                  className="p-2 rounded-full bg-black/45 border border-white/12 text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25 cursor-pointer"
                >
                  <X className="h-4 w-4" strokeWidth={1.8} />
                </button>
              </div>
            </div>

            {/* Locked 16:9 Video Frame */}
            <div className="relative aspect-[16/9] bg-black">
              <iframe
                key={active.key}
                src={`https://www.youtube-nocookie.com/embed/${active.key}?autoplay=1&rel=0&modestbranding=1`}
                title={active.name}
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                allowFullScreen
                className="w-full h-full border-0"
              />
            </div>

            {/* Switcher Strip (if multiple official videos exist) */}
            {videos.length > 1 && (
              <div className="px-5 py-3 border-t border-white/10 flex items-center gap-2 overflow-x-auto no-scrollbar">
                {videos.map((v) => {
                  const isActive = v.id === active.id;
                  return (
                    <button
                      key={v.id}
                      type="button"
                      onClick={() => setSelected(v)}
                      className={`px-3 py-1.5 rounded-full text-xs shrink-0 border transition-colors cursor-pointer ${
                        isActive
                          ? "bg-[#E5A93C] border-[#E5A93C] text-[#08090C] font-semibold"
                          : "bg-white/[0.04] border-white/10 text-[#9CA3AF] hover:text-[#F4F2ED] hover:border-white/25"
                      }`}
                    >
                      {v.type} · {v.name}
                    </button>
                  );
                })}
              </div>
            )}
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};
