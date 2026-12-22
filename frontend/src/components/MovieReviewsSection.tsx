import React, { useEffect, useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  ExternalLink,
  MessageSquarePlus,
  PenLine,
  Star,
  Trash2,
} from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { api, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import { useToast } from "../context/ToastContext";
import type { MovieReviewPublic, MovieReviewsResponse } from "../types/api";
import { StarRating } from "./StarRating";

interface Props {
  movieId: number;
  movieTitle: string;
  userRating: number | null;
  onUserRatingSynced?: (rating: number) => void;
}

const INITIAL_VISIBLE = 3;
const EXCERPT_CHARS = 360;

type ReviewSort = "featured" | "highest" | "newest";

function formatReviewDate(iso: string | null): string {
  if (!iso) return "";
  const dt = new Date(iso);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleDateString("en-US", {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function normalizedRating(r: MovieReviewPublic): number {
  if (r.rating === null) return -1;
  return r.rating_scale > 0 ? r.rating / r.rating_scale : r.rating / 5;
}

function cleanReviewText(raw: string): string {
  return raw
    .replace(/\r\n/g, "\n")
    .replace(/\*\*(.*?)\*\*/g, "$1")
    .replace(/__(.*?)__/g, "$1")
    .replace(/<\/?[^>]+(>|$)/g, "")
    .trim();
}

export const MovieReviewsSection: React.FC<Props> = ({
  movieId,
  movieTitle,
  userRating,
  onUserRatingSynced,
}) => {
  const { user } = useAuth();
  const { pushToast } = useToast();

  const [data, setData] = useState<MovieReviewsResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [expandedAll, setExpandedAll] = useState(false);
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [sortBy, setSortBy] = useState<ReviewSort>("featured");

  // Inline composer state
  const [composerOpen, setComposerOpen] = useState(false);
  const [draftTitle, setDraftTitle] = useState("");
  const [draftContent, setDraftContent] = useState("");
  const [draftRating, setDraftRating] = useState<number | null>(userRating);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    setDraftRating((prev) => (prev === null ? userRating : prev));
  }, [userRating]);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setExpandedAll(false);
    setExpandedIds({});
    setComposerOpen(false);
    setSortBy("featured");

    (async () => {
      try {
        const res = await api.movieReviews(movieId);
        if (!active) return;
        setData(res);
      } catch {
        if (!active) return;
        setData({
          movie_id: movieId,
          total_count: 0,
          sieve_count: 0,
          tmdb_count: 0,
          items: [],
        });
      } finally {
        if (active) setLoading(false);
      }
    })();

    return () => {
      active = false;
    };
  }, [movieId]);

  const myReview = useMemo(() => {
    if (!user || !data) return null;
    return (
      data.items.find(
        (r) => r.source === "sieve" && r.author_user_id === user.id
      ) ?? null
    );
  }, [data, user]);

  const openComposer = () => {
    if (myReview) {
      setDraftTitle(myReview.title ?? "");
      setDraftContent(myReview.content);
      setDraftRating(myReview.rating ?? userRating);
    } else {
      setDraftTitle("");
      setDraftContent("");
      setDraftRating(userRating);
    }
    setComposerOpen(true);
  };

  const handlePublish = async (e: React.FormEvent) => {
    e.preventDefault();
    if (draftContent.trim().length < 4) {
      pushToast("Write at least a few words before publishing.", "error");
      return;
    }
    setSaving(true);
    try {
      const saved = await api.upsertMovieReview(movieId, {
        rating: draftRating,
        title: draftTitle.trim() || null,
        content: draftContent.trim(),
      });
      if (draftRating !== null) {
        onUserRatingSynced?.(draftRating);
      }
      setData((prev) => {
        if (!prev) {
          return {
            movie_id: movieId,
            total_count: 1,
            sieve_count: 1,
            tmdb_count: 0,
            items: [saved],
          };
        }
        const filtered = prev.items.filter((it) => it.id !== saved.id);
        const nextItems = [saved, ...filtered];
        const nextSieve = nextItems.filter((it) => it.source === "sieve").length;
        const nextTmdb = nextItems.filter((it) => it.source === "tmdb").length;
        return {
          ...prev,
          total_count: nextItems.length,
          sieve_count: nextSieve,
          tmdb_count: nextTmdb,
          items: nextItems,
        };
      });
      setComposerOpen(false);
      pushToast(myReview ? "Review updated" : "Review published", "success");
    } catch (err) {
      pushToast(
        err instanceof ApiError ? err.detail : "Could not publish review.",
        "error"
      );
    } finally {
      setSaving(false);
    }
  };

  const handleDeleteMine = async () => {
    if (!myReview) return;
    setSaving(true);
    try {
      await api.deleteMovieReview(movieId);
      setData((prev) => {
        if (!prev) return prev;
        const nextItems = prev.items.filter((it) => it.id !== myReview.id);
        return {
          ...prev,
          total_count: nextItems.length,
          sieve_count: nextItems.filter((it) => it.source === "sieve").length,
          tmdb_count: nextItems.filter((it) => it.source === "tmdb").length,
          items: nextItems,
        };
      });
      setComposerOpen(false);
      pushToast("Review removed", "info");
    } catch (err) {
      pushToast(
        err instanceof ApiError ? err.detail : "Could not delete review.",
        "error"
      );
    } finally {
      setSaving(false);
    }
  };

  const sortedItems = useMemo(() => {
    const list = [...(data?.items ?? [])];
    if (sortBy === "featured") return list;

    if (sortBy === "highest") {
      return list.sort((a, b) => normalizedRating(b) - normalizedRating(a));
    }
    return list.sort((a, b) => {
      const ta = a.created_at ? new Date(a.created_at).getTime() : 0;
      const tb = b.created_at ? new Date(b.created_at).getTime() : 0;
      return tb - ta;
    });
  }, [data, sortBy]);

  const visibleItems = expandedAll
    ? sortedItems
    : sortedItems.slice(0, INITIAL_VISIBLE);
  const hiddenCount = Math.max(0, sortedItems.length - INITIAL_VISIBLE);

  return (
    <section
      aria-label="User reviews"
      className="max-w-[1680px] mx-auto px-5 sm:px-8 lg:px-12 pt-10 pb-4 space-y-5"
    >
      {/* Section Header */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="flex items-center gap-3">
            <h2 className="text-xl sm:text-2xl font-semibold text-[#F4F2ED]">
              User reviews
            </h2>
            {!loading && data && data.total_count > 0 && (
              <span className="font-mono text-xs tabular-nums px-2.5 py-0.5 rounded-full glass-hud text-[#9CA3AF]">
                {data.total_count}
              </span>
            )}
          </div>
          <p className="text-xs text-[#9CA3AF] mt-1">
            Audience perspectives on {movieTitle} — showing top {Math.min(INITIAL_VISIBLE, sortedItems.length || INITIAL_VISIBLE)} first.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Compact Sort Switcher (shown when > 3 reviews) */}
          {sortedItems.length > INITIAL_VISIBLE && (
            <div className="inline-flex items-center p-1 rounded-full glass-hud text-[11px]">
              {(
                [
                  ["featured", "Top"],
                  ["highest", "Highest rated"],
                  ["newest", "Newest"],
                ] as [ReviewSort, string][]
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setSortBy(key)}
                  className={`px-3 py-1 rounded-full transition-colors cursor-pointer ${
                    sortBy === key
                      ? "bg-white/15 text-[#F4F2ED] font-medium"
                      : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          )}

          {user && (
            <button
              type="button"
              onClick={() => (composerOpen ? setComposerOpen(false) : openComposer())}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-medium rounded-full bg-[#E5A93C]/14 border border-[#E5A93C]/45 text-[#E5A93C] hover:bg-[#E5A93C]/24 transition-colors cursor-pointer"
            >
              {myReview ? (
                <>
                  <PenLine className="h-3.5 w-3.5" strokeWidth={1.7} />
                  {composerOpen ? "Close editor" : "Edit your review"}
                </>
              ) : (
                <>
                  <MessageSquarePlus className="h-3.5 w-3.5" strokeWidth={1.7} />
                  {composerOpen ? "Cancel" : "Write a review"}
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {/* Collapsible Inline Review Composer */}
      <AnimatePresence>
        {composerOpen && user && (
          <motion.form
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: "auto" }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
            onSubmit={handlePublish}
            className="overflow-hidden"
          >
            <div className="glass-dock rounded-[16px] p-5 space-y-4 border-[#E5A93C]/30">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <span className="text-xs font-medium text-[#F4F2ED]">
                  {myReview ? "Update your take" : `Share your take on ${movieTitle}`}
                </span>
                <div className="inline-flex items-center gap-2.5 px-3 py-1.5 rounded-full bg-black/45 border border-white/10">
                  <span className="text-[11px] text-[#9CA3AF]">
                    {draftRating !== null ? `Your score · ${draftRating.toFixed(0)}★` : "Add score"}
                  </span>
                  <StarRating
                    value={draftRating}
                    onChange={(r) => setDraftRating(r)}
                    size="sm"
                  />
                </div>
              </div>

              <input
                value={draftTitle}
                onChange={(e) => setDraftTitle(e.target.value)}
                maxLength={140}
                placeholder="Headline (optional) — e.g. Unforgettable pacing and cinematography"
                className="w-full px-4 py-2.5 text-xs bg-black/45 border border-white/12 rounded-[10px] text-[#F4F2ED] placeholder-[#636B78] focus:outline-none focus:border-[#E5A93C]/70"
              />

              <textarea
                value={draftContent}
                onChange={(e) => setDraftContent(e.target.value)}
                rows={4}
                maxLength={4000}
                placeholder="What stood out to you? Direction, performances, atmosphere..."
                className="w-full px-4 py-3 text-sm bg-black/45 border border-white/12 rounded-[10px] text-[#F4F2ED] placeholder-[#636B78] focus:outline-none focus:border-[#E5A93C]/70 resize-y"
              />

              <div className="flex flex-wrap items-center justify-between gap-3">
                <span className="font-mono text-[11px] text-[#636B78] tabular-nums">
                  {draftContent.trim().length} / 4000
                </span>

                <div className="flex items-center gap-2.5">
                  {myReview && (
                    <button
                      type="button"
                      disabled={saving}
                      onClick={() => void handleDeleteMine()}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs rounded-full border border-[#E05A52]/40 text-[#E05A52] hover:bg-[#E05A52]/12 transition-colors cursor-pointer"
                    >
                      <Trash2 className="h-3.5 w-3.5" strokeWidth={1.6} />
                      Delete
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setComposerOpen(false)}
                    className="px-4 py-2 text-xs rounded-full border border-white/12 text-[#9CA3AF] hover:text-[#F4F2ED] cursor-pointer"
                  >
                    Cancel
                  </button>
                  <button
                    type="submit"
                    disabled={saving || draftContent.trim().length < 4}
                    className="px-5 py-2 text-xs font-semibold rounded-full bg-[#E5A93C] text-[#08090C] hover:bg-[#eab44f] disabled:opacity-45 transition-colors cursor-pointer"
                  >
                    {saving ? "Saving..." : myReview ? "Save changes" : "Publish review"}
                  </button>
                </div>
              </div>
            </div>
          </motion.form>
        )}
      </AnimatePresence>

      {/* Loading Skeletons */}
      {loading && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {[0, 1, 2].map((i) => (
            <div
              key={i}
              className="h-44 rounded-[16px] bento-tile animate-pulse p-5"
            />
          ))}
        </div>
      )}

      {/* Empty State */}
      {!loading && sortedItems.length === 0 && (
        <div className="bento-tile rounded-[16px] px-6 py-8 flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <p className="text-sm font-medium text-[#F4F2ED]">
              No audience reviews yet for {movieTitle}
            </p>
            <p className="text-xs text-[#9CA3AF]">
              Be the first Sieve member to leave a short take and help others decide.
            </p>
          </div>
          {user && !composerOpen && (
            <button
              type="button"
              onClick={openComposer}
              className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-full bg-[#E5A93C] text-[#08090C] hover:bg-[#eab44f] transition-colors cursor-pointer"
            >
              <MessageSquarePlus className="h-3.5 w-3.5" strokeWidth={1.8} />
              Write the first review
            </button>
          )}
        </div>
      )}

      {/* Review Cards Grid (Top 3 by default, expandable to all) */}
      {!loading && visibleItems.length > 0 && (
        <div className="space-y-5">
          <motion.div
            layout
            className="grid grid-cols-1 lg:grid-cols-3 gap-4 items-start"
          >
            <AnimatePresence initial={false}>
              {visibleItems.map((rev) => {
                const isMine =
                  Boolean(user) &&
                  rev.source === "sieve" &&
                  rev.author_user_id === user?.id;
                const cleanText = cleanReviewText(rev.content);
                const isLong = cleanText.length > EXCERPT_CHARS;
                const isExpanded = Boolean(expandedIds[rev.id]);
                const shownText =
                  isLong && !isExpanded
                    ? cleanText.slice(0, EXCERPT_CHARS).trimEnd() + "…"
                    : cleanText;
                const dateLabel = formatReviewDate(rev.created_at);
                const initials = rev.author.slice(0, 2).toUpperCase();

                return (
                  <motion.article
                    layout
                    key={rev.id}
                    initial={{ opacity: 0, y: 12 }}
                    animate={{ opacity: 1, y: 0 }}
                    exit={{ opacity: 0, y: -8 }}
                    transition={{ duration: 0.24, ease: [0.16, 1, 0.3, 1] }}
                    className={`bento-tile rounded-[16px] p-5 flex flex-col justify-between gap-4 transition-colors ${
                      isMine ? "border-[#E5A93C]/45 bg-[#E5A93C]/[0.04]" : ""
                    }`}
                  >
                    <div className="space-y-3">
                      {/* Author Header */}
                      <div className="flex items-start justify-between gap-3">
                        <div className="flex items-center gap-3 min-w-0">
                          {rev.avatar_url ? (
                            <img
                              src={rev.avatar_url}
                              alt={rev.author}
                              className="h-9 w-9 rounded-full object-cover border border-white/15 shrink-0"
                            />
                          ) : (
                            <span
                              className={`h-9 w-9 rounded-full flex items-center justify-center font-mono text-[11px] font-semibold shrink-0 border ${
                                rev.source === "sieve"
                                  ? "bg-[#E5A93C]/16 border-[#E5A93C]/45 text-[#E5A93C]"
                                  : "bg-white/[0.06] border-white/15 text-[#F4F2ED]/85"
                              }`}
                            >
                              {initials}
                            </span>
                          )}

                          <div className="min-w-0">
                            <div className="flex items-center gap-2">
                              <p className="text-[13px] font-medium text-[#F4F2ED] truncate">
                                {rev.author}
                              </p>
                              <span
                                className={`text-[10px] px-2 py-0.5 rounded-full shrink-0 ${
                                  isMine
                                    ? "bg-[#E5A93C]/20 text-[#E5A93C] font-medium"
                                    : rev.source === "sieve"
                                    ? "bg-white/10 text-[#F4F2ED]/80"
                                    : "bg-white/[0.05] text-[#9CA3AF]"
                                }`}
                              >
                                {isMine
                                  ? "You"
                                  : rev.source === "sieve"
                                  ? "Sieve"
                                  : "TMDB"}
                              </span>
                            </div>
                            {dateLabel && (
                              <p className="text-[11px] text-[#636B78] mt-0.5">
                                {dateLabel}
                              </p>
                            )}
                          </div>
                        </div>

                        {rev.rating !== null && (
                          <span className="inline-flex items-center gap-1 px-2.5 py-1 rounded-full bg-black/45 border border-white/10 font-mono text-[11px] tabular-nums text-[#F4F2ED] shrink-0">
                            <Star className="h-3 w-3 text-[#E5A93C] fill-[#E5A93C]" />
                            {rev.rating.toFixed(1).replace(/\.0$/, "")}
                            <span className="text-[#636B78]">/{rev.rating_scale}</span>
                          </span>
                        )}
                      </div>

                      {rev.title && (
                        <h3 className="text-sm font-semibold text-[#F4F2ED] leading-snug">
                          {rev.title}
                        </h3>
                      )}

                      <p className="text-[13px] text-[#F4F2ED]/82 leading-relaxed whitespace-pre-line break-words">
                        {shownText}
                      </p>
                    </div>

                    {/* Footer Controls */}
                    {(isLong || rev.url || isMine) && (
                      <div className="pt-2.5 border-t border-white/8 flex items-center justify-between gap-3 text-[11px]">
                        {isLong ? (
                          <button
                            type="button"
                            onClick={() =>
                              setExpandedIds((prev) => ({
                                ...prev,
                                [rev.id]: !prev[rev.id],
                              }))
                            }
                            className="text-[#E5A93C] hover:underline font-medium cursor-pointer"
                          >
                            {isExpanded ? "Show less" : "Read full review"}
                          </button>
                        ) : (
                          <span />
                        )}

                        {isMine && (
                          <button
                            type="button"
                            onClick={openComposer}
                            className="text-[#9CA3AF] hover:text-[#F4F2ED] transition-colors cursor-pointer"
                          >
                            Edit
                          </button>
                        )}

                        {!isMine && rev.url && (
                          <a
                            href={rev.url}
                            target="_blank"
                            rel="noreferrer"
                            className="inline-flex items-center gap-1 text-[#636B78] hover:text-[#F4F2ED] transition-colors"
                          >
                            Source
                            <ExternalLink className="h-3 w-3" strokeWidth={1.6} />
                          </a>
                        )}
                      </div>
                    )}
                  </motion.article>
                );
              })}
            </AnimatePresence>
          </motion.div>

          {/* Expand / Collapse Remaining Reviews Button */}
          {hiddenCount > 0 && (
            <div className="flex justify-center pt-1">
              <button
                type="button"
                onClick={() => setExpandedAll((v) => !v)}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-full glass-dock text-xs font-medium text-[#F4F2ED] hover:border-[#E5A93C]/50 hover:text-[#E5A93C] transition-colors cursor-pointer"
              >
                {expandedAll ? (
                  <>
                    Show top {INITIAL_VISIBLE} reviews
                    <ChevronUp className="h-3.5 w-3.5" strokeWidth={1.8} />
                  </>
                ) : (
                  <>
                    Show {hiddenCount} more {hiddenCount === 1 ? "review" : "reviews"}
                    <ChevronDown className="h-3.5 w-3.5" strokeWidth={1.8} />
                  </>
                )}
              </button>
            </div>
          )}
        </div>
      )}
    </section>
  );
};
