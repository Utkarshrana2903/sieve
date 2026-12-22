import React, { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ChevronRight, Loader2 } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { api, ApiError } from "../api/client";
import { useAuth } from "../context/AuthContext";
import { useToast } from "../context/ToastContext";
import { normalizeTitle } from "../utils/format";
import { tryTmdbProxyFallback } from "../utils/media";

interface Props {
  mode: "login" | "register";
}

interface BackdropSlide {
  id: number;
  title: string;
  year: number | null;
  backdropUrl: string;
}

export const AuthPage: React.FC<Props> = ({ mode }) => {
  const { login, register } = useAuth();
  const { pushToast } = useToast();
  const navigate = useNavigate();
  const reduced = Boolean(useReducedMotion());

  const [email, setEmail] = useState("");
  const [username, setUsername] = useState("");
  const [identifier, setIdentifier] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const [slides, setSlides] = useState<BackdropSlide[]>([]);
  const [slideIdx, setSlideIdx] = useState(0);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [popRes, trendRes] = await Promise.all([
          api.browseMovies({ sort: "popular", page_size: 60 }).catch(() => null),
          api.browseMovies({ sort: "trending", page_size: 40 }).catch(() => null),
        ]);
        if (!active) return;

        const seenIds = new Set<number>();
        const seenUrls = new Set<string>();
        const pool: BackdropSlide[] = [];

        for (const m of [...(popRes?.items ?? []), ...(trendRes?.items ?? [])]) {
          if (!m.backdrop_url || seenIds.has(m.id) || seenUrls.has(m.backdrop_url)) continue;
          seenIds.add(m.id);
          seenUrls.add(m.backdrop_url);
          pool.push({
            id: m.id,
            title: normalizeTitle(m.title),
            year: m.release_year,
            backdropUrl: m.backdrop_url,
          });
        }

        for (let i = pool.length - 1; i > 0; i--) {
          const j = Math.floor(Math.random() * (i + 1));
          [pool[i], pool[j]] = [pool[j], pool[i]];
        }

        setSlides(pool.slice(0, 20));
        setSlideIdx(0);
      } catch {
        // gracefully keep darkroom gradient backdrop
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (reduced || slides.length <= 1) return;
    const t = window.setInterval(() => {
      setSlideIdx((prev) => (prev + 1) % slides.length);
    }, 7000);
    return () => window.clearInterval(t);
  }, [slides.length, reduced]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      const user =
        mode === "register"
          ? await register(email.trim(), username.trim(), password)
          : await login(identifier.trim(), password);

      pushToast(`Signed in as ${user.username}`, "success");
      navigate(user.onboarding_done ? "/" : "/onboarding", { replace: true });
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Authentication failed. Try again.");
    } finally {
      setSubmitting(false);
    }
  };

  const activeSlide = slides[slideIdx] ?? null;

  return (
    <div className="relative -mt-20 min-h-screen flex items-center justify-center overflow-hidden px-4 pt-24 pb-20">
      {/* Crisp, Prominent Full-Bleed Cinema Backdrop */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        <AnimatePresence mode="wait">
          {activeSlide && (
            <motion.img
              key={activeSlide.id}
              src={activeSlide.backdropUrl}
              alt=""
              onError={(e: React.SyntheticEvent<HTMLImageElement>) => {
                tryTmdbProxyFallback(e.currentTarget, activeSlide.backdropUrl);
              }}
              initial={{ opacity: 0, scale: 1.04 }}
              animate={{ opacity: 0.62, scale: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 1.2, ease: [0.16, 1, 0.3, 1] }}
              className="w-full h-full object-cover"
            />
          )}
        </AnimatePresence>

        <div
          className="absolute inset-0"
          style={{
            background:
              "radial-gradient(52% 58% at 50% 50%, rgba(8,9,12,0.52) 0%, rgba(8,9,12,0.34) 55%, rgba(8,9,12,0.78) 100%)",
          }}
        />
        <div className="absolute inset-0 bg-gradient-to-t from-[#08090C]/90 via-transparent to-[#08090C]/65" />
      </div>

      {/* Centered Liquid Glass Auth Card */}
      <motion.section
        initial={{ opacity: 0, y: 16, scale: 0.98 }}
        animate={{ opacity: 1, y: 0, scale: 1 }}
        transition={{ duration: 0.4, ease: [0.16, 1, 0.3, 1] }}
        className="relative z-10 w-full max-w-[430px] glass-dock rounded-[22px] p-7 sm:p-8 border-white/15 shadow-[0_32px_90px_-18px_rgba(0,0,0,0.92)]"
      >
        <div className="text-center mb-6">
          <h1 className="text-2xl sm:text-[26px] font-semibold text-[#F4F2ED] tracking-tight">
            {mode === "register" ? "Create your account" : "Sign in to Sieve"}
          </h1>
          <p className="text-xs text-[#9CA3AF] mt-1.5">
            {mode === "register"
              ? "Rate 5 films after signup to personalize your feed right away."
              : "Enter your email or username to open your personal queue."}
          </p>
        </div>

        <form onSubmit={handleSubmit} className="space-y-4">
          {mode === "register" ? (
            <>
              <div>
                <label htmlFor="email" className="block text-xs text-[#9CA3AF] mb-1.5">
                  Email
                </label>
                <input
                  id="email"
                  type="email"
                  required
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="you@example.com"
                  className="w-full px-3.5 py-2.5 text-sm bg-black/50 border border-white/14 rounded-[10px] text-[#F4F2ED] placeholder-[#848E9C] focus:outline-none focus:border-[#E5A93C]"
                />
              </div>
              <div>
                <label htmlFor="username" className="block text-xs text-[#9CA3AF] mb-1.5">
                  Username
                </label>
                <input
                  id="username"
                  type="text"
                  required
                  minLength={3}
                  maxLength={64}
                  autoComplete="username"
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  placeholder="your_username"
                  className="w-full px-3.5 py-2.5 text-sm bg-black/50 border border-white/14 rounded-[10px] text-[#F4F2ED] placeholder-[#848E9C] focus:outline-none focus:border-[#E5A93C]"
                />
              </div>
            </>
          ) : (
            <div>
              <label htmlFor="identifier" className="block text-xs text-[#9CA3AF] mb-1.5">
                Email or username
              </label>
              <input
                id="identifier"
                type="text"
                required
                autoComplete="username"
                value={identifier}
                onChange={(e) => setIdentifier(e.target.value)}
                placeholder="you@example.com"
                className="w-full px-3.5 py-2.5 text-sm bg-black/50 border border-white/14 rounded-[10px] text-[#F4F2ED] placeholder-[#848E9C] focus:outline-none focus:border-[#E5A93C]"
              />
            </div>
          )}

          <div>
            <label htmlFor="password" className="block text-xs text-[#9CA3AF] mb-1.5">
              Password
            </label>
            <input
              id="password"
              type="password"
              required
              minLength={mode === "register" ? 8 : 1}
              autoComplete={mode === "register" ? "new-password" : "current-password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder={mode === "register" ? "Minimum 8 characters" : "••••••••"}
              className="w-full px-3.5 py-2.5 text-sm bg-black/50 border border-white/14 rounded-[10px] text-[#F4F2ED] placeholder-[#848E9C] focus:outline-none focus:border-[#E5A93C]"
            />
          </div>

          {error && (
            <div className="p-3 text-xs bg-[#E05A52]/14 border border-[#E05A52]/40 text-[#F4F2ED] rounded-[10px]">
              {error}
            </div>
          )}

          <button
            type="submit"
            disabled={submitting}
            className="w-full inline-flex items-center justify-center gap-2 py-2.5 text-xs font-semibold bg-[#E5A93C] text-[#08090C] rounded-full hover:bg-[#eab44f] transition-colors disabled:opacity-50 cursor-pointer"
          >
            {submitting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            {mode === "register" ? "Create account" : "Sign in"}
          </button>
        </form>

        <div className="mt-5 pt-4 border-t border-white/10 text-center text-xs text-[#9CA3AF]">
          {mode === "register" ? (
            <>
              Already have an account?{" "}
              <Link to="/login" className="text-[#E5A93C] hover:underline font-medium">
                Sign in
              </Link>
            </>
          ) : (
            <>
              New to Sieve?{" "}
              <Link to="/register" className="text-[#E5A93C] hover:underline font-medium">
                Create an account
              </Link>
            </>
          )}
        </div>
      </motion.section>

      {/* Floating "Now Streaming" Cinema HUD Pill */}
      <AnimatePresence mode="wait">
        {activeSlide && (
          <motion.div
            key={`pill-${activeSlide.id}`}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.35, ease: [0.16, 1, 0.3, 1] }}
            className="fixed bottom-6 right-5 sm:right-8 z-20 glass-hud rounded-full pl-3.5 pr-4 py-2 border-white/15 flex items-center gap-3 shadow-[0_18px_45px_-12px_rgba(0,0,0,0.85)]"
          >
            <span className="relative flex h-2 w-2 shrink-0">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#E5A93C] opacity-65" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-[#E5A93C]" />
            </span>

            <div className="flex items-baseline gap-2 min-w-0">
              <span className="font-mono text-[10px] uppercase tracking-wider text-[#E5A93C] shrink-0">
                Now streaming
              </span>
              <span className="text-xs font-medium text-[#F4F2ED] truncate max-w-[180px] sm:max-w-[260px]">
                {activeSlide.title}
              </span>
              {activeSlide.year && (
                <span className="font-mono text-[11px] text-[#9CA3AF] tabular-nums shrink-0">
                  {activeSlide.year}
                </span>
              )}
            </div>

            {slides.length > 1 && (
              <div className="hidden sm:flex items-center gap-1.5 pl-2.5 border-l border-white/12">
                <span className="font-mono text-[10px] tabular-nums text-[#9CA3AF]">
                  {String(slideIdx + 1).padStart(2, "0")}/{String(slides.length).padStart(2, "0")}
                </span>
                <button
                  type="button"
                  onClick={() => setSlideIdx((prev) => (prev + 1) % slides.length)}
                  aria-label="Next backdrop"
                  title="Next film"
                  className="p-0.5 rounded-full text-[#9CA3AF] hover:text-[#E5A93C] transition-colors cursor-pointer"
                >
                  <ChevronRight className="h-3.5 w-3.5" strokeWidth={2} />
                </button>
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};
