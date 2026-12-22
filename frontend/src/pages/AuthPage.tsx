import React, { useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ArrowRight, Loader2 } from "lucide-react";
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

const DEMO_PERSONAS = [
  {
    username: "sim_scifi_arjun",
    label: "Arjun — Modern Sci-Fi",
    detail: "6 ratings · includes Dune: Part Two",
    tag: "Sci-Fi",
  },
  {
    username: "sim_anim_sora",
    label: "Sora — Ghibli & Pixar",
    detail: "Loves animation, skips horror",
    tag: "Animation",
  },
  {
    username: "sim_noir_nina",
    label: "Nina — Crime & Thriller",
    detail: "Great for testing variety shifts",
    tag: "Thriller",
  },
  {
    username: "sim_blank_maya",
    label: "Maya — Fresh Account",
    detail: "0 ratings · starter discovery view",
    tag: "New",
  },
];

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

  // Pull real atmospheric cinema stills from the public catalog endpoint
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await api.browseMovies({ sort: "popular", page_size: 10 });
        if (!active) return;
        const found = res.items
          .filter((m) => Boolean(m.backdrop_url))
          .slice(0, 6)
          .map((m) => ({
            id: m.id,
            title: normalizeTitle(m.title),
            year: m.release_year,
            backdropUrl: m.backdrop_url!,
          }));
        setSlides(found);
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

  const handleDemoLogin = async (demoUsername: string) => {
    setError(null);
    setSubmitting(true);
    try {
      const user = await login(demoUsername, "SieveDemo!2026");
      pushToast(`Loaded persona: ${user.username}`, "success");
      navigate("/", { replace: true });
    } catch (err) {
      setError(
        err instanceof ApiError
          ? `${err.detail} (Run 'python -m scripts.simulate_users --keep' to seed demo personas.)`
          : "Could not sign in to demo persona."
      );
    } finally {
      setSubmitting(false);
    }
  };

  const activeSlide = slides[slideIdx] ?? null;

  return (
    <div className="relative -mt-20 min-h-screen flex items-center overflow-hidden pt-24 pb-12">
      {/* Rotating Full-Bleed Cinema Backdrop */}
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
              initial={{ opacity: 0, scale: 1.06 }}
              animate={{ opacity: 0.28, scale: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 1.4, ease: [0.16, 1, 0.3, 1] }}
              className="w-full h-full object-cover blur-[3px]"
            />
          )}
        </AnimatePresence>
        <div className="absolute inset-0 bg-gradient-to-t from-[#08090C] via-[#08090C]/75 to-[#08090C]/70" />
        <div
          className="absolute inset-0"
          style={{
            background:
              "linear-gradient(90deg, rgba(8,9,12,0.92) 0%, rgba(8,9,12,0.6) 50%, rgba(8,9,12,0.92) 100%)",
          }}
        />
      </div>

      {/* Depth-Layered Wordmark */}
      <div className="absolute inset-x-0 top-16 flex justify-center pointer-events-none overflow-hidden">
        <span className="depth-wordmark text-[clamp(7rem,22vw,18rem)] text-[#F4F2ED] opacity-[0.04]">
          SIEVE
        </span>
      </div>

      <div className="relative z-10 max-w-[1440px] w-full mx-auto px-5 sm:px-8 lg:px-12">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 lg:gap-12 items-center">
          {/* Left: Editorial Showcase */}
          <motion.section
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45, ease: [0.16, 1, 0.3, 1] }}
            className="lg:col-span-7 space-y-6"
          >
            <div className="space-y-3.5">
              <span className="inline-flex items-center gap-2 px-3 py-1 rounded-full glass-hud font-mono text-[11px] tabular-nums text-[#E5A93C]">
                98,758 films · Classics to 2026 releases
              </span>
              <h1 className="text-4xl sm:text-5xl lg:text-[54px] font-semibold text-[#F4F2ED] leading-[1.04] tracking-tight">
                Find films worth your night, without endless scrolling.
              </h1>
              <p className="text-sm sm:text-[15px] text-[#9CA3AF] max-w-xl leading-relaxed">
                Rate a handful of favorites and Sieve matches you with movies that share the same
                spirit, directors, and viewer taste — complete with live streaming availability and
                community reviews.
              </p>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
              <div className="bento-tile rounded-[14px] p-4">
                <p className="font-mono text-[10px] text-[#E5A93C]">Catalog</p>
                <p className="text-xl font-semibold tabular-nums text-[#F4F2ED] mt-1">98,758</p>
                <p className="text-[11px] text-[#9CA3AF] mt-1">
                  Timeless archives plus fresh 2024–2026 releases
                </p>
              </div>
              <div className="bento-tile rounded-[14px] p-4">
                <p className="font-mono text-[10px] text-[#A8C7EE]">Personalized</p>
                <p className="text-xl font-semibold text-[#F4F2ED] mt-1">Live tuning</p>
                <p className="text-[11px] text-[#9CA3AF] mt-1">
                  Dial smoothly from comfort picks to bold surprises
                </p>
              </div>
              <div className="bento-tile rounded-[14px] p-4">
                <p className="font-mono text-[10px] text-[#8EE0B5]">Where to watch</p>
                <p className="text-xl font-semibold text-[#F4F2ED] mt-1">Instant</p>
                <p className="text-[11px] text-[#9CA3AF] mt-1">
                  Netflix, Prime Video, JioHotstar, trailers &amp; reviews
                </p>
              </div>
            </div>

            <div className="space-y-2.5">
              <p className="text-xs text-[#9CA3AF]">Jump straight into a demo profile</p>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                {DEMO_PERSONAS.map((p) => (
                  <button
                    key={p.username}
                    type="button"
                    disabled={submitting}
                    onClick={() => void handleDemoLogin(p.username)}
                    className="text-left p-3.5 glass-hud rounded-[12px] hover:border-[#E5A93C]/55 transition-all disabled:opacity-50 cursor-pointer group"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-medium text-[#F4F2ED] group-hover:text-[#E5A93C] transition-colors">
                        {p.label}
                      </span>
                      <span className="inline-flex items-center gap-1 font-mono text-[10px] text-[#9CA3AF]">
                        {p.tag}
                        <ArrowRight className="h-3 w-3 group-hover:translate-x-0.5 transition-transform" />
                      </span>
                    </div>
                    <p className="text-[11px] text-[#9CA3AF] mt-1">{p.detail}</p>
                  </button>
                ))}
              </div>
            </div>

            {activeSlide && (
              <p className="font-mono text-[11px] text-[#848E9C] pt-1">
                Backdrop: {activeSlide.title}
                {activeSlide.year ? ` (${activeSlide.year})` : ""}
              </p>
            )}
          </motion.section>

          {/* Right: Liquid Glass Auth Card */}
          <motion.section
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.45, delay: 0.08, ease: [0.16, 1, 0.3, 1] }}
            className="lg:col-span-5 glass-dock rounded-[20px] p-6 sm:p-8 border-white/12"
          >
            <h2 className="text-2xl font-semibold text-[#F4F2ED]">
              {mode === "register" ? "Create your account" : "Sign in"}
            </h2>
            <p className="text-xs text-[#9CA3AF] mt-1 mb-6">
              {mode === "register"
                ? "Rate 5 starter films after signup to reach Warming Up immediately."
                : "Sign in with your email or username to open your personal queue."}
            </p>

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
                      className="w-full px-3.5 py-2.5 text-sm bg-black/45 border border-white/12 rounded-[10px] text-[#F4F2ED] placeholder-[#848E9C] focus:outline-none focus:border-[#E5A93C]"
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
                      placeholder="cinephile_01"
                      className="w-full px-3.5 py-2.5 text-sm bg-black/45 border border-white/12 rounded-[10px] text-[#F4F2ED] placeholder-[#848E9C] focus:outline-none focus:border-[#E5A93C]"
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
                    placeholder="sim_scifi_arjun"
                    className="w-full px-3.5 py-2.5 text-sm bg-black/45 border border-white/12 rounded-[10px] text-[#F4F2ED] placeholder-[#848E9C] focus:outline-none focus:border-[#E5A93C]"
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
                  className="w-full px-3.5 py-2.5 text-sm bg-black/45 border border-white/12 rounded-[10px] text-[#F4F2ED] placeholder-[#848E9C] focus:outline-none focus:border-[#E5A93C]"
                />
              </div>

              {error && (
                <div className="p-3 text-xs bg-[#E05A52]/12 border border-[#E05A52]/40 text-[#F4F2ED] rounded-[10px]">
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

            <div className="mt-5 pt-4 border-t border-white/10 text-xs text-[#9CA3AF]">
              {mode === "register" ? (
                <>
                  Already have an account?{" "}
                  <Link to="/login" className="text-[#E5A93C] hover:underline">
                    Sign in
                  </Link>
                </>
              ) : (
                <>
                  New to Sieve?{" "}
                  <Link to="/register" className="text-[#E5A93C] hover:underline">
                    Create an account
                  </Link>
                </>
              )}
            </div>
          </motion.section>
        </div>
      </div>
    </div>
  );
};
