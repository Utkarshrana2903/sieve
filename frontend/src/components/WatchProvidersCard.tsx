import React, { useEffect, useMemo, useState } from "react";
import { ArrowUpRight, RefreshCw, Tv } from "lucide-react";
import { api } from "../api/client";
import { tryTmdbProxyFallback } from "../utils/media";
import type { MovieWatchProvidersResponse, WatchProviderPublic } from "../types/api";

interface Props {
  movieId: number;
  movieTitle: string;
}

const REGIONS = [
  { code: "IN", label: "IN" },
  { code: "US", label: "US" },
  { code: "GB", label: "UK" },
] as const;

function resolveProviderUrl(
  providerName: string,
  movieTitle: string,
  region: string
): { href: string; tooltip: string } {
  const name = providerName.toLowerCase();
  const q = encodeURIComponent(movieTitle);
  const jwRegion = region === "GB" ? "uk" : region.toLowerCase();
  const justWatchUrl = `https://www.justwatch.com/${jwRegion}/search?q=${q}`;

  const direct = (href: string, label = providerName) => ({
    href,
    tooltip: `Search "${movieTitle}" on ${label}`,
  });

  // Add-on channels live inside their host storefront
  if (name.includes("amazon channel")) {
    return direct(`https://www.primevideo.com/search/ref=atv_nb_sr?phrase=${q}`, "Prime Video");
  }
  if (name.includes("apple tv channel")) {
    return direct(`https://tv.apple.com/search?term=${q}`, "Apple TV");
  }
  if (name.includes("roku premium channel")) {
    return direct(`https://therokuchannel.roku.com/search/${q}`, "The Roku Channel");
  }

  // Major global & Indian OTT platforms
  if (name.includes("netflix")) {
    return direct(`https://www.netflix.com/search?q=${q}`);
  }
  if (name.includes("prime video") || name.includes("amazon prime")) {
    return direct(`https://www.primevideo.com/search/ref=atv_nb_sr?phrase=${q}`);
  }
  if (name.includes("amazon video")) {
    if (region === "US") {
      return direct(`https://www.amazon.com/s?k=${q}&i=instant-video`, "Amazon Video");
    }
    if (region === "GB") {
      return direct(`https://www.amazon.co.uk/s?k=${q}&i=instant-video`, "Amazon Video");
    }
    return direct(`https://www.primevideo.com/search/ref=atv_nb_sr?phrase=${q}`, "Prime Video Store");
  }
  if (name.includes("jiohotstar") || name.includes("hotstar") || name.includes("jiocinema")) {
    return direct(`https://www.hotstar.com/in/explore?search_query=${q}`, "JioHotstar");
  }
  if (name.includes("apple tv")) {
    return direct(`https://tv.apple.com/search?term=${q}`);
  }
  if (name.includes("youtube tv")) {
    return direct(`https://tv.youtube.com/search/${q}`);
  }
  if (name.includes("youtube")) {
    return direct(`https://www.youtube.com/results?search_query=${q}+movie`);
  }
  if (name.includes("google play")) {
    return direct(`https://play.google.com/store/search?q=${q}&c=movies`);
  }
  if (name.includes("disney plus") || name.includes("disney+")) {
    return {
      href: "https://www.disneyplus.com/search",
      tooltip: `Open Disney+ to search for "${movieTitle}"`,
    };
  }
  if (name.includes("hbo") || /\bmax\b/.test(name)) {
    return {
      href: "https://www.max.com/",
      tooltip: `Open Max to search for "${movieTitle}"`,
    };
  }
  if (name.includes("paramount")) {
    return direct(`https://www.paramountplus.com/search/?q=${q}`);
  }
  if (name.includes("hulu")) {
    return direct(`https://www.hulu.com/search?q=${q}`);
  }
  if (name.includes("peacock")) {
    return direct(`https://www.peacocktv.com/search?q=${q}`);
  }
  if (name.includes("mubi")) {
    return direct(`https://mubi.com/en/search/films?query=${q}`);
  }
  if (name.includes("crunchyroll")) {
    return direct(`https://www.crunchyroll.com/search?q=${q}`);
  }
  if (name.includes("zee5")) {
    return direct(`https://www.zee5.com/search?q=${q}`);
  }
  if (name.includes("sonyliv") || name.includes("sony liv")) {
    return {
      href: "https://www.sonyliv.com/",
      tooltip: `Open SonyLIV to search for "${movieTitle}"`,
    };
  }
  if (name.includes("lionsgate")) {
    return {
      href: "https://lionsgateplay.com/",
      tooltip: `Open Lionsgate Play to search for "${movieTitle}"`,
    };
  }
  if (name.includes("vi movies")) {
    return {
      href: "https://moviesandtv.myvi.in/",
      tooltip: `Open Vi Movies & TV to search for "${movieTitle}"`,
    };
  }
  if (name.includes("airtel xstream")) {
    return {
      href: "https://www.airtelxstream.in/",
      tooltip: `Open Airtel Xstream Play to search for "${movieTitle}"`,
    };
  }
  if (name.includes("mx player")) {
    return {
      href: "https://www.mxplayer.in/",
      tooltip: `Open MX Player to search for "${movieTitle}"`,
    };
  }

  return {
    href: justWatchUrl,
    tooltip: `Find "${movieTitle}" on JustWatch`,
  };
}

const ProviderPill: React.FC<{
  provider: WatchProviderPublic;
  href: string;
  tooltip: string;
  badge?: string;
}> = ({ provider, href, tooltip, badge }) => (
  <a
    href={href}
    target="_blank"
    rel="noreferrer"
    title={tooltip}
    className="group/prov inline-flex items-center gap-2 pl-1.5 pr-2.5 py-1 rounded-[10px] bg-white/[0.06] border border-white/10 hover:border-[#E5A93C]/50 hover:bg-white/[0.1] transition-colors"
  >
    {provider.logo_url ? (
      <img
        src={provider.logo_url}
        alt={provider.provider_name}
        className="h-6 w-6 rounded-[6px] object-cover shrink-0 border border-white/15"
        onError={(e) => { tryTmdbProxyFallback(e.currentTarget, provider.logo_url); }}
      />
    ) : (
      <span className="h-6 w-6 rounded-[6px] bg-white/10 flex items-center justify-center font-mono text-[10px] text-[#E5A93C] shrink-0">
        {provider.provider_name.slice(0, 2).toUpperCase()}
      </span>
    )}
    <span className="text-xs text-[#F4F2ED] truncate max-w-[140px]">
      {provider.provider_name}
    </span>
    {badge && (
      <span className="text-[9px] font-mono uppercase px-1.5 py-0.5 rounded bg-[#5BA882]/18 text-[#5BA882]">
        {badge}
      </span>
    )}
    <ArrowUpRight
      className="h-3 w-3 text-[#636B78] group-hover/prov:text-[#E5A93C] shrink-0 transition-colors"
      strokeWidth={1.7}
    />
  </a>
);

export const WatchProvidersCard: React.FC<Props> = ({ movieId, movieTitle }) => {
  const [region, setRegionState] = useState<string>(() => {
    try {
      const saved = localStorage.getItem("sieve_watch_region");
      return saved === "US" || saved === "GB" || saved === "IN" ? saved : "IN";
    } catch {
      return "IN";
    }
  });
  const setRegion = (next: string) => {
    setRegionState(next);
    try {
      localStorage.setItem("sieve_watch_region", next);
    } catch {
      // ignore storage errors
    }
  };
  const [data, setData] = useState<MovieWatchProvidersResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [retryKey, setRetryKey] = useState(0);

  useEffect(() => {
    let active = true;
    setLoading(true);
    (async () => {
      try {
        const res = await api.movieWatchProviders(movieId, region);
        if (active) setData(res);
      } catch {
        if (active) {
          setData({
            movie_id: movieId,
            status: "backend_unreachable",
            tmdb_id: null,
            region,
            available_regions: [],
            link: null,
            stream: [],
            free: [],
            rent: [],
            buy: [],
          });
        }
      } finally {
        if (active) setLoading(false);
      }
    })();
    return () => {
      active = false;
    };
  }, [movieId, region, retryKey]);

  const rentOrBuy = useMemo(() => {
    if (!data) return [];
    const map = new Map<number, WatchProviderPublic>();
    [...data.rent, ...data.buy].forEach((p) => {
      if (!map.has(p.provider_id)) map.set(p.provider_id, p);
    });
    return Array.from(map.values()).slice(0, 6);
  }, [data]);

  const streamList = data?.stream.slice(0, 6) ?? [];
  const freeList = data?.free.slice(0, 4) ?? [];
  const hasAny = streamList.length > 0 || freeList.length > 0 || rentOrBuy.length > 0;
  const status = data?.status ?? "ok";

  const fallbackRegion =
    status === "ok" && !hasAny && data?.available_regions.length
      ? REGIONS.find((r) => r.code !== region && data.available_regions.includes(r.code))
      : undefined;

  const justWatchSearchUrl = `https://www.justwatch.com/${
    region === "GB" ? "uk" : region.toLowerCase()
  }/search?q=${encodeURIComponent(movieTitle)}`;

  return (
    <div className="bento-tile rounded-[16px] p-4 space-y-3.5">
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-xs font-medium text-[#F4F2ED]">
          <Tv className="h-3.5 w-3.5 text-[#E5A93C]" strokeWidth={1.7} />
          Available on
        </span>

        <div className="inline-flex items-center p-0.5 rounded-full bg-black/45 border border-white/10">
          {REGIONS.map((r) => {
            const active = region === r.code;
            return (
              <button
                key={r.code}
                type="button"
                onClick={() => setRegion(r.code)}
                className={`px-2 py-0.5 rounded-full font-mono text-[10px] transition-colors cursor-pointer ${
                  active
                    ? "bg-[#E5A93C] text-[#08090C] font-semibold"
                    : "text-[#9CA3AF] hover:text-[#F4F2ED]"
                }`}
              >
                {r.label}
              </button>
            );
          })}
        </div>
      </div>

      {loading && (
        <div className="space-y-2 py-1">
          <div className="h-8 w-full rounded-[10px] bg-white/[0.05] animate-pulse" />
          <div className="h-8 w-3/4 rounded-[10px] bg-white/[0.04] animate-pulse" />
        </div>
      )}

      {!loading && hasAny && (
        <div className="space-y-3">
          {(streamList.length > 0 || freeList.length > 0) && (
            <div className="space-y-1.5">
              <span className="font-mono text-[10px] uppercase tracking-wider text-[#636B78]">
                Stream
              </span>
              <div className="flex flex-wrap gap-1.5">
                {streamList.map((p) => {
                  const target = resolveProviderUrl(p.provider_name, movieTitle, region);
                  return (
                    <ProviderPill
                      key={`s-${p.provider_id}`}
                      provider={p}
                      href={target.href}
                      tooltip={target.tooltip}
                    />
                  );
                })}
                {freeList.map((p) => {
                  const target = resolveProviderUrl(p.provider_name, movieTitle, region);
                  return (
                    <ProviderPill
                      key={`f-${p.provider_id}`}
                      provider={p}
                      href={target.href}
                      tooltip={target.tooltip}
                      badge="Free"
                    />
                  );
                })}
              </div>
            </div>
          )}

          {rentOrBuy.length > 0 && (
            <div className="space-y-1.5">
              <span className="font-mono text-[10px] uppercase tracking-wider text-[#636B78]">
                Rent or buy
              </span>
              <div className="flex flex-wrap gap-1.5">
                {rentOrBuy.map((p) => {
                  const target = resolveProviderUrl(p.provider_name, movieTitle, region);
                  return (
                    <ProviderPill
                      key={`r-${p.provider_id}`}
                      provider={p}
                      href={target.href}
                      tooltip={target.tooltip}
                    />
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}

      {!loading && !hasAny && (
        <div className="space-y-2.5 py-1">
          {status === "network_error" ? (
            <>
              <p className="text-xs text-[#E5A93C] leading-relaxed">
                Could not reach TMDB for live streaming availability (check DNS / WARP).
              </p>
              <button
                type="button"
                onClick={() => setRetryKey((k) => k + 1)}
                className="inline-flex items-center gap-1.5 text-[11px] font-medium text-[#F4F2ED] hover:text-[#E5A93C] cursor-pointer"
              >
                <RefreshCw className="h-3 w-3" />
                Retry lookup
              </button>
            </>
          ) : status === "missing_token" || status === "invalid_token" ? (
            <p className="text-xs text-[#E5A93C] leading-relaxed">
              TMDB API token missing or invalid in <code className="font-mono">.env</code>.
            </p>
          ) : status === "backend_unreachable" ? (
            <p className="text-xs text-[#E5A93C] leading-relaxed">
              Restart backend (<code className="font-mono">:8000</code>) to enable live streaming listings.
            </p>
          ) : (
            <>
              <p className="text-xs text-[#9CA3AF] leading-relaxed">
                Not listed on major streaming services in{" "}
                {REGIONS.find((r) => r.code === region)?.label ?? region} right now.
              </p>
              {fallbackRegion && (
                <button
                  type="button"
                  onClick={() => setRegion(fallbackRegion.code)}
                  className="text-[11px] font-medium text-[#E5A93C] hover:underline cursor-pointer"
                >
                  Check {fallbackRegion.label} availability →
                </button>
              )}
            </>
          )}
        </div>
      )}

      <div className="pt-2.5 border-t border-white/8 flex items-center justify-between gap-2 text-[10px] text-[#636B78]">
        <span>
          Data via JustWatch ·{" "}
          <a
            href={data?.link || "https://www.themoviedb.org/"}
            target="_blank"
            rel="noreferrer"
            className="hover:text-[#9CA3AF] transition-colors"
          >
            TMDB
          </a>
        </span>
        <a
          href={justWatchSearchUrl}
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-0.5 text-[#9CA3AF] hover:text-[#E5A93C] transition-colors"
        >
          Compare links
          <ArrowUpRight className="h-3 w-3" strokeWidth={1.7} />
        </a>
      </div>
    </div>
  );
};
