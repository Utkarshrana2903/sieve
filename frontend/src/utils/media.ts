const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "/api/v1";

export function isTmdbImageUrl(url?: string | null): boolean {
  return Boolean(url && url.startsWith("https://image.tmdb.org/t/p/"));
}

export function getMediaProxyUrl(url: string): string {
  return `${API_BASE}/media/tmdb?url=${encodeURIComponent(url)}`;
}

/**
 * One-shot fallback: if direct image.tmdb.org fails (for example due to ISP filtering),
 * retry once through Sieve's disk-cached FastAPI media proxy.
 */
export function tryTmdbProxyFallback(
  img: HTMLImageElement,
  originalUrl?: string | null
): boolean {
  if (!originalUrl || !isTmdbImageUrl(originalUrl)) return false;
  if (img.dataset.sieveProxyTried === "1") return false;
  img.dataset.sieveProxyTried = "1";
  img.src = getMediaProxyUrl(originalUrl);
  return true;
}
