export function normalizeTitle(rawTitle: string): string {
  const withoutYear = rawTitle.trim().replace(/\s*\(\d{4}\)\s*$/, "");
  const match = withoutYear.match(/^(.+),\s*(The|A|An)$/i);
  if (match) {
    return (match[2] + " " + match[1]).trim();
  }
  return withoutYear;
}

export function formatRuntime(mins?: number | null): string | null {
  if (!mins || mins <= 0) return null;
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  if (h === 0) return m + "m";
  return m > 0 ? h + "h " + m + "m" : h + "h";
}

export function extractAnchorTitle(reason: string): string | null {
  const text = reason.trim();
  const ml1m = text.match(/Matches your\s+[0-9.]+\u2605?\s+interest in\s+(.+)/i);
  if (ml1m) return normalizeTitle(ml1m[1]);

  const ml32m = text.match(/Because you rated\s+(.+?)\s*\([0-9.]+\u2605?\)/i);
  if (ml32m) return normalizeTitle(ml32m[1]);

  return null;
}

export function formatMatchPercent(score: number, strategy?: string): number | null {
  if (!strategy || strategy.includes("cold_start") || strategy.includes("fallback")) {
    return null;
  }
  // ML-32M cosine-blended scores sit ~0.55–0.96; legacy ML-1M z-scores can exceed 1.0
  const normalized =
    score <= 1.0
      ? Math.round(Math.min(99, Math.max(72, score * 106)))
      : Math.round(Math.min(99, Math.max(75, 76 + Math.tanh(score / 3.5) * 23)));
  return normalized;
}

export function humanizeReason(reason: string): string {
  const text = reason.trim();

  const ml1m = text.match(/Matches your\s+([0-9.]+)\u2605?\s+interest in\s+(.+)/i);
  if (ml1m) {
    const stars = Number(ml1m[1]);
    const clean = normalizeTitle(ml1m[2]);
    const starText = stars.toFixed(1).replace(/\.0$/, "");
    return stars >= 4.5
      ? "Because you loved " + clean + "."
      : "Because you rated " + clean + " " + starText + "\u2605.";
  }

  const ml32m = text.match(/Because you rated\s+(.+?)\s*\(([0-9.]+)\u2605?\)/i);
  if (ml32m) {
    const clean = normalizeTitle(ml32m[1]);
    const stars = Number(ml32m[2]);
    const starText = stars.toFixed(1).replace(/\.0$/, "");
    return stars >= 4.5
      ? "Because you loved " + clean + "."
      : "Because you rated " + clean + " " + starText + "\u2605.";
  }

  if (/kick off your taste/i.test(text)) {
    return "Acclaimed cinema essential to kick off your feed.";
  }
  if (/ML-32M viewing profile|E06c/i.test(text)) {
    return "Picked from your long-term viewing history.";
  }
  return text;
}
