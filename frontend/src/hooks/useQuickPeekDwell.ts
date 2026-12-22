import { useCallback, useEffect, useRef, useState } from "react";
import { useQuickPeek, type QuickPeekPayload } from "../context/QuickPeekContext";

const ENABLED_KEY = "sieve_quick_peek_enabled";
const DELAY_KEY = "sieve_quick_peek_delay_ms";
const PREF_EVENT = "sieve:quick-peek-pref-change";

export const DEFAULT_DWELL_MS = 680;

export function getQuickPeekEnabled(): boolean {
  try {
    const raw = localStorage.getItem(ENABLED_KEY);
    return raw === null ? true : raw === "1";
  } catch {
    return true;
  }
}

export function setQuickPeekEnabled(enabled: boolean): void {
  try {
    localStorage.setItem(ENABLED_KEY, enabled ? "1" : "0");
    window.dispatchEvent(new CustomEvent(PREF_EVENT));
  } catch {
    // ignore storage errors
  }
}

export function getQuickPeekDelayMs(): number {
  try {
    const parsed = Number(localStorage.getItem(DELAY_KEY));
    if (Number.isFinite(parsed) && parsed >= 250 && parsed <= 1800) {
      return Math.round(parsed);
    }
  } catch {
    // ignore storage errors
  }
  return DEFAULT_DWELL_MS;
}

export function setQuickPeekDelayMs(ms: number): void {
  try {
    const clamped = Math.max(250, Math.min(1800, Math.round(ms)));
    localStorage.setItem(DELAY_KEY, String(clamped));
    window.dispatchEvent(new CustomEvent(PREF_EVENT));
  } catch {
    // ignore storage errors
  }
}

export function useQuickPeekPreferences() {
  const [enabled, setEnabledState] = useState<boolean>(() => getQuickPeekEnabled());
  const [delayMs, setDelayMsState] = useState<number>(() => getQuickPeekDelayMs());

  useEffect(() => {
    const sync = () => {
      setEnabledState(getQuickPeekEnabled());
      setDelayMsState(getQuickPeekDelayMs());
    };
    window.addEventListener(PREF_EVENT, sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener(PREF_EVENT, sync);
      window.removeEventListener("storage", sync);
    };
  }, []);

  return {
    enabled,
    delayMs,
    setEnabled: setQuickPeekEnabled,
    setDelayMs: setQuickPeekDelayMs,
  };
}

interface Options extends QuickPeekPayload {
  disabled?: boolean;
  onEnter?: () => void;
}

export function useQuickPeekDwell(options: Options) {
  const quickPeek = useQuickPeek();
  const { enabled, delayMs } = useQuickPeekPreferences();
  const [isCharging, setIsCharging] = useState(false);
  const timerRef = useRef<number | null>(null);
  const optionsRef = useRef(options);
  optionsRef.current = options;

  const cancelDwell = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    setIsCharging(false);
  }, []);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  const startDwell = useCallback(() => {
    optionsRef.current.onEnter?.();
    if (optionsRef.current.disabled || !enabled || !quickPeek || quickPeek.isOpen) {
      return;
    }
    cancelDwell();
    setIsCharging(true);
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      setIsCharging(false);
      const latest = optionsRef.current;
      quickPeek.openPeek({
        movie: latest.movie,
        userRating: latest.userRating,
        watchlistStatus: latest.watchlistStatus,
        reason: latest.reason,
        onRate: latest.onRate,
        onToggleWatchlist: latest.onToggleWatchlist,
      });
    }, delayMs);
  }, [enabled, delayMs, quickPeek, cancelDwell]);

  const closePeek = useCallback(() => {
    cancelDwell();
    quickPeek?.closeNow();
  }, [cancelDwell, quickPeek]);

  const isPeekActive = quickPeek?.activeMovieId === options.movie.id;

  return {
    isCharging,
    isPeekActive,
    chargeDurationMs: delayMs,
    dwellEnabled: enabled && !options.disabled,
    startDwell,
    cancelDwell,
    closePeek,
  };
}
