import React from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";

interface State {
  hasError: boolean;
  error: Error | null;
}

export class ErrorBoundary extends React.Component<{ children: React.ReactNode }, State> {
  state: State = { hasError: false, error: null };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo): void {
    console.error("Sieve runtime error:", error, info.componentStack);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#0E1013] text-[#F1EFEA] flex items-center justify-center p-6">
          <div className="max-w-lg w-full bg-[#15181E] border border-white/10 p-6 rounded-[4px]">
            <div className="flex items-center gap-2.5 text-[#D9534F] mb-3">
              <AlertTriangle className="h-4 w-4" strokeWidth={1.5} />
              <span className="font-mono text-xs tabular-nums">runtime_exception</span>
            </div>
            <h1 className="text-xl font-semibold mb-2">Something interrupted this view</h1>
            <p className="text-sm text-[#9CA3AF] mb-4">
              The interface hit an unexpected state. Reloading resets the view without affecting your saved ratings or watchlist.
            </p>
            {this.state.error?.message && (
              <pre className="bg-[#0E1013] border border-white/8 p-3 text-xs font-mono text-[#9CA3AF] overflow-x-auto mb-5 rounded-[2px]">
                {this.state.error.message}
              </pre>
            )}
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => window.location.reload()}
                className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium bg-[#E5A93C] text-[#0E1013] rounded-[4px] hover:bg-[#d69b2f] transition-colors cursor-pointer"
              >
                <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.5} />
                Reload application
              </button>
              <a
                href="/"
                className="px-3.5 py-2 text-xs text-[#9CA3AF] border border-white/10 rounded-[4px] hover:text-[#F1EFEA] hover:border-white/20 transition-colors"
              >
                Return to For You
              </a>
            </div>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
