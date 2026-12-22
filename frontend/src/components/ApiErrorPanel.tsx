import React from "react";
import { AlertCircle, RefreshCw } from "lucide-react";

interface Props {
  title?: string;
  message: string;
  onRetry?: () => void;
}

export const ApiErrorPanel: React.FC<Props> = ({
  title = "Unable to load this section",
  message,
  onRetry,
}) => (
  <div className="bg-[#15181E] border border-white/10 p-6 rounded-[4px] max-w-xl">
    <div className="flex items-start gap-3">
      <AlertCircle className="h-4 w-4 text-[#D9534F] mt-0.5 shrink-0" strokeWidth={1.5} />
      <div className="flex-1">
        <h2 className="text-sm font-medium text-[#F1EFEA]">{title}</h2>
        <p className="text-xs text-[#9CA3AF] mt-1">{message}</p>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="mt-4 inline-flex items-center gap-1.5 px-3 py-1.5 text-xs border border-white/12 rounded-[4px] text-[#F1EFEA] hover:border-[#E5A93C]/60 hover:text-[#E5A93C] transition-colors cursor-pointer"
          >
            <RefreshCw className="h-3.5 w-3.5" strokeWidth={1.5} />
            Retry request
          </button>
        )}
      </div>
    </div>
  </div>
);
