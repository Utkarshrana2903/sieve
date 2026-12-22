import React, { useState } from "react";
import { Star } from "lucide-react";

interface Props {
  value: number | null;
  onChange: (rating: number) => void;
  size?: "sm" | "md";
  disabled?: boolean;
}

export const StarRating: React.FC<Props> = ({ value, onChange, size = "sm", disabled = false }) => {
  const [hovered, setHovered] = useState<number | null>(null);
  const active = hovered ?? value ?? 0;
  const iconClass = size === "md" ? "h-5 w-5" : "h-3.5 w-3.5";

  return (
    <div
      className="inline-flex items-center gap-0.5"
      onMouseLeave={() => setHovered(null)}
      role="radiogroup"
      aria-label="Rate movie from 1 to 5 stars"
    >
      {[1, 2, 3, 4, 5].map((star) => {
        const filled = star <= active;
        return (
          <button
            key={star}
            type="button"
            disabled={disabled}
            onMouseEnter={() => setHovered(star)}
            onClick={(e) => {
              e.preventDefault();
              e.stopPropagation();
              onChange(star);
            }}
            className="p-0.5 transition-transform duration-150 hover:scale-110 disabled:opacity-40 cursor-pointer"
            aria-label={`Rate ${star} stars`}
          >
            <Star
              className={`${iconClass} ${
                filled ? "text-[#E5A93C] fill-[#E5A93C]" : "text-[#636B78]"
              }`}
              strokeWidth={1.5}
            />
          </button>
        );
      })}
    </div>
  );
};
