import React from "react";
import { motion } from "motion/react";

interface Props {
  isCharging: boolean;
  isActive?: boolean;
  durationMs?: number;
  className?: string;
}

export const DwellChargeBar: React.FC<Props> = ({
  isCharging,
  isActive = false,
  durationMs = 680,
  className = "",
}) => (
  <div
    className={`pointer-events-none absolute inset-x-0 bottom-0 h-[2.5px] bg-black/35 overflow-hidden z-20 ${className}`}
  >
    <motion.div
      initial={false}
      animate={{
        scaleX: isActive || isCharging ? 1 : 0,
        opacity: isActive || isCharging ? 1 : 0,
      }}
      transition={
        isActive
          ? { duration: 0.12 }
          : isCharging
          ? { duration: durationMs / 1000, ease: "linear" }
          : { duration: 0.14 }
      }
      style={{ transformOrigin: "left center" }}
      className="h-full w-full bg-gradient-to-r from-[#B4841E] via-[#E5A93C] to-[#F4F2ED]"
    />
  </div>
);
