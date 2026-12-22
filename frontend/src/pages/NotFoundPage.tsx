import React from "react";
import { Link } from "react-router-dom";

export const NotFoundPage: React.FC = () => (
  <div className="max-w-[1400px] mx-auto px-4 sm:px-6 py-24 flex flex-col items-start">
    <span className="font-mono text-xs tabular-nums text-[#E5A93C] mb-2">404 · route_not_found</span>
    <h1 className="text-3xl font-semibold text-[#F1EFEA] mb-2">This reel is missing from the archive</h1>
    <p className="text-sm text-[#9CA3AF] max-w-md mb-6">
      The page or film record you requested does not exist in this catalog.
    </p>
    <div className="flex items-center gap-3">
      <Link
        to="/"
        className="px-4 py-2 text-xs font-medium bg-[#E5A93C] text-[#0E1013] rounded-[4px] hover:bg-[#d69b2f] transition-colors"
      >
        Back to For You
      </Link>
      <Link
        to="/explore"
        className="px-4 py-2 text-xs text-[#9CA3AF] border border-white/10 rounded-[4px] hover:text-[#F1EFEA] hover:border-white/20 transition-colors"
      >
        Explore 98k catalog
      </Link>
    </div>
  </div>
);
