import React from "react";
import type { ShowcaseItem } from "../types";
import { hasUrduScript } from "../utils/language";

interface ShowcaseChipsProps {
  items: ShowcaseItem[];
  activeCacheKey: string | null;
  loadingKey: string | null;
  onSelect: (item: ShowcaseItem) => void;
}

export const ShowcaseChips: React.FC<ShowcaseChipsProps> = ({
  items,
  activeCacheKey,
  loadingKey,
  onSelect,
}) => {
  if (items.length === 0) return null;

  return (
    <section className="showcase-section" aria-label="Pre-run showcase topics">
      <p className="section-label">Instant Showcase Topics (Cached in Firestore)</p>
      <div className="showcase-chips">
        {items.map((item) => {
          const isUrdu = hasUrduScript(item.label);
          const isActive = activeCacheKey === item.cache_key;
          const isLoading = loadingKey === item.cache_key;
          return (
            <button
              key={item.cache_key}
              type="button"
              className={`showcase-chip ${isActive ? "active" : ""}`}
              onClick={() => onSelect(item)}
              disabled={Boolean(loadingKey)}
            >
              <span className="showcase-chip-tag">{item.tag}</span>
              <span className={isUrdu ? "urdu-text" : ""}>
                {isLoading ? "Loading…" : item.label}
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
};
