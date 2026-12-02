import React from "react";
import type { ProgressEvent } from "../types";

interface ProgressBannerProps {
  progress: ProgressEvent;
}

export const ProgressBanner: React.FC<ProgressBannerProps> = ({ progress }) => {
  return (
    <div className="progress-card" role="status" aria-live="polite">
      <div className="progress-header">
        <span>{progress.message}</span>
        <strong>
          {progress.total > 0
            ? `${progress.completed}/${progress.total} (${progress.percent}%)`
            : `${progress.percent}%`}
        </strong>
      </div>
      <div className="progress-track">
        <div
          className="progress-fill"
          style={{ width: `${Math.min(Math.max(progress.percent, 4), 100)}%` }}
        />
      </div>
    </div>
  );
};
