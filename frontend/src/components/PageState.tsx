"use client";

import { AlertCircle, RotateCcw } from "lucide-react";

export function ErrorPanel({
  message,
  onRetry,
}: {
  message: string;
  onRetry: () => void;
}) {
  return (
    <div className="error-panel">
      <h2 className="icon-inline">
        <AlertCircle size={18} strokeWidth={1.75} aria-hidden="true" />
        Could not load data
      </h2>
      <p className="muted">{message}</p>
      <p className="label">
        Check that the Flask API is running on <code>127.0.0.1:5000</code> and try again.
      </p>
      <button type="button" className="btn primary icon-inline" onClick={onRetry}>
        <RotateCcw size={14} strokeWidth={1.75} aria-hidden="true" />
        Try again
      </button>
    </div>
  );
}

export function PageSkeleton({ blocks = 2 }: { blocks?: number }) {
  return (
    <div className="stack" aria-busy="true" aria-label="Loading">
      <div className="skeleton-line" style={{ width: "38%" }} />
      {Array.from({ length: blocks }).map((_, idx) => (
        <div key={idx} className="skeleton-block" />
      ))}
    </div>
  );
}
