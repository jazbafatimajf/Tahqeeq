import React from "react";
import { Search, ShieldCheck } from "lucide-react";
import type { DepthType, ModeType } from "../types";
import { hasUrduScript } from "../utils/language";

interface ConfirmationBoxProps {
  mode: ModeType;
  depth: DepthType;
  transcript: string;
  englishQuery: string;
  isSearching: boolean;
  onTranscriptChange: (val: string) => void;
  onEnglishQueryChange: (val: string) => void;
  onRunSearch: () => void;
}

export const ConfirmationBox: React.FC<ConfirmationBoxProps> = ({
  mode,
  depth,
  transcript,
  englishQuery,
  isSearching,
  onTranscriptChange,
  onEnglishQueryChange,
  onRunSearch,
}) => {
  const isTranscriptUrdu = hasUrduScript(transcript);

  return (
    <div className="confirmation-card" aria-label="Pre-search query confirmation">
      <p className="section-label" style={{ marginBottom: "0.65rem" }}>
        Confirm Query Before Search (Editable)
      </p>

      <div className="confirmation-grid">
        <div>
          <label className="field-label" htmlFor="confirm-transcript">
            Heard / Original Input (Urdu or English)
          </label>
          <input
            id="confirm-transcript"
            type="text"
            className={`field-input ${isTranscriptUrdu ? "urdu-text" : ""}`}
            dir={isTranscriptUrdu ? "rtl" : "ltr"}
            value={transcript}
            onChange={(e) => onTranscriptChange(e.target.value)}
            placeholder="Original Urdu or English text"
            disabled={isSearching}
          />
        </div>

        <div>
          <label className="field-label" htmlFor="confirm-english-query">
            English Search Query
          </label>
          <input
            id="confirm-english-query"
            type="text"
            className="field-input"
            dir="ltr"
            value={englishQuery}
            onChange={(e) => onEnglishQueryChange(e.target.value)}
            placeholder="English query sent to OpenAlex, arXiv & Europe PMC"
            disabled={isSearching}
          />
        </div>
      </div>

      <div className="confirmation-footer">
        <span style={{ fontSize: "0.8rem", color: "var(--ink-secondary)" }}>
          Mode:{" "}
          <strong>{mode === "verify_claim" ? "Check a Claim" : "Research a Topic"}</strong> ·
          Depth:{" "}
          <strong>{depth === "deep" ? "Deep (Full Text when available)" : "Quick (Abstracts)"}</strong>
        </span>

        <button
          type="button"
          className="btn btn-primary"
          onClick={onRunSearch}
          disabled={!englishQuery.trim() || isSearching}
        >
          {mode === "verify_claim" ? <ShieldCheck size={16} /> : <Search size={16} />}
          {isSearching
            ? "Analyzing…"
            : mode === "verify_claim"
            ? "Verify Claim"
            : "Search Literature"}
        </button>
      </div>
    </div>
  );
};
