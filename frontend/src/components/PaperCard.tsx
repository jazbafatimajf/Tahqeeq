import React, { useState } from "react";
import { ChevronDown, ChevronUp, ExternalLink } from "lucide-react";
import type { AnalyzedPaper, PaperUrduTranslation, VerifiedQuote } from "../types";
import { formatSourceLabel } from "../utils/language";

interface PaperCardProps {
  paper: AnalyzedPaper;
  showUrdu: boolean;
  urduPaper?: PaperUrduTranslation;
  quoteNoteEn?: string;
}

function renderHighlightedExcerpt(
  excerpt: string,
  quotes: VerifiedQuote[],
  emphasize: boolean
): React.ReactNode {
  if (!excerpt) return null;

  const ranges = quotes
    .filter(
      (q) =>
        q.verified &&
        q.match_start !== null &&
        q.match_end !== null &&
        q.match_start >= 0 &&
        q.match_end <= excerpt.length
    )
    .map((q) => ({ start: q.match_start as number, end: q.match_end as number }))
    .sort((a, b) => a.start - b.start);

  if (ranges.length === 0) {
    return excerpt;
  }

  const parts: React.ReactNode[] = [];
  let cursor = 0;

  ranges.forEach((r, idx) => {
    if (r.start < cursor) return;
    if (r.start > cursor) {
      parts.push(excerpt.slice(cursor, r.start));
    }
    parts.push(
      <mark
        key={`hl-${idx}`}
        className="quote-highlight"
        style={emphasize ? { boxShadow: "0 0 0 2px rgba(195, 152, 41, 0.35)" } : undefined}
      >
        {excerpt.slice(r.start, r.end)}
      </mark>
    );
    cursor = r.end;
  });

  if (cursor < excerpt.length) {
    parts.push(excerpt.slice(cursor));
  }

  return parts;
}

export const PaperCard: React.FC<PaperCardProps> = ({
  paper,
  showUrdu,
  urduPaper,
  quoteNoteEn,
}) => {
  const [quoteExpanded, setQuoteExpanded] = useState(false);

  const activeUrdu = showUrdu && Boolean(urduPaper);
  const stanceLabel = activeUrdu && urduPaper ? urduPaper.stance_ur : paper.stance;
  const reasonText =
    activeUrdu && urduPaper ? urduPaper.one_line_reason_ur : paper.one_line_reason;
  const claimText = activeUrdu && urduPaper ? urduPaper.main_claim_ur : paper.main_claim;

  const verifiedQuotes = paper.quotes.filter((q) => q.verified && q.text.trim().length > 0);
  const isUnverifiedOnly = verifiedQuotes.length === 0;

  return (
    <article className="paper-card">
      <div className="paper-meta-top">
        <div className="badges-group">
          <span
            className={`stance-badge stance-${paper.stance} ${activeUrdu ? "urdu-text" : ""}`}
          >
            {stanceLabel}
          </span>
          <span className="text-source-pill">
            {paper.text_source === "full_text" ? "Full text" : "Abstract only"}
          </span>
          {paper.study_type && <span className="text-source-pill">{paper.study_type}</span>}
          {paper.sample_size && <span className="text-source-pill">{paper.sample_size}</span>}
        </div>

        <span className="paper-year-source">
          {paper.year || "n.d."} · {formatSourceLabel(paper.source)}
        </span>
      </div>

      <h3 className="paper-title">
        <a href={paper.full_text_url || paper.url} target="_blank" rel="noreferrer">
          {paper.title}{" "}
          <ExternalLink
            size={14}
            style={{ display: "inline", verticalAlign: "middle", opacity: 0.65 }}
          />
        </a>
      </h3>

      {paper.authors.length > 0 && (
        <div className="paper-authors-row">
          <span>
            {paper.authors.slice(0, 4).join(", ")}
            {paper.authors.length > 4 ? " et al." : ""}
          </span>
          {paper.doi && <span>DOI: {paper.doi}</span>}
        </div>
      )}

      <p className={`paper-reason ${activeUrdu ? "urdu-text" : ""}`}>{reasonText}</p>

      <button
        type="button"
        className="claim-button"
        onClick={() => setQuoteExpanded((v) => !v)}
        aria-expanded={quoteExpanded}
      >
        <div className="claim-header">
          <span>Main Claim · Click to {quoteExpanded ? "hide" : "inspect"} source quote</span>
          {quoteExpanded ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
        </div>
        <div className={`claim-text ${activeUrdu ? "urdu-text" : ""}`}>{claimText}</div>
      </button>

      {quoteExpanded && (
        <div className="quote-drawer">
          {isUnverifiedOnly ? (
            <div className="quote-unverified-label">
              Unverified — No verbatim quote could be matched against the retrieved paper text.
            </div>
          ) : (
            <>
              <div className="quote-verified-label">
                {quoteNoteEn || "Original English quote (verified against source text)"}
              </div>
              {verifiedQuotes.map((q, idx) => (
                <blockquote
                  key={idx}
                  className="quote-verbatim"
                  style={{ marginTop: idx > 0 ? "0.55rem" : 0 }}
                >
                  “{q.text}”
                </blockquote>
              ))}
            </>
          )}
        </div>
      )}

      {paper.text_excerpt && (
        <div className="snippet-box">
          <div className="snippet-label">
            Source Text Excerpt ({paper.text_source === "full_text" ? "Full text" : "Abstract"})
          </div>
          <div>{renderHighlightedExcerpt(paper.text_excerpt, paper.quotes, quoteExpanded)}</div>
        </div>
      )}
    </article>
  );
};
