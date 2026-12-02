import React, { useEffect, useState } from "react";
import { Languages, Volume2, Square } from "lucide-react";
import type { SearchResult } from "../types";

interface SummaryBarProps {
  result: SearchResult;
  showUrdu: boolean;
  isTranslating: boolean;
  onToggleUrdu: () => void;
}

export const SummaryBar: React.FC<SummaryBarProps> = ({
  result,
  showUrdu,
  isTranslating,
  onToggleUrdu,
}) => {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [showTrace, setShowTrace] = useState(false);

  const speechSupported =
    typeof window !== "undefined" && "speechSynthesis" in window;

  useEffect(() => {
    return () => {
      if (speechSupported) {
        window.speechSynthesis.cancel();
      }
    };
  }, [result.cache_key, speechSupported]);

  const urdu = result.urdu_translation;
  const activeUrdu = showUrdu && Boolean(urdu);

  const verdictText =
    activeUrdu && urdu ? urdu.verdict_summary_ur : result.verdict_summary_text;
  const coverageText =
    activeUrdu && urdu ? urdu.full_text_coverage_ur : result.full_text_coverage_text;
  const summaryText = activeUrdu && urdu ? urdu.summary_ur : result.summary;

  const handleReadAloud = () => {
    if (!speechSupported) return;
    if (isSpeaking) {
      window.speechSynthesis.cancel();
      setIsSpeaking(false);
      return;
    }

    window.speechSynthesis.cancel();
    const textToSpeak = `${verdictText}. ${summaryText}`;
    const utterance = new SpeechSynthesisUtterance(textToSpeak);
    const voices = window.speechSynthesis.getVoices();

    if (activeUrdu) {
      utterance.lang = "ur-PK";
      const urVoice = voices.find((v) => v.lang.toLowerCase().startsWith("ur"));
      if (urVoice) utterance.voice = urVoice;
    } else {
      utterance.lang = "en-US";
      const enVoice = voices.find((v) => v.lang.toLowerCase().startsWith("en"));
      if (enVoice) utterance.voice = enVoice;
    }

    utterance.onend = () => setIsSpeaking(false);
    utterance.onerror = () => setIsSpeaking(false);
    setIsSpeaking(true);
    window.speechSynthesis.speak(utterance);
  };

  return (
    <section className="summary-card" aria-label="Results summary">
      <div className="summary-top">
        <div className="summary-metrics">
          <span className={`metric-pill ${activeUrdu ? "urdu-text" : ""}`}>
            {verdictText}
          </span>
          <span className={`metric-pill ${activeUrdu ? "urdu-text" : ""}`}>
            {coverageText}
          </span>
          {result.from_cache && (
            <span className="text-source-pill">Loaded from cache</span>
          )}
        </div>

        <div className="summary-actions">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={onToggleUrdu}
            disabled={isTranslating}
          >
            <Languages size={15} />
            {isTranslating
              ? "Translating to Urdu…"
              : activeUrdu
              ? "Show English"
              : "Translate to Urdu"}
          </button>

          {speechSupported && (
            <button
              type="button"
              className="btn btn-secondary"
              onClick={handleReadAloud}
            >
              {isSpeaking ? <Square size={14} /> : <Volume2 size={15} />}
              {isSpeaking ? "Stop Audio" : "Read Aloud"}
            </button>
          )}
        </div>
      </div>

      <p className={`summary-body ${activeUrdu ? "urdu-text" : ""}`}>
        {summaryText}
      </p>

      {activeUrdu && urdu && (
        <p
          className="urdu-text"
          style={{
            margin: "0.75rem 0 0",
            fontSize: "0.86rem",
            color: "var(--accent-warm)",
          }}
        >
          {urdu.quote_verification_note_ur}
        </p>
      )}

      {result.search_iterations.length > 0 && (
        <div>
          <button
            type="button"
            className="loop-trace-toggle"
            onClick={() => setShowTrace((v) => !v)}
          >
            {showTrace ? "Hide" : "Show"} search loop trace (
            {result.search_iterations.length} iteration
            {result.search_iterations.length > 1 ? "s" : ""})
          </button>

          {showTrace && (
            <ul className="loop-trace-list">
              {result.search_iterations.map((log) => (
                <li key={log.iteration}>
                  <strong>Pass {log.iteration}:</strong> “{log.query_used}” →{" "}
                  {log.total_unique_candidates} unique candidates ({log.decision}:{" "}
                  {log.reason})
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
};
