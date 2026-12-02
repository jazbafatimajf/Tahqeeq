import React, { useEffect, useState } from "react";
import {
  fetchCachedSearch,
  fetchShowcases,
  runStreamedSearch,
  transcribeInput,
  translateToUrdu,
} from "./api/client";
import { ConfirmationBox } from "./components/ConfirmationBox";
import { Header } from "./components/Header";
import { PaperCard } from "./components/PaperCard";
import { ProgressBanner } from "./components/ProgressBanner";
import { QueryComposer } from "./components/QueryComposer";
import { ShowcaseChips } from "./components/ShowcaseChips";
import { SummaryBar } from "./components/SummaryBar";
import type {
  DepthType,
  ModeType,
  ProgressEvent,
  SearchResult,
  ShowcaseItem,
} from "./types";
import { hasUrduScript } from "./utils/language";

export const App: React.FC = () => {
  const [mode, setMode] = useState<ModeType>("research");
  const [depth, setDepth] = useState<DepthType>("quick");

  const [rawText, setRawText] = useState("");
  const [transcript, setTranscript] = useState("");
  const [englishQuery, setEnglishQuery] = useState("");
  const [detectedLanguage, setDetectedLanguage] = useState<"ur" | "en" | "mixed">("en");
  const [englishManuallyEdited, setEnglishManuallyEdited] = useState(false);

  const [showcases, setShowcases] = useState<ShowcaseItem[]>([]);
  const [loadingShowcaseKey, setLoadingShowcaseKey] = useState<string | null>(null);

  const [isTranscribing, setIsTranscribing] = useState(false);
  const [isSearching, setIsSearching] = useState(false);
  const [isTranslating, setIsTranslating] = useState(false);

  const [progress, setProgress] = useState<ProgressEvent | null>(null);
  const [result, setResult] = useState<SearchResult | null>(null);
  const [showUrdu, setShowUrdu] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  useEffect(() => {
    fetchShowcases()
      .then(setShowcases)
      .catch(() => {
        // Silent fallback if backend is not yet started
      });
  }, []);

  const handleRawTextChange = (value: string) => {
    setRawText(value);
    setTranscript(value);
    const isUrdu = hasUrduScript(value);
    setDetectedLanguage(isUrdu ? "ur" : "en");
    if (!englishManuallyEdited && !isUrdu) {
      setEnglishQuery(value);
    }
  };

  const handlePrepareText = async () => {
    if (!rawText.trim()) return;
    setErrorMsg(null);
    setIsTranscribing(true);
    try {
      const resp = await transcribeInput({ text: rawText });
      setTranscript(resp.transcript);
      setEnglishQuery(resp.english_query);
      setDetectedLanguage(resp.detected_language);
      setEnglishManuallyEdited(false);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to translate query.");
    } finally {
      setIsTranscribing(false);
    }
  };

  const handleAudioRecorded = async (blob: Blob) => {
    setErrorMsg(null);
    setIsTranscribing(true);
    try {
      const resp = await transcribeInput({ audioBlob: blob });
      setRawText(resp.transcript);
      setTranscript(resp.transcript);
      setEnglishQuery(resp.english_query);
      setDetectedLanguage(resp.detected_language);
      setEnglishManuallyEdited(false);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Audio transcription failed.");
    } finally {
      setIsTranscribing(false);
    }
  };

  const handleRunSearch = async () => {
    const queryToRun = englishQuery.trim();
    if (!queryToRun) return;

    setErrorMsg(null);
    setIsSearching(true);
    setShowUrdu(false);
    setResult(null);
    setProgress({
      stage: "cache_check",
      message: "Starting verification pipeline…",
      completed: 0,
      total: 0,
      percent: 4,
    });

    try {
      const finalResult = await runStreamedSearch({
        mode,
        depth,
        query: queryToRun,
        originalQuery: transcript.trim() || queryToRun,
        detectedLanguage,
        onProgress: setProgress,
      });
      setResult(finalResult);
      setProgress(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Search failed.");
      setProgress(null);
    } finally {
      setIsSearching(false);
    }
  };

  const handleSelectShowcase = async (item: ShowcaseItem) => {
    setErrorMsg(null);
    setLoadingShowcaseKey(item.cache_key);
    setProgress(null);
    try {
      const cached = await fetchCachedSearch(item.cache_key);
      setMode(cached.mode);
      setDepth(cached.depth);
      setRawText(cached.original_query);
      setTranscript(cached.original_query);
      setEnglishQuery(cached.english_query);
      setDetectedLanguage(cached.detected_language);
      setEnglishManuallyEdited(false);
      setResult(cached);
      setShowUrdu(cached.detected_language === "ur" && Boolean(cached.urdu_translation));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not load showcase.");
    } finally {
      setLoadingShowcaseKey(null);
    }
  };

  const handleToggleUrdu = async () => {
    if (!result) return;
    if (showUrdu) {
      setShowUrdu(false);
      return;
    }
    if (result.urdu_translation) {
      setShowUrdu(true);
      return;
    }

    setErrorMsg(null);
    setIsTranslating(true);
    try {
      const resp = await translateToUrdu(result);
      setResult({ ...result, urdu_translation: resp.urdu_translation });
      setShowUrdu(true);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Urdu translation failed.");
    } finally {
      setIsTranslating(false);
    }
  };

  return (
    <main className="page-shell">
      <Header />

      <ShowcaseChips
        items={showcases}
        activeCacheKey={result?.cache_key || null}
        loadingKey={loadingShowcaseKey}
        onSelect={handleSelectShowcase}
      />

      <QueryComposer
        mode={mode}
        depth={depth}
        rawText={rawText}
        isTranscribing={isTranscribing}
        isSearching={isSearching}
        onModeChange={setMode}
        onDepthChange={setDepth}
        onRawTextChange={handleRawTextChange}
        onPrepareText={handlePrepareText}
        onAudioRecorded={handleAudioRecorded}
        onMicError={setErrorMsg}
      />

      <ConfirmationBox
        mode={mode}
        depth={depth}
        transcript={transcript}
        englishQuery={englishQuery}
        isSearching={isSearching}
        onTranscriptChange={setTranscript}
        onEnglishQueryChange={(val) => {
          setEnglishManuallyEdited(true);
          setEnglishQuery(val);
        }}
        onRunSearch={handleRunSearch}
      />

      {errorMsg && (
        <div className="error-banner" role="alert">
          {errorMsg}
        </div>
      )}

      {progress && <ProgressBanner progress={progress} />}

      {result && (
        <>
          <SummaryBar
            result={result}
            showUrdu={showUrdu}
            isTranslating={isTranslating}
            onToggleUrdu={handleToggleUrdu}
          />

          <section className="papers-list" aria-label="Analyzed papers">
            {result.papers.length === 0 ? (
              <div className="paper-card">
                <p style={{ margin: 0, color: "var(--ink-secondary)" }}>
                  No relevant papers remained after screening. Try broadening your query or
                  switching terms.
                </p>
              </div>
            ) : (
              result.papers.map((paper) => (
                <PaperCard
                  key={paper.paper_id}
                  paper={paper}
                  showUrdu={showUrdu}
                  urduPaper={result.urdu_translation?.papers[paper.paper_id]}
                  quoteNoteEn={result.urdu_translation?.quote_verification_note_en}
                />
              ))
            )}
          </section>
        </>
      )}
    </main>
  );
};

export default App;
