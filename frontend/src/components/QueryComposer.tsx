import React, { useRef, useState } from "react";
import { Mic, Square, Sparkles } from "lucide-react";
import type { DepthType, ModeType } from "../types";
import { hasUrduScript } from "../utils/language";

interface QueryComposerProps {
  mode: ModeType;
  depth: DepthType;
  rawText: string;
  isTranscribing: boolean;
  isSearching: boolean;
  onModeChange: (mode: ModeType) => void;
  onDepthChange: (depth: DepthType) => void;
  onRawTextChange: (text: string) => void;
  onPrepareText: () => void;
  onAudioRecorded: (blob: Blob) => void;
  onMicError: (message: string) => void;
}

export const QueryComposer: React.FC<QueryComposerProps> = ({
  mode,
  depth,
  rawText,
  isTranscribing,
  isSearching,
  onModeChange,
  onDepthChange,
  onRawTextChange,
  onPrepareText,
  onAudioRecorded,
  onMicError,
}) => {
  const [isRecording, setIsRecording] = useState(false);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<BlobPart[]>([]);

  const isUrdu = hasUrduScript(rawText);
  const micSupported =
    typeof navigator !== "undefined" &&
    Boolean(navigator.mediaDevices?.getUserMedia) &&
    typeof MediaRecorder !== "undefined";

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const preferredTypes = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4"];
      const mimeType = preferredTypes.find((t) => MediaRecorder.isTypeSupported(t)) || "";
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      chunksRef.current = [];
      recorder.ondataavailable = (evt) => {
        if (evt.data.size > 0) chunksRef.current.push(evt.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((track) => track.stop());
        const blob = new Blob(chunksRef.current, {
          type: recorder.mimeType || "audio/webm",
        });
        setIsRecording(false);
        if (blob.size > 0) {
          onAudioRecorded(blob);
        }
      };

      recorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
    } catch (err) {
      setIsRecording(false);
      onMicError(
        err instanceof Error
          ? `Microphone unavailable: ${err.message}`
          : "Could not access microphone."
      );
    }
  };

  const stopRecording = () => {
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }
  };

  return (
    <div className="composer-card">
      <div className="controls-row">
        <div className="segmented" role="group" aria-label="Analysis mode">
          <button
            type="button"
            className={mode === "research" ? "active" : ""}
            onClick={() => onModeChange("research")}
          >
            Research a Topic
          </button>
          <button
            type="button"
            className={mode === "verify_claim" ? "active" : ""}
            onClick={() => onModeChange("verify_claim")}
          >
            Check a Claim
          </button>
        </div>

        <div className="segmented" role="group" aria-label="Analysis depth">
          <button
            type="button"
            className={depth === "quick" ? "active" : ""}
            onClick={() => onDepthChange("quick")}
          >
            Quick (Abstracts)
          </button>
          <button
            type="button"
            className={depth === "deep" ? "active" : ""}
            onClick={() => onDepthChange("deep")}
          >
            Deep (Full Text)
          </button>
        </div>
      </div>

      <div className="input-box-wrap">
        <textarea
          className={`query-textarea ${isUrdu ? "urdu-text" : ""}`}
          dir={isUrdu ? "rtl" : "ltr"}
          value={rawText}
          onChange={(e) => onRawTextChange(e.target.value)}
          placeholder={
            mode === "verify_claim"
              ? "Enter a claim in Urdu or English (e.g. 'Vitamin D supplementation reduces type 2 diabetes risk' or 'کیا وٹامن ڈی...')"
              : "Enter a research topic in Urdu or English (e.g. 'Heat stress impact on wheat yield in Pakistan')"
          }
          disabled={isSearching}
        />
      </div>

      <div className="composer-actions">
        <div className="left-actions">
          {micSupported && (
            <button
              type="button"
              className={`btn ${isRecording ? "btn-recording" : "btn-secondary"}`}
              onClick={isRecording ? stopRecording : startRecording}
              disabled={isTranscribing || isSearching}
            >
              {isRecording ? (
                <>
                  <Square size={15} /> Stop Recording
                </>
              ) : (
                <>
                  <Mic size={15} /> Record Urdu / English
                </>
              )}
            </button>
          )}

          <button
            type="button"
            className="btn btn-secondary"
            onClick={onPrepareText}
            disabled={!rawText.trim() || isTranscribing || isSearching || isRecording}
          >
            <Sparkles size={15} />
            {isTranscribing ? "Translating…" : "Prepare & Translate Query"}
          </button>
        </div>

        <span style={{ fontSize: "0.78rem", color: "var(--ink-muted)" }}>
          {isRecording
            ? "Listening… click Stop when done"
            : "Review or edit your English query below before running."}
        </span>
      </div>
    </div>
  );
};
