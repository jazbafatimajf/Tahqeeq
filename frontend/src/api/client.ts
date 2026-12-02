import type {
  DepthType,
  ModeType,
  ProgressEvent,
  SearchResult,
  ShowcaseItem,
  TranscribeResponse,
  UrduTranslationBundle,
} from "../types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    return data.detail || data.message || `Request failed (${res.status})`;
  } catch {
    return `Request failed (${res.status})`;
  }
}

export async function fetchShowcases(): Promise<ShowcaseItem[]> {
  const res = await fetch(`${API_BASE}/api/showcase`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchCachedSearch(cacheKey: string): Promise<SearchResult> {
  const res = await fetch(`${API_BASE}/api/searches/${encodeURIComponent(cacheKey)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function transcribeInput(params: {
  text?: string;
  audioBlob?: Blob;
}): Promise<TranscribeResponse> {
  const form = new FormData();
  if (params.text && params.text.trim()) {
    form.append("text", params.text.trim());
  }
  if (params.audioBlob) {
    const ext = params.audioBlob.type.includes("mp4") ? "mp4" : "webm";
    form.append("audio", params.audioBlob, `recording.${ext}`);
  }
  const res = await fetch(`${API_BASE}/api/transcribe`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function runStreamedSearch(params: {
  mode: ModeType;
  depth: DepthType;
  query: string;
  originalQuery: string;
  detectedLanguage: "ur" | "en" | "mixed";
  onProgress: (event: ProgressEvent) => void;
}): Promise<SearchResult> {
  const endpoint =
    params.mode === "research" ? "/api/research/stream" : "/api/verify-claim/stream";

  const res = await fetch(`${API_BASE}${endpoint}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      original_query: params.originalQuery,
      detected_language: params.detectedLanguage,
      depth: params.depth,
    }),
  });

  if (!res.ok || !res.body) {
    throw new Error(await parseError(res));
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResult: SearchResult | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";

    for (const part of parts) {
      const line = part
        .split("\n")
        .find((l) => l.startsWith("data: "));
      if (!line) continue;
      const rawJson = line.slice(6).trim();
      if (!rawJson) continue;
      const evt: ProgressEvent = JSON.parse(rawJson);
      params.onProgress(evt);
      if (evt.stage === "error") {
        throw new Error(evt.message || "Analysis failed.");
      }
      if (evt.stage === "complete" && evt.result) {
        finalResult = evt.result;
      }
    }
  }

  if (!finalResult) {
    throw new Error("Stream ended before returning final results.");
  }
  return finalResult;
}

export async function translateToUrdu(
  result: SearchResult
): Promise<{ urdu_translation: UrduTranslationBundle; from_cache: boolean }> {
  const res = await fetch(`${API_BASE}/api/translate-urdu`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      cache_key: result.cache_key,
      result,
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
