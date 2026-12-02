export type ModeType = "research" | "verify_claim";
export type DepthType = "quick" | "deep";
export type StanceType = "Support" | "Conflict" | "Unrelated";
export type SourceType = "openalex" | "arxiv" | "europe_pmc";
export type TextSourceType = "full_text" | "abstract_only";

export interface TranscribeResponse {
  transcript: string;
  english_query: string;
  detected_language: "ur" | "en" | "mixed";
  input_type: "audio" | "text";
}

export interface VerifiedQuote {
  text: string;
  verified: boolean;
  status: "verified" | "unverified";
  match_start: number | null;
  match_end: number | null;
  matched_in: "full_text" | "abstract" | null;
  retries_used: number;
}

export interface AnalyzedPaper {
  paper_id: string;
  title: string;
  authors: string[];
  year: number | null;
  doi: string | null;
  url: string;
  source: SourceType;
  text_source: TextSourceType;
  full_text_url: string | null;
  relevance: "Directly relevant" | "Partly relevant";
  relevance_reason: string;
  stance: StanceType;
  one_line_reason: string;
  main_claim: string;
  study_type: string | null;
  sample_size: string | null;
  text_excerpt: string;
  quotes: VerifiedQuote[];
  checker_retries: number;
}

export interface SearchIterationLog {
  iteration: number;
  query_used: string;
  sources_queried: SourceType[];
  candidates_found: number;
  total_unique_candidates: number;
  decision: "exit_sufficient" | "refine_query" | "exit_max_retries";
  reason: string;
}

export interface VerdictCounts {
  support: number;
  conflict: number;
  unrelated: number;
}

export interface PaperUrduTranslation {
  stance_ur: string;
  one_line_reason_ur: string;
  main_claim_ur: string;
  relevance_reason_ur: string;
}

export interface UrduTranslationBundle {
  summary_ur: string;
  verdict_summary_ur: string;
  full_text_coverage_ur: string;
  papers: Record<string, PaperUrduTranslation>;
  quote_verification_note_en: string;
  quote_verification_note_ur: string;
  translated_at: string;
}

export interface SearchResult {
  cache_key: string;
  mode: ModeType;
  depth: DepthType;
  original_query: string;
  english_query: string;
  detected_language: "ur" | "en" | "mixed";
  summary: string;
  verdict_counts: VerdictCounts;
  verdict_summary_text: string;
  full_text_count: number;
  analyzed_count: number;
  full_text_coverage_text: string;
  papers: AnalyzedPaper[];
  search_iterations: SearchIterationLog[];
  urdu_translation: UrduTranslationBundle | null;
  from_cache: boolean;
  is_showcase: boolean;
  showcase_label: string | null;
  showcase_tag: string | null;
}

export interface ShowcaseItem {
  cache_key: string;
  label: string;
  tag: string;
  mode: ModeType;
  depth: DepthType;
  original_query: string;
  english_query: string;
  detected_language: "ur" | "en" | "mixed";
  verdict_summary_text: string;
  full_text_coverage_text: string;
  analyzed_count: number;
}

export interface ProgressEvent {
  stage:
    | "cache_check"
    | "searching"
    | "search_retry"
    | "analyzing_paper"
    | "synthesizing"
    | "saving"
    | "complete"
    | "error";
  message: string;
  completed: number;
  total: number;
  percent: number;
  result?: SearchResult | null;
}
