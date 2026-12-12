export type RetrievalMode = 'bm25' | 'semantic' | 'hybrid';
export type ConfidenceLevel = 'low' | 'medium' | 'high';
export type DocumentTypeValue =
  | 'final_judgment'
  | 'interim_order'
  | 'procedural_order'
  | 'unknown';
export type CommercialStatusValue =
  | 'candidate'
  | 'verified_commercial'
  | 'non_commercial'
  | 'unverified';

export interface SearchFilters {
  courts?: string[];
  years?: number[];
  benches?: string[];
  document_types?: DocumentTypeValue[];
  commercial_statuses?: CommercialStatusValue[];
  filename_contains?: string;
}

export interface StringFacetItem {
  value: string;
  document_count: number;
}

export interface IntFacetItem {
  value: number;
  document_count: number;
}

export interface MissingMetadataCounts {
  court: number;
  year: number;
  bench: number;
}

export interface SearchFilterFacetsResponse {
  total_documents: number;
  courts: StringFacetItem[];
  years: IntFacetItem[];
  benches: StringFacetItem[];
  document_types: StringFacetItem[];
  commercial_statuses: StringFacetItem[];
  missing_counts: MissingMetadataCounts;
}

export interface DatabaseHealth {
  status: 'connected' | 'not_configured' | 'unreachable';
  detail: string;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  app_name: string;
  environment: string;
  dataset_root_exists: boolean;
  database: DatabaseHealth;
}

export interface SearchRequest {
  query: string;
  mode: RetrievalMode;
  top_k: number;
  filters?: SearchFilters;
}

export interface SearchResultItem {
  passage_id: number;
  passage_text: string;
  document_id: string;
  original_filename: string;
  local_filename: string;
  court: string | null;
  year: number | null;
  bench: string | null;
  document_type: string;
  commercial_status: string;
  physical_page_numbers: number[];
  bm25_rank: number | null;
  bm25_score: number | null;
  semantic_rank: number | null;
  semantic_similarity: number | null;
  rrf_score: number | null;
}

export interface SearchResponse {
  query: string;
  mode: RetrievalMode;
  top_k: number;
  total_results: number;
  timing_ms: number;
  index_metadata: Record<string, unknown>;
  results: SearchResultItem[];
  filters?: SearchFilters | null;
}

export interface QARequest {
  question: string;
  retrieval_mode: RetrievalMode;
  top_k: number;
  allow_bm25_fallback?: boolean;
  session_id?: string | null;
  filters?: SearchFilters;
}

export interface VerifiedCitation {
  citation_id: string;
  passage_id: number;
  document_id: string;
  original_filename: string;
  court: string | null;
  year: number | null;
  physical_page_numbers: number[];
  supporting_excerpt: string;
}

export interface QAResponse {
  question: string;
  answer: string;
  key_points: string[];
  reasoning_summary: string;
  citations: VerifiedCitation[];
  limitations: string[];
  confidence: ConfidenceLevel;
  abstained: boolean;
  retrieval_mode: RetrievalMode;
  fallback_used: boolean;
  retrieval_notice: string | null;
  model_name: string;
  passages_supplied: number;
  latency_ms: number;
  session_id: string;
  turn_id: string;
  filters?: SearchFilters | null;
}

export interface NormalizedRect {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export type HighlightMatchStatus =
  | 'matched'
  | 'fallback_text'
  | 'excerpt_not_in_passage'
  | 'page_out_of_range';

export interface PageHighlightItem {
  page_number: number;
  page_start_char: number | null;
  page_end_char: number | null;
  rects: NormalizedRect[];
  fallback_text: string | null;
  match_status: HighlightMatchStatus;
}

export interface DocumentHighlightsResponse {
  document_id: string;
  passage_id: number;
  original_filename: string;
  mode: 'excerpt' | 'passage';
  excerpt_matched_in_passage: boolean | null;
  target_pages: number[];
  pages: PageHighlightItem[];
}

export interface PdfViewerTarget {
  documentId: string;
  passageId: number;
  originalFilename: string;
  court: string | null;
  year: number | null;
  physicalPageNumbers: number[];
  supportingExcerpt?: string;
  citationId?: string;
}
