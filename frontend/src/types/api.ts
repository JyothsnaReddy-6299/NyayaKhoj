export type RetrievalMode = 'bm25' | 'semantic' | 'hybrid';
export type ConfidenceLevel = 'low' | 'medium' | 'high';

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
}

export interface QARequest {
  question: string;
  retrieval_mode: RetrievalMode;
  top_k: number;
  allow_bm25_fallback?: boolean;
  session_id?: string | null;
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
}
