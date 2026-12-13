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
  passageId?: number;
  originalFilename: string;
  court: string | null;
  year: number | null;
  physicalPageNumbers: number[];
  supportingExcerpt?: string;
  citationId?: string;
}

export interface DocumentCatalogQuery {
  limit?: number;
  offset?: number;
  court?: string;
  year?: number;
  search?: string;
}

export interface DocumentCatalogItem {
  document_id: string;
  original_filename: string;
  case_title: string | null;
  court_name: string | null;
  year: number | null;
  bench: string | null;
  case_type: string | null;
  case_number: string | null;
  document_type: string;
  commercial_status: string;
  page_count: number | null;
  passage_count: number;
  needs_ocr: boolean;
  processing_status: string;
}

export interface DocumentCatalogResponse {
  total: number;
  limit: number;
  offset: number;
  documents: DocumentCatalogItem[];
}

export type SectionStatus = 'grounded' | 'not_stated';
export type CoverageMode = 'full_document' | 'sampled' | 'unavailable';

export interface CompareDocumentsRequest {
  document_a_id: string;
  document_b_id: string;
  focus?: string;
}

export interface ComparisonDocumentSummary {
  document_id: string;
  original_filename: string;
  court: string | null;
  year: number | null;
  bench: string | null;
  case_type: string | null;
  case_number: string | null;
  case_title: string | null;
  document_type: string;
  commercial_status: string;
  disposal_nature: string | null;
  judges: string[];
  page_count: number | null;
  passages_supplied: number;
  total_passages: number;
  coverage_mode: CoverageMode;
}

export interface VerifiedCaseDetailsSide {
  parties: string;
  procedural_posture: string;
  status: SectionStatus;
  citations: VerifiedCitation[];
}

export interface VerifiedTextSide {
  statement: string;
  status: SectionStatus;
  citations: VerifiedCitation[];
}

export interface VerifiedPointsSide {
  points: string[];
  status: SectionStatus;
  citations: VerifiedCitation[];
}

export interface CaseDetailsComparisonSection {
  summary: string;
  judgment_a: VerifiedCaseDetailsSide;
  judgment_b: VerifiedCaseDetailsSide;
}

export interface TextComparisonSection {
  judgment_a: VerifiedTextSide;
  judgment_b: VerifiedTextSide;
}

export interface PointsComparisonSection {
  judgment_a: VerifiedPointsSide;
  judgment_b: VerifiedPointsSide;
}

export interface SimilarityItem {
  point: string;
  citations_a: VerifiedCitation[];
  citations_b: VerifiedCitation[];
}

export interface DifferenceItem {
  dimension: string;
  point: string;
  citations_a: VerifiedCitation[];
  citations_b: VerifiedCitation[];
}

export interface OverallComparisonSection {
  summary: string;
  citations: VerifiedCitation[];
}

export interface CompareDocumentsResponse {
  document_a: ComparisonDocumentSummary;
  document_b: ComparisonDocumentSummary;
  focus: string | null;
  case_details: CaseDetailsComparisonSection;
  material_facts: TextComparisonSection;
  legal_issues: PointsComparisonSection;
  parties_arguments: TextComparisonSection;
  court_reasoning: TextComparisonSection;
  decision_and_outcome: TextComparisonSection;
  statutes_and_sections: PointsComparisonSection;
  similarities: SimilarityItem[];
  differences: DifferenceItem[];
  overall_comparison: OverallComparisonSection;
  abstained: boolean;
  confidence: ConfidenceLevel;
  limitations: string[];
  model_name: string;
  latency_ms: number;
}

export interface CitationGraphQuery {
  document_id?: string;
  court?: string;
  year?: number;
  limit?: number;
}

export interface CitationGraphNode {
  document_id: string;
  original_filename: string;
  case_title: string | null;
  court_name: string | null;
  year: number | null;
  case_type: string | null;
  case_number: string | null;
  document_type: string;
  commercial_status: string;
  outgoing_citation_count: number;
  incoming_citation_count: number;
  unresolved_citation_count: number;
}

export type TreatmentType =
  | 'FOLLOWED'
  | 'APPLIED'
  | 'AFFIRMED'
  | 'DISTINGUISHED'
  | 'DOUBTED'
  | 'QUESTIONED'
  | 'OVERRULED'
  | 'REVERSED'
  | 'REFERRED'
  | 'CITED_WITHOUT_TREATMENT'
  | 'UNCLEAR';

export type TreatmentAnalysisStatus =
  | 'pending'
  | 'completed'
  | 'insufficient_evidence'
  | 'failed';

export interface EdgeTreatmentSummary {
  edge_id: string;
  source_document_id: string;
  target_document_id: string;
  total_resolved_occurrences: number;
  verified_occurrence_count: number;
  insufficient_evidence_count: number;
  failed_count: number;
  pending_count: number;
  treatment_breakdown: Record<string, number>;
  verified_treatments: string[];
  has_multiple_treatments: boolean;
  dominant_treatment: TreatmentType | null;
  analysis_coverage: string;
}

export interface CorpusTreatmentStats {
  total_resolved_occurrences: number;
  completed_verified: number;
  insufficient_evidence: number;
  failed: number;
  pending: number;
  by_treatment_type: Record<string, number>;
}

export interface TreatmentOccurrenceRecord {
  treatment_id: string;
  extracted_citation_id: string;
  citation_edge_id: string | null;
  source_document_id: string;
  source_filename: string | null;
  source_case_title: string | null;
  target_document_id: string;
  target_filename: string | null;
  target_case_title: string | null;
  original_citation_text: string | null;
  normalized_citation: string | null;
  cited_case_title: string | null;
  source_passage_id: number | null;
  source_page_numbers: number[];
  treatment_type: TreatmentType;
  analysis_status: TreatmentAnalysisStatus;
  evidence_quotation: string | null;
  rationale: string | null;
  confidence: number | null;
  verification_passed: boolean;
  rejection_reason: string | null;
  error_detail: string | null;
  model_provider: string | null;
  model_name: string | null;
  analyzed_at: string | null;
}

export interface EdgeTreatmentsResponse {
  edge_id: string;
  source_document_id: string;
  target_document_id: string;
  source_filename: string;
  target_filename: string;
  mention_count: number;
  summary: EdgeTreatmentSummary;
  occurrences: TreatmentOccurrenceRecord[];
  disclaimer: string;
}

export interface CitationGraphEdge {
  edge_id: string;
  source_document_id: string;
  target_document_id: string;
  source_filename: string;
  target_filename: string;
  mention_count: number;
  normalized_citations: string[];
  source_page_numbers: number[];
  resolution_method: string;
  confidence: number | null;
  treatment_summary?: EdgeTreatmentSummary | null;
}

export interface CitationGraphStats {
  total_occurrences: number;
  unique_normalized_references: number;
  resolved_occurrences: number;
  unresolved_occurrences: number;
  total_edges: number;
}

export interface CitationGraphResponse {
  nodes: CitationGraphNode[];
  edges: CitationGraphEdge[];
  stats: CitationGraphStats;
  treatment_stats?: CorpusTreatmentStats | null;
  limit: number;
  disclaimer: string;
}

export interface CitationOccurrenceItem {
  citation_record_id: string;
  source_document_id: string;
  source_filename: string | null;
  source_case_title: string | null;
  target_document_id: string | null;
  target_filename: string | null;
  target_case_title: string | null;
  original_citation_text: string;
  normalized_citation: string;
  citation_type: string;
  cited_case_title: string | null;
  source_passage_id: number | null;
  source_page_numbers: number[];
  context_excerpt: string;
  resolution_status: string;
  resolution_method: string | null;
  extraction_method: string;
  confidence: number | null;
}

export interface DocumentCitationsResponse {
  document_id: string;
  original_filename: string;
  case_title: string | null;
  court_name: string | null;
  year: number | null;
  outgoing_citations: CitationOccurrenceItem[];
  incoming_citations: CitationOccurrenceItem[];
  resolved_outgoing_count: number;
  unresolved_outgoing_count: number;
  incoming_count: number;
  disclaimer: string;
}
