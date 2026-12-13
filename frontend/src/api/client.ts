import type {
  CitationGraphQuery,
  CitationGraphResponse,
  CompareDocumentsRequest,
  CompareDocumentsResponse,
  DocumentCatalogQuery,
  DocumentCatalogResponse,
  DocumentCitationsResponse,
  DocumentHighlightsResponse,
  HealthResponse,
  QARequest,
  QAResponse,
  SearchFilterFacetsResponse,
  SearchRequest,
  SearchResponse,
} from '../types/api';

const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000';

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  const raw = typeof configured === 'string' && configured.trim() ? configured.trim() : DEFAULT_API_BASE_URL;
  return raw.replace(/\/+$/, '');
}

export class ApiRequestError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiRequestError';
    this.status = status;
  }
}

async function parseErrorDetail(response: Response): Promise<string> {
  try {
    const data: unknown = await response.json();
    if (data && typeof data === 'object' && 'detail' in data) {
      const detail = (data as { detail: unknown }).detail;
      if (typeof detail === 'string' && detail.trim()) {
        return detail;
      }
      if (Array.isArray(detail)) {
        const messages = detail
          .map((item) => {
            if (item && typeof item === 'object' && 'msg' in item) {
              return String((item as { msg: unknown }).msg);
            }
            return '';
          })
          .filter(Boolean);
        if (messages.length > 0) {
          return messages.join('; ');
        }
      }
    }
  } catch {
    // Fallback to HTTP status text if body is non-JSON
  }

  if (response.status === 429) {
    return 'Rate limit exceeded (HTTP 429). Please wait a moment and retry.';
  }
  if (response.status === 503) {
    return 'Service unavailable (HTTP 503). Check backend configuration or index readiness.';
  }
  return `Request failed with HTTP ${response.status} (${response.statusText || 'Error'}).`;
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${getApiBaseUrl()}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
    });
  } catch {
    throw new ApiRequestError(
      `Unable to reach the NyayaKhoj backend at ${getApiBaseUrl()}. Verify the FastAPI server is running.`,
      0,
    );
  }

  if (!response.ok) {
    const detail = await parseErrorDetail(response);
    throw new ApiRequestError(detail, response.status);
  }

  return (await response.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/v1/health', { method: 'GET' });
}

export function fetchSearchFilterFacets(): Promise<SearchFilterFacetsResponse> {
  return requestJson<SearchFilterFacetsResponse>('/api/v1/search/filters', { method: 'GET' });
}

export function searchPassages(payload: SearchRequest): Promise<SearchResponse> {
  return requestJson<SearchResponse>('/api/v1/search', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function askLegalQuestion(payload: QARequest): Promise<QAResponse> {
  return requestJson<QAResponse>('/api/v1/qa', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function getDocumentPdfUrl(documentId: string): string {
  return `${getApiBaseUrl()}/api/v1/documents/${encodeURIComponent(documentId)}/pdf`;
}

export function fetchDocumentHighlights(
  documentId: string,
  passageId: number,
  excerpt?: string,
): Promise<DocumentHighlightsResponse> {
  const params = new URLSearchParams({ passage_id: String(passageId) });
  if (excerpt !== undefined && excerpt.trim().length > 0) {
    params.set('excerpt', excerpt);
  }
  return requestJson<DocumentHighlightsResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/highlights?${params.toString()}`,
    { method: 'GET' },
  );
}

export function fetchDocumentsCatalog(
  query: DocumentCatalogQuery = {},
): Promise<DocumentCatalogResponse> {
  const params = new URLSearchParams();
  if (query.limit !== undefined) params.set('limit', String(query.limit));
  if (query.offset !== undefined) params.set('offset', String(query.offset));
  if (query.court !== undefined && query.court.trim()) params.set('court', query.court.trim());
  if (query.year !== undefined) params.set('year', String(query.year));
  if (query.search !== undefined && query.search.trim()) {
    params.set('search', query.search.trim());
  }
  const qs = params.toString();
  return requestJson<DocumentCatalogResponse>(
    qs ? `/api/v1/documents?${qs}` : '/api/v1/documents',
    { method: 'GET' },
  );
}

export function compareJudgments(
  payload: CompareDocumentsRequest,
): Promise<CompareDocumentsResponse> {
  const body: CompareDocumentsRequest = {
    document_a_id: payload.document_a_id,
    document_b_id: payload.document_b_id,
  };
  if (payload.focus !== undefined && payload.focus.trim()) {
    body.focus = payload.focus.trim();
  }
  return requestJson<CompareDocumentsResponse>('/api/v1/documents/compare', {
    method: 'POST',
    body: JSON.stringify(body),
  });
}

export function fetchCitationGraph(
  query: CitationGraphQuery = {},
): Promise<CitationGraphResponse> {
  const params = new URLSearchParams();
  if (query.document_id) params.set('document_id', query.document_id);
  if (query.court !== undefined && query.court.trim()) params.set('court', query.court.trim());
  if (query.year !== undefined) params.set('year', String(query.year));
  if (query.limit !== undefined) params.set('limit', String(query.limit));
  const qs = params.toString();
  return requestJson<CitationGraphResponse>(
    qs ? `/api/v1/citations/graph?${qs}` : '/api/v1/citations/graph',
    { method: 'GET' },
  );
}

export function fetchDocumentCitations(
  documentId: string,
): Promise<DocumentCitationsResponse> {
  return requestJson<DocumentCitationsResponse>(
    `/api/v1/documents/${encodeURIComponent(documentId)}/citations`,
    { method: 'GET' },
  );
}
