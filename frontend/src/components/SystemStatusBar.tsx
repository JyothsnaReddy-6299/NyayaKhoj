import type { HealthResponse, QAResponse, SearchResponse } from '../types/api';
import { InfoTooltip } from './Tooltip';

interface SystemStatusBarProps {
  health: HealthResponse | null;
  searchResult: SearchResponse | null;
  qaResult: QAResponse | null;
}

function readIndexMetadata(searchResult: SearchResponse | null) {
  if (!searchResult?.index_metadata) {
    return null;
  }
  const meta = searchResult.index_metadata as Record<string, Record<string, unknown> | number | undefined>;
  const bm25 = typeof meta.bm25 === 'object' && meta.bm25 ? meta.bm25 : null;
  const faiss = typeof meta.faiss === 'object' && meta.faiss ? meta.faiss : null;
  const rrfK = typeof meta.rrf_k === 'number' ? meta.rrf_k : null;
  return { bm25, faiss, rrfK };
}

export function SystemStatusBar({ health, searchResult, qaResult }: SystemStatusBarProps) {
  const indexMeta = readIndexMetadata(searchResult);

  const uniqueDocs = searchResult
    ? new Set(searchResult.results.map((r) => r.document_id)).size
    : null;
  const uniqueCourts = searchResult
    ? Array.from(new Set(searchResult.results.map((r) => r.court).filter(Boolean) as string[]))
    : [];

  return (
    <section
      aria-label="Live system and corpus telemetry"
      className="grid grid-cols-1 gap-3 sm:grid-cols-2 md:grid-cols-4"
    >
      <div className="rounded-lg border border-borderline bg-white px-4 py-3 shadow-card">
        <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
          <span>PostgreSQL Store</span>
          <InfoTooltip
            label="PostgreSQL provenance explanation"
            content="PostgreSQL stores the authoritative document records, physical PDF pages, chunk offsets, embeddings, and QA audit logs."
          />
        </div>
        <p className="mt-1 text-sm font-semibold text-ink-primary">
          {health
            ? health.database.status === 'connected'
              ? 'Connected'
              : health.database.status
            : 'Unavailable'}
        </p>
        <p className="mt-0.5 truncate text-xs text-ink-secondary">
          {health?.database.detail ?? 'Waiting for /api/v1/health response'}
        </p>
      </div>

      <div className="rounded-lg border border-borderline bg-white px-4 py-3 shadow-card">
        <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
          <span>Dataset &amp; Environment</span>
          <InfoTooltip
            label="Dataset environment details"
            content="Live read-only dataset mount state and backend runtime environment reported by GET /api/v1/health."
          />
        </div>
        <p className="mt-1 text-sm font-semibold text-ink-primary">
          {health
            ? health.dataset_root_exists
              ? 'Corpus Mounted (Read-Only)'
              : 'Dataset Root Missing'
            : 'Status Pending'}
        </p>
        <p className="mt-0.5 text-xs text-ink-secondary">
          {health ? `${health.app_name} · ${health.environment}` : 'Awaiting health check'}
        </p>
      </div>

      <div className="rounded-lg border border-borderline bg-white px-4 py-3 shadow-card">
        <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
          <span>Active Retrieval Index</span>
          <InfoTooltip
            label="Retrieval index versions"
            content="BM25 and FAISS indexes are rebuildable from PostgreSQL and validated via corpus checksums before every query."
          />
        </div>
        {indexMeta ? (
          <>
            <p className="mt-1 truncate text-sm font-semibold text-ink-primary">
              {searchResult?.mode.toUpperCase()}
              {indexMeta.rrfK ? ` (RRF k=${indexMeta.rrfK})` : ''}
            </p>
            <p className="mt-0.5 truncate font-mono text-[11px] text-ink-secondary">
              {indexMeta.faiss?.embedding_model
                ? `${String(indexMeta.faiss.embedding_model)} (${String(indexMeta.faiss.embedding_dim ?? '')}d)`
                : indexMeta.bm25?.tokenizer_version
                  ? `Tokenizer: ${String(indexMeta.bm25.tokenizer_version)}`
                  : 'Index metadata active'}
            </p>
          </>
        ) : (
          <>
            <p className="mt-1 text-sm font-semibold text-ink-primary">Ready on Backend</p>
            <p className="mt-0.5 text-xs text-ink-secondary">
              Run a query to inspect live index metadata
            </p>
          </>
        )}
      </div>

      <div className="rounded-lg border border-borderline bg-white px-4 py-3 shadow-card">
        <div className="flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-ink-muted">
          <span>Active Result Scope</span>
          <InfoTooltip
            label="Active result scope details"
            content="Live counts calculated strictly from the passages and citations returned by your most recent API response."
          />
        </div>
        {searchResult || qaResult ? (
          <>
            <p className="mt-1 text-sm font-semibold tabular-nums-data text-ink-primary">
              {searchResult
                ? `${searchResult.total_results} passage${searchResult.total_results === 1 ? '' : 's'} · ${uniqueDocs} judgment${uniqueDocs === 1 ? '' : 's'}`
                : `${qaResult?.passages_supplied ?? 0} passages supplied`}
            </p>
            <p className="mt-0.5 truncate text-xs text-ink-secondary">
              {uniqueCourts.length > 0
                ? uniqueCourts.join(', ')
                : qaResult
                  ? `${qaResult.citations.length} verified citation${qaResult.citations.length === 1 ? '' : 's'}`
                  : 'No matched courts in current query'}
            </p>
          </>
        ) : (
          <>
            <p className="mt-1 text-sm font-semibold text-ink-primary">No Query Executed</p>
            <p className="mt-0.5 text-xs text-ink-secondary">
              Matched judgments &amp; citations appear here
            </p>
          </>
        )}
      </div>
    </section>
  );
}
