import { useState } from 'react';
import type { PdfViewerTarget, SearchResponse, SearchResultItem } from '../types/api';
import { BookOpenIcon, CopyIcon, PdfFileIcon, ShieldCheckIcon } from './Icons';
import {
  countActiveFilters,
  formatCommercialStatusLabel,
  formatDocumentTypeLabel,
} from './SearchFiltersBar';
import { InfoTooltip } from './Tooltip';

interface PassagesPanelProps {
  searchResult: SearchResponse | null;
  searchError: string | null;
  isLoading: boolean;
  selectedPassageId: number | null;
  citedPassageIds: Set<number>;
  onOpenPdf: (target: PdfViewerTarget) => void;
}

function PassageCard({
  item,
  rank,
  isHighlighted,
  isCitedInAnswer,
  onOpenPdf,
}: {
  item: SearchResultItem;
  rank: number;
  isHighlighted: boolean;
  isCitedInAnswer: boolean;
  onOpenPdf: (target: PdfViewerTarget) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const isLong = item.passage_text.length > 620;
  const displayedText =
    expanded || !isLong ? item.passage_text : `${item.passage_text.slice(0, 620)}...`;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(item.passage_text);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable in restricted browser context
    }
  };

  return (
    <article
      id={`passage-${item.passage_id}`}
      className={`rounded-xl border p-3.5 transition ${
        isHighlighted
          ? 'border-brand bg-brand-soft/45 ring-2 ring-brand/20 shadow-elevated'
          : 'border-borderline bg-white hover:border-slate-300 shadow-card'
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-borderline pb-2.5">
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="inline-flex items-center rounded-md bg-ink-primary px-2 py-0.5 text-[11px] font-semibold tabular-nums-data text-white">
              #{rank}
            </span>
            <span className="rounded-md bg-subtle px-1.5 py-0.5 font-mono text-[11px] font-medium text-ink-secondary ring-1 ring-borderline">
              Passage {item.passage_id}
            </span>
            {isCitedInAnswer && (
              <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-800">
                <ShieldCheckIcon className="h-3 w-3" aria-hidden="true" />
                Cited
              </span>
            )}
          </div>

          <h3 className="break-all font-mono text-xs font-semibold text-ink-primary">
            {item.original_filename}
          </h3>

          <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-ink-secondary">
            {item.court && <span className="font-medium text-ink-primary">{item.court}</span>}
            {item.bench && <span>· {item.bench}</span>}
            {item.year !== null && <span className="tabular-nums-data">· {item.year}</span>}
            <span className="inline-flex items-center gap-1 text-[11px] text-ink-muted">
              <span>· {formatDocumentTypeLabel(item.document_type)}</span>
              <span>({formatCommercialStatusLabel(item.commercial_status)})</span>
              <InfoTooltip
                label="Conservative document classification"
                content="Document type uses conservative explicit rules (remaining 'unknown' when inconclusive). Commercial status remains 'candidate' or 'unverified' until human review."
              />
            </span>
          </div>
        </div>

        <div className="flex shrink-0 flex-wrap items-center gap-1.5">
          <span className="rounded-md border border-brand-border bg-brand-soft px-2 py-0.5 text-[11px] font-semibold tabular-nums-data text-brand">
            Page{item.physical_page_numbers.length > 1 ? 's' : ''}{' '}
            {item.physical_page_numbers.join(', ') || 'Unavailable'}
          </span>
          <button
            type="button"
            onClick={() =>
              onOpenPdf({
                documentId: item.document_id,
                passageId: item.passage_id,
                originalFilename: item.original_filename,
                court: item.court,
                year: item.year,
                physicalPageNumbers: item.physical_page_numbers,
              })
            }
            className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1 text-[11px] font-semibold text-ink-primary transition hover:border-brand hover:text-brand focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
          >
            <PdfFileIcon className="h-3 w-3" aria-hidden="true" />
            <span>View in PDF</span>
          </button>
        </div>
      </div>

      {(item.rrf_score !== null ||
        (item.bm25_rank !== null && item.bm25_score !== null) ||
        (item.semantic_rank !== null && item.semantic_similarity !== null)) && (
        <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-ink-muted tabular-nums-data">
          {item.rrf_score !== null && (
            <span className="font-medium text-brand">
              Hybrid RRF: {item.rrf_score.toFixed(4)}
            </span>
          )}
          {item.bm25_rank !== null && item.bm25_score !== null && (
            <span>
              BM25 #{item.bm25_rank} ({item.bm25_score.toFixed(2)})
            </span>
          )}
          {item.semantic_rank !== null && item.semantic_similarity !== null && (
            <span>
              Semantic #{item.semantic_rank} ({item.semantic_similarity.toFixed(3)})
            </span>
          )}
        </div>
      )}

      <div className="mt-2 border-l-2 border-slate-200 pl-3">
        <div className="mb-1 flex items-center justify-between text-[11px] text-ink-muted">
          <span className="font-medium">Source passage</span>
          <button
            type="button"
            onClick={() => void handleCopy()}
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-ink-secondary transition hover:bg-subtle hover:text-ink-primary"
          >
            <CopyIcon className="h-3 w-3" aria-hidden="true" />
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
        <p className="whitespace-pre-wrap [overflow-wrap:anywhere] text-xs leading-relaxed text-ink-primary">
          {displayedText}
        </p>
      </div>

      {isLong && (
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          className="mt-2 text-xs font-semibold text-brand transition hover:text-brand-hover hover:underline focus:outline-none focus-visible:underline"
        >
          {expanded ? 'Collapse' : `Show full (${item.passage_text.length} chars)`}
        </button>
      )}
    </article>
  );
}

export function PassagesPanel({
  searchResult,
  searchError,
  isLoading,
  selectedPassageId,
  citedPassageIds,
  onOpenPdf,
}: PassagesPanelProps) {
  if (isLoading) {
    return (
      <section
        aria-label="Loading retrieved passages"
        className="rounded-xl border border-borderline bg-white p-5 shadow-card sm:p-6"
      >
        <div className="flex items-center gap-2 border-b border-borderline pb-3">
          <BookOpenIcon className="h-4 w-4 text-brand" aria-hidden="true" />
          <h2 className="font-serif text-lg font-bold text-ink-primary">
            Source Corpus Passages
          </h2>
        </div>
        <div className="mt-4 space-y-3 animate-pulse">
          <div className="h-28 rounded-lg bg-slate-100" />
          <div className="h-28 rounded-lg bg-slate-100" />
          <div className="h-28 rounded-lg bg-slate-100" />
        </div>
        <p className="mt-3 text-xs text-ink-muted">
          Searching PostgreSQL-backed BM25 and FAISS indexes and hydrating physical page spans...
        </p>
      </section>
    );
  }

  if (searchError) {
    return (
      <section
        role="alert"
        className="rounded-xl border border-rose-200 bg-rose-50/90 p-5 text-rose-900 shadow-card"
      >
        <h2 className="text-sm font-semibold">Passage Search Failed</h2>
        <p className="mt-1.5 text-sm leading-relaxed text-rose-800">{searchError}</p>
        <p className="mt-2 text-xs text-rose-700">
          Your query has been preserved above. If Semantic or Hybrid indexes are unavailable, check
          backend readiness or retry with BM25 keyword search.
        </p>
      </section>
    );
  }

  if (!searchResult) {
    return (
      <section className="rounded-xl border border-dashed border-borderline bg-white px-4 py-5 text-center shadow-card">
        <p className="text-xs font-medium text-ink-secondary">
          Search results will appear here.
        </p>
      </section>
    );
  }

  const uniqueDocCount = new Set(searchResult.results.map((r) => r.document_id)).size;
  const activeFilterCount = countActiveFilters(searchResult.filters);
  const hasCategoryFilter = Boolean(
    searchResult.filters?.document_types?.length ||
      searchResult.filters?.commercial_statuses?.length,
  );

  return (
    <section
      aria-label="Retrieved judgment passages"
      className="rounded-xl border border-borderline bg-white p-4 shadow-card sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderline pb-3">
        <div className="flex items-center gap-2">
          <BookOpenIcon className="h-4 w-4 text-brand" aria-hidden="true" />
          <h2 className="font-serif text-base font-bold text-ink-primary">
            Source Passages
          </h2>
        </div>

        <span className="text-xs font-medium text-ink-secondary tabular-nums-data">
          {searchResult.total_results} passage{searchResult.total_results === 1 ? '' : 's'} ·{' '}
          {uniqueDocCount} judgment{uniqueDocCount === 1 ? '' : 's'} ·{' '}
          <span className="uppercase">{searchResult.mode}</span>
          {activeFilterCount > 0 ? ` · ${activeFilterCount} filter${activeFilterCount === 1 ? '' : 's'}` : ''}
        </span>
      </div>

      {searchResult.results.length === 0 ? (
        <div className="mt-4 rounded-lg border border-borderline bg-subtle p-5 text-sm text-ink-secondary">
          {activeFilterCount > 0 ? (
            <>
              <p className="font-semibold text-ink-primary">
                No judgments match the selected filters. Try removing one or more filters.
              </p>
              {hasCategoryFilter && (
                <p className="mt-1 text-xs leading-relaxed text-ink-secondary">
                  The corpus currently contains no matching records for that document type or
                  commercial status combination.
                </p>
              )}
            </>
          ) : (
            <>
              <p className="font-semibold text-ink-primary">No matching passages found</p>
              <p className="mt-1 text-xs leading-relaxed">
                No passages matched this query under{' '}
                <span className="font-semibold uppercase">{searchResult.mode}</span> retrieval. Try
                broadening statutory keywords or switching to Hybrid (RRF) search.
              </p>
            </>
          )}
        </div>
      ) : (
        <div className="mt-4 space-y-4">
          {searchResult.results.map((item, idx) => (
            <PassageCard
              key={item.passage_id}
              item={item}
              rank={idx + 1}
              isHighlighted={selectedPassageId === item.passage_id}
              isCitedInAnswer={citedPassageIds.has(item.passage_id)}
              onOpenPdf={onOpenPdf}
            />
          ))}
        </div>
      )}
    </section>
  );
}
