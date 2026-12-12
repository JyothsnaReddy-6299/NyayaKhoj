import { useState } from 'react';
import type { SearchResponse, SearchResultItem } from '../types/api';

interface PassagesPanelProps {
  searchResult: SearchResponse | null;
  searchError: string | null;
  isLoading: boolean;
  selectedPassageId: number | null;
}

function PassageCard({
  item,
  rank,
  isHighlighted,
}: {
  item: SearchResultItem;
  rank: number;
  isHighlighted: boolean;
}) {
  const [expanded, setExpanded] = useState(false);
  const isLong = item.passage_text.length > 650;
  const displayedText =
    expanded || !isLong ? item.passage_text : `${item.passage_text.slice(0, 650)}...`;

  return (
    <article
      id={`passage-${item.passage_id}`}
      className={`rounded-md border p-4 transition ${
        isHighlighted
          ? 'border-blue-700 bg-blue-50/40 ring-2 ring-blue-700/20'
          : 'border-slate-200 bg-white'
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-2 border-b border-slate-100 pb-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center rounded bg-slate-900 px-2 py-0.5 text-xs font-semibold text-white">
              Rank #{rank}
            </span>
            <span className="font-mono text-xs font-semibold text-slate-900">
              {item.original_filename}
            </span>
            <span className="text-xs text-slate-500">
              (Passage ID: {item.passage_id})
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
            {item.court && <span>{item.court}</span>}
            {item.bench && <span>· {item.bench}</span>}
            {item.year !== null && <span>· {item.year}</span>}
            <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-700">
              type: {item.document_type}
            </span>
            <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] text-slate-700">
              status: {item.commercial_status}
            </span>
          </div>
        </div>

        <span className="rounded border border-blue-200 bg-blue-50 px-2.5 py-0.5 text-xs font-medium text-blue-900">
          PDF Page{item.physical_page_numbers.length > 1 ? 's' : ''}:{' '}
          {item.physical_page_numbers.join(', ') || 'Unavailable'}
        </span>
      </div>

      <div className="mt-2.5 flex flex-wrap gap-2 text-xs">
        {item.rrf_score !== null && (
          <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-medium text-slate-800">
            RRF Score: {item.rrf_score.toFixed(5)}
          </span>
        )}
        {item.bm25_rank !== null && item.bm25_score !== null && (
          <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-slate-700">
            BM25: rank #{item.bm25_rank} (score {item.bm25_score.toFixed(3)})
          </span>
        )}
        {item.semantic_rank !== null && item.semantic_similarity !== null && (
          <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 text-slate-700">
            Semantic: rank #{item.semantic_rank} (sim {item.semantic_similarity.toFixed(4)})
          </span>
        )}
      </div>

      <p className="mt-3 whitespace-pre-wrap text-xs leading-relaxed text-slate-800">
        {displayedText}
      </p>

      {isLong && (
        <button
          type="button"
          onClick={() => setExpanded((prev) => !prev)}
          className="mt-2 text-xs font-medium text-blue-800 hover:underline"
        >
          {expanded ? 'Show less' : 'Show full passage'}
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
}: PassagesPanelProps) {
  if (isLoading) {
    return (
      <section className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="font-serif text-lg font-bold text-slate-900">Retrieved Passages</h2>
        <div className="mt-4 space-y-3 animate-pulse">
          <div className="h-24 rounded bg-slate-100" />
          <div className="h-24 rounded bg-slate-100" />
        </div>
      </section>
    );
  }

  if (searchError) {
    return (
      <section
        role="alert"
        className="rounded-lg border border-rose-200 bg-rose-50 p-5 text-rose-900 shadow-sm"
      >
        <h2 className="text-sm font-semibold">Passage Search Failed</h2>
        <p className="mt-1 text-sm text-rose-800">{searchError}</p>
      </section>
    );
  }

  if (!searchResult) {
    return (
      <section className="rounded-lg border border-dashed border-slate-300 bg-white p-6 text-slate-600">
        <h2 className="font-serif text-lg font-bold text-slate-900">Retrieved Passages</h2>
        <p className="mt-2 text-sm">
          Run a search to inspect ranked source passages, physical PDF page numbers, and
          BM25 / semantic retrieval contributions.
        </p>
      </section>
    );
  }

  return (
    <section
      aria-label="Retrieved judgment passages"
      className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
        <div>
          <h2 className="font-serif text-lg font-bold text-slate-900">
            Retrieved Passages
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Mode: <span className="font-semibold uppercase">{searchResult.mode}</span> ·{' '}
            {searchResult.total_results} result{searchResult.total_results === 1 ? '' : 's'}{' '}
            in {searchResult.timing_ms} ms
          </p>
        </div>
      </div>

      {searchResult.results.length === 0 ? (
        <div className="mt-4 rounded-md border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700">
          No matching passages were returned for this query under{' '}
          <span className="font-semibold uppercase">{searchResult.mode}</span> mode.
        </div>
      ) : (
        <div className="mt-4 space-y-3.5">
          {searchResult.results.map((item, idx) => (
            <PassageCard
              key={item.passage_id}
              item={item}
              rank={idx + 1}
              isHighlighted={selectedPassageId === item.passage_id}
            />
          ))}
        </div>
      )}
    </section>
  );
}
