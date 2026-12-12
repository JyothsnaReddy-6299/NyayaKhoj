import type { VerifiedCitation } from '../types/api';

interface CitationPanelProps {
  citations: VerifiedCitation[];
  hasQaResult: boolean;
  abstained: boolean;
  selectedPassageId: number | null;
  onSelectPassage: (passageId: number) => void;
}

export function CitationPanel({
  citations,
  hasQaResult,
  abstained,
  selectedPassageId,
  onSelectPassage,
}: CitationPanelProps) {
  return (
    <section
      aria-label="Verified legal citations"
      className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
    >
      <div className="flex items-center justify-between border-b border-slate-100 pb-3">
        <h2 className="font-serif text-lg font-bold text-slate-900">
          Verified Citations
        </h2>
        {hasQaResult && (
          <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
            {citations.length} verified
          </span>
        )}
      </div>

      {!hasQaResult ? (
        <p className="mt-4 text-sm text-slate-500">
          Verified citations linking claims to exact source filenames, physical PDF page
          numbers, and verbatim excerpts will appear here after running Grounded QA.
        </p>
      ) : citations.length === 0 ? (
        <div className="mt-4 rounded-md border border-slate-200 bg-slate-50 p-4 text-sm text-slate-700">
          {abstained
            ? 'Zero citations returned because the answer abstained due to insufficient verified evidence.'
            : 'No verified citations were returned for this response.'}
        </div>
      ) : (
        <div className="mt-4 space-y-3.5">
          {citations.map((cite, idx) => {
            const isSelected = selectedPassageId === cite.passage_id;
            const pagesText = cite.physical_page_numbers.join(', ');
            return (
              <article
                key={`${cite.citation_id}-${cite.passage_id}-${idx}`}
                className={`rounded-md border p-4 transition ${
                  isSelected
                    ? 'border-blue-700 bg-blue-50/40 ring-1 ring-blue-700/20'
                    : 'border-slate-200 bg-slate-50/50 hover:border-slate-300'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="inline-flex items-center rounded bg-slate-900 px-2 py-0.5 font-mono text-xs font-semibold text-white">
                      {cite.citation_id}
                    </span>
                    <span className="font-mono text-xs font-medium text-slate-800">
                      {cite.original_filename}
                    </span>
                  </div>
                  <div className="flex flex-wrap items-center gap-2 text-xs">
                    <span className="rounded border border-blue-200 bg-blue-50 px-2 py-0.5 font-medium text-blue-900">
                      PDF Page{cite.physical_page_numbers.length > 1 ? 's' : ''}: {pagesText}
                    </span>
                    <button
                      type="button"
                      onClick={() => onSelectPassage(cite.passage_id)}
                      className="rounded border border-slate-300 bg-white px-2 py-0.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
                    >
                      Passage #{cite.passage_id}
                    </button>
                  </div>
                </div>

                {(cite.court || cite.year !== null) && (
                  <p className="mt-1.5 text-xs text-slate-600">
                    {[cite.court, cite.year].filter(Boolean).join(' · ')}
                  </p>
                )}

                <blockquote className="mt-2.5 whitespace-pre-wrap rounded border-l-4 border-blue-700 bg-white px-3 py-2 font-mono text-xs leading-relaxed text-slate-800">
                  {cite.supporting_excerpt}
                </blockquote>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
