import type { QAResponse, RetrievalMode, SearchFilters, SearchResponse } from '../types/api';
import { ClockHistoryIcon, CloseIcon } from './Icons';
import { countActiveFilters } from './SearchFiltersBar';

export interface RecentResearchEntry {
  id: string;
  query: string;
  mode: RetrievalMode;
  topK: number;
  action: 'search' | 'qa';
  executedAt: string;
  filters?: SearchFilters | null;
  searchResult: SearchResponse | null;
  qaResult: QAResponse | null;
}

interface RecentResearchPanelProps {
  entries: RecentResearchEntry[];
  onRestoreEntry: (entry: RecentResearchEntry) => void;
  onClearHistory: () => void;
  onClose?: () => void;
}

function formatTimestamp(iso: string): string {
  try {
    return new Date(iso).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  } catch {
    return '';
  }
}

export function RecentResearchPanel({
  entries,
  onRestoreEntry,
  onClearHistory,
  onClose,
}: RecentResearchPanelProps) {
  return (
    <section
      aria-label="Recent research queries in this browser"
      className="rounded-xl border border-borderline bg-white p-5 shadow-card"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderline pb-3">
        <div className="flex items-center gap-2">
          <ClockHistoryIcon className="h-4 w-4 text-brand" aria-hidden="true" />
          <h2 className="font-serif text-base font-bold text-ink-primary">
            Recent Research Session History
          </h2>
          <span className="rounded-full bg-subtle px-2 py-0.5 text-[11px] font-medium text-ink-secondary ring-1 ring-borderline">
            {entries.length} saved locally
          </span>
        </div>

        <div className="flex items-center gap-3">
          {entries.length > 0 && (
            <button
              type="button"
              onClick={onClearHistory}
              className="text-xs font-medium text-ink-muted transition hover:text-rose-700 focus:outline-none focus-visible:underline"
            >
              Clear history
            </button>
          )}
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close search history"
              className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-borderline bg-subtle text-ink-secondary transition hover:bg-white hover:text-ink-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
            >
              <CloseIcon className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          )}
        </div>
      </div>

      {entries.length === 0 ? (
        <p className="mt-3 text-xs leading-relaxed text-ink-secondary">
          Queries executed in this browser will appear here so you can revisit retrieved passages,
          verified citations, and abstention states without re-running API calls.
        </p>
      ) : (
        <div className="mt-3 grid grid-cols-1 gap-2.5 md:grid-cols-2">
          {entries.map((entry) => {
            const passageCount = entry.searchResult?.total_results ?? 0;
            const verifiedCount = entry.qaResult?.citations.length ?? 0;
            const filterCount = countActiveFilters(entry.filters);
            return (
              <button
                key={entry.id}
                type="button"
                onClick={() => onRestoreEntry(entry)}
                className="group flex flex-col justify-between rounded-lg border border-borderline bg-subtle p-3.5 text-left transition hover:border-brand/50 hover:bg-white hover:shadow-sm focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
              >
                <p className="line-clamp-2 text-xs font-medium leading-relaxed text-ink-primary group-hover:text-brand">
                  {entry.query}
                </p>
                <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-ink-muted">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="rounded bg-white px-1.5 py-0.5 font-semibold uppercase text-ink-primary ring-1 ring-borderline">
                      {entry.mode} · k={entry.topK}
                    </span>
                    <span className="rounded bg-white px-1.5 py-0.5 text-ink-secondary ring-1 ring-borderline">
                      {passageCount} passage{passageCount === 1 ? '' : 's'}
                    </span>
                    {filterCount > 0 && (
                      <span className="rounded bg-brand-soft px-1.5 py-0.5 font-medium text-brand ring-1 ring-brand-border">
                        {filterCount} filter{filterCount === 1 ? '' : 's'}
                      </span>
                    )}
                    {entry.qaResult && (
                      <span
                        className={`rounded px-1.5 py-0.5 font-medium ${
                          entry.qaResult.abstained
                            ? 'bg-amber-50 text-amber-900 ring-1 ring-amber-200'
                            : 'bg-brand-soft text-brand ring-1 ring-brand-border'
                        }`}
                      >
                        {entry.qaResult.abstained
                          ? 'Abstained'
                          : `${verifiedCount} citation${verifiedCount === 1 ? '' : 's'}`}
                      </span>
                    )}
                  </div>
                  <span className="tabular-nums-data">{formatTimestamp(entry.executedAt)}</span>
                </div>
              </button>
            );
          })}
        </div>
      )}
    </section>
  );
}
