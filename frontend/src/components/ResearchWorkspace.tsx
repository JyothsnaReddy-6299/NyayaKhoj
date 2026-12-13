import { useState, type FormEvent, type KeyboardEvent } from 'react';
import type { RetrievalMode, SearchFilterFacetsResponse, SearchFilters } from '../types/api';
import {
  ChevronDownIcon,
  ClockHistoryIcon,
  FilterSlidersIcon,
  SearchIcon,
  SparkDocumentIcon,
} from './Icons';
import { SearchFiltersBar, countActiveFilters } from './SearchFiltersBar';

interface ResearchWorkspaceProps {
  query: string;
  mode: RetrievalMode;
  topK: number;
  allowBm25Fallback: boolean;
  filters: SearchFilters;
  facets: SearchFilterFacetsResponse | null;
  facetsLoading: boolean;
  facetsError: string | null;
  isSearching: boolean;
  isAnswering: boolean;
  historyCount: number;
  showHistory: boolean;
  onQueryChange: (value: string) => void;
  onModeChange: (mode: RetrievalMode) => void;
  onTopKChange: (topK: number) => void;
  onAllowFallbackChange: (allow: boolean) => void;
  onFiltersChange: (next: SearchFilters) => void;
  onRetryFacets: () => void;
  onToggleHistory: () => void;
  onAskAndSearch: () => void;
  onSearchOnly: () => void;
}

const MODE_OPTIONS: Array<{ value: RetrievalMode; label: string }> = [
  { value: 'hybrid', label: 'Hybrid (RRF)' },
  { value: 'bm25', label: 'BM25' },
  { value: 'semantic', label: 'Semantic' },
];

const DEPTH_OPTIONS: Array<{ value: number; label: string }> = [
  { value: 3, label: 'Top 3' },
  { value: 5, label: 'Top 5' },
  { value: 8, label: 'Top 8' },
  { value: 10, label: 'Top 10' },
];

export function ResearchWorkspace({
  query,
  mode,
  topK,
  allowBm25Fallback,
  filters,
  facets,
  facetsLoading,
  facetsError,
  isSearching,
  isAnswering,
  historyCount,
  showHistory,
  onQueryChange,
  onModeChange,
  onTopKChange,
  onAllowFallbackChange,
  onFiltersChange,
  onRetryFacets,
  onToggleHistory,
  onAskAndSearch,
  onSearchOnly,
}: ResearchWorkspaceProps) {
  const [validationMessage, setValidationMessage] = useState<string | null>(null);
  const [filtersExpanded, setFiltersExpanded] = useState<boolean>(false);
  const [advancedExpanded, setAdvancedExpanded] = useState<boolean>(false);

  const isBusy = isSearching || isAnswering;
  const trimmedLength = query.trim().length;
  const canSearchPassages = trimmedLength >= 1 && !isBusy;
  const canAskQuestion = trimmedLength >= 3 && !isBusy;
  const activeFilterCount = countActiveFilters(filters);
  const activeModeLabel = MODE_OPTIONS.find((opt) => opt.value === mode)?.label ?? 'Hybrid (RRF)';

  const handleQueryInput = (value: string) => {
    if (validationMessage && value.trim().length >= 3) {
      setValidationMessage(null);
    }
    onQueryChange(value);
  };

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (trimmedLength < 3) {
      setValidationMessage('Enter at least 3 characters to run a grounded QA query.');
      return;
    }
    if (!isBusy) {
      setValidationMessage(null);
      onAskAndSearch();
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      if (canAskQuestion) {
        setValidationMessage(null);
        onAskAndSearch();
      } else if (trimmedLength < 3) {
        setValidationMessage('Enter at least 3 characters to submit with Ctrl+Enter.');
      }
    }
  };

  return (
    <section
      aria-label="Legal research query workspace"
      className="rounded-xl border border-borderline bg-white p-4 shadow-card sm:p-5"
    >
      <form onSubmit={handleSubmit} className="space-y-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h1 className="font-serif text-lg font-bold text-ink-primary">
            Legal Research
          </h1>
          <div className="flex items-center gap-2">
            {query.length > 0 && !isBusy && (
              <button
                type="button"
                onClick={() => {
                  onQueryChange('');
                  setValidationMessage(null);
                }}
                className="rounded-md px-2 py-1 text-xs font-medium text-ink-muted transition hover:bg-subtle hover:text-ink-primary"
              >
                Clear
              </button>
            )}
            <button
              type="button"
              onClick={onToggleHistory}
              aria-expanded={showHistory}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51] ${
                showHistory
                  ? 'border-[#FF9B51] bg-[#FFF3E8] text-[#25343F]'
                  : 'border-borderline bg-subtle text-ink-secondary hover:bg-white hover:text-ink-primary'
              }`}
            >
              <ClockHistoryIcon className="h-3.5 w-3.5" aria-hidden="true" />
              <span>History</span>
              {historyCount > 0 && (
                <span className="rounded-full bg-[#25343F] px-1.5 py-0.5 text-[10px] font-semibold tabular-nums-data text-white">
                  {historyCount}
                </span>
              )}
            </button>
          </div>
        </div>

        <div>
          <label htmlFor="research-query" className="sr-only">
            Legal research question or keyword query
          </label>
          <textarea
            id="research-query"
            rows={3}
            maxLength={1000}
            value={query}
            onChange={(e) => handleQueryInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a legal research question (e.g., What grounds are discussed for challenging an arbitral award under Section 34?) or search statutory terms..."
            className="w-full rounded-lg border border-borderline bg-subtle px-3.5 py-2.5 text-sm leading-relaxed text-ink-primary placeholder:text-ink-muted transition focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/15"
          />
          {validationMessage && (
            <p className="mt-1 text-xs font-medium text-rose-700">{validationMessage}</p>
          )}
        </div>

        {/* Compact secondary toggles + primary actions bar */}
        <div className="flex flex-col gap-2.5 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              aria-expanded={filtersExpanded}
              onClick={() => setFiltersExpanded((prev) => !prev)}
              className={`inline-flex h-[34px] items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51] ${
                filtersExpanded || activeFilterCount > 0
                  ? 'border-[#FF9B51] bg-[#FFF3E8] text-[#25343F]'
                  : 'border-borderline bg-white text-ink-secondary hover:bg-subtle hover:text-ink-primary'
              }`}
            >
              <FilterSlidersIcon className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Filters</span>
              {activeFilterCount > 0 && (
                <span className="rounded-full bg-[#25343F] px-1.5 py-0.5 text-[10px] font-semibold tabular-nums-data text-white">
                  {activeFilterCount}
                </span>
              )}
              <ChevronDownIcon
                className={`h-3 w-3 transition-transform ${filtersExpanded ? 'rotate-180' : ''}`}
                aria-hidden="true"
              />
            </button>

            <button
              type="button"
              aria-expanded={advancedExpanded}
              onClick={() => setAdvancedExpanded((prev) => !prev)}
              className={`inline-flex h-[34px] items-center gap-1.5 rounded-lg border px-2.5 text-xs font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51] ${
                advancedExpanded
                  ? 'border-[#25343F] bg-subtle text-ink-primary'
                  : 'border-borderline bg-white text-ink-secondary hover:bg-subtle hover:text-ink-primary'
              }`}
            >
              <span>Advanced Options</span>
              <span className="rounded bg-subtle px-1.5 py-0.5 text-[10px] font-semibold text-ink-secondary ring-1 ring-borderline">
                {activeModeLabel} · Top {topK}
              </span>
              <ChevronDownIcon
                className={`h-3 w-3 transition-transform ${advancedExpanded ? 'rotate-180' : ''}`}
                aria-hidden="true"
              />
            </button>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row sm:items-center">
            <button
              type="button"
              onClick={() => {
                if (trimmedLength < 1) {
                  setValidationMessage('Enter at least 1 character to search passages.');
                  return;
                }
                setValidationMessage(null);
                onSearchOnly();
              }}
              disabled={!canSearchPassages && trimmedLength > 0 ? true : isBusy}
              className="inline-flex h-9 items-center justify-center gap-2 rounded-lg border border-borderline bg-white px-3.5 text-xs font-semibold text-ink-primary transition hover:bg-subtle focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <SearchIcon className="h-3.5 w-3.5 text-ink-secondary" aria-hidden="true" />
              <span>{isSearching && !isAnswering ? 'Searching...' : 'Search Passages'}</span>
            </button>

            <button
              type="submit"
              disabled={isBusy}
              className="inline-flex h-9 items-center justify-center gap-2 rounded-lg bg-[#FF9B51] px-4 text-xs font-semibold text-[#25343F] shadow-sm transition hover:bg-[#F08637] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51] focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <SparkDocumentIcon className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{isAnswering ? 'Answering...' : 'Search & Answer'}</span>
            </button>
          </div>
        </div>

        {advancedExpanded && (
          <div
            aria-label="Advanced retrieval options"
            className="flex flex-wrap items-center gap-3 rounded-lg border border-borderline bg-subtle/60 px-3 py-2.5"
          >
            <div
              role="group"
              aria-label="Retrieval mode"
              className="inline-flex items-center rounded-lg border border-borderline bg-white p-0.5"
            >
              {MODE_OPTIONS.map((opt) => {
                const active = mode === opt.value;
                return (
                  <button
                    key={opt.value}
                    type="button"
                    disabled={isBusy}
                    aria-pressed={active}
                    onClick={() => onModeChange(opt.value)}
                    className={`rounded-md px-2.5 py-1 text-xs font-semibold transition focus:outline-none ${
                      active
                        ? 'bg-[#25343F] text-white ring-1 ring-[#FF9B51]'
                        : 'text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <div className="flex items-center gap-1.5">
              <label htmlFor="retrieval-depth" className="text-xs font-medium text-ink-secondary">
                Passages:
              </label>
              <select
                id="retrieval-depth"
                value={topK}
                disabled={isBusy}
                onChange={(e) => onTopKChange(Number(e.target.value))}
                className="h-8 rounded-lg border border-borderline bg-white px-2.5 text-xs font-medium text-ink-primary focus:border-brand focus:outline-none focus:ring-2 focus:ring-brand/15 disabled:opacity-60"
              >
                {DEPTH_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            {mode === 'hybrid' && (
              <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs text-ink-secondary">
                <input
                  type="checkbox"
                  checked={allowBm25Fallback}
                  disabled={isBusy}
                  onChange={(e) => onAllowFallbackChange(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-borderline text-brand focus:ring-brand"
                />
                <span>Allow BM25 fallback if semantic index is unavailable</span>
              </label>
            )}
          </div>
        )}

        <SearchFiltersBar
          filters={filters}
          facets={facets}
          facetsLoading={facetsLoading}
          facetsError={facetsError}
          isExpanded={filtersExpanded}
          isBusy={isBusy}
          onFiltersChange={onFiltersChange}
          onRetryFacets={onRetryFacets}
        />
      </form>
    </section>
  );
}
