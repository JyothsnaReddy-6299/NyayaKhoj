import { useState, type FormEvent, type KeyboardEvent } from 'react';
import type { RetrievalMode } from '../types/api';
import { ClockHistoryIcon, SearchIcon, SparkDocumentIcon } from './Icons';
import { InfoTooltip } from './Tooltip';

interface ResearchWorkspaceProps {
  query: string;
  mode: RetrievalMode;
  topK: number;
  allowBm25Fallback: boolean;
  isSearching: boolean;
  isAnswering: boolean;
  historyCount: number;
  showHistory: boolean;
  onQueryChange: (value: string) => void;
  onTopKChange: (topK: number) => void;
  onAllowFallbackChange: (allow: boolean) => void;
  onToggleHistory: () => void;
  onAskAndSearch: () => void;
  onSearchOnly: () => void;
}

const DEPTH_OPTIONS: Array<{ value: number; label: string }> = [
  { value: 3, label: 'Top 3 passages (Recommended for QA)' },
  { value: 5, label: 'Top 5 passages' },
  { value: 8, label: 'Top 8 passages' },
  { value: 10, label: 'Top 10 passages' },
];

export function ResearchWorkspace({
  query,
  mode,
  topK,
  allowBm25Fallback,
  isSearching,
  isAnswering,
  historyCount,
  showHistory,
  onQueryChange,
  onTopKChange,
  onAllowFallbackChange,
  onToggleHistory,
  onAskAndSearch,
  onSearchOnly,
}: ResearchWorkspaceProps) {
  const [validationMessage, setValidationMessage] = useState<string | null>(null);

  const isBusy = isSearching || isAnswering;
  const trimmedLength = query.trim().length;
  const canSearchPassages = trimmedLength >= 1 && !isBusy;
  const canAskQuestion = trimmedLength >= 3 && !isBusy;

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
      className="flex h-full flex-col rounded-xl border border-borderline bg-white p-5 shadow-card sm:p-6"
    >
      <form onSubmit={handleSubmit} className="flex flex-1 flex-col justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <h2 className="font-serif text-lg font-bold text-ink-primary">
                Legal Research Workspace
              </h2>
              <p className="mt-0.5 text-xs leading-relaxed text-ink-secondary sm:text-sm">
                Search Indian High Court judgment passages or synthesize an evidence-grounded
                answer with verifiable physical page citations.
              </p>
            </div>
            <div className="flex shrink-0 items-center gap-2">
              {query.length > 0 && !isBusy && (
                <button
                  type="button"
                  onClick={() => {
                    onQueryChange('');
                    setValidationMessage(null);
                  }}
                  className="rounded-md px-2 py-1 text-xs font-medium text-ink-muted transition hover:bg-subtle hover:text-ink-primary"
                >
                  Clear query
                </button>
              )}
              <button
                type="button"
                onClick={onToggleHistory}
                aria-expanded={showHistory}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40 ${
                  showHistory
                    ? 'border-brand bg-brand-soft text-brand'
                    : 'border-borderline bg-subtle text-ink-secondary hover:border-slate-300 hover:bg-white hover:text-ink-primary'
                }`}
              >
                <ClockHistoryIcon className="h-3.5 w-3.5" aria-hidden="true" />
                <span>History</span>
                {historyCount > 0 && (
                  <span
                    className={`rounded-full px-1.5 py-0.5 text-[10px] font-semibold tabular-nums-data ${
                      showHistory ? 'bg-brand text-white' : 'bg-slate-200/80 text-ink-secondary'
                    }`}
                  >
                    {historyCount}
                  </span>
                )}
              </button>
            </div>
          </div>

          <label htmlFor="research-query" className="sr-only">
            Legal research question or keyword query
          </label>
          <textarea
            id="research-query"
            rows={7}
            maxLength={1000}
            value={query}
            onChange={(e) => handleQueryInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask a legal research question (e.g., What grounds are discussed for challenging an arbitral award under Section 34?) or enter statutory terms and party names..."
            className="mt-3 w-full rounded-lg border border-slate-300 bg-subtle px-4 py-3 text-sm leading-relaxed text-ink-primary placeholder:text-slate-400 transition focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/20"
          />

          <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className={validationMessage ? 'font-medium text-rose-700' : 'text-ink-muted'}>
              {validationMessage ??
                'Minimum 3 characters for Search & Answer · Ctrl+Enter to submit'}
            </span>
            <span className="tabular-nums-data text-ink-muted">{query.length} / 1000</span>
          </div>
        </div>

        <div className="flex flex-col gap-3.5 border-t border-borderline pt-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:flex-wrap sm:items-end sm:justify-between">
            <div>
              <div className="flex items-center gap-1.5">
                <label
                  htmlFor="retrieval-depth"
                  className="text-xs font-semibold uppercase tracking-wider text-ink-secondary"
                >
                  Retrieval Depth (top_k)
                </label>
                <InfoTooltip
                  label="Top-K depth explanation"
                  content="Controls how many ranked passages are retrieved (and supplied to QA). Top 3 keeps Groq requests reliably within the 8,000 TPM budget."
                />
              </div>
              <select
                id="retrieval-depth"
                value={topK}
                disabled={isBusy}
                onChange={(e) => onTopKChange(Number(e.target.value))}
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-ink-primary transition focus:border-brand focus:outline-none focus:ring-2 focus:ring-brand/20 disabled:opacity-60 sm:w-auto"
              >
                {DEPTH_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </div>

            {mode === 'hybrid' && (
              <div className="flex items-center gap-2 pb-1">
                <label className="flex cursor-pointer items-center gap-2 text-xs text-ink-secondary">
                  <input
                    type="checkbox"
                    checked={allowBm25Fallback}
                    disabled={isBusy}
                    onChange={(e) => onAllowFallbackChange(e.target.checked)}
                    className="h-4 w-4 rounded border-slate-300 text-brand focus:ring-brand"
                  />
                  <span>Allow explicit BM25 fallback if Hybrid is unavailable</span>
                </label>
                <InfoTooltip
                  label="BM25 fallback behavior"
                  content="Disabled by default so Hybrid never silently downgrades. When checked, QA falls back to BM25 only if Gemini/FAISS is unavailable and discloses the fallback clearly."
                />
              </div>
            )}
          </div>

          <div className="flex flex-col gap-2.5 sm:flex-row sm:justify-end">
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
              className="inline-flex items-center justify-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-ink-primary transition hover:border-slate-400 hover:bg-subtle focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <SearchIcon className="h-4 w-4 text-ink-secondary" aria-hidden="true" />
              <span>{isSearching && !isAnswering ? 'Searching Passages...' : 'Search Passages'}</span>
            </button>

            <button
              type="submit"
              disabled={isBusy}
              className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#FF9B51] px-5 py-2.5 text-sm font-semibold text-[#25343F] shadow-sm transition hover:bg-[#F08637] focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51] focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <SparkDocumentIcon className="h-4 w-4" aria-hidden="true" />
              <span>{isAnswering ? 'Synthesizing & Verifying...' : 'Search & Answer'}</span>
            </button>
          </div>
        </div>
      </form>
    </section>
  );
}
