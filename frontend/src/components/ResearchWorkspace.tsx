import type { FormEvent, KeyboardEvent } from 'react';
import type { RetrievalMode } from '../types/api';

interface ResearchWorkspaceProps {
  query: string;
  mode: RetrievalMode;
  topK: number;
  allowBm25Fallback: boolean;
  isLoading: boolean;
  onQueryChange: (value: string) => void;
  onModeChange: (mode: RetrievalMode) => void;
  onTopKChange: (topK: number) => void;
  onAllowFallbackChange: (allow: boolean) => void;
  onAskAndSearch: () => void;
  onSearchOnly: () => void;
}

const MODE_OPTIONS: Array<{ value: RetrievalMode; label: string; hint: string }> = [
  { value: 'hybrid', label: 'Hybrid (RRF)', hint: 'BM25 + Gemini FAISS' },
  { value: 'bm25', label: 'BM25', hint: 'Exact legal keywords' },
  { value: 'semantic', label: 'Semantic', hint: 'Gemini vector similarity' },
];

const DEPTH_OPTIONS = [3, 5, 8, 10];

export function ResearchWorkspace({
  query,
  mode,
  topK,
  allowBm25Fallback,
  isLoading,
  onQueryChange,
  onModeChange,
  onTopKChange,
  onAllowFallbackChange,
  onAskAndSearch,
  onSearchOnly,
}: ResearchWorkspaceProps) {
  const trimmedLength = query.trim().length;
  const canSearchPassages = trimmedLength >= 1 && !isLoading;
  const canAskQuestion = trimmedLength >= 3 && !isLoading;

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (canAskQuestion) {
      onAskAndSearch();
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>) => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter' && canAskQuestion) {
      event.preventDefault();
      onAskAndSearch();
    }
  };

  return (
    <section
      aria-label="Legal research query workspace"
      className="rounded-lg border border-slate-200 bg-white p-5 shadow-sm sm:p-6"
    >
      <form onSubmit={handleSubmit} className="space-y-4">
        <div>
          <label
            htmlFor="research-query"
            className="block text-sm font-semibold text-slate-900"
          >
            Legal Research Question or Keyword Query
          </label>
          <p className="mt-0.5 text-xs text-slate-500">
            Ask a natural-language question grounded in the ingested High Court orders/judgments, or
            search passages directly by statute, section, or party name.
          </p>
          <textarea
            id="research-query"
            rows={3}
            maxLength={1000}
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="e.g., What grounds are discussed for challenging an arbitral award under Section 34?"
            className="mt-2.5 w-full rounded-md border border-slate-300 bg-slate-50/50 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-700 focus:bg-white focus:outline-none focus:ring-2 focus:ring-blue-700/20"
          />
          <div className="mt-1 flex items-center justify-between text-xs text-slate-500">
            <span>Minimum 3 characters for Grounded QA · Ctrl+Enter to submit</span>
            <span>{query.length}/1000</span>
          </div>
        </div>

        <div className="flex flex-col gap-4 border-t border-slate-100 pt-4 lg:flex-row lg:items-end lg:justify-between">
          <div className="flex flex-wrap items-end gap-4">
            <fieldset>
              <legend className="text-xs font-semibold uppercase tracking-wide text-slate-600">
                Retrieval Mode
              </legend>
              <div className="mt-1.5 inline-flex rounded-md border border-slate-300 bg-slate-50 p-0.5">
                {MODE_OPTIONS.map((opt) => {
                  const active = mode === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => onModeChange(opt.value)}
                      disabled={isLoading}
                      title={opt.hint}
                      className={`rounded px-3 py-1.5 text-xs font-medium transition ${
                        active
                          ? 'bg-slate-900 text-white shadow-sm'
                          : 'text-slate-700 hover:bg-white hover:text-slate-900'
                      } disabled:cursor-not-allowed disabled:opacity-60`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </fieldset>

            <div>
              <label
                htmlFor="retrieval-depth"
                className="block text-xs font-semibold uppercase tracking-wide text-slate-600"
              >
                Passages (top_k)
              </label>
              <select
                id="retrieval-depth"
                value={topK}
                disabled={isLoading}
                onChange={(e) => onTopKChange(Number(e.target.value))}
                className="mt-1.5 rounded-md border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 focus:border-blue-700 focus:outline-none focus:ring-2 focus:ring-blue-700/20 disabled:opacity-60"
              >
                {DEPTH_OPTIONS.map((k) => (
                  <option key={k} value={k}>
                    Top {k} passages
                  </option>
                ))}
              </select>
            </div>

            {mode === 'hybrid' && (
              <label className="flex cursor-pointer items-center gap-2 pb-1 text-xs text-slate-700">
                <input
                  type="checkbox"
                  checked={allowBm25Fallback}
                  disabled={isLoading}
                  onChange={(e) => onAllowFallbackChange(e.target.checked)}
                  className="h-3.5 w-3.5 rounded border-slate-300 text-blue-700 focus:ring-blue-700"
                />
                <span>Permit explicit BM25 fallback if Hybrid is unavailable</span>
              </label>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={onSearchOnly}
              disabled={!canSearchPassages}
              className="rounded-md border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isLoading ? 'Working...' : 'Search Passages'}
            </button>
            <button
              type="submit"
              disabled={!canAskQuestion}
              className="rounded-md bg-blue-800 px-5 py-2 text-sm font-semibold text-white shadow-sm transition hover:bg-blue-900 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isLoading ? 'Running Research Query...' : 'Search & Answer'}
            </button>
          </div>
        </div>
      </form>
    </section>
  );
}
