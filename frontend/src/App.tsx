import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ApiRequestError,
  askLegalQuestion,
  fetchHealth,
  fetchSearchFilterFacets,
  searchPassages,
} from './api/client';
import { AnswerPanel } from './components/AnswerPanel';
import { CitationPanel } from './components/CitationPanel';
import { CompareWorkspace } from './components/CompareWorkspace';
import { Header, type WorkspaceView } from './components/Header';
import { CompareColumnsIcon, NetworkGraphIcon, SearchIcon } from './components/Icons';
import { PassagesPanel } from './components/PassagesPanel';
import { PdfViewerModal } from './components/PdfViewerModal';
import { PrecedentNetworkPage } from './components/PrecedentNetworkPage';
import {
  RecentResearchPanel,
  type RecentResearchEntry,
} from './components/RecentResearchPanel';
import { ResearchWorkspace } from './components/ResearchWorkspace';
import {
  filtersEqual,
  normalizeFiltersPayload,
} from './components/SearchFiltersBar';
import type {
  PdfViewerTarget,
  QAResponse,
  RetrievalMode,
  SearchFilterFacetsResponse,
  SearchFilters,
  SearchResponse,
} from './types/api';

const RECENT_STORAGE_KEY = 'nyayakhoj.recentResearch.v1';
const MAX_RECENT_ENTRIES = 6;

function formatError(err: unknown): string {
  if (err instanceof ApiRequestError) {
    return err.message;
  }
  if (err instanceof Error) {
    return err.message;
  }
  return 'An unexpected error occurred.';
}

function loadRecentEntries(): RecentResearchEntry[] {
  try {
    const raw = window.localStorage.getItem(RECENT_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as RecentResearchEntry[]) : [];
  } catch {
    return [];
  }
}

type AppSection = 'research' | 'compare' | 'network';

export function App() {
  const [isCheckingHealth, setIsCheckingHealth] = useState<boolean>(true);
  const [appSection, setAppSection] = useState<AppSection>('research');
  const [compareRefreshSignal, setCompareRefreshSignal] = useState<number>(0);

  const [activeView, setActiveView] = useState<WorkspaceView>('split');
  const [query, setQuery] = useState<string>('');
  const [mode, setMode] = useState<RetrievalMode>('hybrid');
  const [topK, setTopK] = useState<number>(3);
  const [allowBm25Fallback, setAllowBm25Fallback] = useState<boolean>(false);
  const [filters, setFilters] = useState<SearchFilters>({});
  const [facets, setFacets] = useState<SearchFilterFacetsResponse | null>(null);
  const [facetsLoading, setFacetsLoading] = useState<boolean>(true);
  const [facetsError, setFacetsError] = useState<string | null>(null);

  const [isSearching, setIsSearching] = useState<boolean>(false);
  const [isAnswering, setIsAnswering] = useState<boolean>(false);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [qaResult, setQaResult] = useState<QAResponse | null>(null);
  const [qaError, setQaError] = useState<string | null>(null);
  const [selectedPassageId, setSelectedPassageId] = useState<number | null>(null);
  const [pdfViewerTarget, setPdfViewerTarget] = useState<PdfViewerTarget | null>(null);
  const [showHistory, setShowHistory] = useState<boolean>(false);
  const [recentEntries, setRecentEntries] = useState<RecentResearchEntry[]>(() =>
    loadRecentEntries(),
  );

  const persistRecentEntry = useCallback((entry: RecentResearchEntry) => {
    setRecentEntries((prev) => {
      const deduped = prev.filter(
        (item) =>
          !(
            item.query === entry.query &&
            item.mode === entry.mode &&
            item.topK === entry.topK &&
            item.action === entry.action &&
            filtersEqual(item.filters, entry.filters)
          ),
      );
      const next = [entry, ...deduped].slice(0, MAX_RECENT_ENTRIES);
      try {
        window.localStorage.setItem(RECENT_STORAGE_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage quota errors
      }
      return next;
    });
  }, []);

  const loadHealth = useCallback(async () => {
    setIsCheckingHealth(true);
    try {
      await fetchHealth();
    } catch {
      // Handled gracefully by individual search/QA requests
    } finally {
      setIsCheckingHealth(false);
    }
  }, []);

  const loadFacets = useCallback(async () => {
    setFacetsLoading(true);
    setFacetsError(null);
    try {
      const data = await fetchSearchFilterFacets();
      setFacets(data);
    } catch (err) {
      setFacets(null);
      setFacetsError(formatError(err));
    } finally {
      setFacetsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadHealth();
    void loadFacets();
  }, [loadHealth, loadFacets]);

  const handleSearchOnly = async () => {
    const trimmed = query.trim();
    if (!trimmed || isSearching || isAnswering) return;

    const activeFilters = normalizeFiltersPayload(filters);

    setIsSearching(true);
    setSearchError(null);
    setSearchResult(null);
    setSelectedPassageId(null);
    // Keep Search Passages and Grounded Answer on the same filter scope
    if (qaResult && !filtersEqual(activeFilters, qaResult.filters)) {
      setQaResult(null);
      setQaError(null);
    }
    if (activeView === 'answer') {
      setActiveView('split');
    }

    try {
      const res = await searchPassages({
        query: trimmed,
        mode,
        top_k: topK,
        filters: activeFilters,
      });
      setSearchResult(res);
      persistRecentEntry({
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        query: trimmed,
        mode,
        topK,
        action: 'search',
        executedAt: new Date().toISOString(),
        filters: activeFilters ?? null,
        searchResult: res,
        qaResult: null,
      });
    } catch (err) {
      setSearchError(formatError(err));
    } finally {
      setIsSearching(false);
    }
  };

  const handleAskAndSearch = async () => {
    const trimmed = query.trim();
    if (trimmed.length < 3 || isSearching || isAnswering) return;

    const activeFilters = normalizeFiltersPayload(filters);

    setIsSearching(true);
    setIsAnswering(true);
    setSearchError(null);
    setSearchResult(null);
    setQaError(null);
    setQaResult(null);
    setSelectedPassageId(null);
    setShowHistory(false);

    const searchPromise = searchPassages({
      query: trimmed,
      mode,
      top_k: topK,
      filters: activeFilters,
    });
    const qaPromise = askLegalQuestion({
      question: trimmed,
      retrieval_mode: mode,
      top_k: topK,
      allow_bm25_fallback: mode === 'hybrid' ? allowBm25Fallback : false,
      filters: activeFilters,
    });

    const [searchSettled, qaSettled] = await Promise.allSettled([searchPromise, qaPromise]);

    const resolvedSearch = searchSettled.status === 'fulfilled' ? searchSettled.value : null;
    const resolvedQa = qaSettled.status === 'fulfilled' ? qaSettled.value : null;

    if (resolvedSearch) {
      setSearchResult(resolvedSearch);
    } else if (searchSettled.status === 'rejected') {
      setSearchError(formatError(searchSettled.reason));
    }

    if (resolvedQa) {
      setQaResult(resolvedQa);
    } else if (qaSettled.status === 'rejected') {
      setQaError(formatError(qaSettled.reason));
    }

    if (resolvedSearch || resolvedQa) {
      persistRecentEntry({
        id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
        query: trimmed,
        mode,
        topK,
        action: 'qa',
        executedAt: new Date().toISOString(),
        filters: activeFilters ?? null,
        searchResult: resolvedSearch,
        qaResult: resolvedQa,
      });
    }

    setIsSearching(false);
    setIsAnswering(false);
  };

  const handleSelectPassage = (passageId: number) => {
    setSelectedPassageId(passageId);
    if (activeView === 'answer') {
      setActiveView('split');
    }
    window.requestAnimationFrame(() => {
      const el = document.getElementById(`passage-${passageId}`);
      if (el) {
        el.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }
    });
  };

  const handleRestoreEntry = (entry: RecentResearchEntry) => {
    setQuery(entry.query);
    setMode(entry.mode);
    setTopK(entry.topK);
    setFilters(entry.filters ?? {});
    setSearchError(null);
    setQaError(null);
    setSearchResult(entry.searchResult);
    setQaResult(entry.qaResult);
    setSelectedPassageId(null);
    setShowHistory(false);
    setActiveView('split');
  };

  const handleClearHistory = () => {
    setRecentEntries([]);
    try {
      window.localStorage.removeItem(RECENT_STORAGE_KEY);
    } catch {
      // Ignore storage errors
    }
  };

  const citedPassageIds = useMemo(
    () => new Set((qaResult?.citations ?? []).map((c) => c.passage_id)),
    [qaResult],
  );

  const showAnswerColumn = activeView === 'split' || activeView === 'answer';
  const showPassagesColumn = activeView === 'split' || activeView === 'passages';

  const citationCount = qaResult?.citations.length ?? 0;
  const passageCount = searchResult?.total_results ?? 0;

  const viewTabs: Array<{ id: WorkspaceView; label: string; count?: number }> = [
    { id: 'split', label: 'Split Workspace' },
    { id: 'answer', label: 'Answer & Citations', count: citationCount > 0 ? citationCount : undefined },
    { id: 'passages', label: 'Passages', count: passageCount > 0 ? passageCount : undefined },
  ];

  return (
    <div className="min-h-screen bg-canvas text-ink-primary">
      <Header
        isCheckingHealth={isCheckingHealth || facetsLoading}
        onRefresh={() => {
          void loadHealth();
          void loadFacets();
          setCompareRefreshSignal((n) => n + 1);
        }}
      />

      <main className="mx-auto max-w-7xl space-y-3.5 px-4 py-3.5 sm:px-6 lg:px-8">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <nav
            aria-label="Primary application modes"
            className="inline-flex flex-wrap items-center gap-1 rounded-xl border border-borderline bg-white p-1 shadow-card"
          >
            <button
              type="button"
              onClick={() => setAppSection('research')}
              aria-current={appSection === 'research' ? 'page' : undefined}
              className={`inline-flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-semibold transition focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51]/60 ${
                appSection === 'research'
                  ? 'bg-[#25343F] text-white shadow-sm ring-1 ring-[#FF9B51]'
                  : 'text-ink-secondary hover:bg-[#EAEFEF] hover:text-ink-primary'
              }`}
            >
              <SearchIcon
                className={`h-3.5 w-3.5 ${appSection === 'research' ? 'text-[#FF9B51]' : ''}`}
                aria-hidden="true"
              />
              <span>Legal Research</span>
            </button>

            <button
              type="button"
              onClick={() => setAppSection('compare')}
              aria-current={appSection === 'compare' ? 'page' : undefined}
              className={`inline-flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-semibold transition focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51]/60 ${
                appSection === 'compare'
                  ? 'bg-[#25343F] text-white shadow-sm ring-1 ring-[#FF9B51]'
                  : 'text-ink-secondary hover:bg-[#EAEFEF] hover:text-ink-primary'
              }`}
            >
              <CompareColumnsIcon
                className={`h-3.5 w-3.5 ${appSection === 'compare' ? 'text-[#FF9B51]' : ''}`}
                aria-hidden="true"
              />
              <span>Compare Judgments</span>
            </button>

            <button
              type="button"
              onClick={() => setAppSection('network')}
              aria-current={appSection === 'network' ? 'page' : undefined}
              className={`inline-flex items-center gap-2 rounded-lg px-3 py-1.5 text-xs font-semibold transition focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51]/60 ${
                appSection === 'network'
                  ? 'bg-[#25343F] text-white shadow-sm ring-1 ring-[#FF9B51]'
                  : 'text-ink-secondary hover:bg-[#EAEFEF] hover:text-ink-primary'
              }`}
            >
              <NetworkGraphIcon
                className={`h-3.5 w-3.5 ${appSection === 'network' ? 'text-[#FF9B51]' : ''}`}
                aria-hidden="true"
              />
              <span>Precedent Network</span>
            </button>
          </nav>
        </div>

        <div className={appSection === 'compare' ? 'block' : 'hidden'}>
          <CompareWorkspace
            onOpenPdf={setPdfViewerTarget}
            refreshSignal={compareRefreshSignal}
          />
        </div>

        <div className={appSection === 'network' ? 'block' : 'hidden'}>
          <PrecedentNetworkPage
            isVisible={appSection === 'network'}
            refreshSignal={compareRefreshSignal}
            onOpenPdf={setPdfViewerTarget}
          />
        </div>

        <div className={appSection === 'research' ? 'space-y-4' : 'hidden'}>
          <ResearchWorkspace
            query={query}
            mode={mode}
            topK={topK}
            allowBm25Fallback={allowBm25Fallback}
            filters={filters}
            facets={facets}
            facetsLoading={facetsLoading}
            facetsError={facetsError}
            isSearching={isSearching}
            isAnswering={isAnswering}
            historyCount={recentEntries.length}
            showHistory={showHistory}
            onQueryChange={setQuery}
            onModeChange={setMode}
            onTopKChange={setTopK}
            onAllowFallbackChange={setAllowBm25Fallback}
            onFiltersChange={setFilters}
            onRetryFacets={() => void loadFacets()}
            onToggleHistory={() => setShowHistory((prev) => !prev)}
            onAskAndSearch={() => void handleAskAndSearch()}
            onSearchOnly={() => void handleSearchOnly()}
          />

          {showHistory && (
            <RecentResearchPanel
              entries={recentEntries}
              onRestoreEntry={handleRestoreEntry}
              onClearHistory={handleClearHistory}
              onClose={() => setShowHistory(false)}
            />
          )}

          {!isSearching &&
          !isAnswering &&
          !searchResult &&
          !qaResult &&
          !searchError &&
          !qaError ? (
            <div className="rounded-xl border border-dashed border-borderline bg-white/80 px-4 py-5 text-center text-xs font-medium text-ink-secondary">
              Search results will appear here.
            </div>
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-3">
                <nav
                  aria-label="Workspace views"
                  className="flex flex-wrap items-center gap-1 rounded-lg border border-borderline bg-white p-1 shadow-card"
                >
                  {viewTabs.map((item) => {
                    const active = activeView === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setActiveView(item.id)}
                        aria-current={active ? 'page' : undefined}
                        className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51] ${
                          active
                            ? 'bg-[#25343F] text-white ring-1 ring-[#FF9B51]'
                            : 'text-ink-secondary hover:bg-subtle hover:text-ink-primary'
                        }`}
                      >
                        <span>{item.label}</span>
                        {item.count !== undefined && (
                          <span
                            className={`rounded-full px-1.5 py-0.5 text-[10px] font-semibold tabular-nums-data ${
                              active ? 'bg-[#FF9B51] text-[#25343F]' : 'bg-slate-200/80 text-ink-secondary'
                            }`}
                          >
                            {item.count}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </nav>
              </div>

              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                {showAnswerColumn && (
                  <div
                    className={`min-w-0 space-y-5 ${
                      activeView === 'answer' ? 'lg:col-span-12' : 'lg:col-span-7'
                    }`}
                  >
                    <AnswerPanel
                      qaResult={qaResult}
                      qaError={qaError}
                      isLoading={isAnswering}
                    />
                    {!qaError && (
                      <CitationPanel
                        citations={qaResult?.citations ?? []}
                        hasQaResult={qaResult !== null}
                        abstained={qaResult?.abstained ?? false}
                        selectedPassageId={selectedPassageId}
                        onSelectPassage={handleSelectPassage}
                        onOpenPdf={setPdfViewerTarget}
                      />
                    )}
                  </div>
                )}

                {showPassagesColumn && (
                  <div className={`min-w-0 ${activeView === 'passages' ? 'lg:col-span-12' : 'lg:col-span-5'}`}>
                    <PassagesPanel
                      searchResult={searchResult}
                      searchError={searchError}
                      isLoading={isSearching}
                      selectedPassageId={selectedPassageId}
                      citedPassageIds={citedPassageIds}
                      onOpenPdf={setPdfViewerTarget}
                    />
                  </div>
                )}
              </div>
            </>
          )}
        </div>
      </main>

      <PdfViewerModal
        target={pdfViewerTarget}
        onClose={() => setPdfViewerTarget(null)}
      />
    </div>
  );
}

export default App;
