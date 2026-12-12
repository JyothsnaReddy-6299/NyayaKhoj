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
import { Header, type WorkspaceView } from './components/Header';
import { PassagesPanel } from './components/PassagesPanel';
import { PdfViewerModal } from './components/PdfViewerModal';
import {
  RecentResearchPanel,
  type RecentResearchEntry,
} from './components/RecentResearchPanel';
import { ResearchWorkspace } from './components/ResearchWorkspace';
import { filtersEqual, normalizeFiltersPayload } from './components/SearchFiltersBar';
import { SystemStatusBar } from './components/SystemStatusBar';
import type {
  HealthResponse,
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

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [isCheckingHealth, setIsCheckingHealth] = useState<boolean>(true);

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
    setHealthError(null);
    try {
      const data = await fetchHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setHealthError(formatError(err));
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
    if (activeView === 'history' || activeView === 'answer') {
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
    if (activeView === 'history') {
      setActiveView('split');
    }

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

  return (
    <div className="min-h-screen bg-canvas text-ink-primary">
      <Header
        health={health}
        healthError={healthError}
        isCheckingHealth={isCheckingHealth}
        activeView={activeView}
        citationCount={qaResult?.citations.length ?? 0}
        passageCount={searchResult?.total_results ?? 0}
        historyCount={recentEntries.length}
        onViewChange={setActiveView}
        onRefreshHealth={() => void loadHealth()}
      />

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6 lg:px-8">
        <SystemStatusBar health={health} searchResult={searchResult} qaResult={qaResult} />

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
          onQueryChange={setQuery}
          onModeChange={setMode}
          onTopKChange={setTopK}
          onAllowFallbackChange={setAllowBm25Fallback}
          onFiltersChange={setFilters}
          onRetryFacets={() => void loadFacets()}
          onAskAndSearch={() => void handleAskAndSearch()}
          onSearchOnly={() => void handleSearchOnly()}
        />

        {activeView === 'history' ? (
          <RecentResearchPanel
            entries={recentEntries}
            onRestoreEntry={handleRestoreEntry}
            onClearHistory={handleClearHistory}
          />
        ) : (
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {showAnswerColumn && (
              <div
                className={`min-w-0 space-y-6 ${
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
        )}

        {activeView !== 'history' && recentEntries.length > 0 && (
          <RecentResearchPanel
            entries={recentEntries}
            onRestoreEntry={handleRestoreEntry}
            onClearHistory={handleClearHistory}
          />
        )}
      </main>

      <PdfViewerModal
        target={pdfViewerTarget}
        onClose={() => setPdfViewerTarget(null)}
      />
    </div>
  );
}

export default App;
