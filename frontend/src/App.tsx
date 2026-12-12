import { useCallback, useEffect, useState } from 'react';
import {
  ApiRequestError,
  askLegalQuestion,
  fetchHealth,
  searchPassages,
} from './api/client';
import { AnswerPanel } from './components/AnswerPanel';
import { CitationPanel } from './components/CitationPanel';
import { Header } from './components/Header';
import { PassagesPanel } from './components/PassagesPanel';
import { ResearchWorkspace } from './components/ResearchWorkspace';
import type {
  HealthResponse,
  QAResponse,
  RetrievalMode,
  SearchResponse,
} from './types/api';

function formatError(err: unknown): string {
  if (err instanceof ApiRequestError) {
    return err.message;
  }
  if (err instanceof Error) {
    return err.message;
  }
  return 'An unexpected error occurred.';
}

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [isCheckingHealth, setIsCheckingHealth] = useState<boolean>(true);

  const [query, setQuery] = useState<string>('');
  const [mode, setMode] = useState<RetrievalMode>('hybrid');
  const [topK, setTopK] = useState<number>(3);
  const [allowBm25Fallback, setAllowBm25Fallback] = useState<boolean>(false);

  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [searchResult, setSearchResult] = useState<SearchResponse | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);
  const [qaResult, setQaResult] = useState<QAResponse | null>(null);
  const [qaError, setQaError] = useState<string | null>(null);
  const [selectedPassageId, setSelectedPassageId] = useState<number | null>(null);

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

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  const handleSearchOnly = async () => {
    const trimmed = query.trim();
    if (!trimmed || isLoading) return;

    setIsLoading(true);
    setSearchError(null);
    setSearchResult(null);
    setSelectedPassageId(null);

    try {
      const res = await searchPassages({ query: trimmed, mode, top_k: topK });
      setSearchResult(res);
    } catch (err) {
      setSearchError(formatError(err));
    } finally {
      setIsLoading(false);
    }
  };

  const handleAskAndSearch = async () => {
    const trimmed = query.trim();
    if (trimmed.length < 3 || isLoading) return;

    setIsLoading(true);
    setSearchError(null);
    setSearchResult(null);
    setQaError(null);
    setQaResult(null);
    setSelectedPassageId(null);

    const searchPromise = searchPassages({ query: trimmed, mode, top_k: topK });
    const qaPromise = askLegalQuestion({
      question: trimmed,
      retrieval_mode: mode,
      top_k: topK,
      allow_bm25_fallback: mode === 'hybrid' ? allowBm25Fallback : false,
    });

    const [searchSettled, qaSettled] = await Promise.allSettled([
      searchPromise,
      qaPromise,
    ]);

    if (searchSettled.status === 'fulfilled') {
      setSearchResult(searchSettled.value);
    } else {
      setSearchError(formatError(searchSettled.reason));
    }

    if (qaSettled.status === 'fulfilled') {
      setQaResult(qaSettled.value);
    } else {
      setQaError(formatError(qaSettled.reason));
    }

    setIsLoading(false);
  };

  const handleSelectPassage = (passageId: number) => {
    setSelectedPassageId(passageId);
    const el = document.getElementById(`passage-${passageId}`);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <Header
        health={health}
        healthError={healthError}
        isCheckingHealth={isCheckingHealth}
        onRefreshHealth={() => void loadHealth()}
      />

      <main className="mx-auto max-w-6xl space-y-6 px-4 py-6 sm:px-6">
        <ResearchWorkspace
          query={query}
          mode={mode}
          topK={topK}
          allowBm25Fallback={allowBm25Fallback}
          isLoading={isLoading}
          onQueryChange={setQuery}
          onModeChange={setMode}
          onTopKChange={setTopK}
          onAllowFallbackChange={setAllowBm25Fallback}
          onAskAndSearch={() => void handleAskAndSearch()}
          onSearchOnly={() => void handleSearchOnly()}
        />

        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="space-y-6 lg:col-span-7">
            <AnswerPanel
              qaResult={qaResult}
              qaError={qaError}
              isLoading={isLoading}
            />
            {!qaError && (
              <CitationPanel
                citations={qaResult?.citations ?? []}
                hasQaResult={qaResult !== null}
                abstained={qaResult?.abstained ?? false}
                selectedPassageId={selectedPassageId}
                onSelectPassage={handleSelectPassage}
              />
            )}
          </div>

          <div className="lg:col-span-5">
            <PassagesPanel
              searchResult={searchResult}
              searchError={searchError}
              isLoading={isLoading}
              selectedPassageId={selectedPassageId}
            />
          </div>
        </div>
      </main>
    </div>
  );
}

export default App;
