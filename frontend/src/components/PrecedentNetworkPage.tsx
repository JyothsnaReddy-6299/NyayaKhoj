import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ApiRequestError,
  fetchCitationGraph,
  fetchDocumentCitations,
} from '../api/client';
import type {
  CitationGraphEdge,
  CitationGraphNode,
  CitationGraphResponse,
  DocumentCitationsResponse,
  PdfViewerTarget,
} from '../types/api';
import {
  AlertTriangleIcon,
  ArrowRightIcon,
  CloseIcon,
  InfoCircleIcon,
  NetworkGraphIcon,
  PdfFileIcon,
  SearchIcon,
} from './Icons';
import { NetworkGraphCanvas } from './NetworkGraphCanvas';

interface PrecedentNetworkPageProps {
  isVisible: boolean;
  refreshSignal: number;
  onOpenPdf: (target: PdfViewerTarget) => void;
}

function formatError(err: unknown): string {
  if (err instanceof ApiRequestError) return err.message;
  if (err instanceof Error) return err.message;
  return 'Unable to load citation network from the backend.';
}

function formatDisplayTitle(node: CitationGraphNode): string {
  return (node.case_title && node.case_title.trim()) || node.original_filename;
}

export function PrecedentNetworkPage({
  isVisible,
  refreshSignal,
  onOpenPdf,
}: PrecedentNetworkPageProps) {
  const [graphData, setGraphData] = useState<CitationGraphResponse | null>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [searchTerm, setSearchTerm] = useState<string>('');
  const [courtFilter, setCourtFilter] = useState<string>('');
  const [yearFilter, setYearFilter] = useState<string>('');
  const [connectedOnly, setConnectedOnly] = useState<boolean>(false);

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const detailsCacheRef = useRef<Map<string, DocumentCitationsResponse>>(new Map());
  const [selectedDocDetails, setSelectedDocDetails] =
    useState<DocumentCitationsResponse | null>(null);
  const [detailsLoading, setDetailsLoading] = useState<boolean>(false);
  const [detailsError, setDetailsError] = useState<string | null>(null);
  const [showAllUnresolved, setShowAllUnresolved] = useState<boolean>(false);

  const loadGraph = useCallback(async () => {
    setIsLoading(true);
    setLoadError(null);
    try {
      const data = await fetchCitationGraph({ limit: 100 });
      setGraphData(data);
      detailsCacheRef.current.clear();
    } catch (err) {
      setLoadError(formatError(err));
    } finally {
      setIsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadGraph();
  }, [loadGraph, refreshSignal]);

  // Precompute global resolved degree metrics directly from actual graph edges
  const corpusMetrics = useMemo(() => {
    if (!graphData) {
      return {
        nodeById: new Map<string, CitationGraphNode>(),
        inEdgesByTarget: new Map<string, CitationGraphEdge[]>(),
        outEdgesBySource: new Map<string, CitationGraphEdge[]>(),
        mostCited: [] as Array<{ node: CitationGraphNode; inEdges: number; inMentions: number }>,
        mostConnected: [] as Array<{ node: CitationGraphNode; degree: number; inEdges: number; outEdges: number }>,
        scCount: 0,
        hcCount: 0,
        courts: [] as string[],
        years: [] as number[],
      };
    }

    const nodeById = new Map<string, CitationGraphNode>();
    const inEdgesByTarget = new Map<string, CitationGraphEdge[]>();
    const outEdgesBySource = new Map<string, CitationGraphEdge[]>();
    const courtSet = new Set<string>();
    const yearSet = new Set<number>();
    let scCount = 0;
    let hcCount = 0;

    for (const node of graphData.nodes) {
      nodeById.set(node.document_id, node);
      if (node.court_name) {
        courtSet.add(node.court_name);
        const low = node.court_name.toLowerCase();
        if (low.includes('supreme court')) scCount += 1;
        else if (low.includes('high court')) hcCount += 1;
      }
      if (node.year !== null) yearSet.add(node.year);
    }

    for (const edge of graphData.edges) {
      const outList = outEdgesBySource.get(edge.source_document_id) ?? [];
      outList.push(edge);
      outEdgesBySource.set(edge.source_document_id, outList);

      const inList = inEdgesByTarget.get(edge.target_document_id) ?? [];
      inList.push(edge);
      inEdgesByTarget.set(edge.target_document_id, inList);
    }

    const mostCited = graphData.nodes
      .map((node) => {
        const inList = inEdgesByTarget.get(node.document_id) ?? [];
        const inMentions = inList.reduce((acc, e) => acc + e.mention_count, 0);
        return { node, inEdges: inList.length, inMentions };
      })
      .filter((x) => x.inEdges > 0)
      .sort((a, b) => b.inEdges - a.inEdges || b.inMentions - a.inMentions)
      .slice(0, 3);

    const mostConnected = graphData.nodes
      .map((node) => {
        const inE = (inEdgesByTarget.get(node.document_id) ?? []).length;
        const outE = (outEdgesBySource.get(node.document_id) ?? []).length;
        return { node, degree: inE + outE, inEdges: inE, outEdges: outE };
      })
      .filter((x) => x.degree > 0)
      .sort((a, b) => b.degree - a.degree || b.inEdges - a.inEdges)
      .slice(0, 3);

    return {
      nodeById,
      inEdgesByTarget,
      outEdgesBySource,
      mostCited,
      mostConnected,
      scCount,
      hcCount,
      courts: Array.from(courtSet).sort((a, b) => a.localeCompare(b)),
      years: Array.from(yearSet).sort((a, b) => b - a),
    };
  }, [graphData]);

  // Apply search + court + year + connected-only filtering while preserving valid edge endpoints
  const { filteredNodes, filteredEdges, hasActiveFilters } = useMemo(() => {
    if (!graphData) {
      return {
        filteredNodes: [] as CitationGraphNode[],
        filteredEdges: [] as CitationGraphEdge[],
        hasActiveFilters: false,
      };
    }

    const needle = searchTerm.trim().toLowerCase();
    const parsedYear = yearFilter ? Number(yearFilter) : null;
    const active = Boolean(needle || courtFilter || yearFilter || connectedOnly);

    const baseNodes = graphData.nodes.filter((node) => {
      if (courtFilter && (node.court_name ?? '') !== courtFilter) return false;
      if (parsedYear !== null && node.year !== parsedYear) return false;
      if (needle) {
        const hay = `${node.case_title ?? ''} ${node.original_filename} ${node.case_number ?? ''}`.toLowerCase();
        if (!hay.includes(needle)) return false;
      }
      return true;
    });

    const baseIds = new Set(baseNodes.map((n) => n.document_id));
    const validEdges = graphData.edges.filter(
      (e) => baseIds.has(e.source_document_id) && baseIds.has(e.target_document_id),
    );

    if (!connectedOnly) {
      return {
        filteredNodes: baseNodes,
        filteredEdges: validEdges,
        hasActiveFilters: active,
      };
    }

    const connectedIds = new Set<string>();
    for (const edge of validEdges) {
      connectedIds.add(edge.source_document_id);
      connectedIds.add(edge.target_document_id);
    }

    return {
      filteredNodes: baseNodes.filter((n) => connectedIds.has(n.document_id)),
      filteredEdges: validEdges,
      hasActiveFilters: active,
    };
  }, [graphData, searchTerm, courtFilter, yearFilter, connectedOnly]);

  // Clear selection safely if filters exclude the currently selected node
  useEffect(() => {
    if (!selectedNodeId) return;
    if (!filteredNodes.some((n) => n.document_id === selectedNodeId)) {
      setSelectedNodeId(null);
    }
  }, [filteredNodes, selectedNodeId]);

  // Lazy-fetch & cache GET /api/v1/documents/{document_id}/citations for selected node
  useEffect(() => {
    setShowAllUnresolved(false);
    if (!selectedNodeId) {
      setSelectedDocDetails(null);
      setDetailsError(null);
      setDetailsLoading(false);
      return;
    }

    const cached = detailsCacheRef.current.get(selectedNodeId);
    if (cached) {
      setSelectedDocDetails(cached);
      setDetailsError(null);
      setDetailsLoading(false);
      return;
    }

    let cancelled = false;
    setDetailsLoading(true);
    setDetailsError(null);
    setSelectedDocDetails(null);

    fetchDocumentCitations(selectedNodeId)
      .then((res) => {
        if (cancelled) return;
        detailsCacheRef.current.set(selectedNodeId, res);
        setSelectedDocDetails(res);
      })
      .catch((err) => {
        if (cancelled) return;
        setDetailsError(formatError(err));
      })
      .finally(() => {
        if (!cancelled) setDetailsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedNodeId]);

  const selectedNode = useMemo(
    () => (selectedNodeId ? corpusMetrics.nodeById.get(selectedNodeId) ?? null : null),
    [selectedNodeId, corpusMetrics],
  );

  const selectedIncomingEdges = useMemo(
    () => (selectedNodeId ? corpusMetrics.inEdgesByTarget.get(selectedNodeId) ?? [] : []),
    [selectedNodeId, corpusMetrics],
  );

  const selectedOutgoingEdges = useMemo(
    () => (selectedNodeId ? corpusMetrics.outEdgesBySource.get(selectedNodeId) ?? [] : []),
    [selectedNodeId, corpusMetrics],
  );

  const unresolvedCitations = useMemo(() => {
    if (!selectedDocDetails) return [];
    return selectedDocDetails.outgoing_citations.filter(
      (c) => c.resolution_status === 'unresolved',
    );
  }, [selectedDocDetails]);

  const handleClearFilters = () => {
    setSearchTerm('');
    setCourtFilter('');
    setYearFilter('');
    setConnectedOnly(false);
  };

  const handleSelectAndRevealNode = (documentId: string) => {
    const existsInFiltered = filteredNodes.some((n) => n.document_id === documentId);
    if (!existsInFiltered) {
      handleClearFilters();
    }
    setSelectedNodeId(documentId);
  };

  const openNodePdf = (node: CitationGraphNode, pages: number[] = [1], excerpt?: string, passageId?: number) => {
    onOpenPdf({
      documentId: node.document_id,
      originalFilename: node.original_filename,
      court: node.court_name,
      year: node.year,
      physicalPageNumbers: pages.length > 0 ? pages : [1],
      supportingExcerpt: excerpt,
      passageId,
    });
  };

  if (isLoading && !graphData) {
    return (
      <section aria-label="Loading precedent citation network" className="space-y-5">
        <div className="rounded-xl border border-borderline bg-white p-6 shadow-card">
          <div className="h-6 w-64 animate-pulse rounded bg-slate-200" />
          <div className="mt-2 h-4 w-96 max-w-full animate-pulse rounded bg-slate-100" />
          <div className="mt-6 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {[1, 2, 3, 4].map((i) => (
              <div key={i} className="h-24 animate-pulse rounded-lg border border-borderline bg-subtle" />
            ))}
          </div>
          <div className="mt-6 h-[460px] animate-pulse rounded-xl border border-borderline bg-subtle" />
        </div>
      </section>
    );
  }

  if (loadError && !graphData) {
    return (
      <section className="rounded-xl border border-rose-200 bg-rose-50/70 p-6 shadow-card">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="flex items-start gap-3">
            <AlertTriangleIcon className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
            <div>
              <h2 className="text-sm font-semibold text-rose-900">
                Unable to load Precedent Citation Network
              </h2>
              <p className="mt-1 text-xs text-rose-800">{loadError}</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => void loadGraph()}
            className="rounded-lg border border-rose-300 bg-white px-3.5 py-1.5 text-xs font-semibold text-rose-800 shadow-sm transition hover:bg-rose-50"
          >
            Retry
          </button>
        </div>
      </section>
    );
  }

  const totalNodes = graphData?.nodes.length ?? 0;
  const totalEdges = graphData?.edges.length ?? 0;

  return (
    <section aria-label="Precedent Citation Network" className="space-y-5">
      {/* Page Header & Non-Authority Note */}
      <div className="rounded-xl border border-borderline bg-white p-5 shadow-card">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-2">
              <span className="inline-flex h-7 w-7 items-center justify-center rounded-lg bg-brand-soft text-brand">
                <NetworkGraphIcon className="h-4 w-4" aria-hidden="true" />
              </span>
              <h1 className="font-serif text-xl font-bold text-ink-primary">
                Precedent Network
              </h1>
            </div>
            <p className="text-xs leading-relaxed text-ink-secondary">
              Interactive directed citation graph across the ingested Supreme Court and High Court judgments. Arrows point from citing judgment to cited judgment.
            </p>
          </div>
        </div>

        {/* Compact Research Statistics */}
        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-lg border border-borderline bg-subtle p-3.5">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
              Judgments in Network
            </p>
            <p className="mt-1 text-2xl font-bold text-ink-primary tabular-nums-data">
              {totalNodes}
            </p>
            <p className="mt-1 text-[11px] text-ink-secondary">
              {corpusMetrics.scCount} Supreme Court · {corpusMetrics.hcCount} High Court
            </p>
          </div>

          <div className="rounded-lg border border-borderline bg-subtle p-3.5">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
              Resolved Citation Edges
            </p>
            <p className="mt-1 text-2xl font-bold text-ink-primary tabular-nums-data">
              {totalEdges}
            </p>
            <p className="mt-1 text-[11px] text-ink-secondary tabular-nums-data">
              {graphData?.stats.resolved_occurrences ?? 0} resolved of{' '}
              {graphData?.stats.total_occurrences ?? 0} extracted mentions
            </p>
          </div>

          <div className="rounded-lg border border-borderline bg-subtle p-3.5">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
              Most Cited in Corpus
            </p>
            {corpusMetrics.mostCited.length === 0 ? (
              <p className="mt-2 text-xs text-ink-muted">No incoming links resolved yet.</p>
            ) : (
              <ul className="mt-1.5 space-y-1">
                {corpusMetrics.mostCited.map((item) => (
                  <li key={item.node.document_id} className="flex items-center justify-between gap-2 text-[11px]">
                    <button
                      type="button"
                      onClick={() => handleSelectAndRevealNode(item.node.document_id)}
                      className="truncate text-left font-medium text-brand hover:underline"
                      title={formatDisplayTitle(item.node)}
                    >
                      {formatDisplayTitle(item.node)}
                    </button>
                    <span className="shrink-0 rounded bg-white px-1.5 py-0.5 text-[10px] font-semibold text-ink-secondary ring-1 ring-borderline tabular-nums-data">
                      {item.inEdges} ({item.inMentions}m)
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div className="rounded-lg border border-borderline bg-subtle p-3.5">
            <p className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
              Most Connected Judgments
            </p>
            {corpusMetrics.mostConnected.length === 0 ? (
              <p className="mt-2 text-xs text-ink-muted">No connected judgments yet.</p>
            ) : (
              <ul className="mt-1.5 space-y-1">
                {corpusMetrics.mostConnected.map((item) => (
                  <li key={item.node.document_id} className="flex items-center justify-between gap-2 text-[11px]">
                    <button
                      type="button"
                      onClick={() => handleSelectAndRevealNode(item.node.document_id)}
                      className="truncate text-left font-medium text-brand hover:underline"
                      title={formatDisplayTitle(item.node)}
                    >
                      {formatDisplayTitle(item.node)}
                    </button>
                    <span className="shrink-0 rounded bg-white px-1.5 py-0.5 text-[10px] font-semibold text-ink-secondary ring-1 ring-borderline tabular-nums-data">
                      {item.degree} links
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </div>
      </div>

      {/* Search & Filter Toolbar */}
      <div className="rounded-xl border border-borderline bg-white p-4 shadow-card">
        <div className="grid grid-cols-1 gap-3 md:grid-cols-12 md:items-end">
          <div className="md:col-span-5">
            <label
              htmlFor="network-search-input"
              className="mb-1 block text-[11px] font-semibold uppercase tracking-wide text-ink-muted"
            >
              Search Case Name or Filename
            </label>
            <div className="relative">
              <SearchIcon
                className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-ink-muted"
                aria-hidden="true"
              />
              <input
                id="network-search-input"
                type="text"
                value={searchTerm}
                onChange={(e) => setSearchTerm(e.target.value)}
                placeholder="e.g., Dyna Technologies, Associate Builders, DLHC..."
                className="w-full rounded-lg border border-borderline bg-subtle py-2 pl-9 pr-3 text-xs text-ink-primary placeholder:text-ink-muted focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/20"
              />
            </div>
          </div>

          <div className="md:col-span-3">
            <label
              htmlFor="network-court-filter"
              className="mb-1 block text-[11px] font-semibold uppercase tracking-wide text-ink-muted"
            >
              Court
            </label>
            <select
              id="network-court-filter"
              value={courtFilter}
              onChange={(e) => setCourtFilter(e.target.value)}
              className="w-full rounded-lg border border-borderline bg-subtle px-3 py-2 text-xs text-ink-primary focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/20"
            >
              <option value="">All courts ({corpusMetrics.courts.length})</option>
              {corpusMetrics.courts.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-2">
            <label
              htmlFor="network-year-filter"
              className="mb-1 block text-[11px] font-semibold uppercase tracking-wide text-ink-muted"
            >
              Year
            </label>
            <select
              id="network-year-filter"
              value={yearFilter}
              onChange={(e) => setYearFilter(e.target.value)}
              className="w-full rounded-lg border border-borderline bg-subtle px-3 py-2 text-xs text-ink-primary focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/20"
            >
              <option value="">All years</option>
              {corpusMetrics.years.map((y) => (
                <option key={y} value={String(y)}>
                  {y}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 md:col-span-2 md:justify-end">
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs font-medium text-ink-secondary">
              <input
                type="checkbox"
                checked={connectedOnly}
                onChange={(e) => setConnectedOnly(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-slate-300 text-brand focus:ring-brand"
              />
              <span>Connected only</span>
            </label>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={handleClearFilters}
                className="inline-flex items-center gap-1 rounded-md border border-borderline bg-subtle px-2.5 py-1.5 text-xs font-medium text-ink-secondary transition hover:bg-slate-200/70 hover:text-ink-primary"
              >
                <CloseIcon className="h-3 w-3" aria-hidden="true" />
                <span>Clear</span>
              </button>
            )}
          </div>
        </div>

        <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-borderline/70 pt-2.5 text-[11px] text-ink-muted">
          <span>
            Displaying <strong className="text-ink-primary tabular-nums-data">{filteredNodes.length}</strong> of{' '}
            <span className="tabular-nums-data">{totalNodes}</span> judgments and{' '}
            <strong className="text-ink-primary tabular-nums-data">{filteredEdges.length}</strong> of{' '}
            <span className="tabular-nums-data">{totalEdges}</span> directed edges (edges are shown only when both citing and cited judgments match active filters).
          </span>
        </div>
      </div>

      {/* Main Graph + Judgment Details Split */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="min-w-0 lg:col-span-8">
          {filteredNodes.length === 0 ? (
            <div className="flex h-[420px] flex-col items-center justify-center rounded-xl border border-borderline bg-white p-8 text-center shadow-card">
              <NetworkGraphIcon className="h-9 w-9 text-ink-muted" aria-hidden="true" />
              <h2 className="mt-3 text-sm font-semibold text-ink-primary">
                No judgments match the active network filters
              </h2>
              <p className="mt-1 max-w-md text-xs text-ink-secondary">
                No judgments satisfied your current search, court, year, or connectivity filters. Clear filters to view the full {totalNodes}-judgment network.
              </p>
              {hasActiveFilters && (
                <button
                  type="button"
                  onClick={handleClearFilters}
                  className="mt-4 rounded-lg bg-brand px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-hover"
                >
                  Clear All Filters
                </button>
              )}
            </div>
          ) : (
            <NetworkGraphCanvas
              nodes={filteredNodes}
              edges={filteredEdges}
              selectedNodeId={selectedNodeId}
              isVisible={isVisible}
              onSelectNode={setSelectedNodeId}
            />
          )}
        </div>

        {/* Selected Judgment Details Panel */}
        <aside
          aria-label="Selected judgment details"
          className="min-w-0 lg:col-span-4"
        >
          <div className="rounded-xl border border-borderline bg-white p-4 shadow-card">
            {!selectedNode ? (
              <div className="py-10 text-center">
                <NetworkGraphIcon className="mx-auto h-8 w-8 text-ink-muted" aria-hidden="true" />
                <h2 className="mt-3 text-sm font-semibold text-ink-primary">
                  Select a Judgment Node
                </h2>
                <p className="mt-1.5 text-xs leading-relaxed text-ink-secondary">
                  Click any node in the graph—or choose one from Most Cited / Most Connected above—to inspect its incoming citing judgments, outgoing cited judgments, and open its PDF.
                </p>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-1.5">
                      {selectedNode.court_name && (
                        <span className="rounded-md bg-brand-soft px-2 py-0.5 text-[11px] font-semibold text-brand ring-1 ring-brand-border">
                          {selectedNode.court_name}
                        </span>
                      )}
                      {selectedNode.year !== null && (
                        <span className="rounded-md bg-subtle px-2 py-0.5 text-[11px] font-medium text-ink-secondary ring-1 ring-borderline tabular-nums-data">
                          {selectedNode.year}
                        </span>
                      )}
                    </div>
                    <h2 className="mt-2 break-words font-serif text-base font-bold leading-snug text-ink-primary">
                      {formatDisplayTitle(selectedNode)}
                    </h2>
                    <p className="mt-1 break-all font-mono text-[11px] text-ink-muted">
                      {selectedNode.original_filename}
                    </p>
                    {selectedNode.case_number && (
                      <p className="mt-1 text-xs text-ink-secondary">
                        Case No.: <span className="font-medium text-ink-primary">{selectedNode.case_number}</span>
                      </p>
                    )}
                  </div>
                  <button
                    type="button"
                    onClick={() => setSelectedNodeId(null)}
                    aria-label="Clear selected judgment"
                    className="shrink-0 rounded-md p-1 text-ink-muted hover:bg-subtle hover:text-ink-primary"
                  >
                    <CloseIcon className="h-4 w-4" aria-hidden="true" />
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => openNodePdf(selectedNode, [1])}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-brand px-3.5 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
                >
                  <PdfFileIcon className="h-4 w-4" aria-hidden="true" />
                  <span>Open Original Judgment PDF</span>
                </button>

                {/* Citation counts */}
                <div className="grid grid-cols-2 gap-2.5">
                  <div className="rounded-lg border border-emerald-200 bg-emerald-50/60 p-2.5">
                    <p className="text-[10px] font-semibold uppercase tracking-wide text-emerald-800">
                      Incoming (Citing)
                    </p>
                    <p className="mt-0.5 text-lg font-bold text-emerald-950 tabular-nums-data">
                      {selectedIncomingEdges.length}
                    </p>
                    <p className="text-[10px] text-emerald-800 tabular-nums-data">
                      {selectedNode.incoming_citation_count} mention(s) in corpus
                    </p>
                  </div>

                  <div className="rounded-lg border border-brand-border bg-brand-soft/70 p-2.5">
                    <p className="text-[10px] font-semibold uppercase tracking-wide text-[#25343F]">
                      Outgoing (Cited)
                    </p>
                    <p className="mt-0.5 text-lg font-bold text-[#25343F] tabular-nums-data">
                      {selectedOutgoingEdges.length}
                    </p>
                    <p className="text-[10px] text-ink-secondary tabular-nums-data">
                      {selectedNode.outgoing_citation_count} total refs ({selectedNode.unresolved_citation_count} external)
                    </p>
                  </div>
                </div>

                {/* Citing this judgment */}
                <div className="space-y-2 border-t border-borderline pt-3">
                  <h3 className="text-xs font-semibold text-ink-primary">
                    Judgments Citing Selected ({selectedIncomingEdges.length})
                  </h3>
                  {selectedIncomingEdges.length === 0 ? (
                    <p className="text-xs text-ink-muted">
                      No other ingested judgments resolve to this judgment.
                    </p>
                  ) : (
                    <ul className="max-h-44 space-y-2 overflow-y-auto pr-1">
                      {selectedIncomingEdges.map((edge) => {
                        const srcNode = corpusMetrics.nodeById.get(edge.source_document_id);
                        return (
                          <li
                            key={edge.edge_id}
                            className="rounded-lg border border-borderline bg-subtle p-2.5 text-xs"
                          >
                            <div className="flex items-start justify-between gap-2">
                              <button
                                type="button"
                                onClick={() => handleSelectAndRevealNode(edge.source_document_id)}
                                className="text-left font-medium text-brand hover:underline"
                              >
                                {srcNode ? formatDisplayTitle(srcNode) : edge.source_filename}
                              </button>
                              {srcNode && (
                                <button
                                  type="button"
                                  onClick={() => openNodePdf(srcNode, edge.source_page_numbers)}
                                  className="shrink-0 rounded border border-borderline bg-white px-1.5 py-0.5 text-[10px] font-medium text-ink-secondary hover:text-brand"
                                  title="Open citing judgment at cited page"
                                >
                                  p. {edge.source_page_numbers.join(', ') || '1'}
                                </button>
                              )}
                            </div>
                            <p className="mt-1 text-[11px] text-ink-muted">
                              {edge.mention_count} mention(s)
                              {edge.normalized_citations.length > 0
                                ? ` · ${edge.normalized_citations.slice(0, 2).join(', ')}`
                                : ''}
                            </p>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>

                {/* Cited by this judgment */}
                <div className="space-y-2 border-t border-borderline pt-3">
                  <h3 className="text-xs font-semibold text-ink-primary">
                    Judgments Cited by Selected ({selectedOutgoingEdges.length})
                  </h3>
                  {selectedOutgoingEdges.length === 0 ? (
                    <p className="text-xs text-ink-muted">
                      No outgoing references resolved to other corpus judgments.
                    </p>
                  ) : (
                    <ul className="max-h-44 space-y-2 overflow-y-auto pr-1">
                      {selectedOutgoingEdges.map((edge) => {
                        const tgtNode = corpusMetrics.nodeById.get(edge.target_document_id);
                        return (
                          <li
                            key={edge.edge_id}
                            className="rounded-lg border border-borderline bg-subtle p-2.5 text-xs"
                          >
                            <div className="flex items-start justify-between gap-2">
                              <button
                                type="button"
                                onClick={() => handleSelectAndRevealNode(edge.target_document_id)}
                                className="inline-flex items-start gap-1 text-left font-medium text-brand hover:underline"
                              >
                                <ArrowRightIcon className="mt-0.5 h-3 w-3 shrink-0" aria-hidden="true" />
                                <span>{tgtNode ? formatDisplayTitle(tgtNode) : edge.target_filename}</span>
                              </button>
                              <button
                                type="button"
                                onClick={() => openNodePdf(selectedNode, edge.source_page_numbers)}
                                className="shrink-0 rounded border border-borderline bg-white px-1.5 py-0.5 text-[10px] font-medium text-ink-secondary hover:text-brand"
                                title="Open source judgment at citing page"
                              >
                                Source p. {edge.source_page_numbers.join(', ') || '1'}
                              </button>
                            </div>
                            <p className="mt-1 text-[11px] text-ink-muted">
                              {edge.mention_count} mention(s) · {edge.resolution_method.replace(/_/g, ' ')}
                            </p>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>

                {/* External / Unresolved references from /documents/{id}/citations */}
                <div className="space-y-2 border-t border-borderline pt-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-xs font-semibold text-ink-primary">
                      External / Unresolved References
                    </h3>
                    {selectedDocDetails && (
                      <span className="text-[11px] text-ink-muted tabular-nums-data">
                        {selectedDocDetails.unresolved_outgoing_count}
                      </span>
                    )}
                  </div>
                  {detailsLoading && (
                    <div className="h-12 animate-pulse rounded-lg bg-subtle" />
                  )}
                  {detailsError && (
                    <p className="text-[11px] text-rose-700">{detailsError}</p>
                  )}
                  {!detailsLoading && !detailsError && selectedDocDetails && (
                    unresolvedCitations.length === 0 ? (
                      <p className="text-xs text-ink-muted">None extracted for this judgment.</p>
                    ) : (
                      <>
                        <ul className="max-h-40 space-y-1.5 overflow-y-auto pr-1">
                          {(showAllUnresolved
                            ? unresolvedCitations
                            : unresolvedCitations.slice(0, 6)
                          ).map((occ) => (
                            <li
                              key={occ.citation_record_id}
                              className="rounded border border-borderline/80 bg-subtle px-2.5 py-1.5 text-[11px]"
                            >
                              <div className="flex items-center justify-between gap-2">
                                <span className="truncate font-medium text-ink-primary">
                                  {occ.cited_case_title || occ.original_citation_text}
                                </span>
                                <span className="shrink-0 text-[10px] text-ink-muted">
                                  p. {occ.source_page_numbers.join(', ') || '?'}
                                </span>
                              </div>
                              <p className="truncate text-[10px] text-ink-muted">
                                {occ.normalized_citation}
                              </p>
                            </li>
                          ))}
                        </ul>
                        {unresolvedCitations.length > 6 && (
                          <button
                            type="button"
                            onClick={() => setShowAllUnresolved((v) => !v)}
                            className="text-[11px] font-medium text-brand hover:underline"
                          >
                            {showAllUnresolved
                              ? 'Show fewer external references'
                              : `Show all ${unresolvedCitations.length} external references`}
                          </button>
                        )}
                      </>
                    )
                  )}
                </div>
              </div>
            )}
          </div>
        </aside>
      </div>

      {/* Explicit Legal Disclaimer */}
      <div className="flex items-start gap-2.5 rounded-xl border border-borderline bg-white px-4 py-3 text-[11px] leading-relaxed text-ink-secondary shadow-card">
        <InfoCircleIcon className="mt-0.5 h-4 w-4 shrink-0 text-ink-muted" aria-hidden="true" />
        <p>{graphData?.disclaimer}</p>
      </div>
    </section>
  );
}
