import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ApiRequestError,
  fetchCitationGraph,
  fetchDocumentCitations,
  fetchEdgeTreatments,
} from '../api/client';
import type {
  CitationGraphEdge,
  CitationGraphNode,
  CitationGraphResponse,
  DocumentCitationsResponse,
  EdgeTreatmentsResponse,
  PdfViewerTarget,
  TreatmentType,
} from '../types/api';
import {
  AlertTriangleIcon,
  ArrowRightIcon,
  CloseIcon,
  PdfFileIcon,
  SearchIcon,
} from './Icons';
import { NetworkGraphCanvas } from './NetworkGraphCanvas';
import {
  MIXED_TREATMENT_STYLE,
  SUBSTANTIVE_TREATMENT_TYPES,
  TREATMENT_STYLES,
  resolveEdgeVisualInfo,
} from './treatmentStyles';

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
  const [treatmentFilter, setTreatmentFilter] = useState<string>('');
  const [connectedOnly, setConnectedOnly] = useState<boolean>(false);

  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);

  const detailsCacheRef = useRef<Map<string, DocumentCitationsResponse>>(new Map());
  const [selectedDocDetails, setSelectedDocDetails] =
    useState<DocumentCitationsResponse | null>(null);
  const [detailsLoading, setDetailsLoading] = useState<boolean>(false);
  const [detailsError, setDetailsError] = useState<string | null>(null);
  const [showAllUnresolved, setShowAllUnresolved] = useState<boolean>(false);

  const edgeDetailsCacheRef = useRef<Map<string, EdgeTreatmentsResponse>>(new Map());
  const [selectedEdgeDetails, setSelectedEdgeDetails] =
    useState<EdgeTreatmentsResponse | null>(null);
  const [edgeDetailsLoading, setEdgeDetailsLoading] = useState<boolean>(false);
  const [edgeDetailsError, setEdgeDetailsError] = useState<string | null>(null);

  const loadGraph = useCallback(async () => {
    setIsLoading(true);
    setLoadError(null);
    try {
      const data = await fetchCitationGraph({ limit: 100 });
      setGraphData(data);
      detailsCacheRef.current.clear();
      edgeDetailsCacheRef.current.clear();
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

  // Apply search + court + year + treatment + connected-only filtering while preserving valid edge endpoints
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
    const active = Boolean(needle || courtFilter || yearFilter || treatmentFilter || connectedOnly);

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
    let validEdges = graphData.edges.filter(
      (e) => baseIds.has(e.source_document_id) && baseIds.has(e.target_document_id),
    );

    if (treatmentFilter) {
      validEdges = validEdges.filter((edge) => {
        const summary = edge.treatment_summary;
        if (treatmentFilter === '__insufficient__') {
          return (summary?.insufficient_evidence_count ?? 0) > 0;
        }
        if (treatmentFilter === '__pending__') {
          return (
            !summary ||
            summary.pending_count > 0 ||
            summary.analysis_coverage === 'pending'
          );
        }
        return Boolean(summary?.verified_treatments?.includes(treatmentFilter));
      });
    }

    if (!connectedOnly && !treatmentFilter) {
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
  }, [graphData, searchTerm, courtFilter, yearFilter, treatmentFilter, connectedOnly]);

  // Clear selections safely if filters exclude the currently selected node or edge
  useEffect(() => {
    if (selectedNodeId && !filteredNodes.some((n) => n.document_id === selectedNodeId)) {
      setSelectedNodeId(null);
    }
    if (selectedEdgeId && !filteredEdges.some((e) => e.edge_id === selectedEdgeId)) {
      setSelectedEdgeId(null);
    }
  }, [filteredNodes, filteredEdges, selectedNodeId, selectedEdgeId]);

  // Lazy-fetch & cache GET /api/v1/citations/edges/{edge_id}/treatments for selected edge
  useEffect(() => {
    if (!selectedEdgeId) {
      setSelectedEdgeDetails(null);
      setEdgeDetailsError(null);
      setEdgeDetailsLoading(false);
      return;
    }

    const cached = edgeDetailsCacheRef.current.get(selectedEdgeId);
    if (cached) {
      setSelectedEdgeDetails(cached);
      setEdgeDetailsError(null);
      setEdgeDetailsLoading(false);
      return;
    }

    let cancelled = false;
    setEdgeDetailsLoading(true);
    setEdgeDetailsError(null);
    setSelectedEdgeDetails(null);

    fetchEdgeTreatments(selectedEdgeId)
      .then((res) => {
        if (cancelled) return;
        edgeDetailsCacheRef.current.set(selectedEdgeId, res);
        setSelectedEdgeDetails(res);
      })
      .catch((err) => {
        if (cancelled) return;
        setEdgeDetailsError(formatError(err));
      })
      .finally(() => {
        if (!cancelled) setEdgeDetailsLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedEdgeId]);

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

  const selectedEdge = useMemo(
    () =>
      selectedEdgeId
        ? graphData?.edges.find((e) => e.edge_id === selectedEdgeId) ?? null
        : null,
    [selectedEdgeId, graphData],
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
    setTreatmentFilter('');
    setConnectedOnly(false);
  };

  const handleSelectAndRevealNode = (documentId: string) => {
    const existsInFiltered = filteredNodes.some((n) => n.document_id === documentId);
    if (!existsInFiltered) {
      handleClearFilters();
    }
    setSelectedEdgeId(null);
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

  const totalNodes = graphData?.nodes.length ?? 0;
  const totalEdges = graphData?.edges.length ?? 0;

  if (isLoading && !graphData) {
    return (
      <section aria-label="Loading precedent citation network" className="space-y-4">
        <div className="rounded-xl border border-borderline bg-white p-4 shadow-card">
          <div className="h-9 animate-pulse rounded-lg bg-subtle" />
          <div className="mt-4 h-[500px] animate-pulse rounded-xl border border-borderline bg-subtle" />
        </div>
      </section>
    );
  }

  if (loadError && !graphData) {
    return (
      <section className="rounded-xl border border-rose-200 bg-rose-50/70 p-4 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <AlertTriangleIcon className="h-4 w-4 shrink-0 text-rose-700" aria-hidden="true" />
            <p className="text-xs font-medium text-rose-900">{loadError}</p>
          </div>
          <button
            type="button"
            onClick={() => void loadGraph()}
            className="rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-semibold text-rose-800 hover:bg-rose-50"
          >
            Retry
          </button>
        </div>
      </section>
    );
  }

  return (
    <section aria-label="Precedent Citation Network" className="space-y-4">
      {/* Compact Aligned Filter Toolbar */}
      <div className="rounded-xl border border-borderline bg-white p-3 shadow-card">
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-12 lg:items-center">
          <div className="sm:col-span-2 lg:col-span-3">
            <label htmlFor="network-search-input" className="sr-only">
              Search judgment name or filename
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
                placeholder="Search judgment or filename..."
                className="h-9 w-full rounded-lg border border-borderline bg-subtle pl-9 pr-3 text-xs text-ink-primary placeholder:text-ink-muted focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/15"
              />
            </div>
          </div>

          <div className="lg:col-span-2">
            <label htmlFor="network-court-filter" className="sr-only">
              Court
            </label>
            <select
              id="network-court-filter"
              value={courtFilter}
              onChange={(e) => setCourtFilter(e.target.value)}
              className="h-9 w-full rounded-lg border border-borderline bg-subtle px-2.5 text-xs text-ink-primary focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/15"
            >
              <option value="">All courts</option>
              {corpusMetrics.courts.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </div>

          <div className="lg:col-span-2">
            <label htmlFor="network-year-filter" className="sr-only">
              Year
            </label>
            <select
              id="network-year-filter"
              value={yearFilter}
              onChange={(e) => setYearFilter(e.target.value)}
              className="h-9 w-full rounded-lg border border-borderline bg-subtle px-2.5 text-xs text-ink-primary focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/15"
            >
              <option value="">All years</option>
              {corpusMetrics.years.map((y) => (
                <option key={y} value={String(y)}>
                  {y}
                </option>
              ))}
            </select>
          </div>

          <div className="lg:col-span-2">
            <label htmlFor="network-treatment-filter" className="sr-only">
              Judicial treatment
            </label>
            <select
              id="network-treatment-filter"
              value={treatmentFilter}
              onChange={(e) => setTreatmentFilter(e.target.value)}
              className="h-9 w-full rounded-lg border border-borderline bg-subtle px-2.5 text-xs text-ink-primary focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/15"
            >
              <option value="">All treatments</option>
              {SUBSTANTIVE_TREATMENT_TYPES.map((tType) => (
                <option key={tType} value={tType}>
                  {TREATMENT_STYLES[tType].label} ({tType})
                </option>
              ))}
              <option value="__insufficient__">Insufficient evidence</option>
              <option value="__pending__">Pending analysis</option>
            </select>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 sm:col-span-2 lg:col-span-3 lg:justify-end">
            <label className="inline-flex cursor-pointer items-center gap-1.5 text-xs font-medium text-ink-secondary">
              <input
                type="checkbox"
                checked={connectedOnly}
                onChange={(e) => setConnectedOnly(e.target.checked)}
                className="h-3.5 w-3.5 rounded border-borderline text-brand focus:ring-brand"
              />
              <span>Connected</span>
            </label>

            <span className="text-[11px] text-ink-muted tabular-nums-data">
              {filteredNodes.length}/{totalNodes} · {filteredEdges.length}/{totalEdges} edges
            </span>

            {hasActiveFilters && (
              <button
                type="button"
                onClick={handleClearFilters}
                className="inline-flex items-center gap-1 rounded-md border border-borderline bg-subtle px-2 py-1 text-xs font-medium text-ink-secondary hover:bg-white hover:text-ink-primary"
              >
                <CloseIcon className="h-3 w-3" aria-hidden="true" />
                <span>Clear</span>
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Main Graph (full width until a node/edge is selected) */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div
          className={`min-w-0 ${
            selectedNode || selectedEdge ? 'lg:col-span-8' : 'lg:col-span-12'
          }`}
        >
          {filteredNodes.length === 0 ? (
            <div className="flex h-[320px] flex-col items-center justify-center rounded-xl border border-dashed border-borderline bg-white p-6 text-center shadow-card">
              <p className="text-sm font-medium text-ink-primary">No judgments found.</p>
              {hasActiveFilters && (
                <button
                  type="button"
                  onClick={handleClearFilters}
                  className="mt-3 rounded-lg bg-[#FF9B51] px-3.5 py-1.5 text-xs font-semibold text-[#25343F] hover:bg-[#F08637]"
                >
                  Clear Filters
                </button>
              )}
            </div>
          ) : (
            <NetworkGraphCanvas
              nodes={filteredNodes}
              edges={filteredEdges}
              selectedNodeId={selectedNodeId}
              selectedEdgeId={selectedEdgeId}
              isVisible={isVisible}
              onSelectNode={(docId) => setSelectedNodeId(docId)}
              onSelectEdge={(edgeId) => setSelectedEdgeId(edgeId)}
            />
          )}
        </div>

        {/* Selected Edge or Judgment Details Panel (only mounted when selected) */}
        {(selectedEdge || selectedNode) && (
        <aside
          aria-label="Selected judgment or treatment details"
          className="min-w-0 lg:col-span-4"
        >
          <div className="rounded-xl border border-borderline bg-white p-3.5 shadow-card">
            {selectedEdge ? (
              (() => {
                const srcNode = corpusMetrics.nodeById.get(selectedEdge.source_document_id) ?? null;
                const tgtNode = corpusMetrics.nodeById.get(selectedEdge.target_document_id) ?? null;
                const summary = selectedEdgeDetails?.summary ?? selectedEdge.treatment_summary ?? null;
                const visual = resolveEdgeVisualInfo(summary);
                const breakdownEntries = Object.entries(summary?.treatment_breakdown ?? {});

                return (
                  <div className="space-y-4">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <span className="inline-flex items-center gap-1.5 rounded-md border border-brand-border bg-brand-soft px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-[#25343F]">
                          Citation Edge Treatment
                        </span>
                        <h2 className="mt-1.5 font-serif text-base font-bold text-ink-primary">
                          Citing → Cited Relationship
                        </h2>
                      </div>
                      <button
                        type="button"
                        onClick={() => setSelectedEdgeId(null)}
                        aria-label="Close edge treatment details"
                        className="shrink-0 rounded-md p-1 text-ink-muted hover:bg-subtle hover:text-ink-primary"
                      >
                        <CloseIcon className="h-4 w-4" aria-hidden="true" />
                      </button>
                    </div>

                    {selectedNode && (
                      <button
                        type="button"
                        onClick={() => setSelectedEdgeId(null)}
                        className="text-xs font-medium text-brand hover:underline"
                      >
                        ← Back to {formatDisplayTitle(selectedNode)}
                      </button>
                    )}

                    {/* Source -> Target summary box */}
                    <div className="space-y-2.5 rounded-lg border border-borderline bg-subtle p-3 text-xs">
                      <div>
                        <p className="text-[10px] font-semibold uppercase tracking-wide text-ink-muted">
                          Later / Citing Judgment
                        </p>
                        <div className="mt-0.5 flex items-start justify-between gap-2">
                          <button
                            type="button"
                            onClick={() => handleSelectAndRevealNode(selectedEdge.source_document_id)}
                            className="text-left font-semibold text-brand hover:underline"
                          >
                            {srcNode ? formatDisplayTitle(srcNode) : selectedEdge.source_filename}
                          </button>
                          {srcNode && (
                            <button
                              type="button"
                              onClick={() => openNodePdf(srcNode, selectedEdge.source_page_numbers)}
                              className="shrink-0 rounded border border-borderline bg-white px-2 py-0.5 text-[10px] font-medium text-ink-primary hover:border-brand"
                            >
                              PDF p. {selectedEdge.source_page_numbers.join(', ') || '1'}
                            </button>
                          )}
                        </div>
                      </div>

                      <div className="flex items-center gap-1.5 text-[11px] font-semibold text-ink-muted">
                        <ArrowRightIcon className="h-3.5 w-3.5" aria-hidden="true" />
                        <span>cites</span>
                      </div>

                      <div>
                        <p className="text-[10px] font-semibold uppercase tracking-wide text-ink-muted">
                          Earlier / Cited Judgment
                        </p>
                        <div className="mt-0.5 flex items-start justify-between gap-2">
                          <button
                            type="button"
                            onClick={() => handleSelectAndRevealNode(selectedEdge.target_document_id)}
                            className="text-left font-semibold text-brand hover:underline"
                          >
                            {tgtNode ? formatDisplayTitle(tgtNode) : selectedEdge.target_filename}
                          </button>
                          {tgtNode && (
                            <button
                              type="button"
                              onClick={() => openNodePdf(tgtNode, [1])}
                              className="shrink-0 rounded border border-borderline bg-white px-2 py-0.5 text-[10px] font-medium text-ink-primary hover:border-brand"
                            >
                              Open PDF
                            </button>
                          )}
                        </div>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-borderline/70 pt-2 text-[11px] text-ink-secondary tabular-nums-data">
                        <span>
                          Occurrences represented: <strong className="text-ink-primary">{summary?.total_resolved_occurrences ?? selectedEdge.mention_count}</strong>
                        </span>
                        <span>
                          Verified: <strong className="text-emerald-800">{summary?.verified_occurrence_count ?? 0}</strong> · Insufficient: <strong className="text-ink-primary">{summary?.insufficient_evidence_count ?? 0}</strong>
                        </span>
                      </div>
                    </div>

                    {/* Non-collapsing breakdown when edge has verified treatments */}
                    <div className="space-y-1.5">
                      <div className="flex items-center justify-between">
                        <p className="text-[11px] font-semibold uppercase tracking-wide text-ink-muted">
                          Treatment
                        </p>
                        {visual.isConflictingMixed && (
                          <span className="text-[10px] font-semibold text-violet-800">
                            Multiple treatments
                          </span>
                        )}
                      </div>
                      {breakdownEntries.length > 0 ? (
                        <div className="flex flex-wrap gap-1.5">
                          {breakdownEntries.map(([tKey, count]) => {
                            const st = TREATMENT_STYLES[tKey as TreatmentType];
                            return (
                              <span
                                key={tKey}
                                className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold tabular-nums-data ${
                                  st ? st.badgeClass : MIXED_TREATMENT_STYLE.badgeClass
                                }`}
                              >
                                <span className={`h-2 w-2 rounded-full ${st ? st.dotClass : MIXED_TREATMENT_STYLE.dotClass}`} aria-hidden="true" />
                                <span>{st ? st.label : tKey}</span>
                                <span>({count})</span>
                              </span>
                            );
                          })}
                        </div>
                      ) : (
                        <p className="rounded-lg border border-borderline bg-subtle px-3 py-2 text-xs text-ink-secondary">
                          No verified treatment evidence available.
                        </p>
                      )}
                    </div>

                    {/* Occurrence-level records */}
                    <div className="space-y-2 border-t border-borderline pt-3">
                      <h3 className="text-xs font-semibold text-ink-primary">
                        Occurrences ({selectedEdgeDetails?.occurrences.length ?? 0})
                      </h3>

                      {edgeDetailsLoading && (
                        <div className="space-y-2">
                          <div className="h-16 animate-pulse rounded-lg bg-subtle" />
                          <div className="h-16 animate-pulse rounded-lg bg-subtle" />
                        </div>
                      )}

                      {edgeDetailsError && (
                        <p className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                          {edgeDetailsError}
                        </p>
                      )}

                      {!edgeDetailsLoading && !edgeDetailsError && selectedEdgeDetails && (
                        selectedEdgeDetails.occurrences.length === 0 ? (
                          <p className="text-xs text-ink-muted">
                            No verified treatment evidence available.
                          </p>
                        ) : (
                          <ul className="max-h-[420px] space-y-2.5 overflow-y-auto pr-1">
                            {selectedEdgeDetails.occurrences.map((occ, idx) => {
                              const isVerified =
                                occ.analysis_status === 'completed' && occ.verification_passed;
                              const badgeStyle = isVerified
                                ? TREATMENT_STYLES[occ.treatment_type]
                                : TREATMENT_STYLES.UNCLEAR;
                              const pageLabel =
                                occ.source_page_numbers.length > 0
                                  ? `p. ${occ.source_page_numbers.join(', ')}`
                                  : 'Page N/A';

                              return (
                                <li
                                  key={occ.treatment_id}
                                  className="rounded-lg border border-borderline bg-subtle p-3 text-xs"
                                >
                                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                                    <span
                                      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-semibold ${badgeStyle.badgeClass}`}
                                    >
                                      <span>#{idx + 1}</span>
                                      <span>·</span>
                                      <span>
                                        {isVerified
                                          ? badgeStyle.label
                                          : occ.analysis_status === 'pending'
                                            ? 'Pending analysis'
                                            : occ.analysis_status === 'failed'
                                              ? 'Failed'
                                              : 'Insufficient evidence'}
                                      </span>
                                    </span>

                                    <span
                                      className={`text-[10px] font-semibold ${
                                        isVerified ? 'text-emerald-800' : 'text-ink-muted'
                                      }`}
                                    >
                                      {isVerified ? 'Verified' : 'Insufficient evidence'}
                                    </span>
                                  </div>

                                  {/* Never expose unverified quotations */}
                                  {isVerified && occ.evidence_quotation ? (
                                    <blockquote className="mt-2 whitespace-pre-wrap [overflow-wrap:anywhere] rounded border-l-4 border-[#25343F] bg-white px-2.5 py-2 font-mono text-[11px] leading-relaxed text-ink-primary">
                                      “{occ.evidence_quotation}”
                                    </blockquote>
                                  ) : (
                                    <p className="mt-2 text-[11px] italic text-ink-secondary">
                                      No verified treatment evidence available.
                                    </p>
                                  )}

                                  <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
                                    <span className="text-[11px] text-ink-muted tabular-nums-data">
                                      {pageLabel}
                                    </span>

                                    {srcNode && (
                                      <button
                                        type="button"
                                        onClick={() =>
                                          openNodePdf(
                                            srcNode,
                                            occ.source_page_numbers,
                                            isVerified && occ.evidence_quotation
                                              ? occ.evidence_quotation
                                              : undefined,
                                            occ.source_passage_id ?? undefined,
                                          )
                                        }
                                        className="inline-flex items-center gap-1 rounded border border-borderline bg-white px-2 py-1 text-[10px] font-semibold text-brand transition hover:border-brand hover:bg-brand-soft"
                                      >
                                        <PdfFileIcon className="h-3 w-3" aria-hidden="true" />
                                        <span>Open Source PDF</span>
                                      </button>
                                    )}
                                  </div>
                                </li>
                              );
                            })}
                          </ul>
                        )
                      )}
                    </div>
                  </div>
                )
              })()
            ) : selectedNode ? (
              <div className="space-y-3">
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
                    <h2 className="mt-1.5 break-words font-serif text-sm font-bold leading-snug text-ink-primary">
                      {formatDisplayTitle(selectedNode)}
                    </h2>
                    <p className="mt-0.5 break-all font-mono text-[11px] text-ink-muted">
                      {selectedNode.original_filename}
                    </p>
                    {selectedNode.case_number && (
                      <p className="mt-0.5 text-xs text-ink-secondary">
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
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-brand px-3 py-1.5 text-xs font-semibold text-white shadow-sm transition hover:bg-brand-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
                >
                  <PdfFileIcon className="h-4 w-4" aria-hidden="true" />
                  <span>Open Original Judgment PDF</span>
                </button>

                {/* Compact Citation Counts */}
                <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-borderline bg-subtle px-3 py-2 text-[11px] tabular-nums-data">
                  <span>
                    <strong className="text-emerald-800">{selectedIncomingEdges.length}</strong> citing ({selectedNode.incoming_citation_count} mentions)
                  </span>
                  <span>
                    <strong className="text-ink-primary">{selectedOutgoingEdges.length}</strong> cited ({selectedNode.unresolved_citation_count} external)
                  </span>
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
                        const edgeVisual = resolveEdgeVisualInfo(edge.treatment_summary);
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
                            <div className="mt-1 flex flex-wrap items-center justify-between gap-1.5 text-[11px] text-ink-muted">
                              <span>
                                {edge.mention_count} mention(s) · {edgeVisual.statusText}
                              </span>
                              <button
                                type="button"
                                onClick={() => setSelectedEdgeId(edge.edge_id)}
                                className="font-semibold text-brand hover:underline"
                              >
                                Inspect treatment →
                              </button>
                            </div>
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
                        const edgeVisual = resolveEdgeVisualInfo(edge.treatment_summary);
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
                            <div className="mt-1 flex flex-wrap items-center justify-between gap-1.5 text-[11px] text-ink-muted">
                              <span>
                                {edge.mention_count} mention(s) · {edgeVisual.statusText}
                              </span>
                              <button
                                type="button"
                                onClick={() => setSelectedEdgeId(edge.edge_id)}
                                className="font-semibold text-brand hover:underline"
                              >
                                Inspect treatment →
                              </button>
                            </div>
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
            ) : null}
          </div>
        </aside>
        )}
      </div>

      {/* Concise research disclaimer */}
      <p className="text-center text-[11px] text-ink-muted">
        Research assistance only; verify legal authorities independently.
      </p>
    </section>
  );
}
