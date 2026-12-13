import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import cytoscape, { type Core, type ElementDefinition } from 'cytoscape';
import type { CitationGraphEdge, CitationGraphNode } from '../types/api';

interface NetworkGraphCanvasProps {
  nodes: CitationGraphNode[];
  edges: CitationGraphEdge[];
  selectedNodeId: string | null;
  isVisible: boolean;
  onSelectNode: (documentId: string | null) => void;
}

interface HoverTooltipState {
  x: number;
  y: number;
  kind: 'node' | 'edge';
  title: string;
  subtitle: string;
  meta: string;
}

function isSupremeCourt(courtName: string | null): boolean {
  return (courtName ?? '').toLowerCase().includes('supreme court');
}

function isHighCourt(courtName: string | null): boolean {
  return (courtName ?? '').toLowerCase().includes('high court');
}

function formatShortCaseLabel(node: CitationGraphNode): string {
  const rawTitle = (node.case_title ?? '').trim();
  if (rawTitle) {
    const stripped = rawTitle.replace(/^[A-Za-z0-9./()\-\s]+?\bof\s+/i, '').trim();
    const parts = stripped.split(/\s+(?:versus|vs\.?|v\.)\s+/i);
    if (parts.length === 2) {
      const p1 = parts[0].replace(/^(?:M\/S\.?|THE|SHRI|SMT\.?)\s+/i, '').trim().slice(0, 14);
      const p2 = parts[1].replace(/^(?:M\/S\.?|THE|SHRI|SMT\.?)\s+/i, '').trim().slice(0, 12);
      const compact = `${p1} v. ${p2}`.trim();
      return compact.length > 30 ? `${compact.slice(0, 29)}…` : compact;
    }
    return stripped.length > 28 ? `${stripped.slice(0, 27)}…` : stripped;
  }
  if (node.case_number) {
    return node.case_number.length > 26 ? `${node.case_number.slice(0, 25)}…` : node.case_number;
  }
  return node.original_filename.length > 24
    ? `${node.original_filename.slice(0, 23)}…`
    : node.original_filename;
}

export function NetworkGraphCanvas({
  nodes,
  edges,
  selectedNodeId,
  isVisible,
  onSelectNode,
}: NetworkGraphCanvasProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const cyRef = useRef<Core | null>(null);
  const onSelectRef = useRef(onSelectNode);
  onSelectRef.current = onSelectNode;

  const [tooltip, setTooltip] = useState<HoverTooltipState | null>(null);
  const [zoomPct, setZoomPct] = useState<number>(100);

  const nodeMap = useMemo(
    () => new Map(nodes.map((n) => [n.document_id, n])),
    [nodes],
  );

  const runGraphLayout = useCallback((cy: Core, edgeCount: number) => {
    const layout = cy.layout(
      edgeCount > 0
        ? {
            name: 'cose',
            animate: false,
            fit: true,
            padding: 28,
            nodeRepulsion: () => 5000,
            idealEdgeLength: () => 82,
            edgeElasticity: () => 80,
            componentSpacing: 42,
            gravity: 0.9,
            numIter: 850,
            nestingFactor: 1.2,
          }
        : {
            name: 'grid',
            animate: false,
            fit: true,
            padding: 28,
            avoidOverlap: true,
            condense: true,
          },
    );
    layout.run();
    cy.fit(undefined, 28);
    setZoomPct(Math.round(cy.zoom() * 100));
  }, []);

  // Build Cytoscape instance when filtered nodes/edges change
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const inDegree = new Map<string, number>();
    const outDegree = new Map<string, number>();
    for (const edge of edges) {
      outDegree.set(edge.source_document_id, (outDegree.get(edge.source_document_id) ?? 0) + 1);
      inDegree.set(edge.target_document_id, (inDegree.get(edge.target_document_id) ?? 0) + 1);
    }

    const elements: ElementDefinition[] = [
      ...nodes.map((node) => {
        const inCnt = inDegree.get(node.document_id) ?? 0;
        const outCnt = outDegree.get(node.document_id) ?? 0;
        const totalDeg = inCnt + outCnt;
        const courtKind = isSupremeCourt(node.court_name)
          ? 'sc'
          : isHighCourt(node.court_name)
            ? 'hc'
            : 'other';

        return {
          data: {
            id: node.document_id,
            label: formatShortCaseLabel(node),
            fullTitle: node.case_title ?? node.original_filename,
            courtName: node.court_name ?? 'Court unavailable',
            yearLabel: node.year ? String(node.year) : 'Year N/A',
            filename: node.original_filename,
            courtKind,
            inEdgeCount: inCnt,
            outEdgeCount: outCnt,
            totalDegree: totalDeg,
            isIsolated: totalDeg === 0 ? 'true' : 'false',
            size: Math.round(24 + Math.min(22, totalDeg * 4)),
          },
        };
      }),
      ...edges.map((edge) => ({
        data: {
          id: edge.edge_id,
          source: edge.source_document_id,
          target: edge.target_document_id,
          mentionCount: edge.mention_count,
          width: Math.min(4.2, 1.4 + edge.mention_count * 0.55),
          sourceTitle:
            nodeMap.get(edge.source_document_id)?.case_title ?? edge.source_filename,
          targetTitle:
            nodeMap.get(edge.target_document_id)?.case_title ?? edge.target_filename,
          pagesLabel:
            edge.source_page_numbers.length > 0
              ? `pp. ${edge.source_page_numbers.join(', ')}`
              : 'Pages unavailable',
          citationsLabel: edge.normalized_citations.slice(0, 2).join('; '),
        },
      })),
    ];

    const cy = cytoscape({
      container,
      elements,
      minZoom: 0.2,
      maxZoom: 3.2,
      wheelSensitivity: 0.25,
      boxSelectionEnabled: false,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': '#667885',
            shape: 'ellipse',
            width: 'data(size)',
            height: 'data(size)',
            label: 'data(label)',
            'font-size': 10,
            'min-zoomed-font-size': 7,
            'font-family': 'Inter, system-ui, sans-serif',
            'font-weight': 500,
            color: '#25343F',
            'text-valign': 'bottom',
            'text-halign': 'center',
            'text-margin-y': 5,
            'text-wrap': 'wrap',
            'text-max-width': '98px',
            'text-outline-color': '#FFFFFF',
            'text-outline-width': 2,
            'border-width': 2,
            'border-color': '#FFFFFF',
            'transition-property': 'opacity, border-color, border-width',
            'transition-duration': 150,
          },
        },
        {
          selector: 'node[courtKind = "sc"]',
          style: {
            'background-color': '#25343F',
            shape: 'ellipse',
          },
        },
        {
          selector: 'node[courtKind = "hc"]',
          style: {
            'background-color': '#536E7E',
            shape: 'round-rectangle',
          },
        },
        {
          selector: 'node[isIsolated = "true"]',
          style: {
            'background-opacity': 0.68,
            'border-style': 'dashed',
            'border-color': '#BFC9D1',
          },
        },
        {
          selector: 'edge',
          style: {
            width: 'data(width)',
            'line-color': '#BFC9D1',
            'target-arrow-color': '#455663',
            'target-arrow-shape': 'triangle',
            'arrow-scale': 1.05,
            'curve-style': 'bezier',
            opacity: 0.85,
            'transition-property': 'opacity, line-color, target-arrow-color',
            'transition-duration': 150,
          },
        },
        {
          selector: 'node.dimmed',
          style: {
            opacity: 0.18,
            'text-opacity': 0.25,
          },
        },
        {
          selector: 'edge.dimmed',
          style: {
            opacity: 0.1,
          },
        },
        {
          selector: 'node.neighbor-incoming',
          style: {
            'border-color': '#047857',
            'border-width': 3.5,
            opacity: 1,
            'text-opacity': 1,
            'font-weight': 700,
          },
        },
        {
          selector: 'node.neighbor-outgoing',
          style: {
            'border-color': '#25343F',
            'border-width': 3.5,
            opacity: 1,
            'text-opacity': 1,
            'font-weight': 700,
          },
        },
        {
          selector: 'node.selected-node',
          style: {
            'border-color': '#FF9B51',
            'border-width': 4.5,
            opacity: 1,
            'text-opacity': 1,
            'font-weight': 700,
            'z-index': 999,
          },
        },
        {
          selector: 'edge.incoming-edge',
          style: {
            'line-color': '#059669',
            'target-arrow-color': '#047857',
            opacity: 1,
            'z-index': 900,
          },
        },
        {
          selector: 'edge.outgoing-edge',
          style: {
            'line-color': '#25343F',
            'target-arrow-color': '#25343F',
            opacity: 1,
            'z-index': 900,
          },
        },
      ],
    });

    cyRef.current = cy;
    runGraphLayout(cy, edges.length);

    cy.on('tap', 'node', (evt) => {
      onSelectRef.current(evt.target.id());
    });

    cy.on('tap', (evt) => {
      if (evt.target === cy) {
        onSelectRef.current(null);
      }
    });

    cy.on('zoom', () => {
      setZoomPct(Math.round(cy.zoom() * 100));
    });

    cy.on('mouseover', 'node', (evt) => {
      container.style.cursor = 'pointer';
      const data = evt.target.data();
      const pos = evt.renderedPosition;
      setTooltip({
        x: pos.x,
        y: pos.y,
        kind: 'node',
        title: String(data.fullTitle),
        subtitle: `${data.courtName} · ${data.yearLabel}`,
        meta: `${data.inEdgeCount} citing · ${data.outEdgeCount} cited in corpus · ${data.filename}`,
      });
    });

    cy.on('mouseout', 'node', () => {
      container.style.cursor = 'grab';
      setTooltip(null);
    });

    cy.on('mouseover', 'edge', (evt) => {
      container.style.cursor = 'pointer';
      const data = evt.target.data();
      const pos = evt.renderedPosition;
      setTooltip({
        x: pos.x,
        y: pos.y,
        kind: 'edge',
        title: `${String(data.sourceTitle).slice(0, 42)} → ${String(data.targetTitle).slice(0, 42)}`,
        subtitle: `${data.mentionCount} mention(s) · ${data.pagesLabel}`,
        meta: data.citationsLabel || 'Corpus resolved citation',
      });
    });

    cy.on('mouseout', 'edge', () => {
      container.style.cursor = 'grab';
      setTooltip(null);
    });

    const resizeObserver = new ResizeObserver(() => {
      if (container.clientWidth > 0 && container.clientHeight > 0) {
        cy.resize();
      }
    });
    resizeObserver.observe(container);

    return () => {
      setTooltip(null);
      resizeObserver.disconnect();
      cy.removeAllListeners();
      cy.destroy();
      cyRef.current = null;
    };
  }, [nodes, edges, nodeMap, runGraphLayout]);

  // Resize & fit cleanly whenever the tab transitions from hidden to visible
  useEffect(() => {
    const cy = cyRef.current;
    if (isVisible && cy) {
      cy.resize();
      cy.fit(undefined, 32);
      setZoomPct(Math.round(cy.zoom() * 100));
    }
  }, [isVisible]);

  // Apply selection & neighborhood highlighting without re-running layout
  useEffect(() => {
    const cy = cyRef.current;
    if (!cy) return;

    cy.elements().removeClass(
      'selected-node neighbor-incoming neighbor-outgoing incoming-edge outgoing-edge dimmed',
    );

    if (!selectedNodeId) return;
    const selected = cy.getElementById(selectedNodeId);
    if (selected.empty()) return;

    const incomingEdges = selected.incomers('edge');
    const incomingNodes = incomingEdges.sources();
    const outgoingEdges = selected.outgoers('edge');
    const outgoingNodes = outgoingEdges.targets();

    const neighborhood = selected
      .union(incomingEdges)
      .union(incomingNodes)
      .union(outgoingEdges)
      .union(outgoingNodes);

    cy.elements().difference(neighborhood).addClass('dimmed');
    incomingEdges.addClass('incoming-edge');
    incomingNodes.addClass('neighbor-incoming');
    outgoingEdges.addClass('outgoing-edge');
    outgoingNodes.addClass('neighbor-outgoing');
    selected.addClass('selected-node');
  }, [selectedNodeId, nodes, edges]);

  const handleZoomIn = () => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.zoom({
      level: Math.min(3.2, cy.zoom() * 1.25),
      renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 },
    });
  };

  const handleZoomOut = () => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.zoom({
      level: Math.max(0.2, cy.zoom() * 0.8),
      renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 },
    });
  };

  const handleFit = () => {
    const cy = cyRef.current;
    if (!cy) return;
    cy.fit(undefined, 32);
  };

  const handleResetLayout = () => {
    const cy = cyRef.current;
    if (!cy) return;
    runGraphLayout(cy, edges.length);
  };

  return (
    <div className="relative overflow-hidden rounded-xl border border-borderline bg-white shadow-card">
      {/* Top control & legend bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-borderline bg-subtle px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-3 text-[11px] text-ink-secondary">
          <span className="inline-flex items-center gap-1.5 font-medium">
            <span className="h-3 w-3 rounded-full bg-[#25343F]" aria-hidden="true" />
            Supreme Court
          </span>
          <span className="inline-flex items-center gap-1.5 font-medium">
            <span className="h-3 w-3 rounded-sm bg-[#536E7E]" aria-hidden="true" />
            High Court
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="text-ink-muted" aria-hidden="true">
              ──▶
            </span>
            Citing → Cited
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span
              className="h-3 w-3 rounded-full border border-dashed border-[#BFC9D1] bg-[#BFC9D1]/60"
              aria-hidden="true"
            />
            No corpus edge
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[11px] font-medium text-ink-muted tabular-nums-data">
            {zoomPct}%
          </span>
          <button
            type="button"
            onClick={handleZoomIn}
            aria-label="Zoom in"
            className="rounded-md border border-borderline bg-white px-2.5 py-1 text-xs font-semibold text-ink-secondary transition hover:bg-subtle hover:text-ink-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
          >
            +
          </button>
          <button
            type="button"
            onClick={handleZoomOut}
            aria-label="Zoom out"
            className="rounded-md border border-borderline bg-white px-2.5 py-1 text-xs font-semibold text-ink-secondary transition hover:bg-subtle hover:text-ink-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
          >
            −
          </button>
          <button
            type="button"
            onClick={handleFit}
            className="rounded-md border border-borderline bg-white px-2.5 py-1 text-xs font-medium text-ink-secondary transition hover:bg-subtle hover:text-ink-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
          >
            Fit Screen
          </button>
          <button
            type="button"
            onClick={handleResetLayout}
            className="rounded-md border border-borderline bg-white px-2.5 py-1 text-xs font-medium text-ink-secondary transition hover:bg-subtle hover:text-ink-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
          >
            Reset Layout
          </button>
        </div>
      </div>

      {/* Cytoscape graph mount area */}
      <div className="relative h-[460px] w-full bg-[#F4F7F7] sm:h-[540px] lg:h-[600px]">
        <div
          ref={containerRef}
          aria-label="Interactive precedent citation network graph"
          className="h-full w-full cursor-grab active:cursor-grabbing"
        />

        {tooltip && (
          <div
            role="status"
            style={{
              left: `${Math.min(Math.max(tooltip.x + 12, 12), 420)}px`,
              top: `${Math.min(Math.max(tooltip.y + 12, 12), 460)}px`,
            }}
            className="pointer-events-none absolute z-30 max-w-xs rounded-lg border border-borderline bg-white/95 p-2.5 text-xs shadow-elevated backdrop-blur-sm"
          >
            <p className="font-semibold leading-snug text-ink-primary line-clamp-2">
              {tooltip.title}
            </p>
            <p className="mt-0.5 text-[11px] font-medium text-brand">{tooltip.subtitle}</p>
            <p className="mt-1 text-[11px] text-ink-muted line-clamp-2">{tooltip.meta}</p>
          </div>
        )}
      </div>

      <div className="border-t border-borderline bg-subtle px-4 py-2 text-[11px] text-ink-muted">
        Drag nodes to rearrange, drag background to pan, scroll to zoom, and click any node to inspect citing/cited relationships.
      </div>
    </div>
  );
}
