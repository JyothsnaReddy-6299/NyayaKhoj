import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import * as pdfjsLib from 'pdfjs-dist';
import pdfWorkerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url';
import {
  ApiRequestError,
  fetchDocumentHighlights,
  getDocumentPdfUrl,
} from '../api/client';
import type {
  DocumentHighlightsResponse,
  PageHighlightItem,
  PdfViewerTarget,
} from '../types/api';
import {
  AlertTriangleIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  CloseIcon,
  PdfFileIcon,
  ShieldCheckIcon,
} from './Icons';

pdfjsLib.GlobalWorkerOptions.workerSrc = pdfWorkerUrl;

const ZOOM_LEVELS = [0.75, 1.0, 1.25, 1.5] as const;

interface PdfViewerModalProps {
  target: PdfViewerTarget | null;
  onClose: () => void;
}

function formatErrorMessage(err: unknown, fallback: string): string {
  if (err instanceof ApiRequestError) return err.message;
  if (err instanceof Error && err.message.trim()) return err.message;
  return fallback;
}

function formatMatchStatusLabel(status: PageHighlightItem['match_status']): string {
  switch (status) {
    case 'matched':
      return 'Highlighted';
    case 'fallback_text':
      return 'Fallback text';
    case 'excerpt_not_in_passage':
      return 'Unmatched excerpt';
    case 'page_out_of_range':
      return 'Out of range';
    default:
      return status;
  }
}

export function PdfViewerModal({ target, onClose }: PdfViewerModalProps) {
  const [pdfDoc, setPdfDoc] = useState<pdfjsLib.PDFDocumentProxy | null>(null);
  const [numPages, setNumPages] = useState<number>(0);
  const [currentPage, setCurrentPage] = useState<number>(1);
  const [pageInput, setPageInput] = useState<string>('1');
  const [zoom, setZoom] = useState<number>(1.0);

  const [isLoadingPdf, setIsLoadingPdf] = useState<boolean>(false);
  const [pdfError, setPdfError] = useState<string | null>(null);

  const [highlights, setHighlights] = useState<DocumentHighlightsResponse | null>(null);
  const [isLoadingHighlights, setIsLoadingHighlights] = useState<boolean>(false);
  const [highlightError, setHighlightError] = useState<string | null>(null);

  const [viewportDims, setViewportDims] = useState<{ width: number; height: number } | null>(
    null,
  );
  const [isRenderingPage, setIsRenderingPage] = useState<boolean>(false);
  const [pageRenderTick, setPageRenderTick] = useState<number>(0);
  const [retryCounter, setRetryCounter] = useState<number>(0);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const firstHighlightRef = useRef<HTMLDivElement | null>(null);

  // Close on Escape key
  useEffect(() => {
    if (!target) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        onClose();
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [target, onClose]);

  // Load PDF document and backend highlight metadata
  useEffect(() => {
    if (!target) {
      setPdfDoc(null);
      setNumPages(0);
      setHighlights(null);
      setPdfError(null);
      setHighlightError(null);
      setViewportDims(null);
      return;
    }

    let cancelled = false;
    const initialPage = target.physicalPageNumbers[0] ?? 1;

    setPdfDoc(null);
    setNumPages(0);
    setCurrentPage(initialPage);
    setPageInput(String(initialPage));
    setViewportDims(null);
    setIsLoadingPdf(true);
    setPdfError(null);
    setHighlights(null);
    setIsLoadingHighlights(true);
    setHighlightError(null);

    const pdfjsAssetsBase = new URL(
      `${import.meta.env.BASE_URL.replace(/\/?$/, '/')}pdfjs/`,
      window.location.origin,
    ).href;

    const loadingTask = pdfjsLib.getDocument({
      url: getDocumentPdfUrl(target.documentId),
      cMapUrl: `${pdfjsAssetsBase}cmaps/`,
      cMapPacked: true,
      standardFontDataUrl: `${pdfjsAssetsBase}standard_fonts/`,
      iccUrl: `${pdfjsAssetsBase}iccs/`,
      wasmUrl: `${pdfjsAssetsBase}wasm/`,
      useWorkerFetch: true,
      disableRange: false,
      disableStream: false,
    });

    void loadingTask.promise
      .then((loadedPdf) => {
        if (cancelled) {
          return;
        }
        setPdfDoc(loadedPdf);
        setNumPages(loadedPdf.numPages);
        setCurrentPage((prev) => Math.max(1, Math.min(prev, loadedPdf.numPages)));
        setIsLoadingPdf(false);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setPdfError(
          formatErrorMessage(err, 'Unable to load the original judgment PDF from the backend.'),
        );
        setIsLoadingPdf(false);
      });

    if (target.passageId !== undefined && target.passageId >= 1) {
      void fetchDocumentHighlights(target.documentId, target.passageId, target.supportingExcerpt)
        .then((hlData) => {
          if (cancelled) return;
          setHighlights(hlData);
          if (hlData.target_pages.length > 0) {
            const firstTarget = hlData.target_pages[0];
            setCurrentPage(firstTarget);
            setPageInput(String(firstTarget));
          }
        })
        .catch((err: unknown) => {
          if (cancelled) return;
          setHighlightError(
            formatErrorMessage(err, 'Could not fetch citation highlight coordinates.'),
          );
        })
        .finally(() => {
          if (!cancelled) {
            setIsLoadingHighlights(false);
          }
        });
    } else {
      setIsLoadingHighlights(false);
    }

    return () => {
      cancelled = true;
      void loadingTask.destroy();
    };
  }, [target, retryCounter]);

  // Clamp page when numPages updates after highlights set an initial page
  useEffect(() => {
    if (numPages > 0 && currentPage > numPages) {
      setCurrentPage(numPages);
      setPageInput(String(numPages));
    }
  }, [numPages, currentPage]);

  // Keep page input synchronized with currentPage
  useEffect(() => {
    setPageInput(String(currentPage));
  }, [currentPage]);

  // Render active PDF page to canvas
  useEffect(() => {
    if (isLoadingPdf || !pdfDoc || numPages === 0 || currentPage < 1 || currentPage > numPages) {
      return;
    }

    let cancelled = false;
    let renderTask: pdfjsLib.RenderTask | null = null;
    setIsRenderingPage(true);

    void (async () => {
      try {
        const page = await pdfDoc.getPage(currentPage);
        if (cancelled) return;

        const canvas = canvasRef.current;
        if (!canvas) return;

        const viewport = page.getViewport({ scale: zoom });
        const dpr = Math.min(window.devicePixelRatio || 1, 2);

        canvas.width = Math.floor(viewport.width * dpr);
        canvas.height = Math.floor(viewport.height * dpr);
        canvas.style.width = `${viewport.width}px`;
        canvas.style.height = `${viewport.height}px`;

        const context = canvas.getContext('2d');
        if (!context) return;

        context.setTransform(1, 0, 0, 1, 0, 0);
        context.clearRect(0, 0, canvas.width, canvas.height);
        setViewportDims({ width: viewport.width, height: viewport.height });

        renderTask = page.render({
          canvasContext: context,
          canvas,
          viewport,
          transform: dpr !== 1 ? [dpr, 0, 0, dpr, 0, 0] : undefined,
        });
        await renderTask.promise;
        if (!cancelled) {
          setPageRenderTick((t) => t + 1);
        }
      } catch (err: unknown) {
        if (
          !cancelled &&
          err instanceof Error &&
          err.name !== 'RenderingCancelledException'
        ) {
          setPdfError(`Failed to render PDF page ${currentPage}.`);
        }
      } finally {
        if (!cancelled) {
          setIsRenderingPage(false);
        }
      }
    })();

    return () => {
      cancelled = true;
      if (renderTask) {
        renderTask.cancel();
      }
    };
  }, [isLoadingPdf, pdfDoc, numPages, currentPage, zoom]);

  const activePageHighlight: PageHighlightItem | null = useMemo(() => {
    if (!highlights) return null;
    return highlights.pages.find((p) => p.page_number === currentPage) ?? null;
  }, [highlights, currentPage]);

  // Scroll first highlight rectangle into view once rendered
  useEffect(() => {
    if (
      activePageHighlight &&
      activePageHighlight.rects.length > 0 &&
      firstHighlightRef.current
    ) {
      firstHighlightRef.current.scrollIntoView({
        behavior: 'smooth',
        block: 'center',
        inline: 'nearest',
      });
    }
  }, [activePageHighlight, pageRenderTick]);

  const navigateToPage = useCallback(
    (pageNum: number) => {
      if (numPages <= 0) return;
      const clamped = Math.max(1, Math.min(pageNum, numPages));
      setCurrentPage(clamped);
    },
    [numPages],
  );

  const handlePageSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const parsed = Number.parseInt(pageInput, 10);
    if (!Number.isNaN(parsed)) {
      navigateToPage(parsed);
    } else {
      setPageInput(String(currentPage));
    }
  };

  if (!target) {
    return null;
  }

  const hasNonBlockingExcerptWarning =
    highlights?.excerpt_matched_in_passage === false ||
    activePageHighlight?.match_status === 'excerpt_not_in_passage' ||
    activePageHighlight?.match_status === 'page_out_of_range';

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`Original Judgment PDF Viewer: ${target.originalFilename}`}
      className="fixed inset-0 z-50 flex justify-end bg-ink-primary/45"
      onClick={onClose}
    >
      <div
        className="flex h-full w-full flex-col bg-canvas shadow-2xl md:max-w-4xl lg:max-w-5xl md:border-l md:border-borderline"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="border-b border-borderline bg-white px-4 py-3.5 sm:px-6">
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0 flex-1">
              <div className="flex flex-wrap items-center gap-2">
                <span className="inline-flex items-center gap-1 rounded-md bg-brand px-2 py-0.5 font-mono text-xs font-semibold text-white">
                  <PdfFileIcon className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>
                    {target.citationId
                      ? `Citation ${target.citationId}`
                      : target.passageId !== undefined
                        ? `Passage #${target.passageId}`
                        : 'Judgment PDF'}
                  </span>
                </span>
                <h2 className="break-all font-mono text-xs font-semibold text-ink-primary sm:text-sm">
                  {target.originalFilename}
                </h2>
              </div>

              {(target.court || target.year !== null) && (
                <p className="mt-1 text-xs text-ink-secondary">
                  {[target.court, target.year].filter(Boolean).join(' · ')}
                </p>
              )}
            </div>

            <button
              type="button"
              onClick={onClose}
              aria-label="Close PDF viewer"
              className="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-borderline bg-white text-ink-secondary transition hover:border-slate-300 hover:bg-subtle hover:text-ink-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
            >
              <CloseIcon className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          {/* Controls Toolbar */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-3 border-t border-borderline pt-3">
            {/* Page Navigation */}
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => navigateToPage(currentPage - 1)}
                disabled={numPages === 0 || currentPage <= 1 || isLoadingPdf}
                aria-label="Previous PDF page"
                className="inline-flex items-center gap-1 rounded-md border border-borderline bg-white px-2.5 py-1.5 text-xs font-medium text-ink-primary transition hover:bg-subtle disabled:cursor-not-allowed disabled:opacity-45"
              >
                <ChevronLeftIcon className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Prev</span>
              </button>

              <form onSubmit={handlePageSubmit} className="inline-flex items-center gap-1.5 text-xs">
                <label htmlFor="pdf-page-input" className="text-ink-secondary">
                  Page
                </label>
                <input
                  id="pdf-page-input"
                  type="number"
                  min={1}
                  max={Math.max(1, numPages)}
                  value={pageInput}
                  disabled={numPages === 0}
                  onChange={(e) => setPageInput(e.target.value)}
                  onBlur={() => {
                    const parsed = Number.parseInt(pageInput, 10);
                    if (!Number.isNaN(parsed) && numPages > 0) {
                      navigateToPage(parsed);
                    } else {
                      setPageInput(String(currentPage));
                    }
                  }}
                  className="w-14 rounded-md border border-slate-300 bg-white px-2 py-1 text-center text-xs font-semibold tabular-nums-data text-ink-primary focus:border-brand focus:outline-none focus:ring-2 focus:ring-brand/20"
                />
                <span className="tabular-nums-data text-ink-secondary">
                  of {numPages || '—'}
                </span>
              </form>

              <button
                type="button"
                onClick={() => navigateToPage(currentPage + 1)}
                disabled={numPages === 0 || currentPage >= numPages || isLoadingPdf}
                aria-label="Next PDF page"
                className="inline-flex items-center gap-1 rounded-md border border-borderline bg-white px-2.5 py-1.5 text-xs font-medium text-ink-primary transition hover:bg-subtle disabled:cursor-not-allowed disabled:opacity-45"
              >
                <span>Next</span>
                <ChevronRightIcon className="h-3.5 w-3.5" aria-hidden="true" />
              </button>
            </div>

            {/* Zoom Controls */}
            <div
              role="group"
              aria-label="PDF zoom level"
              className="inline-flex items-center gap-1 rounded-lg border border-borderline bg-subtle p-1"
            >
              {ZOOM_LEVELS.map((level) => {
                const active = zoom === level;
                return (
                  <button
                    key={level}
                    type="button"
                    onClick={() => setZoom(level)}
                    aria-pressed={active}
                    className={`rounded-md px-2 py-1 text-xs font-medium tabular-nums-data transition ${
                      active
                        ? 'bg-white text-brand shadow-sm ring-1 ring-borderline font-semibold'
                        : 'text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    {Math.round(level * 100)}%
                  </button>
                );
              })}
            </div>
          </div>

          {/* Multi-Page Highlight Pills */}
          {highlights && highlights.pages.length > 0 && (
            <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-borderline pt-2.5 text-xs">
              <span className="font-semibold text-ink-secondary">
                {highlights.pages.length > 1 ? 'Spanned Evidence Pages:' : 'Evidence Page:'}
              </span>
              {highlights.pages.map((p) => {
                const isActive = p.page_number === currentPage;
                const statusLabel =
                  p.match_status === 'matched'
                    ? `${p.rects.length} highlight${p.rects.length === 1 ? '' : 's'}`
                    : formatMatchStatusLabel(p.match_status);
                return (
                  <button
                    key={p.page_number}
                    type="button"
                    onClick={() => navigateToPage(p.page_number)}
                    className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium tabular-nums-data transition ${
                      isActive
                        ? 'border-brand bg-brand text-white'
                        : 'border-brand-border bg-brand-soft text-brand hover:border-brand'
                    }`}
                  >
                    <span>Page {p.page_number}</span>
                    <span className={isActive ? 'text-[#FF9B51]' : 'text-ink-secondary'}>
                      · {statusLabel}
                    </span>
                  </button>
                );
              })}
              {isLoadingHighlights && (
                <span className="text-ink-muted">Resolving coordinates...</span>
              )}
            </div>
          )}
        </div>

        {/* Context & Warnings Strip */}
        {(target.supportingExcerpt ||
          highlightError ||
          hasNonBlockingExcerptWarning ||
          activePageHighlight?.match_status === 'fallback_text') && (
          <div className="space-y-2 border-b border-borderline bg-white px-4 py-3 text-xs sm:px-6">
            {target.supportingExcerpt && (
              <div className="rounded-lg border border-borderline bg-subtle px-3 py-2">
                <div className="flex items-center gap-1.5 font-semibold text-ink-secondary">
                  <ShieldCheckIcon className="h-3.5 w-3.5 text-emerald-700" aria-hidden="true" />
                  <span>Cited Supporting Excerpt</span>
                </div>
                <p className="mt-1 line-clamp-3 whitespace-pre-wrap font-mono text-[11px] leading-relaxed text-ink-primary">
                  {target.supportingExcerpt}
                </p>
              </div>
            )}

            {highlightError && (
              <div
                role="status"
                className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-amber-950"
              >
                <AlertTriangleIcon className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
                <span>
                  Highlight lookup unavailable ({highlightError}). Displaying raw physical PDF page.
                </span>
              </div>
            )}

            {hasNonBlockingExcerptWarning && (
              <div
                role="status"
                className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-amber-950"
              >
                <AlertTriangleIcon className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" aria-hidden="true" />
                <span>
                  {activePageHighlight?.match_status === 'page_out_of_range'
                    ? 'Recorded physical page exceeds PDF page count. No highlight boxes fabricated.'
                    : 'Excerpt did not match the stored passage substring verbatim; no highlight boxes were fabricated.'}
                </span>
              </div>
            )}

            {activePageHighlight?.match_status === 'fallback_text' &&
              activePageHighlight.fallback_text && (
                <div
                  role="status"
                  className="rounded-lg border border-amber-200 bg-amber-50/80 px-3 py-2.5 text-amber-950"
                >
                  <p className="font-semibold">
                    Exact visual box highlighting unavailable on physical Page {currentPage}
                  </p>
                  <p className="mt-0.5 text-[11px] text-amber-900">
                    The PDF text layer could not return bounding coordinates for this segment (for
                    example, scanned or custom-encoded glyphs). Showing the verified page text slice
                    from PostgreSQL:
                  </p>
                  <blockquote className="mt-2 max-h-28 overflow-y-auto whitespace-pre-wrap rounded border border-amber-200 bg-white px-2.5 py-2 font-mono text-[11px] leading-relaxed text-ink-primary">
                    {activePageHighlight.fallback_text}
                  </blockquote>
                </div>
              )}
          </div>
        )}

        {/* Main PDF Canvas Viewport */}
        <div className="relative flex-1 overflow-auto p-4 sm:p-6">
          {isLoadingPdf ? (
            <div className="mx-auto flex max-w-xl flex-col items-center justify-center rounded-xl border border-borderline bg-white p-10 text-center shadow-card">
              <div className="h-8 w-8 animate-spin rounded-full border-2 border-brand border-t-transparent" />
              <p className="mt-3 text-sm font-semibold text-ink-primary">
                Loading original judgment PDF...
              </p>
              <p className="mt-1 text-xs text-ink-secondary">
                Streaming from backend document store and resolving page highlight coordinates.
              </p>
            </div>
          ) : pdfError ? (
            <div
              role="alert"
              className="mx-auto max-w-xl rounded-xl border border-rose-200 bg-rose-50 p-6 text-rose-900 shadow-card"
            >
              <div className="flex items-start gap-3">
                <AlertTriangleIcon className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
                <div>
                  <h3 className="text-sm font-semibold text-rose-950">Unable to Display PDF</h3>
                  <p className="mt-1 text-sm text-rose-800">{pdfError}</p>
                  <div className="mt-4 flex flex-wrap gap-2">
                    <button
                      type="button"
                      onClick={() => setRetryCounter((c) => c + 1)}
                      className="rounded-md bg-rose-800 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-900"
                    >
                      Retry
                    </button>
                    <button
                      type="button"
                      onClick={onClose}
                      className="rounded-md border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-900 transition hover:bg-rose-100"
                    >
                      Close Viewer
                    </button>
                  </div>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex justify-center">
              <div
                className="relative inline-block border border-borderline bg-white shadow-elevated"
                style={
                  viewportDims
                    ? { width: `${viewportDims.width}px`, height: `${viewportDims.height}px` }
                    : undefined
                }
              >
                <canvas ref={canvasRef} className="block" />

                {/* Translucent Backend-Computed Highlight Rectangles */}
                {viewportDims &&
                  activePageHighlight?.match_status === 'matched' &&
                  activePageHighlight.rects.map((rect, idx) => (
                    <div
                      key={`${currentPage}-${idx}`}
                      ref={idx === 0 ? firstHighlightRef : undefined}
                      aria-hidden="true"
                      className="pointer-events-none absolute rounded-[2px] bg-amber-300/35 ring-1 ring-amber-500/70"
                      style={{
                        left: `${rect.x0 * 100}%`,
                        top: `${rect.y0 * 100}%`,
                        width: `${(rect.x1 - rect.x0) * 100}%`,
                        height: `${(rect.y1 - rect.y0) * 100}%`,
                      }}
                    />
                  ))}

                {isRenderingPage && (
                  <div className="pointer-events-none absolute right-3 top-3 rounded bg-ink-primary/80 px-2 py-1 text-[11px] font-medium text-white">
                    Rendering page {currentPage}...
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
