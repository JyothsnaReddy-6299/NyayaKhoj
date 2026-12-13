import { useCallback, useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  ApiRequestError,
  compareJudgments,
  fetchDocumentsCatalog,
} from '../api/client';
import type {
  CompareDocumentsResponse,
  ComparisonDocumentSummary,
  DocumentCatalogItem,
  PdfViewerTarget,
  SectionStatus,
  VerifiedCitation,
} from '../types/api';
import {
  AlertTriangleIcon,
  ChevronDownIcon,
  CloseIcon,
  CompareColumnsIcon,
  PdfFileIcon,
  RefreshIcon,
  SearchIcon,
  ShieldCheckIcon,
  SwapHorizontalIcon,
} from './Icons';
import {
  formatCommercialStatusLabel,
  formatDocumentTypeLabel,
} from './SearchFiltersBar';
import { InfoTooltip } from './Tooltip';

interface CompareWorkspaceProps {
  onOpenPdf: (target: PdfViewerTarget) => void;
  refreshSignal: number;
}

const CATALOG_PAGE_SIZE = 50;

function formatError(err: unknown): string {
  if (err instanceof ApiRequestError) return err.message;
  if (err instanceof Error && err.message.trim()) return err.message;
  return 'An unexpected error occurred while processing the comparison request.';
}

function formatPages(pages: number[]): string {
  if (pages.length === 0) return 'Page unavailable';
  if (pages.length === 1) return `Page ${pages[0]}`;
  return `Pages ${pages.join(', ')}`;
}

function StatusBadge({ status }: { status: SectionStatus }) {
  if (status === 'grounded') {
    return (
      <span className="inline-flex shrink-0 items-center gap-1 whitespace-nowrap rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-800">
        <ShieldCheckIcon className="h-3 w-3" aria-hidden="true" />
        <span>Grounded</span>
      </span>
    );
  }
  return (
    <span className="inline-flex shrink-0 items-center whitespace-nowrap rounded-full border border-slate-200 bg-subtle px-2 py-0.5 text-[11px] font-medium text-ink-muted">
      Not stated
    </span>
  );
}

function CoverageBadge({ mode }: { mode: ComparisonDocumentSummary['coverage_mode'] }) {
  if (mode === 'full_document') {
    return (
      <span className="rounded-full border border-emerald-200 bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-800">
        Full document
      </span>
    );
  }
  if (mode === 'sampled') {
    return (
      <span className="rounded-full border border-amber-200 bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-900">
        Sampled coverage
      </span>
    );
  }
  return (
    <span className="rounded-full border border-rose-200 bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-800">
      Unavailable
    </span>
  );
}

interface CitationChipListProps {
  citations: VerifiedCitation[];
  sideLabel?: 'A' | 'B';
  onOpenPdf: (target: PdfViewerTarget) => void;
}

function CitationChipList({ citations, sideLabel, onOpenPdf }: CitationChipListProps) {
  if (citations.length === 0) return null;

  return (
    <div className="mt-3 space-y-2">
      {citations.map((cit, idx) => {
        const inferredSide =
          sideLabel ?? (cit.citation_id.startsWith('B') ? 'B' : cit.citation_id.startsWith('A') ? 'A' : undefined);
        const sideChipClass =
          inferredSide === 'B'
            ? 'bg-slate-700 text-white'
            : 'bg-brand text-white';

        return (
          <div
            key={`${cit.citation_id}-${cit.passage_id}-${idx}`}
            className="rounded-lg border border-borderline bg-subtle p-2.5 text-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex min-w-0 flex-wrap items-center gap-1.5">
                <span className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${sideChipClass}`}>
                  {inferredSide ? `Judgment ${inferredSide} · ` : ''}
                  {cit.citation_id}
                </span>
                <span className="truncate font-medium text-ink-primary" title={cit.original_filename}>
                  {cit.original_filename}
                </span>
                <span className="rounded border border-brand-border bg-brand-soft px-1.5 py-0.5 text-[10px] font-semibold text-brand">
                  {formatPages(cit.physical_page_numbers)}
                </span>
              </div>

              <button
                type="button"
                onClick={() =>
                  onOpenPdf({
                    documentId: cit.document_id,
                    passageId: cit.passage_id,
                    originalFilename: cit.original_filename,
                    court: cit.court,
                    year: cit.year,
                    physicalPageNumbers: cit.physical_page_numbers,
                    supportingExcerpt: cit.supporting_excerpt,
                    citationId: cit.citation_id,
                  })
                }
                className="inline-flex shrink-0 items-center gap-1 rounded-md border border-brand-border bg-white px-2 py-1 text-[11px] font-semibold text-brand transition hover:bg-brand-soft focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
              >
                <PdfFileIcon className="h-3.5 w-3.5" aria-hidden="true" />
                <span>View in PDF</span>
              </button>
            </div>

            <blockquote className="mt-1.5 whitespace-pre-wrap break-words border-l-2 border-brand/40 pl-2.5 text-[11px] leading-relaxed text-ink-secondary">
              “{cit.supporting_excerpt}”
            </blockquote>
          </div>
        );
      })}
    </div>
  );
}

interface JudgmentSelectorProps {
  id: string;
  label: string;
  badgeText: 'A' | 'B';
  selectedId: string;
  disabledDocumentId: string;
  items: DocumentCatalogItem[];
  totalCount: number;
  hasMore: boolean;
  loading: boolean;
  loadingMore: boolean;
  isBusy: boolean;
  onSelect: (documentId: string) => void;
  onLoadMore: () => void;
  onSearchCatalog: (searchTerm: string) => void;
}

function JudgmentSelector({
  id,
  label,
  badgeText,
  selectedId,
  disabledDocumentId,
  items,
  totalCount,
  hasMore,
  loading,
  loadingMore,
  isBusy,
  onSelect,
  onLoadMore,
  onSearchCatalog,
}: JudgmentSelectorProps) {
  const [open, setOpen] = useState(false);
  const [searchInput, setSearchInput] = useState('');
  const containerRef = useRef<HTMLDivElement | null>(null);

  const selectedItem = useMemo(
    () => items.find((item) => item.document_id === selectedId) ?? null,
    [items, selectedId],
  );

  useEffect(() => {
    if (!open) return;
    const handlePointer = (event: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const handleKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handlePointer);
    document.addEventListener('keydown', handleKey);
    return () => {
      document.removeEventListener('mousedown', handlePointer);
      document.removeEventListener('keydown', handleKey);
    };
  }, [open]);

  const localFiltered = useMemo(() => {
    const q = searchInput.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (doc) =>
        doc.original_filename.toLowerCase().includes(q) ||
        (doc.case_title ?? '').toLowerCase().includes(q) ||
        (doc.case_number ?? '').toLowerCase().includes(q) ||
        (doc.court_name ?? '').toLowerCase().includes(q) ||
        String(doc.year ?? '').includes(q),
    );
  }, [items, searchInput]);

  useEffect(() => {
    if (!open || !hasMore) return;
    const timer = window.setTimeout(() => {
      onSearchCatalog(searchInput);
    }, 250);
    return () => window.clearTimeout(timer);
  }, [searchInput, open, hasMore, onSearchCatalog]);

  const badgeStyles =
    badgeText === 'A'
      ? 'bg-brand text-white'
      : 'bg-slate-700 text-white';

  return (
    <div ref={containerRef} className="relative min-w-0">
      <div className="mb-1.5 flex items-center justify-between gap-2">
        <label htmlFor={id} className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink-secondary">
          <span className={`inline-flex h-5 w-5 items-center justify-center rounded text-[11px] font-bold ${badgeStyles}`}>
            {badgeText}
          </span>
          <span>{label}</span>
        </label>
        {selectedItem && !isBusy && (
          <button
            type="button"
            onClick={() => onSelect('')}
            className="text-[11px] font-medium text-ink-muted transition hover:text-ink-primary"
          >
            Clear
          </button>
        )}
      </div>

      <button
        id={id}
        type="button"
        disabled={isBusy || loading}
        aria-expanded={open}
        aria-haspopup="listbox"
        onClick={() => setOpen((prev) => !prev)}
        className={`flex w-full items-start justify-between gap-2 rounded-lg border px-3.5 py-2.5 text-left transition focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40 disabled:cursor-not-allowed disabled:opacity-60 ${
          selectedItem
            ? 'border-brand-border bg-white text-ink-primary shadow-sm'
            : 'border-slate-300 bg-subtle text-ink-secondary hover:border-slate-400 hover:bg-white'
        }`}
      >
        <div className="min-w-0 flex-1">
          {loading && !selectedItem ? (
            <span className="text-xs text-ink-muted">Loading documents catalog...</span>
          ) : selectedItem ? (
            <>
              <p className="truncate text-sm font-semibold text-ink-primary">
                {selectedItem.case_title || selectedItem.original_filename}
              </p>
              <p className="mt-0.5 truncate text-[11px] text-ink-secondary">
                {selectedItem.case_title ? `${selectedItem.original_filename} · ` : ''}
                {selectedItem.court_name ?? 'Court unknown'}
                {selectedItem.year ? ` · ${selectedItem.year}` : ''}
                {selectedItem.case_number ? ` · ${selectedItem.case_number}` : ''}
              </p>
              <div className="mt-1.5 flex flex-wrap items-center gap-1.5">
                <span className="rounded border border-borderline bg-subtle px-1.5 py-0.5 text-[10px] font-medium text-ink-secondary">
                  {formatDocumentTypeLabel(selectedItem.document_type)}
                </span>
                <span className="rounded border border-borderline bg-subtle px-1.5 py-0.5 text-[10px] font-medium text-ink-secondary tabular-nums-data">
                  {selectedItem.page_count ?? '?'} pages · {selectedItem.passage_count} passages
                </span>
                {selectedItem.needs_ocr && (
                  <span className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-900">
                    Needs OCR
                  </span>
                )}
              </div>
            </>
          ) : (
            <span className="text-xs">Select {label} from corpus ({totalCount} available)...</span>
          )}
        </div>
        <ChevronDownIcon
          className={`mt-1 h-4 w-4 shrink-0 text-ink-muted transition-transform ${open ? 'rotate-180' : ''}`}
          aria-hidden="true"
        />
      </button>

      {open && (
        <div className="absolute left-0 right-0 z-30 mt-1.5 overflow-hidden rounded-xl border border-borderline bg-white shadow-lg">
          <div className="border-b border-borderline bg-subtle p-2.5">
            <div className="relative">
              <SearchIcon
                className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-ink-muted"
                aria-hidden="true"
              />
              <input
                type="text"
                autoFocus
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                aria-label={`Search ${label}`}
                placeholder="Search by title, filename, case number, court, or year..."
                className="w-full rounded-lg border border-slate-300 bg-white py-1.5 pl-8 pr-7 text-xs text-ink-primary placeholder:text-slate-400 focus:border-brand focus:outline-none focus:ring-2 focus:ring-brand/20"
              />
              {searchInput && (
                <button
                  type="button"
                  onClick={() => setSearchInput('')}
                  aria-label="Clear filter text"
                  className="absolute right-2 top-2 text-ink-muted hover:text-ink-primary"
                >
                  <CloseIcon className="h-3.5 w-3.5" aria-hidden="true" />
                </button>
              )}
            </div>
          </div>

          <ul role="listbox" aria-label={label} className="max-h-72 divide-y divide-borderline overflow-y-auto">
            {localFiltered.length === 0 ? (
              <li className="px-3.5 py-6 text-center text-xs text-ink-muted">
                No ingested judgments match “{searchInput}”.
              </li>
            ) : (
              localFiltered.map((doc) => {
                const isSelected = doc.document_id === selectedId;
                const isSameAsOther = doc.document_id === disabledDocumentId;

                return (
                  <li key={doc.document_id}>
                    <button
                      type="button"
                      role="option"
                      aria-selected={isSelected}
                      disabled={isSameAsOther}
                      onClick={() => {
                        onSelect(doc.document_id);
                        setOpen(false);
                      }}
                      className={`w-full px-3.5 py-2.5 text-left transition focus:outline-none ${
                        isSameAsOther
                          ? 'cursor-not-allowed bg-subtle/80 opacity-55'
                          : isSelected
                            ? 'bg-brand-soft/70'
                            : 'hover:bg-subtle'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-2">
                        <p className="min-w-0 flex-1 truncate text-xs font-semibold text-ink-primary">
                          {doc.case_title || doc.original_filename}
                        </p>
                        {isSameAsOther && (
                          <span className="shrink-0 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] font-semibold text-ink-secondary">
                            Selected in {badgeText === 'A' ? 'B' : 'A'}
                          </span>
                        )}
                      </div>
                      <p className="mt-0.5 truncate text-[11px] text-ink-secondary">
                        {doc.case_title ? `${doc.original_filename} · ` : ''}
                        {doc.court_name ?? 'Court unknown'}
                        {doc.year ? ` · ${doc.year}` : ''}
                        {doc.case_number ? ` · ${doc.case_number}` : ''}
                      </p>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[10px] text-ink-muted">
                        <span>{formatDocumentTypeLabel(doc.document_type)}</span>
                        <span>·</span>
                        <span className="tabular-nums-data">
                          {doc.page_count ?? '?'}p / {doc.passage_count} passages
                        </span>
                        {doc.needs_ocr && (
                          <>
                            <span>·</span>
                            <span className="font-semibold text-amber-800">Needs OCR</span>
                          </>
                        )}
                      </div>
                    </button>
                  </li>
                );
              })
            )}
          </ul>

          {hasMore && (
            <div className="border-t border-borderline bg-subtle p-2 text-center">
              <button
                type="button"
                disabled={loadingMore}
                onClick={onLoadMore}
                className="text-xs font-semibold text-brand hover:underline disabled:opacity-50"
              >
                {loadingMore ? 'Loading more judgments...' : `Load more (${items.length} of ${totalCount})`}
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function findFirstCitationForSide(
  res: CompareDocumentsResponse,
  side: 'A' | 'B',
): VerifiedCitation | null {
  const key = side === 'A' ? 'judgment_a' : 'judgment_b';
  const simKey = side === 'A' ? 'citations_a' : 'citations_b';
  const sideGroups: VerifiedCitation[][] = [
    res.case_details[key].citations,
    res.material_facts[key].citations,
    res.legal_issues[key].citations,
    res.parties_arguments[key].citations,
    res.court_reasoning[key].citations,
    res.decision_and_outcome[key].citations,
    res.statutes_and_sections[key].citations,
    ...res.similarities.map((s) => s[simKey]),
    ...res.differences.map((d) => d[simKey]),
    res.overall_comparison.citations.filter((c) => c.citation_id.startsWith(side)),
  ];
  for (const list of sideGroups) {
    if (list.length > 0) return list[0];
  }
  return null;
}

function DocumentSummaryCard({
  summary,
  side,
  onOpenPdf,
}: {
  summary: ComparisonDocumentSummary;
  side: 'Judgment A' | 'Judgment B';
  onOpenPdf: () => void;
}) {
  const accent =
    side === 'Judgment A' ? 'border-t-brand' : 'border-t-slate-700';

  return (
    <div className={`rounded-xl border border-borderline border-t-4 ${accent} bg-white p-4 shadow-card`}>
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-bold uppercase tracking-wider text-ink-muted">
              {side}
            </span>
            <CoverageBadge mode={summary.coverage_mode} />
          </div>
          <h3 className="mt-1 break-words font-serif text-base font-bold text-ink-primary">
            {summary.case_title || summary.original_filename}
          </h3>
          {summary.case_title && (
            <p className="mt-0.5 break-all font-mono text-[11px] text-ink-muted">
              {summary.original_filename}
            </p>
          )}
        </div>

        <button
          type="button"
          onClick={onOpenPdf}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-borderline bg-subtle px-2.5 py-1.5 text-xs font-medium text-ink-primary transition hover:border-brand hover:bg-brand-soft hover:text-brand"
        >
          <PdfFileIcon className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Open PDF</span>
        </button>
      </div>

      <dl className="mt-3 grid grid-cols-2 gap-x-3 gap-y-1.5 border-t border-borderline pt-3 text-xs">
        <div>
          <dt className="text-[10px] font-semibold uppercase tracking-wider text-ink-muted">Court &amp; Year</dt>
          <dd className="text-ink-primary">
            {summary.court ?? 'Unknown'}
            {summary.year ? ` (${summary.year})` : ''}
          </dd>
        </div>
        <div>
          <dt className="text-[10px] font-semibold uppercase tracking-wider text-ink-muted">Case Reference</dt>
          <dd className="break-words text-ink-primary">
            {[summary.case_type, summary.case_number].filter(Boolean).join(' ') || 'Not specified'}
          </dd>
        </div>
        <div>
          <dt className="text-[10px] font-semibold uppercase tracking-wider text-ink-muted">Classification</dt>
          <dd className="text-ink-secondary">
            {formatDocumentTypeLabel(summary.document_type)} ·{' '}
            {formatCommercialStatusLabel(summary.commercial_status)}
          </dd>
        </div>
        <div>
          <dt className="text-[10px] font-semibold uppercase tracking-wider text-ink-muted">Passages Supplied</dt>
          <dd className="tabular-nums-data text-ink-primary">
            {summary.passages_supplied} / {summary.total_passages}
            {summary.page_count ? ` (${summary.page_count}p PDF)` : ''}
          </dd>
        </div>
        {summary.judges.length > 0 && (
          <div className="col-span-2">
            <dt className="text-[10px] font-semibold uppercase tracking-wider text-ink-muted">Coram / Bench</dt>
            <dd className="text-ink-secondary">{summary.judges.join(', ')}</dd>
          </div>
        )}
        {summary.disposal_nature && (
          <div className="col-span-2">
            <dt className="text-[10px] font-semibold uppercase tracking-wider text-ink-muted">Recorded Disposal</dt>
            <dd className="text-ink-secondary">{summary.disposal_nature}</dd>
          </div>
        )}
      </dl>
    </div>
  );
}

function PairedTextSectionCard({
  index,
  title,
  section,
  onOpenPdf,
}: {
  index: number;
  title: string;
  section: CompareDocumentsResponse['material_facts'];
  onOpenPdf: (target: PdfViewerTarget) => void;
}) {
  return (
    <section className="rounded-xl border border-borderline bg-white p-5 shadow-card">
      <h3 className="border-b border-borderline pb-3 font-serif text-base font-bold text-ink-primary">
        {index}. {title}
      </h3>
      <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
        {(['judgment_a', 'judgment_b'] as const).map((sideKey) => {
          const block = section[sideKey];
          const label = sideKey === 'judgment_a' ? 'Judgment A' : 'Judgment B';
          const sideChar = sideKey === 'judgment_a' ? 'A' : 'B';

          return (
            <div key={sideKey} className="min-w-0 rounded-lg border border-borderline bg-white p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-ink-secondary">
                  {label}
                </span>
                <StatusBadge status={block.status} />
              </div>

              {block.status === 'grounded' && block.statement.trim() ? (
                <p className="mt-2.5 whitespace-pre-wrap text-sm leading-relaxed text-ink-primary">
                  {block.statement}
                </p>
              ) : (
                <p className="mt-2.5 text-xs italic text-ink-muted">
                  Not established in the supplied passages for {label}.
                </p>
              )}

              <CitationChipList
                citations={block.citations}
                sideLabel={sideChar}
                onOpenPdf={onOpenPdf}
              />
            </div>
          );
        })}
      </div>
    </section>
  );
}

function PairedPointsSectionCard({
  index,
  title,
  note,
  section,
  onOpenPdf,
}: {
  index: number;
  title: string;
  note?: string;
  section: CompareDocumentsResponse['legal_issues'];
  onOpenPdf: (target: PdfViewerTarget) => void;
}) {
  return (
    <section className="rounded-xl border border-borderline bg-white p-5 shadow-card">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderline pb-3">
        <h3 className="font-serif text-base font-bold text-ink-primary">
          {index}. {title}
        </h3>
        {note && <span className="text-[11px] text-ink-muted">{note}</span>}
      </div>
      <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
        {(['judgment_a', 'judgment_b'] as const).map((sideKey) => {
          const block = section[sideKey];
          const label = sideKey === 'judgment_a' ? 'Judgment A' : 'Judgment B';
          const sideChar = sideKey === 'judgment_a' ? 'A' : 'B';

          return (
            <div key={sideKey} className="min-w-0 rounded-lg border border-borderline bg-white p-3.5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-bold uppercase tracking-wider text-ink-secondary">
                  {label}
                </span>
                <StatusBadge status={block.status} />
              </div>

              {block.status === 'grounded' && block.points.length > 0 ? (
                <ul className="mt-2.5 list-disc space-y-1.5 pl-4 text-sm leading-relaxed text-ink-primary">
                  {block.points.map((point, idx) => (
                    <li key={idx}>{point}</li>
                  ))}
                </ul>
              ) : (
                <p className="mt-2.5 text-xs italic text-ink-muted">
                  Not stated in the supplied passages for {label}.
                </p>
              )}

              <CitationChipList
                citations={block.citations}
                sideLabel={sideChar}
                onOpenPdf={onOpenPdf}
              />
            </div>
          );
        })}
      </div>
    </section>
  );
}

export function CompareWorkspace({ onOpenPdf, refreshSignal }: CompareWorkspaceProps) {
  const [catalogItems, setCatalogItems] = useState<DocumentCatalogItem[]>([]);
  const [catalogTotal, setCatalogTotal] = useState<number>(0);
  const [isLoadingCatalog, setIsLoadingCatalog] = useState<boolean>(true);
  const [isLoadingMore, setIsLoadingMore] = useState<boolean>(false);
  const [catalogError, setCatalogError] = useState<string | null>(null);

  const [docAId, setDocAId] = useState<string>('');
  const [docBId, setDocBId] = useState<string>('');
  const [focus, setFocus] = useState<string>('');

  const [isComparing, setIsComparing] = useState<boolean>(false);
  const [compareError, setCompareError] = useState<string | null>(null);
  const [result, setResult] = useState<CompareDocumentsResponse | null>(null);

  const loadInitialCatalog = useCallback(async () => {
    setIsLoadingCatalog(true);
    setCatalogError(null);
    try {
      const data = await fetchDocumentsCatalog({ limit: CATALOG_PAGE_SIZE, offset: 0 });
      setCatalogItems(data.documents);
      setCatalogTotal(data.total);
    } catch (err) {
      setCatalogError(formatError(err));
    } finally {
      setIsLoadingCatalog(false);
    }
  }, []);

  useEffect(() => {
    void loadInitialCatalog();
  }, [loadInitialCatalog, refreshSignal]);

  const handleLoadMore = useCallback(async () => {
    if (isLoadingMore) return;
    setIsLoadingMore(true);
    try {
      const data = await fetchDocumentsCatalog({
        limit: CATALOG_PAGE_SIZE,
        offset: catalogItems.length,
      });
      setCatalogItems((prev) => {
        const existing = new Set(prev.map((d) => d.document_id));
        return [...prev, ...data.documents.filter((d) => !existing.has(d.document_id))];
      });
      setCatalogTotal(data.total);
    } catch (err) {
      setCatalogError(formatError(err));
    } finally {
      setIsLoadingMore(false);
    }
  }, [catalogItems.length, isLoadingMore]);

  const handleCatalogSearch = useCallback(async (searchTerm: string) => {
    const trimmed = searchTerm.trim();
    if (!trimmed) return;
    try {
      const data = await fetchDocumentsCatalog({
        limit: CATALOG_PAGE_SIZE,
        offset: 0,
        search: trimmed,
      });
      setCatalogItems((prev) => {
        const existing = new Set(prev.map((d) => d.document_id));
        const newOnes = data.documents.filter((d) => !existing.has(d.document_id));
        return newOnes.length > 0 ? [...prev, ...newOnes] : prev;
      });
    } catch {
      // Keep client-side filtering responsive even if search request fails silently
    }
  }, []);

  const handleSwapSides = () => {
    setDocAId(docBId);
    setDocBId(docAId);
    setCompareError(null);
  };

  const handleSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    if (!docAId || !docBId || isComparing) return;
    if (docAId === docBId) {
      setCompareError('Select two different judgments for comparison.');
      return;
    }

    setIsComparing(true);
    setCompareError(null);
    setResult(null);

    try {
      const response = await compareJudgments({
        document_a_id: docAId,
        document_b_id: docBId,
        focus: focus.trim() || undefined,
      });
      setResult(response);
    } catch (err) {
      setCompareError(formatError(err));
    } finally {
      setIsComparing(false);
    }
  };

  const selectedDocA = catalogItems.find((d) => d.document_id === docAId) ?? null;
  const selectedDocB = catalogItems.find((d) => d.document_id === docBId) ?? null;
  const canCompare = Boolean(docAId && docBId && docAId !== docBId && !isComparing);

  return (
    <div className="space-y-5">
      <section
        aria-label="Select two judgments to compare"
        className="rounded-xl border border-borderline bg-white p-5 shadow-card sm:p-6"
      >
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-borderline pb-4">
          <div>
            <div className="flex items-center gap-2">
              <CompareColumnsIcon className="h-5 w-5 text-brand" aria-hidden="true" />
              <h2 className="font-serif text-lg font-bold text-ink-primary">
                Compare Two Judgments
              </h2>
              <InfoTooltip
                label="Compare feature scope"
                content="Loads passages strictly from the two chosen PostgreSQL documents (zero cross-corpus retrieval) and verifies every citation character-for-character."
              />
            </div>
            <p className="mt-0.5 text-xs leading-relaxed text-ink-secondary sm:text-sm">
              Select two judgments from the PostgreSQL corpus for a side-by-side, citation-verified legal comparison.
            </p>
          </div>

          <div className="flex items-center gap-2">
            {(docAId || docBId) && !isComparing && (
              <button
                type="button"
                onClick={handleSwapSides}
                className="inline-flex items-center gap-1.5 rounded-lg border border-borderline bg-subtle px-2.5 py-1.5 text-xs font-medium text-ink-secondary transition hover:bg-white hover:text-ink-primary"
              >
                <SwapHorizontalIcon className="h-3.5 w-3.5" aria-hidden="true" />
                <span>Swap A / B</span>
              </button>
            )}
          </div>
        </div>

        {catalogError && (
          <div
            role="alert"
            className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-xs text-rose-900"
          >
            <span>Unable to load document catalog: {catalogError}</span>
            <button
              type="button"
              onClick={() => void loadInitialCatalog()}
              className="inline-flex items-center gap-1 rounded border border-rose-300 bg-white px-2.5 py-1 font-semibold text-rose-900 hover:bg-rose-100"
            >
              <RefreshIcon className="h-3 w-3" aria-hidden="true" />
              <span>Retry</span>
            </button>
          </div>
        )}

        <form onSubmit={handleSubmit} className="mt-4 space-y-4">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <JudgmentSelector
              id="compare-doc-a"
              label="Judgment A"
              badgeText="A"
              selectedId={docAId}
              disabledDocumentId={docBId}
              items={catalogItems}
              totalCount={catalogTotal}
              hasMore={catalogItems.length < catalogTotal}
              loading={isLoadingCatalog}
              loadingMore={isLoadingMore}
              isBusy={isComparing}
              onSelect={(id) => {
                setDocAId(id);
                setCompareError(null);
              }}
              onLoadMore={() => void handleLoadMore()}
              onSearchCatalog={handleCatalogSearch}
            />

            <JudgmentSelector
              id="compare-doc-b"
              label="Judgment B"
              badgeText="B"
              selectedId={docBId}
              disabledDocumentId={docAId}
              items={catalogItems}
              totalCount={catalogTotal}
              hasMore={catalogItems.length < catalogTotal}
              loading={isLoadingCatalog}
              loadingMore={isLoadingMore}
              isBusy={isComparing}
              onSelect={(id) => {
                setDocBId(id);
                setCompareError(null);
              }}
              onLoadMore={() => void handleLoadMore()}
              onSearchCatalog={handleCatalogSearch}
            />
          </div>

          {(selectedDocA?.needs_ocr ||
            selectedDocB?.needs_ocr ||
            (selectedDocA && selectedDocA.passage_count <= 1) ||
            (selectedDocB && selectedDocB.passage_count <= 1)) && (
            <div className="rounded-lg border border-amber-200 bg-amber-50/80 px-3.5 py-2.5 text-xs text-amber-950">
              {selectedDocA?.needs_ocr || selectedDocB?.needs_ocr
                ? 'One or more selected documents require OCR and lack extractable text. Comparing them will return an insufficient-evidence abstention without calling the LLM.'
                : 'Note: One or more selected documents contain only a single passage (brief or procedural order). Extracted facts, arguments, or statutory reasoning may be marked "Not stated".'}
            </div>
          )}

          <div className="grid grid-cols-1 gap-3 border-t border-borderline pt-4 md:grid-cols-12 md:items-end">
            <div className="md:col-span-8">
              <div className="flex items-center justify-between gap-2">
                <label
                  htmlFor="compare-focus"
                  className="text-xs font-semibold uppercase tracking-wider text-ink-secondary"
                >
                  Optional Comparison Focus
                </label>
                <span className="text-[11px] tabular-nums-data text-ink-muted">
                  {focus.length} / 300
                </span>
              </div>
              <input
                id="compare-focus"
                type="text"
                maxLength={300}
                disabled={isComparing}
                value={focus}
                onChange={(e) => setFocus(e.target.value)}
                placeholder="e.g., Arbitral award challenge under Section 34 or limitation condonation"
                className="mt-1.5 w-full rounded-lg border border-slate-300 bg-subtle px-3.5 py-2 text-xs text-ink-primary placeholder:text-slate-400 transition focus:border-brand focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand/20 disabled:opacity-60"
              />
            </div>

            <div className="md:col-span-4 md:flex md:justify-end">
              <button
                type="submit"
                disabled={!canCompare}
                className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-brand px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-brand-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-brand focus-visible:ring-offset-2 disabled:cursor-not-allowed disabled:opacity-50 md:w-auto"
              >
                <CompareColumnsIcon className="h-4 w-4" aria-hidden="true" />
                <span>
                  {isComparing ? 'Comparing & Verifying...' : 'Compare Judgments'}
                </span>
              </button>
            </div>
          </div>
        </form>
      </section>

      {compareError && (
        <section
          role="alert"
          className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-900 shadow-card"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangleIcon className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
            <div>
              <h3 className="font-semibold">Comparison Request Failed</h3>
              <p className="mt-1 text-xs leading-relaxed text-rose-800">{compareError}</p>
            </div>
          </div>
        </section>
      )}

      {isComparing && (
        <section
          aria-live="polite"
          className="rounded-xl border border-borderline bg-white p-8 text-center shadow-card"
        >
          <div className="mx-auto h-7 w-7 animate-spin rounded-full border-2 border-brand border-t-transparent" />
          <p className="mt-3 font-serif text-base font-semibold text-ink-primary">
            Comparing Selected Judgments...
          </p>
          <p className="mt-1 text-xs text-ink-secondary">
            Selecting document-scoped passages within Groq TPM limits and verifying every citation against PostgreSQL.
          </p>
        </section>
      )}

      {!isComparing && !result && !compareError && (
        <section className="rounded-xl border border-dashed border-slate-300 bg-white/70 p-8 text-center">
          <CompareColumnsIcon className="mx-auto h-7 w-7 text-ink-muted" aria-hidden="true" />
          <h3 className="mt-2 font-serif text-base font-semibold text-ink-primary">
            Select Judgment A and Judgment B to Begin
          </h3>
          <p className="mx-auto mt-1 max-w-xl text-xs leading-relaxed text-ink-secondary">
            Choose any two ingested judgments above to compare their facts, legal issues, party arguments, reasoning, outcome, statutes, similarities, and differences with clickable physical PDF citations.
          </p>
        </section>
      )}

      {!isComparing && result && (
        <div className="space-y-5">
          {/* Status, Confidence & Model Banner */}
          <section
            aria-label="Comparison verification summary"
            className={`rounded-xl border p-4 shadow-card ${
              result.abstained
                ? 'border-amber-300 bg-amber-50/90 text-amber-950'
                : 'border-borderline bg-white text-ink-primary'
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2">
                {result.abstained ? (
                  <>
                    <AlertTriangleIcon className="h-5 w-5 text-amber-700" aria-hidden="true" />
                    <span className="font-serif text-base font-bold">
                      Abstained — Insufficient Grounded Comparative Evidence
                    </span>
                  </>
                ) : (
                  <>
                    <ShieldCheckIcon className="h-5 w-5 text-emerald-700" aria-hidden="true" />
                    <span className="font-serif text-base font-bold">
                      Evidence-Grounded Comparison
                    </span>
                  </>
                )}

                <span className="rounded-full border border-borderline bg-subtle px-2.5 py-0.5 text-[11px] font-semibold uppercase tracking-wider text-ink-secondary">
                  Confidence: {result.confidence}
                </span>

                {result.focus && (
                  <span className="rounded-full border border-brand-border bg-brand-soft px-2.5 py-0.5 text-[11px] font-medium text-brand">
                    Focus: {result.focus}
                  </span>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2 text-[11px] text-ink-muted tabular-nums-data">
                <span>Model: {result.model_name}</span>
                <span>·</span>
                <span>{result.latency_ms} ms</span>
                <span>·</span>
                <span>Legal research assistance only</span>
              </div>
            </div>

            {result.limitations.length > 0 && (
              <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50/70 p-3 text-xs text-amber-950">
                <p className="font-semibold uppercase tracking-wider text-[10px] text-amber-900">
                  Limitations &amp; Corpus Disclosures
                </p>
                <ul className="mt-1.5 list-disc space-y-1 pl-4 leading-relaxed">
                  {result.limitations.map((lim, idx) => (
                    <li key={idx}>{lim}</li>
                  ))}
                </ul>
              </div>
            )}
          </section>

          {/* Authoritative PostgreSQL Document Summaries Side-by-Side */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <DocumentSummaryCard
              summary={result.document_a}
              side="Judgment A"
              onOpenPdf={() => {
                const firstCit = findFirstCitationForSide(result, 'A');
                onOpenPdf({
                  documentId: result.document_a.document_id,
                  passageId: firstCit?.passage_id,
                  originalFilename: result.document_a.original_filename,
                  court: result.document_a.court,
                  year: result.document_a.year,
                  physicalPageNumbers: firstCit?.physical_page_numbers ?? [1],
                  supportingExcerpt: firstCit?.supporting_excerpt,
                  citationId: firstCit?.citation_id,
                });
              }}
            />
            <DocumentSummaryCard
              summary={result.document_b}
              side="Judgment B"
              onOpenPdf={() => {
                const firstCit = findFirstCitationForSide(result, 'B');
                onOpenPdf({
                  documentId: result.document_b.document_id,
                  passageId: firstCit?.passage_id,
                  originalFilename: result.document_b.original_filename,
                  court: result.document_b.court,
                  year: result.document_b.year,
                  physicalPageNumbers: firstCit?.physical_page_numbers ?? [1],
                  supportingExcerpt: firstCit?.supporting_excerpt,
                  citationId: firstCit?.citation_id,
                });
              }}
            />
          </div>

          {/* 1. Case Details */}
          <section className="rounded-xl border border-borderline bg-white p-5 shadow-card">
            <h3 className="border-b border-borderline pb-3 font-serif text-base font-bold text-ink-primary">
              1. Case Details
            </h3>
            <p className="mt-3 whitespace-pre-wrap rounded-lg border border-borderline bg-subtle p-3 text-xs leading-relaxed text-ink-secondary">
              {result.case_details.summary}
            </p>
            <div className="mt-4 grid grid-cols-1 gap-4 md:grid-cols-2">
              {(['judgment_a', 'judgment_b'] as const).map((sideKey) => {
                const block = result.case_details[sideKey];
                const label = sideKey === 'judgment_a' ? 'Judgment A' : 'Judgment B';
                const sideChar = sideKey === 'judgment_a' ? 'A' : 'B';

                return (
                  <div key={sideKey} className="min-w-0 rounded-lg border border-borderline p-3.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-bold uppercase tracking-wider text-ink-secondary">
                        {label} (Extracted Text Details)
                      </span>
                      <StatusBadge status={block.status} />
                    </div>
                    {block.status === 'grounded' ? (
                      <div className="mt-2.5 space-y-2 text-sm text-ink-primary">
                        {block.parties && (
                          <p>
                            <span className="font-semibold">Parties: </span>
                            {block.parties}
                          </p>
                        )}
                        {block.procedural_posture && (
                          <p>
                            <span className="font-semibold">Posture: </span>
                            {block.procedural_posture}
                          </p>
                        )}
                      </div>
                    ) : (
                      <p className="mt-2.5 text-xs italic text-ink-muted">
                        Party details or procedural posture not established from supplied passages.
                      </p>
                    )}
                    <CitationChipList
                      citations={block.citations}
                      sideLabel={sideChar}
                      onOpenPdf={onOpenPdf}
                    />
                  </div>
                );
              })}
            </div>
          </section>

          {/* 2–7 Side-by-Side Legal Aspects */}
          <PairedTextSectionCard
            index={2}
            title="Material Facts"
            section={result.material_facts}
            onOpenPdf={onOpenPdf}
          />
          <PairedPointsSectionCard
            index={3}
            title="Legal Issues"
            section={result.legal_issues}
            onOpenPdf={onOpenPdf}
          />
          <PairedTextSectionCard
            index={4}
            title="Parties' Arguments"
            section={result.parties_arguments}
            onOpenPdf={onOpenPdf}
          />
          <PairedTextSectionCard
            index={5}
            title="Court Reasoning"
            section={result.court_reasoning}
            onOpenPdf={onOpenPdf}
          />
          <PairedTextSectionCard
            index={6}
            title="Decision and Outcome"
            section={result.decision_and_outcome}
            onOpenPdf={onOpenPdf}
          />
          <PairedPointsSectionCard
            index={7}
            title="Statutes and Sections"
            note="Reflects provisions explicitly cited in supplied passages"
            section={result.statutes_and_sections}
            onOpenPdf={onOpenPdf}
          />

          {/* 8. Similarities */}
          <section className="rounded-xl border border-borderline bg-white p-5 shadow-card">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderline pb-3">
              <h3 className="font-serif text-base font-bold text-ink-primary">
                8. Similarities
              </h3>
              <span className="text-[11px] font-medium text-ink-muted">
                Verified with supporting evidence from both Judgment A and Judgment B
              </span>
            </div>

            {result.similarities.length === 0 ? (
              <p className="mt-3 text-xs italic text-ink-muted">
                No similarities supported by verified citations from both judgments were established.
              </p>
            ) : (
              <div className="mt-4 space-y-4">
                {result.similarities.map((item, idx) => (
                  <div key={idx} className="rounded-lg border border-borderline p-4">
                    <p className="text-sm font-medium leading-relaxed text-ink-primary">
                      {item.point}
                    </p>
                    <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
                      <div>
                        <span className="text-[10px] font-bold uppercase tracking-wider text-brand">
                          Judgment A Evidence
                        </span>
                        <CitationChipList
                          citations={item.citations_a}
                          sideLabel="A"
                          onOpenPdf={onOpenPdf}
                        />
                      </div>
                      <div>
                        <span className="text-[10px] font-bold uppercase tracking-wider text-ink-secondary">
                          Judgment B Evidence
                        </span>
                        <CitationChipList
                          citations={item.citations_b}
                          sideLabel="B"
                          onOpenPdf={onOpenPdf}
                        />
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* 9. Differences */}
          <section className="rounded-xl border border-borderline bg-white p-5 shadow-card">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderline pb-3">
              <h3 className="font-serif text-base font-bold text-ink-primary">
                9. Differences
              </h3>
              <span className="text-[11px] font-medium text-ink-muted">
                Each point cites the specific judgment(s) supporting it
              </span>
            </div>

            {result.differences.length === 0 ? (
              <p className="mt-3 text-xs italic text-ink-muted">
                No verified comparative differences were established from the supplied passages.
              </p>
            ) : (
              <div className="mt-4 space-y-4">
                {result.differences.map((item, idx) => (
                  <div key={idx} className="rounded-lg border border-borderline p-4">
                    <span className="inline-block rounded bg-subtle px-2 py-0.5 text-[11px] font-semibold text-ink-secondary">
                      {item.dimension}
                    </span>
                    <p className="mt-2 text-sm font-medium leading-relaxed text-ink-primary">
                      {item.point}
                    </p>
                    <div className="mt-3 grid grid-cols-1 gap-3 md:grid-cols-2">
                      <div>
                        <span className="text-[10px] font-bold uppercase tracking-wider text-brand">
                          Judgment A Evidence
                        </span>
                        {item.citations_a.length > 0 ? (
                          <CitationChipList
                            citations={item.citations_a}
                            sideLabel="A"
                            onOpenPdf={onOpenPdf}
                          />
                        ) : (
                          <p className="mt-2 text-xs italic text-ink-muted">
                            No affirmative statement cited in Judgment A.
                          </p>
                        )}
                      </div>
                      <div>
                        <span className="text-[10px] font-bold uppercase tracking-wider text-ink-secondary">
                          Judgment B Evidence
                        </span>
                        {item.citations_b.length > 0 ? (
                          <CitationChipList
                            citations={item.citations_b}
                            sideLabel="B"
                            onOpenPdf={onOpenPdf}
                          />
                        ) : (
                          <p className="mt-2 text-xs italic text-ink-muted">
                            No affirmative statement cited in Judgment B.
                          </p>
                        )}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </section>

          {/* 10. Overall Comparison */}
          <section className="rounded-xl border border-borderline bg-white p-5 shadow-card">
            <h3 className="border-b border-borderline pb-3 font-serif text-base font-bold text-ink-primary">
              10. Overall Comparison
            </h3>
            <p className="mt-3 whitespace-pre-wrap text-sm leading-relaxed text-ink-primary">
              {result.overall_comparison.summary}
            </p>
            <CitationChipList
              citations={result.overall_comparison.citations}
              onOpenPdf={onOpenPdf}
            />
          </section>
        </div>
      )}
    </div>
  );
}
