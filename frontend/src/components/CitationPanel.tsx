import { useState } from 'react';
import type { PdfViewerTarget, VerifiedCitation } from '../types/api';
import { ArrowRightIcon, CopyIcon, PdfFileIcon, ShieldCheckIcon } from './Icons';
import { InfoTooltip } from './Tooltip';

interface CitationPanelProps {
  citations: VerifiedCitation[];
  hasQaResult: boolean;
  abstained: boolean;
  selectedPassageId: number | null;
  onSelectPassage: (passageId: number) => void;
  onOpenPdf: (target: PdfViewerTarget) => void;
}

function CitationCard({
  cite,
  index,
  isSelected,
  onSelectPassage,
  onOpenPdf,
}: {
  cite: VerifiedCitation;
  index: number;
  isSelected: boolean;
  onSelectPassage: (passageId: number) => void;
  onOpenPdf: (target: PdfViewerTarget) => void;
}) {
  const [copied, setCopied] = useState(false);
  const pagesText = cite.physical_page_numbers.join(', ');

  const handleCopyExcerpt = async () => {
    try {
      await navigator.clipboard.writeText(cite.supporting_excerpt);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <article
      className={`rounded-xl border p-3.5 transition ${
        isSelected
          ? 'border-brand bg-brand-soft/45 ring-2 ring-brand/20 shadow-elevated'
          : 'border-borderline bg-white hover:border-slate-300'
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="inline-flex items-center gap-1 rounded-md bg-brand px-2 py-0.5 font-mono text-[11px] font-semibold text-white">
              <span>[{index + 1}]</span>
              <span className="text-[#FF9B51]">·</span>
              <span>{cite.citation_id}</span>
            </span>
            <h3 className="break-all font-mono text-xs font-semibold text-ink-primary">
              {cite.original_filename}
            </h3>
          </div>

          {(cite.court || cite.year !== null) && (
            <p className="mt-1 text-xs text-ink-secondary">
              {[cite.court, cite.year].filter(Boolean).join(' · ')}
            </p>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="rounded-md border border-brand-border bg-brand-soft px-2 py-0.5 text-[11px] font-semibold tabular-nums-data text-brand">
            Page{cite.physical_page_numbers.length > 1 ? 's' : ''} {pagesText}
          </span>
          <button
            type="button"
            onClick={() =>
              onOpenPdf({
                documentId: cite.document_id,
                passageId: cite.passage_id,
                originalFilename: cite.original_filename,
                court: cite.court,
                year: cite.year,
                physicalPageNumbers: cite.physical_page_numbers,
                supportingExcerpt: cite.supporting_excerpt,
                citationId: cite.citation_id,
              })
            }
            className="inline-flex items-center gap-1 rounded-md bg-brand px-2.5 py-1 text-[11px] font-semibold text-white transition hover:bg-brand-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40"
          >
            <PdfFileIcon className="h-3 w-3" aria-hidden="true" />
            <span>View in PDF</span>
          </button>
          <button
            type="button"
            onClick={() => onSelectPassage(cite.passage_id)}
            className={`inline-flex items-center gap-1 rounded-md border px-2 py-1 text-[11px] font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40 ${
              isSelected
                ? 'border-brand bg-brand text-white'
                : 'border-slate-300 bg-white text-ink-secondary hover:border-brand hover:text-brand'
            }`}
          >
            <span>Passage #{cite.passage_id}</span>
            <ArrowRightIcon className="h-3 w-3" aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="mt-2.5 border-l-2 border-brand pl-3">
        <div className="mb-1 flex items-center justify-between text-[11px] text-ink-muted">
          <span className="inline-flex items-center gap-1 font-medium text-emerald-800">
            <ShieldCheckIcon className="h-3 w-3" aria-hidden="true" />
            Verified excerpt
          </span>
          <button
            type="button"
            onClick={() => void handleCopyExcerpt()}
            className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-medium text-ink-secondary transition hover:bg-subtle hover:text-ink-primary"
          >
            <CopyIcon className="h-3 w-3" aria-hidden="true" />
            <span>{copied ? 'Copied' : 'Copy'}</span>
          </button>
        </div>
        <blockquote className="whitespace-pre-wrap [overflow-wrap:anywhere] text-xs leading-relaxed text-ink-primary">
          {cite.supporting_excerpt}
        </blockquote>
      </div>
    </article>
  );
}

export function CitationPanel({
  citations,
  hasQaResult,
  abstained,
  selectedPassageId,
  onSelectPassage,
  onOpenPdf,
}: CitationPanelProps) {
  return (
    <section
      aria-label="Verified legal citations"
      className="rounded-xl border border-borderline bg-white p-4 shadow-card sm:p-5"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-borderline pb-3">
        <div className="flex items-center gap-2">
          <ShieldCheckIcon className="h-4 w-4 text-brand" aria-hidden="true" />
          <h2 className="font-serif text-base font-bold text-ink-primary">
            Verified Citations
          </h2>
          <InfoTooltip
            label="Citation verification"
            content="Citations are verified against exact stored judgment text and physical PDF page numbers."
          />
        </div>

        {hasQaResult && (
          <span
            className={`rounded-full px-2.5 py-0.5 text-xs font-semibold tabular-nums-data ${
              citations.length > 0
                ? 'border border-emerald-200 bg-emerald-50 text-emerald-800'
                : 'border border-borderline bg-subtle text-ink-secondary'
            }`}
          >
            {citations.length} verified
          </span>
        )}
      </div>

      {!hasQaResult ? (
        <p className="mt-3 text-xs text-ink-secondary">
          Verified citations will appear here after running Search &amp; Answer.
        </p>
      ) : citations.length === 0 ? (
        <div
          role="status"
          className={`mt-4 rounded-lg border p-4 text-sm ${
            abstained
              ? 'border-amber-200 bg-amber-50/70 text-amber-950'
              : 'border-rose-200 bg-rose-50/80 text-rose-900'
          }`}
        >
          <p className="font-semibold">
            {abstained
              ? 'No Verified Citations Returned (Abstained)'
              : 'Citation Verification Returned Zero Matches'}
          </p>
          <p className="mt-1 text-xs leading-relaxed opacity-90">
            {abstained
              ? 'Because the model abstained or unverified citation claims were removed during deterministic validation, no primary-source citations are attached.'
              : 'No citations passed exact-substring and physical page-span checks for this response.'}
          </p>
        </div>
      ) : (
        <div className="mt-4 space-y-4">
          {citations.map((cite, idx) => (
            <CitationCard
              key={`${cite.citation_id}-${cite.passage_id}-${idx}`}
              cite={cite}
              index={idx}
              isSelected={selectedPassageId === cite.passage_id}
              onSelectPassage={onSelectPassage}
              onOpenPdf={onOpenPdf}
            />
          ))}
        </div>
      )}
    </section>
  );
}
