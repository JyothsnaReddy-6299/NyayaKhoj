import type { QAResponse } from '../types/api';
import { AlertTriangleIcon, ShieldCheckIcon, SparkDocumentIcon } from './Icons';
import { countActiveFilters } from './SearchFiltersBar';
import { InfoTooltip } from './Tooltip';

interface AnswerPanelProps {
  qaResult: QAResponse | null;
  qaError: string | null;
  isLoading: boolean;
}

const CONFIDENCE_STYLES: Record<QAResponse['confidence'], string> = {
  high: 'border-emerald-200 bg-emerald-50 text-emerald-800',
  medium: 'border-brand-border bg-brand-soft text-brand',
  low: 'border-amber-200 bg-amber-50 text-amber-900',
};

export function AnswerPanel({ qaResult, qaError, isLoading }: AnswerPanelProps) {
  if (isLoading) {
    return (
      <section
        aria-label="Generating grounded answer"
        className="rounded-xl border border-borderline bg-white p-5 shadow-card sm:p-6"
      >
        <div className="flex items-center gap-2 border-b border-borderline pb-3">
          <SparkDocumentIcon className="h-4 w-4 text-brand" aria-hidden="true" />
          <h2 className="font-serif text-lg font-bold text-ink-primary">
            AI Legal Answer Workspace
          </h2>
        </div>
        <div className="mt-4 space-y-3 animate-pulse">
          <div className="h-4 w-3/4 rounded bg-slate-200" />
          <div className="h-4 w-full rounded bg-slate-200" />
          <div className="h-4 w-5/6 rounded bg-slate-200" />
          <div className="h-20 w-full rounded-lg bg-slate-100" />
        </div>
        <p className="mt-4 text-xs text-ink-muted">
          Synthesizing answer from retrieved passages and running deterministic substring &amp; page
          verification against PostgreSQL...
        </p>
      </section>
    );
  }

  if (qaError) {
    return (
      <section
        role="alert"
        className="rounded-xl border border-rose-200 bg-rose-50/90 p-5 text-rose-900 shadow-card sm:p-6"
      >
        <div className="flex items-start gap-3">
          <AlertTriangleIcon className="mt-0.5 h-5 w-5 shrink-0 text-rose-700" aria-hidden="true" />
          <div>
            <h2 className="text-sm font-semibold text-rose-950">Grounded QA Request Failed</h2>
            <p className="mt-1 text-sm leading-relaxed text-rose-800">{qaError}</p>
            <p className="mt-2 text-xs text-rose-700">
              Your research query was preserved. If you hit a rate or token budget error (HTTP
              429/413), try lowering Retrieval Depth to Top 3 passages or waiting a moment before
              retrying.
            </p>
          </div>
        </div>
      </section>
    );
  }

  if (!qaResult) {
    return (
      <section className="rounded-xl border border-dashed border-slate-300 bg-white p-6 shadow-card">
        <div className="flex items-center gap-2">
          <SparkDocumentIcon className="h-4 w-4 text-brand" aria-hidden="true" />
          <h2 className="font-serif text-lg font-bold text-ink-primary">
            AI Legal Answer Workspace
          </h2>
        </div>
        <p className="mt-2.5 text-sm leading-relaxed text-ink-secondary">
          Click <strong className="font-semibold text-ink-primary">Search &amp; Answer</strong> to
          generate a structured legal synthesis with deterministic exact-substring citation checks,
          or use <strong className="font-semibold text-ink-primary">Search Passages</strong> for
          retrieval without LLM synthesis.
        </p>
        <div className="mt-4 grid grid-cols-1 gap-2.5 border-t border-borderline pt-4 text-xs text-ink-secondary sm:grid-cols-3">
          <div className="rounded-lg bg-subtle p-3 ring-1 ring-borderline">
            <span className="font-semibold text-ink-primary">Evidence-Only Prompting</span>
            <p className="mt-1 leading-relaxed">
              Groq receives only retrieved judgment excerpts, isolated from instructions.
            </p>
          </div>
          <div className="rounded-lg bg-subtle p-3 ring-1 ring-borderline">
            <span className="font-semibold text-ink-primary">Deterministic Verification</span>
            <p className="mt-1 leading-relaxed">
              Every quote must match PostgreSQL passage text and physical PDF page spans verbatim.
            </p>
          </div>
          <div className="rounded-lg bg-subtle p-3 ring-1 ring-borderline">
            <span className="font-semibold text-ink-primary">Explicit Abstention</span>
            <p className="mt-1 leading-relaxed">
              Out-of-corpus or unsupported questions abstain cleanly rather than guessing.
            </p>
          </div>
        </div>
      </section>
    );
  }

  const hasVerificationStripNotice = qaResult.limitations.some((item) =>
    /removed\s+\d+\s+unverified\s+citation|citation verification/i.test(item),
  );
  const citationFailureAbstained =
    qaResult.abstained && qaResult.citations.length === 0 && hasVerificationStripNotice;
  const activeFilterCount = countActiveFilters(qaResult.filters);
  const emptyDueToFilters =
    qaResult.abstained && qaResult.passages_supplied === 0 && activeFilterCount > 0;
  const hasCategoryFilter = Boolean(
    qaResult.filters?.document_types?.length ||
      qaResult.filters?.commercial_statuses?.length,
  );

  return (
    <section
      aria-label="Grounded legal research answer"
      className="rounded-xl border border-borderline bg-white p-5 shadow-card sm:p-6"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-borderline pb-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="font-serif text-xl font-bold text-ink-primary">
              Grounded Answer
            </h2>
            <span className="rounded border border-borderline bg-subtle px-2 py-0.5 text-[11px] font-medium text-ink-secondary">
              AI Synthesis · Verify Against Cited Passages
            </span>
          </div>
          <p className="mt-1 text-xs text-ink-muted">
            Research assistance only — not a substitute for independent legal judgment or formal
            counsel.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs font-medium">
          <span
            className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 capitalize ${
              CONFIDENCE_STYLES[qaResult.confidence]
            }`}
          >
            <span>Confidence: {qaResult.confidence}</span>
            <InfoTooltip
              label="Confidence level meaning"
              content="Qualitative evidence assessment conditioned strictly on retrieved corpus passages, not a measure of broader case law completeness."
            />
          </span>

          <span
            className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-1 ${
              qaResult.abstained
                ? 'border-amber-300 bg-amber-50 font-semibold text-amber-950'
                : 'border-emerald-200 bg-emerald-50 font-semibold text-emerald-800'
            }`}
          >
            {!qaResult.abstained && <ShieldCheckIcon className="h-3.5 w-3.5" aria-hidden="true" />}
            <span>
              {qaResult.abstained
                ? 'Abstained'
                : `${qaResult.citations.length} Verified Citation${qaResult.citations.length === 1 ? '' : 's'}`}
            </span>
          </span>

          <span className="rounded-full border border-borderline bg-subtle px-2.5 py-1 text-ink-secondary">
            Mode: <strong className="uppercase text-ink-primary">{qaResult.retrieval_mode}</strong>
          </span>
        </div>
      </div>

      {qaResult.abstained && (
        <div
          role="status"
          className="mt-4 rounded-lg border border-amber-300 bg-amber-50/85 p-4 text-amber-950"
        >
          <p className="text-sm font-semibold">
            {emptyDueToFilters
              ? 'No judgments match the selected filters. Try removing one or more filters.'
              : citationFailureAbstained
                ? 'Abstained — Citation Verification Rejected Unsupported Claims'
                : 'Abstained — Insufficient Supporting Evidence in Retrieved Corpus'}
          </p>
          <p className="mt-1 text-xs leading-relaxed text-amber-900">
            {emptyDueToFilters
              ? hasCategoryFilter
                ? 'The current corpus contains no matching records for the selected document type, commercial status, or filter combination.'
                : 'Zero passages matched the active legal metadata filters, so no answer was generated.'
              : citationFailureAbstained
                ? 'Deterministic verification stripped unverified citation claims that failed exact PostgreSQL substring or physical page-span checks. Because zero verified citations remained, the system abstained instead of presenting ungrounded prose.'
                : 'The available retrieved passages do not establish an answer to this question. No verified citations were produced.'}
          </p>
        </div>
      )}

      {!qaResult.abstained && hasVerificationStripNotice && (
        <div
          role="status"
          className="mt-4 rounded-lg border border-amber-200 bg-amber-50/70 p-3.5 text-xs text-amber-950"
        >
          <span className="font-semibold">Partial Citation Verification Filter Applied:</span> One
          or more model citation claims did not match exact PostgreSQL passage substrings and were
          removed. Only verified citations remain listed below.
        </div>
      )}

      {qaResult.fallback_used && (
        <div className="mt-4 rounded-lg border border-brand-border bg-brand-soft p-3.5 text-xs text-brand">
          <span className="font-semibold">Explicit Retrieval Fallback Disclosed:</span>{' '}
          {qaResult.retrieval_notice ??
            `Requested mode was unavailable; executed using ${qaResult.retrieval_mode.toUpperCase()} retrieval.`}
        </div>
      )}

      <div className="mt-5 space-y-5">
        <div>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
            Direct Answer
          </h3>
          <p className="mt-2 whitespace-pre-line [overflow-wrap:anywhere] text-[15px] leading-7 text-ink-primary">
            {qaResult.answer}
          </p>
        </div>

        {qaResult.key_points.length > 0 && (
          <div className="border-t border-borderline pt-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-muted">
              Key Findings
            </h3>
            <ul className="mt-2.5 space-y-2 text-sm leading-relaxed text-ink-primary">
              {qaResult.key_points.map((point, idx) => (
                <li key={idx} className="flex items-start gap-2.5">
                  <span
                    className="mt-2 h-1.5 w-1.5 shrink-0 rounded-full bg-brand"
                    aria-hidden="true"
                  />
                  <span>{point}</span>
                </li>
              ))}
            </ul>
          </div>
        )}

        {qaResult.reasoning_summary && (
          <div className="rounded-lg border border-borderline bg-subtle p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-secondary">
              Reasoning Summary
            </h3>
            <p className="mt-1.5 text-sm leading-relaxed text-ink-secondary">
              {qaResult.reasoning_summary}
            </p>
          </div>
        )}

        {qaResult.limitations.length > 0 && (
          <div className="rounded-lg border border-borderline bg-[#FAF9F5] p-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-ink-secondary">
              Limitations &amp; Corpus Caveats
            </h3>
            <ul className="mt-2 list-disc space-y-1.5 pl-4 text-xs leading-relaxed text-ink-secondary">
              {qaResult.limitations.map((lim, idx) => (
                <li key={idx}>{lim}</li>
              ))}
            </ul>
          </div>
        )}
      </div>

      <dl className="mt-5 grid grid-cols-2 gap-3 border-t border-borderline pt-4 text-xs sm:grid-cols-5">
        <div>
          <dt className="text-ink-muted">Retrieval Mode</dt>
          <dd className="mt-0.5 font-semibold uppercase text-ink-primary">
            {qaResult.retrieval_mode}
          </dd>
        </div>
        <div>
          <dt className="text-ink-muted">Passages Supplied</dt>
          <dd className="mt-0.5 font-semibold tabular-nums-data text-ink-primary">
            {qaResult.passages_supplied}
          </dd>
        </div>
        <div>
          <dt className="text-ink-muted">Fallback Used</dt>
          <dd className="mt-0.5 font-semibold text-ink-primary">
            {qaResult.fallback_used ? 'Yes (Disclosed)' : 'No'}
          </dd>
        </div>
        <div className="min-w-0">
          <dt className="text-ink-muted">LLM Model</dt>
          <dd className="mt-0.5 truncate font-mono text-[11px] font-medium text-ink-primary">
            {qaResult.model_name}
          </dd>
        </div>
        <div>
          <dt className="text-ink-muted">QA Latency</dt>
          <dd className="mt-0.5 font-semibold tabular-nums-data text-ink-primary">
            {qaResult.latency_ms} ms
          </dd>
        </div>
        <div>
          <dt className="text-ink-muted">Scope Filters</dt>
          <dd className="mt-0.5 font-semibold text-ink-primary">
            {activeFilterCount > 0 ? `${activeFilterCount} active` : 'Unfiltered'}
          </dd>
        </div>
      </dl>
    </section>
  );
}
