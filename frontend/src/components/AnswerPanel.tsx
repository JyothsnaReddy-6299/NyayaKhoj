import type { QAResponse } from '../types/api';

interface AnswerPanelProps {
  qaResult: QAResponse | null;
  qaError: string | null;
  isLoading: boolean;
}

const CONFIDENCE_STYLES: Record<QAResponse['confidence'], string> = {
  high: 'border-emerald-200 bg-emerald-50 text-emerald-800',
  medium: 'border-blue-200 bg-blue-50 text-blue-800',
  low: 'border-amber-200 bg-amber-50 text-amber-900',
};

export function AnswerPanel({ qaResult, qaError, isLoading }: AnswerPanelProps) {
  if (isLoading) {
    return (
      <section className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm">
        <h2 className="font-serif text-lg font-bold text-slate-900">Grounded Answer</h2>
        <div className="mt-4 space-y-3 animate-pulse">
          <div className="h-4 w-3/4 rounded bg-slate-200" />
          <div className="h-4 w-full rounded bg-slate-200" />
          <div className="h-4 w-5/6 rounded bg-slate-200" />
        </div>
        <p className="mt-4 text-xs text-slate-500">
          Retrieving passages and verifying citations against PostgreSQL...
        </p>
      </section>
    );
  }

  if (qaError) {
    return (
      <section
        role="alert"
        className="rounded-lg border border-rose-200 bg-rose-50 p-5 text-rose-900 shadow-sm"
      >
        <h2 className="text-sm font-semibold">Grounded QA Request Failed</h2>
        <p className="mt-1 text-sm text-rose-800">{qaError}</p>
      </section>
    );
  }

  if (!qaResult) {
    return (
      <section className="rounded-lg border border-dashed border-slate-300 bg-white p-6 text-slate-600">
        <h2 className="font-serif text-lg font-bold text-slate-900">Grounded Answer</h2>
        <p className="mt-2 text-sm">
          Submit a question with <strong>Search &amp; Answer</strong> to generate an
          evidence-grounded summary with verified citations, or use{' '}
          <strong>Search Passages</strong> for direct retrieval only.
        </p>
      </section>
    );
  }

  return (
    <section
      aria-label="Grounded legal research answer"
      className="rounded-lg border border-slate-200 bg-white p-6 shadow-sm"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-4">
        <div>
          <h2 className="font-serif text-lg font-bold text-slate-900">Grounded Answer</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Research aid only — not professional legal advice.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs font-medium">
          <span
            className={`rounded-full border px-2.5 py-0.5 capitalize ${
              CONFIDENCE_STYLES[qaResult.confidence]
            }`}
          >
            Confidence: {qaResult.confidence}
          </span>
          <span
            className={`rounded-full border px-2.5 py-0.5 ${
              qaResult.abstained
                ? 'border-amber-300 bg-amber-100 text-amber-950 font-semibold'
                : 'border-slate-200 bg-slate-100 text-slate-800'
            }`}
          >
            Abstained: {qaResult.abstained ? 'Yes' : 'No'}
          </span>
          <span className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-slate-700">
            Mode used: <strong className="uppercase">{qaResult.retrieval_mode}</strong>
          </span>
        </div>
      </div>

      {qaResult.abstained && (
        <div
          role="status"
          className="mt-4 rounded-md border border-amber-300 bg-amber-50 p-4 text-amber-950"
        >
          <p className="text-sm font-semibold">
            Abstained — Insufficient Verified Evidence
          </p>
          <p className="mt-1 text-xs text-amber-900">
            The system declined to assert a supported legal conclusion from the retrieved
            passages or no citations passed exact source verification.
          </p>
        </div>
      )}

      {qaResult.fallback_used && (
        <div className="mt-4 rounded-md border border-blue-200 bg-blue-50 p-3 text-xs text-blue-950">
          <span className="font-semibold">Explicit Fallback Disclosed:</span>{' '}
          {qaResult.retrieval_notice ??
            `Requested mode was unavailable; executed using ${qaResult.retrieval_mode.toUpperCase()} instead.`}
        </div>
      )}

      <div className="mt-4 space-y-4">
        <p className="whitespace-pre-line text-sm leading-relaxed text-slate-900">
          {qaResult.answer}
        </p>

        {qaResult.key_points.length > 0 && (
          <div>
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
              Key Findings
            </h3>
            <ul className="mt-2 list-disc space-y-1.5 pl-5 text-sm text-slate-800">
              {qaResult.key_points.map((point, idx) => (
                <li key={idx}>{point}</li>
              ))}
            </ul>
          </div>
        )}

        {qaResult.reasoning_summary && (
          <div className="rounded-md border border-slate-200 bg-slate-50 p-3.5">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
              Reasoning Summary
            </h3>
            <p className="mt-1 text-sm leading-relaxed text-slate-700">
              {qaResult.reasoning_summary}
            </p>
          </div>
        )}

        {qaResult.limitations.length > 0 && (
          <div className="rounded-md border border-slate-200 bg-slate-50/70 p-3.5">
            <h3 className="text-xs font-semibold uppercase tracking-wide text-slate-600">
              Limitations &amp; Corpus Caveats
            </h3>
            <ul className="mt-1.5 list-disc space-y-1 pl-5 text-xs text-slate-700">
              {qaResult.limitations.map((lim, idx) => (
                <li key={idx}>{lim}</li>
              ))}
            </ul>
          </div>
        )}
      </div>

      <dl className="mt-5 grid grid-cols-2 gap-3 border-t border-slate-100 pt-4 text-xs text-slate-600 sm:grid-cols-4">
        <div>
          <dt className="text-slate-400">Passages Supplied</dt>
          <dd className="font-semibold text-slate-800">{qaResult.passages_supplied}</dd>
        </div>
        <div>
          <dt className="text-slate-400">Fallback Used</dt>
          <dd className="font-semibold text-slate-800">
            {qaResult.fallback_used ? 'Yes' : 'No'}
          </dd>
        </div>
        <div>
          <dt className="text-slate-400">Model</dt>
          <dd className="truncate font-mono text-[11px] font-medium text-slate-800">
            {qaResult.model_name}
          </dd>
        </div>
        <div>
          <dt className="text-slate-400">Latency</dt>
          <dd className="font-semibold text-slate-800">{qaResult.latency_ms} ms</dd>
        </div>
      </dl>
    </section>
  );
}
