import type { HealthResponse } from '../types/api';

interface HeaderProps {
  health: HealthResponse | null;
  healthError: string | null;
  isCheckingHealth: boolean;
  onRefreshHealth: () => void;
}

export function Header({
  health,
  healthError,
  isCheckingHealth,
  onRefreshHealth,
}: HeaderProps) {
  let badgeColor = 'border-slate-300 bg-slate-100 text-slate-700';
  let dotColor = 'bg-slate-400';
  let statusLabel = 'Checking backend...';

  if (!isCheckingHealth) {
    if (healthError || !health) {
      badgeColor = 'border-rose-200 bg-rose-50 text-rose-800';
      dotColor = 'bg-rose-600';
      statusLabel = 'Backend unreachable';
    } else if (health.status === 'ok' && health.database.status === 'connected') {
      badgeColor = 'border-emerald-200 bg-emerald-50 text-emerald-800';
      dotColor = 'bg-emerald-600';
      statusLabel = 'Connected · PostgreSQL ready';
    } else {
      badgeColor = 'border-amber-200 bg-amber-50 text-amber-900';
      dotColor = 'bg-amber-500';
      statusLabel = `Degraded · DB ${health.database.status}`;
    }
  }

  return (
    <header className="border-b border-slate-200 bg-white">
      <div className="mx-auto flex max-w-6xl flex-col gap-4 px-4 py-5 sm:flex-row sm:items-center sm:justify-between sm:px-6">
        <div>
          <div className="flex items-baseline gap-2.5">
            <h1 className="font-serif text-2xl font-bold tracking-tight text-slate-900">
              NyayaKhoj
            </h1>
            <span className="text-sm font-medium text-slate-500">न्यायखोज</span>
          </div>
          <p className="mt-1 text-sm text-slate-600">
            Discover precedents. Understand judgments. Trace every answer.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <div
            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs font-medium ${badgeColor}`}
            title={healthError ?? health?.database.detail ?? 'Checking backend health'}
          >
            <span className={`h-2 w-2 rounded-full ${dotColor}`} aria-hidden="true" />
            <span>{statusLabel}</span>
          </div>
          <button
            type="button"
            onClick={onRefreshHealth}
            disabled={isCheckingHealth}
            className="rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isCheckingHealth ? 'Checking...' : 'Refresh'}
          </button>
        </div>
      </div>
    </header>
  );
}
