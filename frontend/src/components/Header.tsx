import type { HealthResponse } from '../types/api';
import { RefreshIcon, ScaleEmblemIcon } from './Icons';

export type WorkspaceView = 'split' | 'answer' | 'passages' | 'history';

interface HeaderProps {
  health: HealthResponse | null;
  healthError: string | null;
  isCheckingHealth: boolean;
  activeView: WorkspaceView;
  citationCount: number;
  passageCount: number;
  historyCount: number;
  onViewChange: (view: WorkspaceView) => void;
  onRefreshHealth: () => void;
}

export function Header({
  health,
  healthError,
  isCheckingHealth,
  activeView,
  citationCount,
  passageCount,
  historyCount,
  onViewChange,
  onRefreshHealth,
}: HeaderProps) {
  let badgeColor = 'border-borderline bg-subtle text-ink-secondary';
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

  const navItems: Array<{ id: WorkspaceView; label: string; count?: number }> = [
    { id: 'split', label: 'Split Workspace' },
    { id: 'answer', label: 'Answer & Citations', count: citationCount > 0 ? citationCount : undefined },
    { id: 'passages', label: 'Passages', count: passageCount > 0 ? passageCount : undefined },
    { id: 'history', label: 'Recent', count: historyCount > 0 ? historyCount : undefined },
  ];

  return (
    <header className="sticky top-0 z-20 border-b border-borderline bg-white">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col gap-3 py-3.5 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-brand text-white shadow-sm">
              <ScaleEmblemIcon className="h-5 w-5" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <div className="flex flex-wrap items-baseline gap-2">
                <h1 className="font-serif text-xl font-bold tracking-tight text-ink-primary sm:text-2xl">
                  NyayaKhoj
                </h1>
                <span className="text-xs font-medium text-ink-muted sm:text-sm">न्यायखोज</span>
                <span className="hidden rounded border border-borderline bg-subtle px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider text-ink-secondary sm:inline-block">
                  Legal Intelligence
                </span>
              </div>
              <p className="truncate text-xs text-ink-secondary sm:text-sm">
                Discover precedents. Understand judgments. Trace every answer.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 lg:justify-end">
            <nav aria-label="Workspace views" className="flex flex-wrap items-center gap-1 rounded-lg border border-borderline bg-subtle p-1">
              {navItems.map((item) => {
                const active = activeView === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onViewChange(item.id)}
                    aria-current={active ? 'page' : undefined}
                    className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-xs font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40 ${
                      active
                        ? 'bg-white text-ink-primary shadow-sm ring-1 ring-borderline'
                        : 'text-ink-secondary hover:text-ink-primary'
                    }`}
                  >
                    <span>{item.label}</span>
                    {item.count !== undefined && (
                      <span
                        className={`rounded-full px-1.5 py-0.5 text-[10px] font-semibold tabular-nums-data ${
                          active ? 'bg-brand-soft text-brand' : 'bg-slate-200/80 text-ink-secondary'
                        }`}
                      >
                        {item.count}
                      </span>
                    )}
                  </button>
                );
              })}
            </nav>

            <div className="flex items-center gap-2">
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
                aria-label="Refresh backend connection status"
                className="inline-flex items-center gap-1.5 rounded-md border border-borderline bg-white px-2.5 py-1.5 text-xs font-medium text-ink-secondary transition hover:border-slate-300 hover:bg-subtle hover:text-ink-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40 disabled:cursor-not-allowed disabled:opacity-50"
              >
                <RefreshIcon
                  className={`h-3.5 w-3.5 ${isCheckingHealth ? 'animate-spin' : ''}`}
                  aria-hidden="true"
                />
                <span className="hidden sm:inline">{isCheckingHealth ? 'Checking' : 'Refresh'}</span>
              </button>
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}
