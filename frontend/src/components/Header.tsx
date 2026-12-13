import { RefreshIcon, ScaleEmblemIcon } from './Icons';

export type WorkspaceView = 'split' | 'answer' | 'passages';

interface HeaderProps {
  isCheckingHealth: boolean;
  onRefresh: () => void;
}

export function Header({ isCheckingHealth, onRefresh }: HeaderProps) {
  return (
    <header className="sticky top-0 z-20 border-b border-borderline bg-white">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3 sm:px-6 lg:px-8">
        <div className="flex items-center gap-2.5">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#25343F] text-[#FF9B51] shadow-sm">
            <ScaleEmblemIcon className="h-5 w-5" aria-hidden="true" />
          </div>
          <span className="font-serif text-xl font-bold tracking-tight text-ink-primary">
            NyayaKhoj
          </span>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={isCheckingHealth}
          aria-label="Refresh"
          className="inline-flex items-center gap-1.5 rounded-lg border border-borderline bg-white px-3 py-1.5 text-xs font-medium text-ink-secondary shadow-sm transition hover:border-slate-300 hover:bg-subtle hover:text-ink-primary focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <RefreshIcon
            className={`h-3.5 w-3.5 ${isCheckingHealth ? 'animate-spin' : ''}`}
            aria-hidden="true"
          />
          <span>{isCheckingHealth ? 'Refreshing' : 'Refresh'}</span>
        </button>
      </div>
    </header>
  );
}
