import { RefreshIcon, ScaleEmblemIcon } from './Icons';

export type WorkspaceView = 'split' | 'answer' | 'passages';

interface HeaderProps {
  isCheckingHealth: boolean;
  onRefresh: () => void;
}

export function Header({ isCheckingHealth, onRefresh }: HeaderProps) {
  return (
    <header className="sticky top-0 z-20 border-b border-[#BFC9D1]/25 bg-[#25343F] text-white shadow-sm">
      <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-2.5 sm:px-6 lg:px-8">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-[#FF9B51] text-[#25343F] shadow-sm">
            <ScaleEmblemIcon className="h-4 w-4" aria-hidden="true" />
          </div>
          <span className="font-serif text-lg font-bold tracking-tight text-white">
            NyayaKhoj
          </span>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={isCheckingHealth}
          aria-label="Refresh"
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#BFC9D1]/40 bg-[#25343F] px-3 py-1.5 text-xs font-medium text-[#EAEFEF] shadow-sm transition hover:border-[#FF9B51] hover:bg-[#314452] hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-[#FF9B51]/60 disabled:cursor-not-allowed disabled:opacity-50"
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
