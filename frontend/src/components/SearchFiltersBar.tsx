import { useEffect, useId, useRef, useState } from 'react';
import type {
  CommercialStatusValue,
  DocumentTypeValue,
  SearchFilterFacetsResponse,
  SearchFilters,
} from '../types/api';
import { ChevronDownIcon, CloseIcon, FilterSlidersIcon, RefreshIcon } from './Icons';

const DOC_TYPE_LABELS: Record<string, string> = {
  unknown: 'Unknown (Unclassified)',
  final_judgment: 'Final Judgment',
  interim_order: 'Interim Order',
  procedural_order: 'Procedural Order',
};

const COMMERCIAL_STATUS_LABELS: Record<string, string> = {
  unverified: 'Unverified',
  candidate: 'Candidate',
  verified_commercial: 'Verified Commercial',
  non_commercial: 'Non-Commercial',
};

export function formatDocumentTypeLabel(value: string): string {
  return DOC_TYPE_LABELS[value] ?? value;
}

export function formatCommercialStatusLabel(value: string): string {
  return COMMERCIAL_STATUS_LABELS[value] ?? value;
}

export function normalizeFiltersPayload(
  filters: SearchFilters | null | undefined,
): SearchFilters | undefined {
  if (!filters) return undefined;
  const normalized: SearchFilters = {};
  if (filters.courts && filters.courts.length > 0) {
    normalized.courts = [...filters.courts];
  }
  if (filters.years && filters.years.length > 0) {
    normalized.years = [...filters.years];
  }
  if (filters.benches && filters.benches.length > 0) {
    normalized.benches = [...filters.benches];
  }
  if (filters.document_types && filters.document_types.length > 0) {
    normalized.document_types = [...filters.document_types];
  }
  if (filters.commercial_statuses && filters.commercial_statuses.length > 0) {
    normalized.commercial_statuses = [...filters.commercial_statuses];
  }
  const trimmedFilename = filters.filename_contains?.trim();
  if (trimmedFilename) {
    normalized.filename_contains = trimmedFilename;
  }
  return Object.keys(normalized).length > 0 ? normalized : undefined;
}

export function countActiveFilters(filters: SearchFilters | null | undefined): number {
  if (!filters) return 0;
  return (
    (filters.courts?.length ?? 0) +
    (filters.years?.length ?? 0) +
    (filters.benches?.length ?? 0) +
    (filters.document_types?.length ?? 0) +
    (filters.commercial_statuses?.length ?? 0) +
    (filters.filename_contains?.trim() ? 1 : 0)
  );
}

export function filtersEqual(
  a: SearchFilters | null | undefined,
  b: SearchFilters | null | undefined,
): boolean {
  const normA = normalizeFiltersPayload(a);
  const normB = normalizeFiltersPayload(b);
  return JSON.stringify(normA ?? null) === JSON.stringify(normB ?? null);
}

interface MultiSelectOption<T extends string | number> {
  value: T;
  label: string;
  count: number;
}

interface MultiSelectDropdownProps<T extends string | number> {
  id: string;
  label: string;
  placeholder: string;
  options: MultiSelectOption<T>[];
  selected: T[];
  disabled: boolean;
  onToggle: (value: T) => void;
}

function MultiSelectDropdown<T extends string | number>({
  id,
  label,
  placeholder,
  options,
  selected,
  disabled,
  onToggle,
}: MultiSelectDropdownProps<T>) {
  const [open, setOpen] = useState(false);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const listId = useId();

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (event: MouseEvent) => {
      if (containerRef.current && !containerRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setOpen(false);
      }
    };
    document.addEventListener('mousedown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('mousedown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
    };
  }, [open]);

  let buttonText = placeholder;
  if (selected.length === 1) {
    const match = options.find((opt) => opt.value === selected[0]);
    buttonText = match ? match.label : String(selected[0]);
  } else if (selected.length > 1) {
    buttonText = `${selected.length} selected`;
  }

  return (
    <div ref={containerRef} className="relative min-w-0">
      <label
        htmlFor={id}
        className="block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
      >
        {label}
      </label>
      <button
        id={id}
        type="button"
        disabled={disabled}
        aria-expanded={open}
        aria-controls={open ? listId : undefined}
        onClick={() => setOpen((prev) => !prev)}
        className={`mt-1 flex w-full items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left text-xs transition focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/30 disabled:cursor-not-allowed disabled:opacity-60 ${
          selected.length > 0
            ? 'border-brand bg-brand-soft/60 font-semibold text-brand'
            : 'border-slate-300 bg-white font-medium text-ink-primary hover:border-slate-400'
        }`}
      >
        <span className="truncate">{buttonText}</span>
        <ChevronDownIcon
          className={`h-3.5 w-3.5 shrink-0 transition-transform ${open ? 'rotate-180' : ''}`}
          aria-hidden="true"
        />
      </button>

      {open && (
        <div
          id={listId}
          role="group"
          aria-label={`${label} filter options`}
          className="absolute left-0 right-0 z-30 mt-1 max-h-56 overflow-y-auto rounded-lg border border-borderline bg-white p-1.5 shadow-elevated"
        >
          {options.length === 0 ? (
            <p className="px-2.5 py-2 text-xs text-ink-muted">No recorded values in corpus</p>
          ) : (
            options.map((opt) => {
              const checked = selected.includes(opt.value);
              return (
                <label
                  key={String(opt.value)}
                  className={`flex cursor-pointer items-center justify-between gap-2 rounded-md px-2.5 py-1.5 text-xs transition ${
                    checked ? 'bg-brand-soft text-brand font-medium' : 'text-ink-primary hover:bg-subtle'
                  }`}
                >
                  <span className="flex min-w-0 items-center gap-2">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => onToggle(opt.value)}
                      className="h-3.5 w-3.5 shrink-0 rounded border-slate-300 text-brand focus:ring-brand"
                    />
                    <span className="truncate">{opt.label}</span>
                  </span>
                  <span className="shrink-0 rounded bg-subtle px-1.5 py-0.5 text-[10px] font-semibold tabular-nums-data text-ink-secondary ring-1 ring-borderline">
                    {opt.count}
                  </span>
                </label>
              );
            })
          )}
        </div>
      )}
    </div>
  );
}

interface SearchFiltersBarProps {
  filters: SearchFilters;
  facets: SearchFilterFacetsResponse | null;
  facetsLoading: boolean;
  facetsError: string | null;
  isBusy: boolean;
  onFiltersChange: (next: SearchFilters) => void;
  onRetryFacets: () => void;
}

export function SearchFiltersBar({
  filters,
  facets,
  facetsLoading,
  facetsError,
  isBusy,
  onFiltersChange,
  onRetryFacets,
}: SearchFiltersBarProps) {
  const [isExpanded, setIsExpanded] = useState<boolean>(() =>
    typeof window !== 'undefined' ? window.innerWidth >= 768 : true,
  );

  const activeCount = countActiveFilters(filters);

  const toggleItem = <K extends keyof Omit<SearchFilters, 'filename_contains'>>(
    key: K,
    value: NonNullable<SearchFilters[K]>[number],
  ) => {
    const current = (filters[key] ?? []) as Array<NonNullable<SearchFilters[K]>[number]>;
    const exists = current.includes(value);
    const updated = exists ? current.filter((item) => item !== value) : [...current, value];
    onFiltersChange({
      ...filters,
      [key]: updated.length > 0 ? updated : undefined,
    });
  };

  const removeChip = (chipKey: keyof SearchFilters, value?: string | number) => {
    if (chipKey === 'filename_contains') {
      onFiltersChange({ ...filters, filename_contains: undefined });
      return;
    }
    const current = (filters[chipKey] ?? []) as Array<string | number>;
    const updated = current.filter((item) => item !== value);
    onFiltersChange({
      ...filters,
      [chipKey]: updated.length > 0 ? updated : undefined,
    });
  };

  const clearAllFilters = () => {
    onFiltersChange({});
  };

  const courtOptions: MultiSelectOption<string>[] = (facets?.courts ?? []).map((item) => ({
    value: item.value,
    label: item.value,
    count: item.document_count,
  }));

  const yearOptions: MultiSelectOption<number>[] = (facets?.years ?? []).map((item) => ({
    value: item.value,
    label: String(item.value),
    count: item.document_count,
  }));

  const benchOptions: MultiSelectOption<string>[] = (facets?.benches ?? []).map((item) => ({
    value: item.value,
    label: item.value,
    count: item.document_count,
  }));

  const docTypeOptions: MultiSelectOption<DocumentTypeValue>[] = (facets?.document_types ?? []).map(
    (item) => ({
      value: item.value as DocumentTypeValue,
      label: formatDocumentTypeLabel(item.value),
      count: item.document_count,
    }),
  );

  const commStatusOptions: MultiSelectOption<CommercialStatusValue>[] = (
    facets?.commercial_statuses ?? []
  ).map((item) => ({
    value: item.value as CommercialStatusValue,
    label: formatCommercialStatusLabel(item.value),
    count: item.document_count,
  }));

  const activeChips: Array<{
    id: string;
    label: string;
    onRemove: () => void;
  }> = [
    ...(filters.courts ?? []).map((c) => ({
      id: `court-${c}`,
      label: `Court: ${c}`,
      onRemove: () => removeChip('courts', c),
    })),
    ...(filters.years ?? []).map((y) => ({
      id: `year-${y}`,
      label: `Year: ${y}`,
      onRemove: () => removeChip('years', y),
    })),
    ...(filters.benches ?? []).map((b) => ({
      id: `bench-${b}`,
      label: `Bench: ${b}`,
      onRemove: () => removeChip('benches', b),
    })),
    ...(filters.document_types ?? []).map((dt) => ({
      id: `doctype-${dt}`,
      label: `Document Type: ${formatDocumentTypeLabel(dt)}`,
      onRemove: () => removeChip('document_types', dt),
    })),
    ...(filters.commercial_statuses ?? []).map((cs) => ({
      id: `comm-${cs}`,
      label: `Commercial Status: ${formatCommercialStatusLabel(cs)}`,
      onRemove: () => removeChip('commercial_statuses', cs),
    })),
    ...(filters.filename_contains?.trim()
      ? [
          {
            id: 'filename',
            label: `Filename: "${filters.filename_contains.trim()}"`,
            onRemove: () => removeChip('filename_contains'),
          },
        ]
      : []),
  ];

  return (
    <div className="border-t border-borderline pt-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <FilterSlidersIcon className="h-4 w-4 text-brand" aria-hidden="true" />
          <span className="text-xs font-semibold uppercase tracking-wider text-ink-secondary">
            Advanced Legal Filters
          </span>
          {activeCount > 0 && (
            <span className="rounded-full bg-brand-soft px-2 py-0.5 text-[11px] font-semibold tabular-nums-data text-brand ring-1 ring-brand-border">
              {activeCount} active
            </span>
          )}
          {facetsLoading && (
            <span className="text-[11px] text-ink-muted">Loading corpus facets...</span>
          )}
        </div>

        <div className="flex items-center gap-2">
          {activeCount > 0 && (
            <button
              type="button"
              disabled={isBusy}
              onClick={clearAllFilters}
              className="rounded-md px-2 py-1 text-xs font-medium text-brand transition hover:bg-brand-soft disabled:opacity-50"
            >
              Clear All Filters
            </button>
          )}
          <button
            type="button"
            aria-expanded={isExpanded}
            onClick={() => setIsExpanded((prev) => !prev)}
            className="inline-flex items-center gap-1 rounded-md border border-borderline bg-subtle px-2.5 py-1 text-xs font-medium text-ink-secondary transition hover:bg-white hover:text-ink-primary md:hidden"
          >
            <span>
              {isExpanded ? 'Hide' : `Filters${activeCount > 0 ? ` (${activeCount} active)` : ''}`}
            </span>
            <ChevronDownIcon
              className={`h-3.5 w-3.5 transition-transform ${isExpanded ? 'rotate-180' : ''}`}
              aria-hidden="true"
            />
          </button>
        </div>
      </div>

      {facetsError && (
        <div
          role="status"
          className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-amber-200 bg-amber-50/80 px-3 py-2 text-xs text-amber-950"
        >
          <span>Unable to load filter options ({facetsError}). Unfiltered search still works.</span>
          <button
            type="button"
            onClick={onRetryFacets}
            className="inline-flex items-center gap-1 rounded border border-amber-300 bg-white px-2 py-0.5 font-semibold text-amber-900 hover:bg-amber-100"
          >
            <RefreshIcon className="h-3 w-3" aria-hidden="true" />
            <span>Retry</span>
          </button>
        </div>
      )}

      {isExpanded && (
        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          <MultiSelectDropdown
            id="filter-courts"
            label="Court"
            placeholder="All courts"
            options={courtOptions}
            selected={filters.courts ?? []}
            disabled={isBusy || facetsLoading}
            onToggle={(val) => toggleItem('courts', val)}
          />

          <MultiSelectDropdown
            id="filter-years"
            label="Year"
            placeholder="All years"
            options={yearOptions}
            selected={filters.years ?? []}
            disabled={isBusy || facetsLoading}
            onToggle={(val) => toggleItem('years', val)}
          />

          <MultiSelectDropdown
            id="filter-benches"
            label="Bench"
            placeholder="All benches"
            options={benchOptions}
            selected={filters.benches ?? []}
            disabled={isBusy || facetsLoading}
            onToggle={(val) => toggleItem('benches', val)}
          />

          <MultiSelectDropdown
            id="filter-doc-types"
            label="Document Type"
            placeholder="All document types"
            options={docTypeOptions}
            selected={filters.document_types ?? []}
            disabled={isBusy || facetsLoading}
            onToggle={(val) => toggleItem('document_types', val)}
          />

          <MultiSelectDropdown
            id="filter-comm-statuses"
            label="Commercial Status"
            placeholder="All statuses"
            options={commStatusOptions}
            selected={filters.commercial_statuses ?? []}
            disabled={isBusy || facetsLoading}
            onToggle={(val) => toggleItem('commercial_statuses', val)}
          />

          <div className="min-w-0">
            <label
              htmlFor="filter-filename"
              className="block text-[11px] font-semibold uppercase tracking-wider text-ink-muted"
            >
              Filename Contains
            </label>
            <input
              id="filter-filename"
              type="text"
              maxLength={120}
              disabled={isBusy}
              value={filters.filename_contains ?? ''}
              onChange={(e) =>
                onFiltersChange({
                  ...filters,
                  filename_contains: e.target.value || undefined,
                })
              }
              placeholder="e.g., DLHC0101 or HCMA"
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs text-ink-primary placeholder:text-slate-400 transition focus:border-brand focus:outline-none focus:ring-2 focus:ring-brand/20 disabled:opacity-60"
            />
          </div>
        </div>
      )}

      {activeChips.length > 0 && (
        <div
          aria-label="Active search filters"
          className="mt-3 flex flex-wrap items-center gap-2"
        >
          {activeChips.map((chip) => (
            <span
              key={chip.id}
              className="inline-flex max-w-full items-center gap-1.5 rounded-full border border-brand-border bg-brand-soft px-2.5 py-1 text-xs font-medium text-brand"
            >
              <span className="truncate">{chip.label}</span>
              <button
                type="button"
                disabled={isBusy}
                onClick={chip.onRemove}
                aria-label={`Remove ${chip.label} filter`}
                className="inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-full text-brand transition hover:bg-brand hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-brand/40 disabled:opacity-50"
              >
                <CloseIcon className="h-3 w-3" aria-hidden="true" />
              </button>
            </span>
          ))}
        </div>
      )}
    </div>
  );
}
