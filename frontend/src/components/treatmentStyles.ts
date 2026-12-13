import type { EdgeTreatmentSummary, TreatmentType } from '../types/api';

export interface TreatmentVisualStyle {
  label: string;
  shortLabel: string;
  edgeColor: string;
  lineStyle: 'solid' | 'dashed' | 'dotted';
  badgeClass: string;
  dotClass: string;
  description: string;
}

export const SUBSTANTIVE_TREATMENT_TYPES: TreatmentType[] = [
  'FOLLOWED',
  'APPLIED',
  'AFFIRMED',
  'DISTINGUISHED',
  'DOUBTED',
  'QUESTIONED',
  'OVERRULED',
  'REVERSED',
  'REFERRED',
  'CITED_WITHOUT_TREATMENT',
];

export const TREATMENT_STYLES: Record<TreatmentType, TreatmentVisualStyle> = {
  FOLLOWED: {
    label: 'Followed',
    shortLabel: 'FOLLOWED',
    edgeColor: '#059669',
    lineStyle: 'solid',
    badgeClass: 'border-emerald-300 bg-emerald-50 text-emerald-900',
    dotClass: 'bg-[#059669]',
    description: 'Later judgment adopts or follows the earlier precedent’s legal principle.',
  },
  APPLIED: {
    label: 'Applied',
    shortLabel: 'APPLIED',
    edgeColor: '#0D9488',
    lineStyle: 'solid',
    badgeClass: 'border-teal-300 bg-teal-50 text-teal-900',
    dotClass: 'bg-[#0D9488]',
    description: 'Later judgment applies the earlier precedent to the present facts or legal issue.',
  },
  AFFIRMED: {
    label: 'Affirmed',
    shortLabel: 'AFFIRMED',
    edgeColor: '#15803D',
    lineStyle: 'solid',
    badgeClass: 'border-green-300 bg-green-50 text-green-900',
    dotClass: 'bg-[#15803D]',
    description: 'Appellate judgment explicitly upholds the earlier decision under appeal.',
  },
  DISTINGUISHED: {
    label: 'Distinguished',
    shortLabel: 'DISTINGUISHED',
    edgeColor: '#D97706',
    lineStyle: 'dashed',
    badgeClass: 'border-amber-300 bg-amber-50 text-amber-950',
    dotClass: 'bg-[#D97706]',
    description: 'Later judgment explains why the earlier precedent does not govern the present facts.',
  },
  DOUBTED: {
    label: 'Doubted',
    shortLabel: 'DOUBTED',
    edgeColor: '#EA580C',
    lineStyle: 'dashed',
    badgeClass: 'border-orange-300 bg-orange-50 text-orange-950',
    dotClass: 'bg-[#EA580C]',
    description: 'Later judgment expresses doubt regarding the earlier authority.',
  },
  QUESTIONED: {
    label: 'Questioned',
    shortLabel: 'QUESTIONED',
    edgeColor: '#C2410C',
    lineStyle: 'dashed',
    badgeClass: 'border-orange-400 bg-orange-50 text-orange-950',
    dotClass: 'bg-[#C2410C]',
    description: 'Later judgment questions the reasoning or scope without expressly overruling it.',
  },
  OVERRULED: {
    label: 'Overruled',
    shortLabel: 'OVERRULED',
    edgeColor: '#DC2626',
    lineStyle: 'solid',
    badgeClass: 'border-red-300 bg-red-50 text-red-900',
    dotClass: 'bg-[#DC2626]',
    description: 'Later judgment expressly sets aside or rejects the earlier legal rule.',
  },
  REVERSED: {
    label: 'Reversed',
    shortLabel: 'REVERSED',
    edgeColor: '#BE123C',
    lineStyle: 'dashed',
    badgeClass: 'border-rose-300 bg-rose-50 text-rose-900',
    dotClass: 'bg-[#BE123C]',
    description: 'Appellate decision overturns the earlier judgment in the same proceeding.',
  },
  REFERRED: {
    label: 'Referred',
    shortLabel: 'REFERRED',
    edgeColor: '#4338CA',
    lineStyle: 'dotted',
    badgeClass: 'border-indigo-300 bg-indigo-50 text-indigo-900',
    dotClass: 'bg-[#4338CA]',
    description: 'Matter or question is referred to a larger bench or another judicial forum.',
  },
  CITED_WITHOUT_TREATMENT: {
    label: 'Cited (No Treatment)',
    shortLabel: 'CITED',
    edgeColor: '#455663',
    lineStyle: 'solid',
    badgeClass: 'border-[#BFC9D1] bg-[#EAEFEF] text-[#25343F]',
    dotClass: 'bg-[#455663]',
    description: 'Cited or mentioned without substantive judicial treatment of its reasoning.',
  },
  UNCLEAR: {
    label: 'Unclear / Insufficient Evidence',
    shortLabel: 'UNCLEAR',
    edgeColor: '#BFC9D1',
    lineStyle: 'dotted',
    badgeClass: 'border-[#BFC9D1] bg-subtle text-ink-secondary',
    dotClass: 'bg-[#BFC9D1]',
    description: 'Context or verbatim evidence is insufficient to confirm judicial treatment.',
  },
};

export const MIXED_TREATMENT_STYLE: TreatmentVisualStyle = {
  label: 'Multiple Contexts',
  shortLabel: 'MULTIPLE',
  edgeColor: '#7C3AED',
  lineStyle: 'dashed',
  badgeClass: 'border-violet-300 bg-violet-50 text-violet-900',
  dotClass: 'bg-[#7C3AED]',
  description: 'Different occurrences along this edge carry distinct verified treatments.',
};

export interface EdgeVisualInfo {
  edgeLabel: string;
  edgeColor: string;
  lineStyle: 'solid' | 'dashed' | 'dotted';
  statusText: string;
  hasConfirmedTreatment: boolean;
  isConflictingMixed: boolean;
  verifiedBreakdownText: string;
}

export function resolveEdgeVisualInfo(summary?: EdgeTreatmentSummary | null): EdgeVisualInfo {
  if (!summary) {
    return {
      edgeLabel: '',
      edgeColor: '#BFC9D1',
      lineStyle: 'dotted',
      statusText: 'Pending treatment analysis',
      hasConfirmedTreatment: false,
      isConflictingMixed: false,
      verifiedBreakdownText: '',
    };
  }

  const entries = Object.entries(summary.treatment_breakdown ?? {});
  const breakdownText = entries
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([k, count]) => `${TREATMENT_STYLES[k as TreatmentType]?.shortLabel ?? k} (${count})`)
    .join(' · ');

  // Conflicting verified treatments without a single consistent dominant classification
  if (summary.verified_occurrence_count > 0 && summary.dominant_treatment === null && entries.length > 1) {
    return {
      edgeLabel: entries.map(([k, c]) => `${TREATMENT_STYLES[k as TreatmentType]?.shortLabel ?? k}:${c}`).join(' / '),
      edgeColor: MIXED_TREATMENT_STYLE.edgeColor,
      lineStyle: MIXED_TREATMENT_STYLE.lineStyle,
      statusText: `Multiple verified contexts: ${breakdownText}`,
      hasConfirmedTreatment: true,
      isConflictingMixed: true,
      verifiedBreakdownText: breakdownText,
    };
  }

  if (summary.verified_occurrence_count > 0 && summary.dominant_treatment) {
    const style = TREATMENT_STYLES[summary.dominant_treatment];
    return {
      edgeLabel:
        summary.has_multiple_treatments && entries.length > 1
          ? `${style.shortLabel} (+${entries.length - 1})`
          : style.shortLabel,
      edgeColor: style.edgeColor,
      lineStyle: style.lineStyle,
      statusText: summary.has_multiple_treatments
        ? `Verified: ${breakdownText}`
        : `Verified: ${style.label}`,
      hasConfirmedTreatment: true,
      isConflictingMixed: false,
      verifiedBreakdownText: breakdownText,
    };
  }

  if (summary.insufficient_evidence_count > 0 && summary.pending_count === 0) {
    return {
      edgeLabel: '',
      edgeColor: '#BFC9D1',
      lineStyle: 'dotted',
      statusText: `Insufficient evidence (${summary.insufficient_evidence_count} unclear)`,
      hasConfirmedTreatment: false,
      isConflictingMixed: false,
      verifiedBreakdownText: '',
    };
  }

  if (summary.failed_count > 0) {
    return {
      edgeLabel: '',
      edgeColor: '#BFC9D1',
      lineStyle: 'dotted',
      statusText: `Analysis failed (${summary.failed_count})`,
      hasConfirmedTreatment: false,
      isConflictingMixed: false,
      verifiedBreakdownText: '',
    };
  }

  return {
    edgeLabel: '',
    edgeColor: '#BFC9D1',
    lineStyle: 'dotted',
    statusText: 'Pending treatment analysis',
    hasConfirmedTreatment: false,
    isConflictingMixed: false,
    verifiedBreakdownText: '',
  };
}
