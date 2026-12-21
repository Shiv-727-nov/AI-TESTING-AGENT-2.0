/* ================================================================
   Coverage, as four separate measurements.

   The backend keeps them apart on purpose, and conflating them is a
   mistake this project has already made once: the approved mini-PDF flow
   reports **100% claim coverage** and **54.84% segment citation
   coverage** at the same time, from 17 of 31 segments cited. A screen
   that shows one percentage and calls it "source coverage" is reporting
   something nobody measured.

   What each one answers:

     claim coverage              of the claims the flow makes, how many
                                 cite a segment. 100% means the flow is
                                 fully attributed; it says nothing about
                                 what the flow left out.
                                 -> TraceabilityCoverage.claim_coverage

     segment citation coverage   of the segments offered, how many are
                                 cited. Deliberately NOT a quality
                                 measure: driving it to 100% would mean
                                 citing a page footer as an application
                                 rule.
                                 -> SourceCoverageReport.segment_citation_coverage

     requirement coverage        of the segments whose role means the
                                 flow owed something, how many are cited.
                                 This is the one that is a finding.
                                 -> SourceCoverageReport.requirement_coverage

     test coverage               which screens a generated suite covers.
                                 A different artifact entirely.
                                 -> CoverageScopeReport

   Pure: type-only imports, no fetch, no React. Unit-tested offline.
   ================================================================ */

import type {
  CoverageScopeReport,
  SourceCoverageReport,
  TraceabilityCoverage,
} from '../types';

export interface CoverageMetric {
  key: string;
  label: string;
  /** A ratio in 0..1, or null when the backend did not report it. */
  ratio: number | null;
  /** "17 of 31 segments" — the counts the ratio came from. */
  detail: string;
  /** What this number actually answers. Shown, not just commented. */
  meaning: string;
}

export function formatRatio(ratio: number | null | undefined): string {
  if (ratio === null || ratio === undefined || Number.isNaN(ratio)) return '—';
  return `${(ratio * 100).toFixed(2).replace(/\.00$/, '')}%`;
}

/**
 * The claim-level metric, from a traceability report.
 *
 * Reported on its own because it is the only coverage figure a
 * reconstruction response carries, and because it is the one most easily
 * mistaken for the others.
 */
export function claimCoverageMetric(
  coverage: TraceabilityCoverage | undefined | null,
): CoverageMetric {
  return {
    key: 'claim_coverage',
    label: 'Claim coverage',
    ratio: coverage ? coverage.claim_coverage : null,
    detail: coverage
      ? `${coverage.claims_with_refs} of ${coverage.claim_count} claims cite a segment`
      : 'not reported',
    meaning:
      'Of the claims this flow makes, how many are attributed to a source segment. It does not say what the source contained and the flow left out.',
  };
}

/**
 * Every metric a source-coverage report carries, each under its own
 * name, with the counts it was computed from.
 *
 * Deliberately returns a list rather than one headline number: there is
 * no single honest headline.
 */
export function coverageMetrics(
  report: SourceCoverageReport | null | undefined,
  traceability?: TraceabilityCoverage | null,
): CoverageMetric[] {
  const metrics: CoverageMetric[] = [];

  if (traceability) metrics.push(claimCoverageMetric(traceability));

  if (report) {
    metrics.push({
      key: 'segment_citation_coverage',
      label: 'Segment citation coverage',
      ratio: report.segment_citation_coverage,
      detail: `${report.cited_count} of ${report.segment_count} source segments cited`,
      meaning:
        'Of the segments offered to the model, how many the flow cites. Not a quality measure: a page header or a footer is not something a flow should cite.',
    });
    metrics.push({
      key: 'requirement_coverage',
      label: 'Requirement coverage',
      ratio: report.requirement_coverage,
      detail:
        report.substantive_count > 0
          ? `${report.substantive_count - report.uncovered_requirement_ids.length} of ${report.substantive_count} substantive segments cited`
          : 'no substantive segments in this source',
      meaning:
        'Of the segments whose role means the flow owed something — requirement, rule, workflow — how many are cited. This is the one that is a review finding.',
    });
  }

  return metrics;
}

/** The test-side metric. A different artifact, so a different function. */
export function testCoverageMetric(
  scope: CoverageScopeReport | null | undefined,
): CoverageMetric | null {
  if (!scope) return null;
  const ratio =
    scope.flow_screen_count > 0
      ? scope.covered_screen_count / scope.flow_screen_count
      : null;
  return {
    key: 'test_coverage',
    label: 'Screen coverage of this suite',
    ratio,
    detail: `${scope.covered_screen_count} of ${scope.flow_screen_count} approved-flow screens have tests`,
    meaning:
      scope.partial
        ? 'This suite is partial: the approved flow has screens it does not cover. It must not be read as testing the whole flow.'
        : 'This suite covers every screen of the approved flow it was generated against.',
  };
}

/**
 * The warnings a source-coverage report produced, as-is.
 *
 * Advisory by construction — the endpoint contacts no provider, writes
 * nothing, and cannot fail a flow. A missing requirement is a review
 * finding, acted on through the ordinary edit/approve workflow.
 */
export function coverageWarnings(
  report: SourceCoverageReport | null | undefined,
): string[] {
  return report?.warnings ?? [];
}

/** Role counts, ordered so the roles the flow owes come first. */
const ROLE_ORDER = [
  'requirement',
  'rule',
  'workflow',
  'test_constraint',
  'negative_scope',
  'acceptance',
  'interpretation',
  'boilerplate',
  'unclassified',
];

export function orderedRoles(
  roles: Record<string, number> | undefined,
): { role: string; count: number; flowOwes: boolean }[] {
  if (!roles) return [];
  const owed = new Set(['requirement', 'rule', 'workflow']);
  const known = ROLE_ORDER.filter((role) => roles[role] !== undefined);
  const extra = Object.keys(roles)
    .filter((role) => !ROLE_ORDER.includes(role))
    .sort();
  return [...known, ...extra].map((role) => ({
    role,
    count: roles[role],
    flowOwes: owed.has(role),
  }));
}
