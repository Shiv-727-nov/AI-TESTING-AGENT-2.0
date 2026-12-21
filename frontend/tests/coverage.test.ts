/* ================================================================
   Regression tests for coverage labelling.

   The defect: the UI had no coverage display at all, and the obvious
   way to add one — a single "source coverage" percentage — would
   misreport. The approved mini-PDF flow is the case that proves it:
   100% claim coverage and 54.84% segment citation coverage are both
   true of the same artifact at the same time.

   These tests pin the numbers from that real flow (31 segments, 17
   cited) so a future change that merges the metrics fails here.
   ================================================================ */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  claimCoverageMetric,
  coverageMetrics,
  coverageWarnings,
  formatRatio,
  orderedRoles,
  testCoverageMetric,
} from '../src/lib/coverage.ts';
import type { SourceCoverageReport, TraceabilityCoverage } from '../src/types/index.ts';

/** The approved mini-PDF flow's real figures. */
const MINI_PDF_TRACEABILITY: TraceabilityCoverage = {
  claim_count: 38,
  claims_with_refs: 38,
  claim_coverage: 1.0,
  allowed_segment_count: 31,
  cited_segment_count: 17,
  segment_coverage: 0.5484,
};

const MINI_PDF_COVERAGE: SourceCoverageReport = {
  project_id: 'aa9628e5-3bf4-477e-894f-41565f88fb9d',
  flow_version_id: '8cb6e6f4-5906-4263-9cea-4858f30668d0',
  flow_version_no: 1,
  segment_count: 31,
  cited_count: 17,
  segment_citation_coverage: 0.5484,
  substantive_count: 18,
  requirement_coverage: 0.9444,
  uncovered_requirement_ids: ['doc1-s0021'],
  test_relevant_ids: ['doc1-s0027', 'doc1-s0028'],
  test_relevant_uncited_ids: ['doc1-s0028'],
  needs_review_ids: [],
  roles: {
    requirement: 9,
    rule: 5,
    workflow: 4,
    test_constraint: 2,
    boilerplate: 8,
    interpretation: 3,
  },
  ok: false,
  warnings: ['doc1-s0021: requirement content is not cited by any flow claim - …'],
  metrics_note:
    'claim coverage, segment citation coverage, requirement coverage and test coverage are four different measurements; see app.flow.source_coverage',
};

test('100% claim coverage and 54.84% segment citation coverage are reported separately', () => {
  const metrics = coverageMetrics(MINI_PDF_COVERAGE, MINI_PDF_TRACEABILITY);
  const byKey = Object.fromEntries(metrics.map((m) => [m.key, m]));

  assert.equal(formatRatio(byKey.claim_coverage.ratio), '100%');
  assert.equal(formatRatio(byKey.segment_citation_coverage.ratio), '54.84%');
  assert.equal(formatRatio(byKey.requirement_coverage.ratio), '94.44%');

  // Three distinct metrics, three distinct labels. None of them is
  // called "source coverage" on its own.
  const labels = metrics.map((m) => m.label);
  assert.equal(new Set(labels).size, labels.length);
  assert.ok(labels.includes('Claim coverage'));
  assert.ok(labels.includes('Segment citation coverage'));
  assert.ok(labels.includes('Requirement coverage'));
});

test('each metric states what it measures, and claim coverage disclaims the rest', () => {
  const claim = claimCoverageMetric(MINI_PDF_TRACEABILITY);
  assert.match(claim.meaning, /does not say what the source contained/i);
  assert.equal(claim.detail, '38 of 38 claims cite a segment');

  const metrics = coverageMetrics(MINI_PDF_COVERAGE, null);
  const segment = metrics.find((m) => m.key === 'segment_citation_coverage');
  assert.match(segment?.meaning ?? '', /not a quality measure/i);
  assert.equal(segment?.detail, '17 of 31 source segments cited');

  const requirement = metrics.find((m) => m.key === 'requirement_coverage');
  assert.equal(requirement?.detail, '17 of 18 substantive segments cited');
});

test('claim coverage is omitted, not guessed, when no traceability report is present', () => {
  const metrics = coverageMetrics(MINI_PDF_COVERAGE, null);
  assert.equal(metrics.find((m) => m.key === 'claim_coverage'), undefined);
  assert.equal(formatRatio(claimCoverageMetric(null).ratio), '—');
});

test('no report at all yields no metrics rather than zeroes', () => {
  assert.deepEqual(coverageMetrics(null, null), []);
  assert.deepEqual(coverageWarnings(null), []);
  assert.equal(testCoverageMetric(null), null);
});

test('test coverage is a fourth metric about the suite, not the flow', () => {
  const partial = testCoverageMetric({
    kind: 'screen_subset',
    partial: true,
    flow_screen_count: 3,
    covered_screen_count: 2,
    covered_screen_ids: ['S-01', 'S-02'],
    uncovered_screen_ids: ['S-03'],
  });
  assert.equal(formatRatio(partial?.ratio ?? null), '66.67%');
  assert.match(partial?.meaning ?? '', /partial/i);
  assert.match(partial?.detail ?? '', /2 of 3 approved-flow screens/);

  const whole = testCoverageMetric({
    kind: 'whole_flow',
    partial: false,
    flow_screen_count: 3,
    covered_screen_count: 3,
  });
  assert.equal(formatRatio(whole?.ratio ?? null), '100%');
  assert.match(whole?.meaning ?? '', /every screen/i);
});

test('roles the flow owes are marked, and the rest are not', () => {
  const roles = orderedRoles(MINI_PDF_COVERAGE.roles);
  const owed = roles.filter((r) => r.flowOwes).map((r) => r.role);
  assert.deepEqual(owed, ['requirement', 'rule', 'workflow']);

  // Ordering puts the owed roles first, so a reader sees them before
  // boilerplate counts.
  assert.deepEqual(roles.slice(0, 3).map((r) => r.role), [
    'requirement',
    'rule',
    'workflow',
  ]);
  assert.equal(orderedRoles(undefined).length, 0);
});

test('formatRatio trims a trailing .00 and handles missing values', () => {
  assert.equal(formatRatio(1), '100%');
  assert.equal(formatRatio(0), '0%');
  assert.equal(formatRatio(0.5), '50%');
  assert.equal(formatRatio(0.5484), '54.84%');
  assert.equal(formatRatio(null), '—');
  assert.equal(formatRatio(undefined), '—');
  assert.equal(formatRatio(Number.NaN), '—');
});
