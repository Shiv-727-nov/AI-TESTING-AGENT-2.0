/* ================================================================
   Project stage and dashboard counts (review item R-31).

   The "Completed" card was always 0: it counted `completed` and
   `export_ready`, which the stage derivation could never produce, and
   ignored the backend's real terminal statuses (`tests_approved`,
   `exported` in app/models/enums.py).
   ================================================================ */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  BACKEND_PROJECT_STATUSES,
  dashboardStats,
  deriveStatus,
  nextStepFor,
} from '../src/lib/projectStatus.ts';
import type { ProjectStatus } from '../src/types/index.ts';

const EMPTY = { document_count: 0, screen_count: 0, test_count: 0 };

test('the backend terminal statuses count as completed', () => {
  const stages = ['exported', 'tests_approved'].map((status) => deriveStatus({ status, ...EMPTY }));
  assert.deepEqual(stages, ['completed', 'export_ready']);
  assert.equal(dashboardStats(stages.map((status) => ({ status }))).completed, 2);
});

test('a terminal status wins over the artifact counts', () => {
  // An exported project has tests; it must not be shown as still in review.
  assert.equal(
    deriveStatus({ status: 'exported', document_count: 3, screen_count: 4, test_count: 12 }),
    'completed',
  );
});

test('a run in flight is processing whatever exists already', () => {
  for (const status of ['flow_generating', 'tests_generating']) {
    assert.equal(deriveStatus({ status, document_count: 2, screen_count: 5, test_count: 9 }), 'processing');
  }
});

test('other statuses fall back to the artifacts, because the column stops at flow_review', () => {
  // The backend only ever writes flow_generating and flow_review, so a
  // project whose tests exist still reports flow_review.
  assert.equal(deriveStatus({ status: 'flow_review', document_count: 1, screen_count: 3, test_count: 8 }), 'test_review');
  assert.equal(deriveStatus({ status: 'flow_review', document_count: 1, screen_count: 3, test_count: 0 }), 'flow_review');
  assert.equal(deriveStatus({ status: 'draft', document_count: 1, screen_count: 0, test_count: 0 }), 'ingesting');
  assert.equal(deriveStatus({ status: 'draft', ...EMPTY }), 'draft');
});

test('every backend status maps to a stage the dashboard knows', () => {
  const known: ProjectStatus[] = ['draft', 'ingesting', 'processing', 'flow_review', 'test_review', 'export_ready', 'completed'];
  for (const status of BACKEND_PROJECT_STATUSES) {
    assert.ok(known.includes(deriveStatus({ status, ...EMPTY })), status);
  }
});

test('dashboardStats puts each project in exactly one bucket', () => {
  const statuses: ProjectStatus[] = [
    'draft',
    'ingesting',
    'processing',
    'flow_review',
    'test_review',
    'export_ready',
    'completed',
    'completed',
  ];
  assert.deepEqual(dashboardStats(statuses.map((status) => ({ status }))), {
    total: 8,
    inReview: 2,
    processing: 2,
    completed: 3,
  });
  assert.deepEqual(dashboardStats([]), { total: 0, inReview: 0, processing: 0, completed: 0 });
});

test('a finished project opens on export, an empty one on its sources', () => {
  assert.equal(nextStepFor({ id: 'p1', status: 'completed' }), '/projects/p1/export');
  assert.equal(nextStepFor({ id: 'p1', status: 'export_ready' }), '/projects/p1/export');
  assert.equal(nextStepFor({ id: 'p1', status: 'test_review' }), '/projects/p1/test-review');
  assert.equal(nextStepFor({ id: 'p1', status: 'draft' }), '/projects/p1/sources');
  assert.equal(nextStepFor({ id: 'p1', status: 'ingesting' }), '/projects/p1/sources');
});
