/* ================================================================
   Project stage and the dashboard counts (review item R-31).

   The backend's `ProjectStatus` (app/models/enums.py) is:

     draft, inputs_ready, flow_generating, flow_review, flow_approved,
     tests_generating, tests_review, tests_approved, exported

   The dashboard used to count "completed" as `completed || export_ready` —
   two values that exist only in the frontend's own `ProjectStatus` union and
   that the stage derivation never produced, so the card was always 0.

   The stage is still derived mostly from the artifacts that exist rather
   than the status column, because the backend only advances that column as
   far as `flow_review` (`app.flow.service` sets `flow_generating` and
   `flow_review`; nothing later writes it). The two terminal values are
   honoured whenever the backend does report them, so "completed" counts
   projects whose suite is approved (`tests_approved`) or exported
   (`exported`), and nothing else.
   ================================================================ */

import type { Project, ProjectOut, ProjectStatus } from '../types';

/** The values of the backend's `ProjectStatus` enum. */
export const BACKEND_PROJECT_STATUSES = [
  'draft',
  'inputs_ready',
  'flow_generating',
  'flow_review',
  'flow_approved',
  'tests_generating',
  'tests_review',
  'tests_approved',
  'exported',
] as const;

export type BackendProjectStatus = (typeof BACKEND_PROJECT_STATUSES)[number];

type StageInput = Pick<
  ProjectOut,
  'status' | 'document_count' | 'screen_count' | 'test_count'
>;

/** Which stage a project has reached, for routing and the badge. */
export function deriveStatus(row: StageInput): ProjectStatus {
  switch (row.status) {
    case 'flow_generating':
    case 'tests_generating':
      // A run in flight has no artifact to count yet.
      return 'processing';
    case 'exported':
      return 'completed';
    case 'tests_approved':
      return 'export_ready';
    default:
      break;
  }
  if (row.test_count > 0) return 'test_review';
  if (row.screen_count > 0) return 'flow_review';
  if (row.document_count > 0) return 'ingesting';
  return 'draft';
}

export interface DashboardStats {
  total: number;
  inReview: number;
  processing: number;
  completed: number;
}

/** The four dashboard cards, from the derived stage of each project. */
export function dashboardStats(projects: Pick<Project, 'status'>[]): DashboardStats {
  const stats: DashboardStats = { total: projects.length, inReview: 0, processing: 0, completed: 0 };
  for (const project of projects) {
    switch (project.status) {
      case 'flow_review':
      case 'test_review':
        stats.inReview += 1;
        break;
      case 'processing':
      case 'ingesting':
        stats.processing += 1;
        break;
      case 'export_ready':
      case 'completed':
        stats.completed += 1;
        break;
      default:
        break;
    }
  }
  return stats;
}

/**
 * Where a dashboard row should open.
 *
 * A project with documents but no flow belongs on its sources screen,
 * where its segment count is verifiable before anything is spent; an
 * approved or exported suite belongs on the export screen.
 */
export function nextStepFor(project: Pick<Project, 'id' | 'status'>): string {
  switch (project.status) {
    case 'processing':
      return `/projects/${project.id}/processing`;
    case 'flow_review':
      return `/projects/${project.id}/flow-review`;
    case 'test_review':
      return `/projects/${project.id}/test-review`;
    case 'export_ready':
    case 'completed':
      return `/projects/${project.id}/export`;
    default:
      return `/projects/${project.id}/sources`;
  }
}
