/* ================================================================
   Test service — M5/M6 API integration.

   The endpoints this uses, verified against the live OpenAPI document:

     GET  /api/v1/projects/{id}/tests/preflight     free — no provider call
     POST /api/v1/projects/{id}/tests               PAID — 1-2 LLM calls
     GET  /api/v1/projects/{id}/tests
     GET  /api/v1/projects/{id}/tests/versions
     GET  /api/v1/projects/{id}/tests/versions/{version_no}
     POST /api/v1/projects/{id}/tests/versions      human edit -> new version
     POST /api/v1/projects/{id}/tests/approvals
     GET  /api/v1/projects/{id}/tests/approved
     GET  /api/v1/projects/{id}/tests/export        .xlsx download

   Shapes are re-exported from `../../types`, which mirrors
   `app/testgen/schemas.py`. They used to be declared here as a second,
   narrower copy; the copy was missing `quality_warnings`,
   `coverage_scope`, `flow_version_id` and `flow_version_no`, and typed
   `traceability` as `unknown`, so a caller could not tell a clean run
   from one with findings.
   ================================================================ */

import { ApiError, apiGet, apiGetBlob, apiPost, apiUrl } from '../client';
import type {
  ExecutionExport,
  ApprovedTestSuiteDetail,
  FlowEvidenceMap,
  GenerateTestsRequest,
  GenerateTestsResponse,
  ReviewAction,
  SourceRef,
  TestGenPreflight,
  TestSuite,
  TestSuiteApprovalResponse,
  TestSuiteVersionDetail,
  TestSuiteVersionSummary,
} from '../../types';

export type {
  ApprovedTestSuiteDetail,
  GenerateTestsResponse,
  TestGenPreflight,
  TestSuiteApprovalResponse,
  TestSuiteVersionDetail,
  TestSuiteVersionSummary,
};

async function orNull<T>(promise: Promise<T>): Promise<T | null> {
  try {
    return await promise;
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
}

// --- reads (free) -------------------------------------------------------------

/** The current suite version, or null when none has been generated yet. */
export async function getCurrentTestSuite(
  projectId: string,
): Promise<TestSuiteVersionDetail | null> {
  return orNull(apiGet<TestSuiteVersionDetail>(`/projects/${projectId}/tests`));
}

/** A project with no generated suite gets an empty list, not a 404. */
export async function getTestSuiteVersions(
  projectId: string,
): Promise<TestSuiteVersionSummary[]> {
  return (await orNull(
    apiGet<TestSuiteVersionSummary[]>(`/projects/${projectId}/tests/versions`),
  )) ?? [];
}

export async function getTestSuiteVersion(
  projectId: string,
  versionNo: number,
): Promise<TestSuiteVersionDetail> {
  return apiGet<TestSuiteVersionDetail>(`/projects/${projectId}/tests/versions/${versionNo}`);
}

/** The approved suite, or null when approval has not happened yet. */
export async function getApprovedTestSuite(
  projectId: string,
): Promise<ApprovedTestSuiteDetail | null> {
  return orNull(apiGet<ApprovedTestSuiteDetail>(`/projects/${projectId}/tests/approved`));
}

/**
 * Whether tests can be generated for this project, and what it would
 * cost. **No provider call, nothing reserved, nothing written.**
 *
 * This is the honest answer to "how many screens can one request
 * cover?", and the reason this screen no longer hardcodes a limit:
 * `max_screens_per_request`, `required_total_cases` and
 * `max_total_cases` all come from the backend's own configuration.
 *
 * `null` for a 404, which means either no such project or — the usual
 * case — no approved flow to generate against yet.
 */
export async function getTestGenPreflight(
  projectId: string,
): Promise<TestGenPreflight | null> {
  return orNull(apiGet<TestGenPreflight>(`/projects/${projectId}/tests/preflight`));
}

/** Resolved evidence for one stored suite version, for the trace panel. */
export async function getTestEvidence(
  projectId: string,
  versionNo: number,
): Promise<FlowEvidenceMap | null> {
  return orNull(
    apiGet<FlowEvidenceMap>(`/projects/${projectId}/evidence/tests/versions/${versionNo}`),
  );
}

// --- the paid step ------------------------------------------------------------

/**
 * Generate a suite from the approved flow. **This spends money**: one
 * Gemini call, plus at most one bounded repair.
 *
 * Only ever called from an explicit user action, and never from an
 * effect, a retry or a refresh.
 *
 * `screen_ids` narrows the request to a subset of the approved flow's
 * screens. It must be stated — nothing is chosen on the caller's behalf
 * — and a screen the approved flow does not declare is a 422 before any
 * provider call. The resulting version records what it covers, so a
 * partial suite can never be read as covering the whole flow.
 */
export async function generateTests(
  projectId: string,
  body: GenerateTestsRequest = {},
): Promise<GenerateTestsResponse> {
  return apiPost<GenerateTestsResponse>(`/projects/${projectId}/tests`, body);
}

// --- human review (free) ------------------------------------------------------

/**
 * Submit an edited suite as a new version.
 *
 * The whole suite is sent, not a patch — the backend accepts or refuses
 * it whole and never trims a case on the reviewer's behalf.
 * `base_version_no` is the version being edited; a 409 means someone
 * else moved it first.
 *
 * The suite must be the artifact as the backend returned it, with only
 * the edited fields changed. `TestSuite` forbids unknown keys *and* the
 * traceability check refuses an edit that silently drops source refs the
 * parent carried, so rebuilding a case from a screen's own row shape is
 * a 422 waiting to happen.
 */
export async function saveTestSuiteEdit(
  projectId: string,
  body: { test_suite: TestSuite; base_version_no: number; created_by?: string },
): Promise<TestSuiteVersionDetail> {
  return apiPost<TestSuiteVersionDetail>(`/projects/${projectId}/tests/versions`, body);
}

/**
 * Approve, reject or request changes on one exact suite version.
 *
 * Approving re-applies the per-screen minimum and the quality gate, so
 * it can be refused with 422 even though the version saved cleanly —
 * that is the gate working, not a bug. Rejecting applies no gate.
 */
export async function approveTestSuite(
  projectId: string,
  body: {
    version_no: number;
    action: ReviewAction;
    actor: string;
    comment?: string;
  },
): Promise<TestSuiteApprovalResponse> {
  return apiPost<TestSuiteApprovalResponse>(`/projects/${projectId}/tests/approvals`, body);
}

// --- export -------------------------------------------------------------------

/**
 * The approved suite in the **execution-export** shape.
 *
 * One object per case carrying every field an executor needs: `id`, `name`,
 * `url`, `screen_id`, `preconditions`, `authentication`, `test_data`,
 * `steps` (each with a Playwright `selector`, a `value`, its screen and its
 * evidence), `expected` as typed assertions, `source_refs` and
 * `execution_readiness`.
 *
 * **Not the same artifact as `/tests/approved`.** That one is the authoring
 * contract a reviewer signs off - prose actions, a control's name, a prose
 * expected result - and is deliberately not executable. Downloading it and
 * finding no selectors is the defect this exists to fix.
 *
 * Built from the same conversion the dispatch makes, so an exported case and
 * the case a run would send cannot differ.
 */
export async function getExecutionExport(projectId: string): Promise<ExecutionExport> {
  return apiGet<ExecutionExport>(`/projects/${projectId}/tests/execution-export`);
}

/** The download URL for the approved suite's workbook. */
export function testSuiteExportUrl(projectId: string): string {
  return apiUrl(`/projects/${projectId}/tests/export`);
}

/**
 * Download the approved suite as .xlsx.
 *
 * Exports the **approved** version, not the newest: if a suite has been
 * edited since approval, the signed-off artifact is what ships.
 */
export async function downloadTestSuiteExport(
  projectId: string,
  filename = 'test-suite.xlsx',
): Promise<void> {
  const blob = await apiGetBlob(`/projects/${projectId}/tests/export`);
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

/** Every source segment a case cites, de-duplicated, for the trace panel. */
export function citedSegmentIds(refs: SourceRef[] | undefined): string[] {
  return [...new Set((refs ?? []).map(ref => ref.segment_id))];
}
