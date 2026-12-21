/* ================================================================
   Flow service — M3/M4 API integration.

   The endpoints this uses, verified against the live OpenAPI document:

     POST /api/v1/projects/{id}/process                  PAID — LLM calls
     GET  /api/v1/projects/{id}/flow
     GET  /api/v1/projects/{id}/flow/versions
     GET  /api/v1/projects/{id}/flow/versions/{version_no}
     GET  /api/v1/projects/{id}/flow/source-coverage      free, advisory
     POST /api/v1/projects/{id}/flow/validate             free, writes nothing
     POST /api/v1/projects/{id}/flow/versions             edit -> new version
     POST /api/v1/projects/{id}/flow/approvals            approve one version
     GET  /api/v1/projects/{id}/flow/approved

   Every call goes through `apiGet`/`apiPost`, so a 409 carries the
   version conflict and a 422 carries the traceability problems with
   their field paths. The previous hand-rolled `fetch` calls threw
   `new Error('Failed to reconstruct flow')` and discarded the payload.
   ================================================================ */

import { ApiError, apiGet, apiPost } from '../client';
import type {
  ApprovedFlowDetail,
  Flow,
  FlowApprovalResponse,
  FlowValidationResponse,
  FlowVersionDetail,
  FlowVersionSummary,
  ReconstructRequest,
  ReconstructResponse,
  ReviewAction,
  SourceCoverageReport,
} from '../../types';

/** `null` for a 404, which is a complete answer to "is there a flow yet?". */
async function orNull<T>(promise: Promise<T>): Promise<T | null> {
  try {
    return await promise;
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
}

// --- reads (free) -------------------------------------------------------------

export async function getCurrentFlow(projectId: string): Promise<FlowVersionDetail | null> {
  return orNull(apiGet<FlowVersionDetail>(`/projects/${projectId}/flow`));
}

export async function getFlowVersions(projectId: string): Promise<FlowVersionSummary[]> {
  return apiGet<FlowVersionSummary[]>(`/projects/${projectId}/flow/versions`);
}

export async function getFlowVersion(
  projectId: string,
  versionNo: number,
): Promise<FlowVersionDetail> {
  return apiGet<FlowVersionDetail>(`/projects/${projectId}/flow/versions/${versionNo}`);
}

/** The approved flow version, or null when nothing has been approved yet. */
export async function getApprovedFlow(projectId: string): Promise<ApprovedFlowDetail | null> {
  return orNull(apiGet<ApprovedFlowDetail>(`/projects/${projectId}/flow/approved`));
}

/**
 * What happened to every source segment, for one flow version.
 *
 * Read-only, free, contacts no provider and **cannot fail a flow**. It
 * reports four separate measurements; see `SourceCoverageReport`.
 * `versionNo` defaults to the current version on the backend side.
 */
export async function getFlowSourceCoverage(
  projectId: string,
  versionNo?: number,
): Promise<SourceCoverageReport | null> {
  const query = versionNo === undefined ? '' : `?version_no=${versionNo}`;
  return orNull(
    apiGet<SourceCoverageReport>(`/projects/${projectId}/flow/source-coverage${query}`),
  );
}

// --- the paid step ------------------------------------------------------------

/**
 * Reconstruct the flow. **This spends money**: one or more Gemini calls.
 *
 * Only ever called from an explicit user action. There is deliberately
 * no retry, no polling and no mount-time trigger anywhere in this app —
 * a re-render must never be able to buy a second reconstruction.
 */
export async function reconstructFlow(
  projectId: string,
  payload: ReconstructRequest = {},
): Promise<ReconstructResponse> {
  return apiPost<ReconstructResponse>(`/projects/${projectId}/process`, payload);
}

// --- human review (free) ------------------------------------------------------

/**
 * Judge a candidate edit without saving it.
 *
 * `ok: false` arrives as **200**, not 422: a dry run that finds problems
 * has succeeded at its job, so a review screen can validate freely
 * without treating an ordinary editing state as a failure.
 */
export async function validateFlowEdit(
  projectId: string,
  body: { flow: Flow; base_version_no: number },
): Promise<FlowValidationResponse> {
  return apiPost<FlowValidationResponse>(`/projects/${projectId}/flow/validate`, body);
}

/**
 * Submit an edited flow as a new version.
 *
 * The whole flow is sent, not a patch. A 409 means the version the
 * reviewer started from is no longer current — someone else saved first.
 */
export async function createFlowVersion(
  projectId: string,
  body: { flow: Flow; base_version_no: number; created_by?: string },
): Promise<FlowVersionDetail> {
  return apiPost<FlowVersionDetail>(`/projects/${projectId}/flow/versions`, body);
}

/**
 * Approve (or reject) one exact flow version. This is the gate test
 * generation reads.
 *
 * The response carries the approval record *and* the version summary it
 * was recorded against, so a caller never has to assume which artifact
 * was signed off.
 */
export async function approveFlow(
  projectId: string,
  body: {
    version_no: number;
    action: ReviewAction;
    actor: string;
    comment?: string;
  },
): Promise<FlowApprovalResponse> {
  return apiPost<FlowApprovalResponse>(`/projects/${projectId}/flow/approvals`, body);
}
