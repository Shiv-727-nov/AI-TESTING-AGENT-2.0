/* ================================================================
   Execution service — Phase 2 /api/v1 backend integration.

   All endpoints live under the authenticated `/api/v1` router (`app/api/v1/execution.py`)
   and proxy through `next.config.mjs` with Bearer token auth via `client.ts`:

     GET  /api/v1/projects/{id}/execution/config
     PUT  /api/v1/projects/{id}/execution/config
     GET  /api/v1/projects/{id}/execution/readiness
     POST /api/v1/projects/{id}/tests/execute
     GET  /api/v1/projects/{id}/tests/executions
     GET  /api/v1/projects/{id}/tests/executions/{run_id}
     GET  /api/v1/projects/{id}/execution/developer-report
   ================================================================ */

import { ApiError, apiGet, apiPost, apiPut } from '../client';
import type {
  DeveloperReportResponse,
  ExecutionConfigResponse,
  ExecutionReadinessResponse,
  ExecutionRunListResponse,
  ExecutionRunRecord,
  ExecutionSettings,
  SaveExecutionConfigResponse,
} from '../../types';

const UUID_RE =
  /^[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i;

export function isUuid(value: string): boolean {
  return UUID_RE.test(value);
}

/**
 * Extract an `http://` or `https://` origin (scheme + host[:port]) for
 * `ExecutionSettings.base_url_override`, which rejects paths, queries,
 * and fragments. Returns `null` when empty or not a valid http(s) URL.
 */
export function toOriginOrNull(rawUrl: string | undefined | null): string | null {
  const trimmed = (rawUrl ?? '').trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return null;
    }
    return parsed.origin;
  } catch {
    return null;
  }
}

/**
 * Normalise an evidence screenshot/artifact path so browser loads always stay
 * relative to Next.js's `/evidence/:path*` proxy (`next.config.mjs`) or keep
 * explicit non-local http(s) URLs. Avoids dead `:8000` direct links when
 * `backend-execution` sits behind `app/` and `BearerAuthMiddleware`.
 */
export function resolveEvidenceUrl(rawPath: string | undefined | null): string {
  const trimmed = (rawPath ?? '').trim();
  if (!trimmed) return '';
  if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
    try {
      const parsed = new URL(trimmed);
      if (parsed.pathname.startsWith('/evidence/')) {
        return `${parsed.pathname}${parsed.search}`;
      }
    } catch {
      return trimmed;
    }
    return trimmed;
  }
  const normalized = trimmed.startsWith('/') ? trimmed : `/${trimmed}`;
  if (normalized.startsWith('/evidence/')) {
    return normalized;
  }
  return `/evidence/${normalized.replace(/^\/+/, '')}`;
}

async function orNullOn404<T>(promise: Promise<T>): Promise<T | null> {
  try {
    return await promise;
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
}

/**
 * Read the project's persisted execution configuration and runner capabilities.
 * Returns `null` on 404 (no such project).
 */
export async function getExecutionConfig(
  projectId: string,
): Promise<ExecutionConfigResponse | null> {
  return orNullOn404(
    apiGet<ExecutionConfigResponse>(`/projects/${projectId}/execution/config`),
  );
}

/**
 * Persist execution configuration for a project via `PUT .../execution/config`.
 */
export async function saveExecutionConfig(
  projectId: string,
  settings: ExecutionSettings,
): Promise<SaveExecutionConfigResponse> {
  return apiPut<SaveExecutionConfigResponse>(
    `/projects/${projectId}/execution/config`,
    settings,
  );
}

/**
 * Read the pre-run readiness report (`GET .../execution/readiness`).
 * Returns `null` on 404 (missing project or no approved test suite yet).
 */
export async function getExecutionReadiness(
  projectId: string,
): Promise<ExecutionReadinessResponse | null> {
  return orNullOn404(
    apiGet<ExecutionReadinessResponse>(`/projects/${projectId}/execution/readiness`),
  );
}

/**
 * Dispatch an execution run of the approved suite's eligible cases (`POST .../tests/execute`).
 * Sends no request body; `?include_exploratory=` overrides the saved tier only when set.
 */
export async function executeApprovedTests(
  projectId: string,
  options?: { include_exploratory?: boolean },
): Promise<ExecutionRunRecord> {
  const qs =
    typeof options?.include_exploratory === 'boolean'
      ? `?include_exploratory=${options.include_exploratory ? 'true' : 'false'}`
      : '';
  return apiPost<ExecutionRunRecord>(`/projects/${projectId}/tests/execute${qs}`);
}

/**
 * List recorded execution runs of a project, newest first (`GET .../tests/executions`).
 */
export async function listExecutionRuns(
  projectId: string,
  options?: { suite_version_no?: number; limit?: number; offset?: number },
): Promise<ExecutionRunListResponse> {
  const params = new URLSearchParams();
  if (typeof options?.suite_version_no === 'number') {
    params.set('suite_version_no', String(options.suite_version_no));
  }
  if (typeof options?.limit === 'number') {
    params.set('limit', String(options.limit));
  }
  if (typeof options?.offset === 'number') {
    params.set('offset', String(options.offset));
  }
  const suffix = params.toString() ? `?${params.toString()}` : '';
  return apiGet<ExecutionRunListResponse>(`/projects/${projectId}/tests/executions${suffix}`);
}

/**
 * Fetch one persisted execution run by ID (`GET .../tests/executions/{run_id}`).
 * Returns `null` on 404.
 */
export async function getExecutionRun(
  projectId: string,
  runId: string,
): Promise<ExecutionRunRecord | null> {
  return orNullOn404(
    apiGet<ExecutionRunRecord>(`/projects/${projectId}/tests/executions/${runId}`),
  );
}

/**
 * Fetch the developer report (`GET .../execution/developer-report`), pinned to
 * `run_id` when specified or the latest run of the approved suite version.
 * Returns `null` on 404 (no project, no approved suite, or unknown run_id).
 */
export async function getDeveloperReport(
  projectId: string,
  options?: { run_id?: string | null },
): Promise<DeveloperReportResponse | null> {
  const suffix = options?.run_id
    ? `?run_id=${encodeURIComponent(options.run_id)}`
    : '';
  return orNullOn404(
    apiGet<DeveloperReportResponse>(
      `/projects/${projectId}/execution/developer-report${suffix}`,
    ),
  );
}
