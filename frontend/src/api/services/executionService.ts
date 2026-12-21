/* ================================================================
   Execution service — M8 execution configuration API integration.

   Uses the production execution router under `/api/v1`:

     GET  /api/v1/projects/{id}/execution/config
     PUT  /api/v1/projects/{id}/execution/config

   `ExecutionSettings` on the backend (`app/execution/configuration.py`)
   sets `extra="forbid"` and accepts only:
     - `base_url_override` (http/https origin only, no path/query/fragment)
     - `include_exploratory`
     - `timeout_seconds`
     - `max_concurrency`
     - `environment_label`
     - `updated_by`

   Runner-specific inputs for the standalone execution runner
   (`testCases`, `api_tests`, `virtualUsers`, `duration`, etc.) are not
   persisted by this endpoint and remain scoped to the client handoff.
   ================================================================ */

import { ApiError, apiGet, apiPut } from '../client';
import type {
  ExecutionConfigResponse,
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
 * Read the project's persisted execution configuration and runner capabilities.
 * Returns `null` on 404 (no such project).
 */
export async function getExecutionConfig(
  projectId: string,
): Promise<ExecutionConfigResponse | null> {
  try {
    return await apiGet<ExecutionConfigResponse>(
      `/projects/${projectId}/execution/config`,
    );
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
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
