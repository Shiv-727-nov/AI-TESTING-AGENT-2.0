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

import { ApiError, apiGet, apiPut, executionGet, executionPost } from '../client';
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

/** Statuses `GET /runs/{run_id}` uses once the worker has stopped. */
const TERMINAL_RUN_STATUSES = new Set([
  'completed',
  'partial',
  'failed',
  'cancelled',
  'interrupted',
]);

export function isTerminalRunStatus(status: string): boolean {
  return TERMINAL_RUN_STATUSES.has(status);
}

export interface ExecutionRunAccepted {
  run_id: string;
  status: string;
  stage?: string;
  status_url: string;
  report_url: string;
  hitl_access_token?: string;
}

export interface HitlSessionSummary {
  session_id: string;
  test_id: string;
  browser?: string;
  page_url?: string;
  challenge_kind?: string;
  prompt_message?: string;
  status: string;
  occurred?: boolean;
  verification_succeeded?: boolean;
  resumed?: boolean;
}

export interface LiveFrameMeta {
  seq: number;
  test_id: string;
  step: string;
  page_url: string;
  browser: string;
  updated_at?: number;
}

export interface ExecutionRunStatus {
  run_id?: string;
  status: string;
  stage?: string;
  error_summary?: string;
  has_report?: boolean;
  lineage?: {
    parent_run_id?: string | null;
    baseline_run_id?: string | null;
    iteration_no?: number | null;
    suite_version_no?: number | null;
    selection_mode?: string | null;
  };
  hitl_sessions?: HitlSessionSummary[];
  live_frame?: LiveFrameMeta;
  live_playwright_results?: Array<{
    test_id: string;
    name?: string;
    browser?: string;
    status: string;
    error?: string;
    duration_ms?: number;
    failure_classification?: string;
    steps?: Array<{ step: number | string; action: string; status: string; error?: string }>;
    screenshots?: string[];
  }>;
}

export type PlaywrightRowStatus = 'passed' | 'failed' | 'blocked' | 'skipped';

export function normalizePlaywrightRowStatus(raw: unknown): PlaywrightRowStatus {
  const cleaned = typeof raw === 'string' ? raw.trim().toLowerCase() : '';
  if (cleaned === 'passed') return 'passed';
  if (cleaned === 'blocked') return 'blocked';
  if (cleaned === 'skipped') return 'skipped';
  return 'failed';
}

export interface PlaywrightEvidenceRow {
  test_id: string;
  name: string;
  status: PlaywrightRowStatus;
  failure_classification?: string;
  blocked_reason?: string;
  error?: string;
  steps: Array<{ step: number | string; action: string; status: string; error?: string }>;
  screenshots: string[];
  video_url?: string;
}

export interface EngineEvidence {
  status: string;
  engine_mode: string;
  error?: string;
  findings?: number;
}

export interface InterpretedExecutionReport {
  /** True only when the report actually contained a `details.playwright` array. */
  hasPlaywright: boolean;
  playwright: PlaywrightEvidenceRow[];
  passed: number;
  failed: number;
  blocked: number;
  skipped: number;
  api: {
    total_run: number;
    passed: number;
    failed: number;
    results: Array<Record<string, unknown>>;
  } | null;
  k6: EngineEvidence | null;
  security: EngineEvidence | null;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function engineEvidence(value: unknown, findingsKey?: string): EngineEvidence | null {
  const row = asRecord(value);
  if (!row) return null;
  const findingsRaw = findingsKey ? row[findingsKey] : undefined;
  const findings = Array.isArray(findingsRaw) ? findingsRaw.length : undefined;
  const error = typeof row.error === 'string' && row.error ? row.error : undefined;
  return {
    status: typeof row.status === 'string' ? row.status : 'unknown',
    engine_mode: typeof row.engine_mode === 'string' ? row.engine_mode : 'unknown',
    error,
    findings,
  };
}

/**
 * Read a `GET /runs/{run_id}/report` body.
 *
 * A missing Playwright list is not a pass. Callers must surface that as an
 * error instead of marking the queued cases `passed`.
 */
export function interpretExecutionReport(report: unknown): InterpretedExecutionReport {
  const data = asRecord(report) ?? {};
  const details = asRecord(data.details);
  const rawList = details && Array.isArray(details.playwright)
    ? details.playwright
    : Array.isArray(data.playwright)
      ? data.playwright
      : null;

  const playwright: PlaywrightEvidenceRow[] = [];
  if (rawList) {
    for (const item of rawList) {
      const run = asRecord(item);
      if (!run) continue;
      const steps = Array.isArray(run.steps)
        ? run.steps.map((step, index) => {
            const stepObj = asRecord(step);
            return {
              step: stepObj && (typeof stepObj.step === 'number' || typeof stepObj.step === 'string')
                ? stepObj.step
                : index + 1,
              action: stepObj
                ? String(stepObj.action || 'step')
                : typeof step === 'string'
                  ? step
                  : 'step',
              status: stepObj && typeof stepObj.status === 'string' ? stepObj.status : 'failed',
              error: stepObj && typeof stepObj.error === 'string' ? stepObj.error : undefined,
            };
          })
        : [];
      playwright.push({
        test_id: String(run.test_id || ''),
        name: String(run.name || run.test_id || ''),
        status: normalizePlaywrightRowStatus(run.status),
        failure_classification:
          typeof run.failure_classification === 'string' ? run.failure_classification : undefined,
        blocked_reason: typeof run.blocked_reason === 'string' ? run.blocked_reason : undefined,
        error: typeof run.error === 'string' ? run.error : undefined,
        steps,
        screenshots: Array.isArray(run.screenshots)
          ? run.screenshots.filter((shot): shot is string => typeof shot === 'string')
          : [],
        video_url: typeof run.video_url === 'string' ? run.video_url : undefined,
      });
    }
  }

  const apiRaw = asRecord(details?.api) ?? asRecord(data.api);
  const apiResults = apiRaw && Array.isArray(apiRaw.results)
    ? apiRaw.results.filter((row): row is Record<string, unknown> => !!asRecord(row))
    : [];
  const api = apiRaw && apiResults.length > 0
    ? {
        total_run: typeof apiRaw.total_run === 'number' ? apiRaw.total_run : apiResults.length,
        passed:
          typeof apiRaw.passed === 'number'
            ? apiRaw.passed
            : apiResults.filter((row) => row.status === 'passed').length,
        failed:
          typeof apiRaw.failed === 'number'
            ? apiRaw.failed
            : apiResults.filter((row) => row.status === 'failed').length,
        results: apiResults,
      }
    : null;

  return {
    hasPlaywright: rawList !== null,
    playwright,
    passed: playwright.filter((row) => row.status === 'passed').length,
    failed: playwright.filter((row) => row.status === 'failed').length,
    blocked: playwright.filter((row) => row.status === 'blocked').length,
    skipped: playwright.filter((row) => row.status === 'skipped').length,
    api,
    k6: engineEvidence(details?.k6 ?? data.k6),
    security: engineEvidence(details?.zap ?? data.zap, 'findings'),
  };
}

/**
 * Queue Playwright + k6 + the passive HTTP security audit on `backend-execution`.
 * The Next rewrite sends this to `EXECUTION_URL` (`http://127.0.0.1:8000` by default).
 */
export async function startExecutionRun(
  payload: Record<string, unknown>,
  signal?: AbortSignal,
): Promise<ExecutionRunAccepted> {
  const data = await executionPost<Record<string, unknown>>('/runs', payload, signal);
  const runId = typeof data.run_id === 'string' ? data.run_id.trim() : '';
  if (!runId) {
    throw new Error(
      'POST /runs did not return a run_id. The execution service did not accept the run.',
    );
  }
  return {
    run_id: runId,
    status: typeof data.status === 'string' ? data.status : 'queued',
    stage: typeof data.stage === 'string' ? data.stage : undefined,
    status_url: typeof data.status_url === 'string' ? data.status_url : `/runs/${runId}`,
    report_url:
      typeof data.report_url === 'string' ? data.report_url : `/runs/${runId}/report`,
    hitl_access_token:
      typeof data.hitl_access_token === 'string' ? data.hitl_access_token : undefined,
  };
}

export async function getExecutionRun(
  runId: string,
  signal?: AbortSignal,
): Promise<ExecutionRunStatus> {
  const data = await executionGet<Record<string, unknown>>(
    `/runs/${encodeURIComponent(runId)}`,
    signal,
  );
  return {
    run_id: typeof data.run_id === 'string' ? data.run_id : runId,
    status: typeof data.status === 'string' ? data.status : '',
    stage: typeof data.stage === 'string' ? data.stage : undefined,
    error_summary: typeof data.error_summary === 'string' ? data.error_summary : undefined,
    has_report: 'report' in data ? Boolean(data.report) : undefined,
    lineage:
      data.lineage && typeof data.lineage === 'object'
        ? (data.lineage as ExecutionRunStatus['lineage'])
        : undefined,
    hitl_sessions: Array.isArray(data.hitl_sessions)
      ? (data.hitl_sessions as HitlSessionSummary[])
      : undefined,
    live_frame:
      data.live_frame && typeof data.live_frame === 'object'
        ? (data.live_frame as LiveFrameMeta)
        : undefined,
    live_playwright_results: Array.isArray(data.live_playwright_results)
      ? (data.live_playwright_results as ExecutionRunStatus['live_playwright_results'])
      : undefined,
  };
}

export async function listExecutionRuns(
  limit = 5,
  signal?: AbortSignal,
): Promise<
  Array<{
    run_id: string;
    status: string;
    stage?: string;
    app_url?: string;
    has_report?: boolean;
    created_at?: string | null;
    lineage?: ExecutionRunStatus['lineage'];
  }>
> {
  const data = await executionGet<{ runs?: unknown[] }>(
    `/runs?limit=${encodeURIComponent(String(limit))}`,
    signal,
  );
  if (!Array.isArray(data?.runs)) return [];
  return data.runs.filter(
    (
      item,
    ): item is {
      run_id: string;
      status: string;
      stage?: string;
      app_url?: string;
      has_report?: boolean;
      created_at?: string | null;
      lineage?: ExecutionRunStatus['lineage'];
    } =>
      Boolean(item && typeof item === 'object' && typeof (item as { run_id?: unknown }).run_id === 'string'),
  );
}

export async function getExecutionReport(
  runId: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  return executionGet<Record<string, unknown>>(
    `/runs/${encodeURIComponent(runId)}/report`,
    signal,
  );
}

export async function cancelExecutionRun(runId: string): Promise<void> {
  await executionPost(`/runs/${encodeURIComponent(runId)}/cancel`, {});
}
