/* ================================================================
   Feedback loop service — bridges Phase 2 execution reports back
   into Phase 1 test generation, plus Before/After run comparison.

   - Phase 2 (proxied straight to backend-execution):
       GET /runs/{runId}/feedback-bundle?selection=failed|passed|all
       GET /runs/compare?before={runA}&after={runB}
   - Phase 1 (proxied under /api/v1):
       POST /api/v1/projects/{projectId}/feedback-loop/upload
       GET  /api/v1/projects/{projectId}/feedback-loop
       GET  /api/v1/projects/{projectId}/feedback-loop/{feedbackId}
       POST /api/v1/projects/{projectId}/feedback-loop/{feedbackId}/generate
   ================================================================ */

import { apiGet, apiPost, executionGet } from '../client';
import type { GenerateTestsResponse } from '../../types';

export type FeedbackSelectionMode = 'failed' | 'passed' | 'all';

export interface RunLineage {
  parent_run_id?: string | null;
  baseline_run_id?: string | null;
  iteration_no?: number | null;
  suite_version_no?: number | null;
  selection_mode?: string | null;
}

export interface EngineCompletionState {
  enabled: boolean;
  status: string;
  engine_mode: string;
  finished: boolean;
}

export interface EngineCompletionSummary {
  all_engines_completed: boolean;
  pending_engines: string[];
  engines: {
    playwright: EngineCompletionState;
    api: EngineCompletionState;
    k6: EngineCompletionState;
    security: EngineCompletionState;
  };
}

export interface FeedbackScreenshotRef {
  test_id: string;
  url: string;
  label?: string | null;
  step?: number | string | null;
}

export interface FeedbackBundle {
  source_run_id: string;
  app_url: string;
  run_status: string;
  completeness_status: string;
  selection_mode: FeedbackSelectionMode;
  iteration_no: number;
  next_iteration_no: number;
  baseline_run_id?: string | null;
  parent_run_id?: string | null;
  suite_version_no?: number | null;
  all_engines_completed: boolean;
  pending_engines: string[];
  engine_completion: Record<string, EngineCompletionState>;
  counts: {
    playwright_total?: number;
    playwright_passed?: number;
    playwright_failed?: number;
    playwright_selected?: number;
    api_total?: number;
    api_passed?: number;
    api_failed?: number;
    api_selected?: number;
    screenshot_count?: number;
    k6_status?: string;
    security_status?: string;
    security_findings_count?: number;
    [key: string]: unknown;
  };
  playwright_cases: Array<Record<string, unknown>>;
  api_cases: Array<Record<string, unknown>>;
  k6_summary: Record<string, unknown>;
  security_summary: Record<string, unknown>;
  screenshots: FeedbackScreenshotRef[];
  source_suite_meta?: Record<string, unknown> | null;
}

export interface FeedbackUploadResponse {
  feedback_id: string;
  project_id: string;
  source_run_id: string;
  selection_mode: FeedbackSelectionMode;
  iteration_no: number;
  next_iteration_no: number;
  baseline_run_id?: string | null;
  all_engines_completed: boolean;
  counts: Record<string, unknown>;
  status: string;
  created_at?: string | null;
}

export interface FeedbackItemDetail {
  feedback_id: string;
  project_id: string;
  source_run_id: string;
  selection_mode: FeedbackSelectionMode;
  iteration_no: number;
  next_iteration_no: number;
  baseline_run_id?: string | null;
  parent_run_id?: string | null;
  all_engines_completed: boolean;
  counts: Record<string, unknown>;
  status: string;
  generated_version_id?: string | null;
  generated_version_no?: number | null;
  generation_run_id?: string | null;
  notes?: string | null;
  created_by?: string | null;
  created_at?: string | null;
  bundle: FeedbackBundle;
  generated_execution_export?: Record<string, unknown> | null;
}

export interface FeedbackGenerateResponse {
  feedback_id: string;
  mode?: 'with_approved_flow' | 'direct_feedback_no_flow';
  generation?: GenerateTestsResponse | null;
  test_suite_version?: GenerateTestsResponse['test_suite_version'] | null;
  processing_run_id?: string | null;
  attached_images_count?: number;
  execution_export_suite?: Record<string, unknown> | null;
}

export type DeltaChange =
  | 'FIXED'
  | 'REGRESSED'
  | 'STILL_FAILING'
  | 'STILL_PASSING'
  | 'NEW'
  | 'REMOVED';

export interface PlaywrightRunDelta {
  key: string;
  test_id: string;
  name: string;
  browser: string;
  change: DeltaChange;
  before_status?: string | null;
  after_status?: string | null;
  before_error?: string | null;
  after_error?: string | null;
  before_failure_classification?: string | null;
  after_failure_classification?: string | null;
  before_duration_ms?: number | null;
  after_duration_ms?: number | null;
  duration_delta_ms?: number | null;
  before_screenshots: string[];
  after_screenshots: string[];
}

export interface SecurityFindingDelta {
  risk_level: string;
  description: string;
  affected_url: string;
  owasp_category?: string | null;
  owasp_ref?: string | null;
  cwe_id?: string | null;
}

export interface RunComparisonResult {
  verdict: 'improved' | 'regressed' | 'mixed' | 'unchanged';
  before_run: {
    run_id: string;
    app_url: string;
    status: string;
    created_at?: string | null;
    lineage?: RunLineage;
  };
  after_run: {
    run_id: string;
    app_url: string;
    status: string;
    created_at?: string | null;
    lineage?: RunLineage;
  };
  summary_delta: {
    before_total: number;
    after_total: number;
    total_delta: number;
    before_passed: number;
    after_passed: number;
    passed_delta: number;
    before_failed: number;
    after_failed: number;
    failed_delta: number;
    before_pass_rate: number;
    after_pass_rate: number;
    pass_rate_delta: number;
    before_execution_time_seconds?: number | null;
    after_execution_time_seconds?: number | null;
    execution_time_delta_seconds?: number | null;
  };
  playwright_counts: {
    fixed: number;
    regressed: number;
    still_failing: number;
    still_passing: number;
    new: number;
    removed: number;
  };
  playwright_deltas: PlaywrightRunDelta[];
  api_deltas: Array<{
    key: string;
    test_id: string;
    method: string;
    url: string;
    change: DeltaChange;
    before_status?: string | null;
    after_status?: string | null;
    before_status_code?: number | null;
    after_status_code?: number | null;
    before_error?: string | null;
    after_error?: string | null;
  }>;
  k6_delta: {
    before: Record<string, unknown>;
    after: Record<string, unknown>;
    avg_response_time_delta?: number | null;
    p50_response_time_delta?: number | null;
    p95_response_time_delta?: number | null;
    error_rate_delta?: number | null;
    requests_per_sec_delta?: number | null;
  };
  security_delta: {
    before_status: string;
    after_status: string;
    before_count: number;
    after_count: number;
    count_delta: number;
    resolved: SecurityFindingDelta[];
    new: SecurityFindingDelta[];
    persistent: SecurityFindingDelta[];
  };
}

const NON_TERMINAL_ENGINE_STATUSES = new Set([
  '',
  'queued',
  'running',
  'pending',
  'in_progress',
  'not_started',
  'not_run',
  'discovering',
  'reporting',
  'awaiting_human',
  'unknown',
]);

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : {};
}

function readEngineExecStatus(
  executions: unknown[],
  names: string[],
): { status: string; mode: string } | null {
  const matches = executions
    .map(asRecord)
    .filter((entry) => names.includes(String(entry.engine ?? '').trim().toLowerCase()));
  if (matches.length === 0) return null;
  const statuses = matches.map((m) => String(m.status ?? '').trim().toLowerCase());
  const mode = String(matches.find((m) => m.engine_mode)?.engine_mode ?? 'unknown');
  const pending = statuses.find((s) => NON_TERMINAL_ENGINE_STATUSES.has(s));
  if (pending !== undefined) return { status: pending || 'running', mode };
  if (new Set(statuses).size === 1) return { status: statuses[0], mode };
  if (statuses.every((s) => s === 'passed' || s === 'completed' || s === 'skipped')) {
    return { status: 'completed', mode };
  }
  return { status: 'partial', mode };
}

/**
 * Determine whether Playwright, REST API, k6, and Security/ZAP have all reached
 * a terminal state in a report before prompting the user to enter the feedback loop.
 */
export function computeEngineCompletion(
  reportData: Record<string, unknown> | null,
): EngineCompletionSummary {
  const data = asRecord(reportData);
  const summary = asRecord(data.summary);
  const details = asRecord(data.details);
  const executions = Array.isArray(data.engine_executions) ? data.engine_executions : [];

  const pwList = Array.isArray(details.playwright) ? details.playwright : [];
  const apiObj = asRecord(details.api);
  const apiResults = Array.isArray(apiObj.results) ? apiObj.results : [];
  const k6Obj = asRecord(details.k6);
  const zapObj = asRecord(details.zap);

  const resolve = (
    names: string[],
    fallbackStatus: unknown,
    fallbackMode: unknown,
    enabledHint: boolean,
  ): EngineCompletionState => {
    const exec = readEngineExecStatus(executions, names);
    const mode = String(exec?.mode || fallbackMode || 'unknown');
    if (!enabledHint && !exec) {
      return { enabled: false, status: 'skipped', engine_mode: mode, finished: true };
    }
    const raw = String(exec?.status ?? fallbackStatus ?? '').trim().toLowerCase();
    if (!raw) {
      return { enabled: true, status: 'not_run', engine_mode: mode, finished: false };
    }
    return {
      enabled: raw !== 'skipped',
      status: raw,
      engine_mode: mode,
      finished: !NON_TERMINAL_ENGINE_STATUSES.has(raw),
    };
  };

  const engines = {
    playwright: resolve(
      ['playwright'],
      pwList.length > 0 ? 'completed' : undefined,
      'playwright',
      pwList.length > 0,
    ),
    api: resolve(
      ['api', 'rest_api'],
      apiResults.length > 0 ? 'completed' : apiObj.status,
      'rest_api',
      apiResults.length > 0,
    ),
    k6: resolve(
      ['k6', 'performance', 'load'],
      summary.k6_status ?? k6Obj.status,
      summary.k6_engine_mode ?? k6Obj.engine_mode,
      Object.keys(k6Obj).length > 0 || summary.k6_status !== undefined,
    ),
    security: resolve(
      ['zap', 'security'],
      summary.zap_status ?? zapObj.status,
      summary.zap_engine_mode ?? zapObj.engine_mode,
      Object.keys(zapObj).length > 0 || summary.zap_status !== undefined,
    ),
  };

  const pending_engines = (Object.entries(engines) as Array<[string, EngineCompletionState]>)
    .filter(([, state]) => state.enabled && !state.finished)
    .map(([name]) => name);

  return {
    all_engines_completed: pending_engines.length === 0 && Object.values(engines).some((e) => e.enabled),
    pending_engines,
    engines,
  };
}

export async function getRunFeedbackBundle(
  runId: string,
  selection: FeedbackSelectionMode,
  signal?: AbortSignal,
): Promise<FeedbackBundle> {
  return executionGet<FeedbackBundle>(
    `/runs/${encodeURIComponent(runId)}/feedback-bundle?selection=${encodeURIComponent(selection)}`,
    signal,
  );
}

export async function compareExecutionRuns(
  beforeRunId: string,
  afterRunId: string,
  signal?: AbortSignal,
): Promise<RunComparisonResult> {
  const qs = `before=${encodeURIComponent(beforeRunId)}&after=${encodeURIComponent(afterRunId)}`;
  return executionGet<RunComparisonResult>(`/runs/compare?${qs}`, signal);
}

export async function uploadFeedbackLoop(
  projectId: string,
  bundle: FeedbackBundle,
  notes?: string,
): Promise<FeedbackUploadResponse> {
  return apiPost<FeedbackUploadResponse>(
    `/projects/${encodeURIComponent(projectId)}/feedback-loop/upload`,
    {
      ...bundle,
      ...(notes && notes.trim() ? { notes: notes.trim() } : {}),
    },
  );
}

export async function listFeedbackLoops(
  projectId: string,
): Promise<FeedbackItemDetail[]> {
  return apiGet<FeedbackItemDetail[]>(
    `/projects/${encodeURIComponent(projectId)}/feedback-loop`,
  );
}

export async function getFeedbackLoop(
  projectId: string,
  feedbackId: string,
): Promise<FeedbackItemDetail> {
  return apiGet<FeedbackItemDetail>(
    `/projects/${encodeURIComponent(projectId)}/feedback-loop/${encodeURIComponent(feedbackId)}`,
  );
}

export async function generateFromFeedbackLoop(
  projectId: string,
  feedbackId: string,
  screenIds?: string[],
): Promise<FeedbackGenerateResponse> {
  return apiPost<FeedbackGenerateResponse>(
    `/projects/${encodeURIComponent(projectId)}/feedback-loop/${encodeURIComponent(feedbackId)}/generate`,
    screenIds && screenIds.length > 0 ? { screen_ids: screenIds } : {},
  );
}
