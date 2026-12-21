/* ================================================================
   Pure helpers for Phase 2 Execution Setup, Execution & Developer Report.

   Side-effect free so unit tests can verify payload shaping, summary math,
   filter logic, and status presentation without a DOM or running backend.
   ================================================================ */

import type {
  CaseExecutionRecord,
  ExecutionRunRecord,
  ExecutionSettings,
} from '../types';
import { toOriginOrNull } from '../api/services/executionService';

export type ExecutionFilter = 'all' | 'passed' | 'failed' | 'blocked' | 'errors';

export interface RunSummaryCounts {
  total: number;
  passed: number;
  failed: number;
  blocked: number;
  inconclusive: number;
  errors: number;
  dispatched: number;
}

/**
 * Combine `results` and array-form `not_eligible` rows once without duplicates,
 * handling both live `POST /tests/execute` (where `not_eligible` is an array)
 * and persisted `GET /tests/executions` summaries (where `not_eligible` is a count).
 */
export function collectRunCases(run: ExecutionRunRecord | null | undefined): CaseExecutionRecord[] {
  if (!run) return [];
  const seen = new Set<string>();
  const combined: CaseExecutionRecord[] = [];
  for (const record of run.results ?? []) {
    if (!seen.has(record.test_id)) {
      seen.add(record.test_id);
      combined.push(record);
    }
  }
  if (Array.isArray(run.not_eligible)) {
    for (const record of run.not_eligible) {
      if (!seen.has(record.test_id)) {
        seen.add(record.test_id);
        combined.push(record);
      }
    }
  }
  return combined;
}

/** Derive consistent KPI counts for an execution run without inventing passes. */
export function summarizeRunCases(run: ExecutionRunRecord | null | undefined): RunSummaryCounts {
  const cases = collectRunCases(run);
  let passed = 0;
  let failed = 0;
  let blocked = 0;
  let inconclusive = 0;
  let errors = 0;
  let dispatched = 0;

  for (const item of cases) {
    if (item.dispatched) dispatched += 1;
    switch (item.status) {
      case 'PASSED':
        passed += 1;
        break;
      case 'FAILED':
        failed += 1;
        break;
      case 'BLOCKED':
        blocked += 1;
        break;
      case 'INCONCLUSIVE':
        inconclusive += 1;
        break;
      case 'AUTOMATION_ERROR':
      case 'ENVIRONMENT_ERROR':
        errors += 1;
        break;
      default:
        break;
    }
  }

  return {
    total: cases.length,
    passed,
    failed,
    blocked,
    inconclusive,
    errors,
    dispatched,
  };
}

/** Filter case records by UI status bucket. */
export function filterRunCases(
  cases: CaseExecutionRecord[],
  filter: ExecutionFilter,
): CaseExecutionRecord[] {
  switch (filter) {
    case 'passed':
      return cases.filter((c) => c.status === 'PASSED');
    case 'failed':
      return cases.filter((c) => c.status === 'FAILED');
    case 'blocked':
      return cases.filter((c) => c.status === 'BLOCKED' || c.status === 'INCONCLUSIVE');
    case 'errors':
      return cases.filter(
        (c) => c.status === 'AUTOMATION_ERROR' || c.status === 'ENVIRONMENT_ERROR',
      );
    case 'all':
    default:
      return cases;
  }
}

/** Badge class matching the design tokens in `index.css`. */
export function statusBadgeClass(status: string): string {
  switch (status) {
    case 'PASSED':
      return 'badge-success';
    case 'FAILED':
    case 'AUTOMATION_ERROR':
    case 'ENVIRONMENT_ERROR':
      return 'badge-error';
    case 'BLOCKED':
    case 'INCONCLUSIVE':
    case 'UNSUPPORTED':
      return 'badge-warning';
    default:
      return 'badge-neutral';
  }
}

export interface ExecutionFormValues {
  baseUrlInput: string;
  includeExploratory: boolean;
  timeoutInput: string;
  maxConcurrencyInput: string;
  environmentLabelInput: string;
}

export interface ExecutionFormValidation {
  ok: boolean;
  error: string | null;
  payload: ExecutionSettings | null;
}

/**
 * Validate and build a strict `ExecutionSettings` payload (`extra="forbid"`).
 * Rejects malformed URLs/paths and out-of-range numbers on the client before
 * hitting `PUT .../execution/config`, while keeping blank inputs as `null`.
 */
export function buildExecutionConfigPayload(
  values: ExecutionFormValues,
): ExecutionFormValidation {
  const rawBaseUrl = values.baseUrlInput.trim();
  let base_url_override: string | null = null;
  if (rawBaseUrl) {
    const parsedOrigin = toOriginOrNull(rawBaseUrl);
    if (!parsedOrigin) {
      return {
        ok: false,
        error:
          'Base URL override must be an http:// or https:// origin (for example https://staging.example.com).',
        payload: null,
      };
    }
    try {
      const parsed = new URL(rawBaseUrl);
      if (parsed.username || parsed.password) {
        return {
          ok: false,
          error: 'Base URL override must not include credentials (user:pass@).',
          payload: null,
        };
      }
      if (parsed.pathname !== '/' || parsed.search || parsed.hash) {
        return {
          ok: false,
          error:
            'Base URL override must be an origin only (scheme + host[:port]), with no path, query, or fragment.',
          payload: null,
        };
      }
    } catch {
      return {
        ok: false,
        error: 'Base URL override is not a valid URL.',
        payload: null,
      };
    }
    base_url_override = parsedOrigin;
  }

  let timeout_seconds: number | null = null;
  const rawTimeout = values.timeoutInput.trim();
  if (rawTimeout) {
    const num = Number(rawTimeout);
    if (!Number.isFinite(num) || num <= 0 || num > 900) {
      return {
        ok: false,
        error: 'Per-case timeout must be greater than 0 and at most 900 seconds.',
        payload: null,
      };
    }
    timeout_seconds = num;
  }

  let max_concurrency: number | null = null;
  const rawConc = values.maxConcurrencyInput.trim();
  if (rawConc) {
    const num = Number(rawConc);
    if (!Number.isInteger(num) || num < 1 || num > 8) {
      return {
        ok: false,
        error: 'Max concurrency must be a whole number from 1 to 8.',
        payload: null,
      };
    }
    max_concurrency = num;
  }

  const trimmedEnv = values.environmentLabelInput.trim();
  if (trimmedEnv.length > 120) {
    return {
      ok: false,
      error: 'Environment label must be at most 120 characters.',
      payload: null,
    };
  }

  return {
    ok: true,
    error: null,
    payload: {
      base_url_override,
      include_exploratory: values.includeExploratory,
      timeout_seconds,
      max_concurrency,
      environment_label: trimmedEnv || null,
    },
  };
}
