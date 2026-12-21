/* ================================================================
   One reading of every error shape this backend returns.

   There were three ad-hoc copies of this logic — `client.ts`,
   `flowService.ts` and `testService.ts` each had their own — and they
   disagreed. The one that mattered: a 422 from flow reconstruction or
   test generation carries `AppError.to_dict()`, which is
   `{code, type, message, details}`, and the copy in `client.ts` only
   looked for a plain string or FastAPI's validation array, so a
   traceability refusal surfaced as the bare text "422
   Unprocessable Content". The whole diagnosis was in `details`.

   Pure on purpose: nothing here touches `fetch`, `window` or React, so
   it is unit-testable offline and cannot make a request of its own.

   The four shapes, all under `detail`:

     "project … not found"                     plain string (HTTPException)
     {code, type, message, details}            AppError.to_dict()
     [{loc, msg, type}, …]                     FastAPI request validation
     anything else                             fall back to the status line
   ================================================================ */

import type {
  AppErrorPayload,
  SourceRefProblem,
  ValidationErrorItem,
} from '../types';

/** A problem a reviewer can act on: where it is, what kind, and why. */
export interface ErrorProblem {
  /** JSON path into the artifact or request body, e.g. `qa[3].steps[0]`. */
  path: string;
  /** Stable slug — a `ProblemKind`, a quality `kind`, or a pydantic type. */
  kind: string;
  detail: string;
  segment_id?: string | null;
  test_id?: string | null;
}

/**
 * The backend's own classification of a failure, from
 * `app.diagnostics.LLMDiagnostic.to_ui_payload`.
 *
 * It already existed server-side and was written only to a debug capture
 * file, so a screen had to infer "can this be retried?" from the message.
 * `kind` branches, `remediation` is what to do about it, and `retryable` /
 * `repairable` are deliberately two different answers: a rate limit is
 * retryable and not repairable, a rejected answer is the other way round,
 * and a truncation is neither.
 */
export interface ErrorDiagnostic {
  kind: string;
  summary: string;
  retryable: boolean;
  repairable: boolean;
  remediation: string[];
}

export interface ParsedApiError {
  /** The backend's own sentence, never a generic replacement for it. */
  message: string;
  /** `AppError.code`, when the payload carried one. */
  code: string | null;
  /** The exception class name, when the payload carried one. */
  type: string | null;
  /** The structured diagnosis. Kept whole — it is the debugging value. */
  details: Record<string, unknown> | null;
  /** Nested findings, flattened into one list with their field paths. */
  problems: ErrorProblem[];
  /**
   * Whether the backend stated that nothing was billed. `true` comes
   * from a budget preflight or a limit refusal that stopped before any
   * provider call; `false` means a response arrived and was billed;
   * `null` means it was not stated, which includes a timeout whose
   * outcome nobody can prove.
   */
  nothingWasSpent: boolean | null;
  /** `app.flow.failures` classification, when the payload carried one. */
  failureReason: string | null;
  /** The backend's classification, when the payload carried one. */
  diagnostic: ErrorDiagnostic | null;
  /**
   * The processing run's id, when the backend stamped one.
   *
   * The reference to the durable artifacts. A failed run's own database row
   * is rolled back with the work, so this is what names the telemetry and
   * capture files that survive it — the one thing that makes a report of a
   * failure matchable to the record of it.
   */
  runId: string | null;
}

/** The diagnostic out of `details`, or null when the payload has none. */
export function diagnosticFromDetails(
  details: Record<string, unknown> | null,
): ErrorDiagnostic | null {
  const raw = details?.diagnostic;
  if (!isRecord(raw)) return null;
  const kind = asString(raw.kind);
  const summary = asString(raw.summary);
  if (!kind || !summary) return null;
  return {
    kind,
    summary,
    retryable: raw.retryable === true,
    repairable: raw.repairable === true,
    remediation: Array.isArray(raw.remediation)
      ? raw.remediation.filter((line): line is string => typeof line === 'string')
      : [],
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function asString(value: unknown): string | null {
  return typeof value === 'string' && value.length > 0 ? value : null;
}

/** `["body", "test_suite", "qa", 3, "steps"]` -> `test_suite.qa[3].steps`. */
export function formatLoc(loc: (string | number)[] | undefined): string {
  if (!loc || loc.length === 0) return '';
  const parts = loc[0] === 'body' || loc[0] === 'query' || loc[0] === 'path'
    ? loc.slice(1)
    : loc;
  let out = '';
  for (const part of parts) {
    if (typeof part === 'number') out += `[${part}]`;
    else out += out ? `.${part}` : String(part);
  }
  return out;
}

/**
 * Nested findings out of an `AppError.details`, whatever the producing
 * stage called its list.
 *
 * The backend uses several keys for the same idea and they all matter:
 * `problems` is a traceability report's `SourceRefProblem` objects on
 * the flow and test-suite paths but prompt-ready *strings* on the
 * screen-coverage and quality-approval paths, and `quality_problems` is
 * the per-case quality diagnosis. Reading only one of them is how a
 * refusal came to be displayed as `{...}`.
 */
export function problemsFromDetails(
  details: Record<string, unknown> | null,
): ErrorProblem[] {
  if (!details) return [];
  const found: ErrorProblem[] = [];
  const seen = new Set<string>();

  const push = (problem: ErrorProblem) => {
    const key = `${problem.path}|${problem.kind}|${problem.detail}`;
    if (seen.has(key)) return;
    seen.add(key);
    found.push(problem);
  };

  for (const key of ['problems', 'quality_problems', 'output_problems'] as const) {
    const list = details[key];
    if (!Array.isArray(list)) continue;
    for (const entry of list) {
      if (typeof entry === 'string') {
        // A prompt-ready line. It has no path of its own; saying so is
        // more honest than inventing one.
        push({ path: '', kind: key === 'problems' ? 'problem' : key, detail: entry });
        continue;
      }
      if (!isRecord(entry)) continue;
      const problem = entry as Partial<SourceRefProblem> & {
        test_id?: unknown;
        kind?: unknown;
        type?: unknown;
        detail?: unknown;
        msg?: unknown;
        path?: unknown;
      };
      push({
        path: asString(problem.path) ?? '',
        // `kind` on a traceability or quality finding, `type` on a schema
        // one: `output_problems` entries carry the stable slug under `type`,
        // which is where a pydantic error type and a validator's own slug
        // both live. Reading only `kind` labelled every schema finding
        // "problem", so the column that exists to tell them apart said the
        // same word for a missing field and a failed semantic rule.
        kind: asString(problem.kind) ?? asString(problem.type) ?? 'problem',
        detail:
          asString(problem.detail) ??
          asString(problem.msg) ??
          JSON.stringify(entry),
        segment_id: asString(problem.segment_id),
        test_id: asString(problem.test_id),
      });
    }
  }

  // Screen-reference refusals name ids rather than paths.
  for (const key of ['unknown_screen_ids', 'missing_case_kinds', 'foreign_segment_ids'] as const) {
    const list = details[key];
    if (!Array.isArray(list)) continue;
    for (const value of list) {
      const text = asString(value);
      if (text) push({ path: '', kind: key, detail: text });
    }
  }

  return found;
}

/**
 * Read one error body into something a screen can render without
 * losing the technical detail underneath it.
 *
 * `status` and `statusText` are only used for the fallback message: a
 * body that says something is always preferred to a status line.
 */
export function parseErrorBody(
  body: unknown,
  status: number,
  statusText: string,
): ParsedApiError {
  const fallback = `${status} ${statusText || 'request failed'}`.trim();
  const empty: ParsedApiError = {
    message: fallback,
    code: null,
    type: null,
    details: null,
    problems: [],
    nothingWasSpent: null,
    failureReason: null,
    diagnostic: null,
    runId: null,
  };

  // The body itself may be the detail (some callers pass it pre-unwrapped).
  const detail = isRecord(body) && 'detail' in body ? body.detail : body;

  if (typeof detail === 'string' && detail.length > 0) {
    return { ...empty, message: detail };
  }

  if (Array.isArray(detail)) {
    // FastAPI request validation. Each entry names the offending field.
    const items = detail as ValidationErrorItem[];
    const problems: ErrorProblem[] = items.map((item) => ({
      path: formatLoc(item.loc),
      kind: asString(item.type) ?? 'value_error',
      detail: asString(item.msg) ?? JSON.stringify(item),
    }));
    const summary = problems
      .map((p) => (p.path ? `${p.path}: ${p.detail}` : p.detail))
      .join('; ');
    return {
      ...empty,
      message: summary || 'the request body does not match the API contract',
      code: 'request_validation_error',
      problems,
    };
  }

  if (isRecord(detail)) {
    const payload = detail as Partial<AppErrorPayload> & Record<string, unknown>;
    const details = isRecord(payload.details) ? payload.details : null;
    const nothing = details?.nothing_was_spent;
    const billed = details?.billed;
    return {
      message: asString(payload.message) ?? fallback,
      code: asString(payload.code),
      type: asString(payload.type),
      details,
      problems: problemsFromDetails(details),
      nothingWasSpent:
        typeof nothing === 'boolean'
          ? nothing
          : typeof billed === 'boolean'
            ? !billed
            : null,
      failureReason: asString(details?.failure_reason),
      diagnostic: diagnosticFromDetails(details),
      runId: asString(details?.run_id),
    };
  }

  return empty;
}

/**
 * What this status means for the person looking at the screen, in front
 * of the backend's own message rather than instead of it.
 *
 * Every status the API actually uses is named. 401 and 403 are included
 * although no route authenticates yet: a reverse proxy or a dev-server
 * misconfiguration produces them, and "401 Unauthorized" with no gloss
 * reads like an application bug.
 */
export function statusHint(status: number): string | null {
  switch (status) {
    case 0:
      return 'The backend could not be reached. Is it running on 127.0.0.1:8001?';
    case 401:
      return 'The request was not authenticated.';
    case 403:
      return 'The request was refused. This project may not be readable from here.';
    case 404:
      return 'Not found — the project, version or artifact does not exist yet.';
    case 409:
      return 'Someone saved a newer version while this one was open. Reload before saving again.';
    case 422:
      return 'The backend refused the request and explained why below. Nothing was changed.';
    case 429:
      return 'Rate limited. Wait before retrying; the request was not processed.';
    case 502:
      return 'The LLM provider call failed. The request itself was well formed.';
    case 503:
    case 504:
      return 'The backend is unavailable or timed out.';
    default:
      if (status >= 500) return 'The backend failed while handling the request.';
      return null;
  }
}
