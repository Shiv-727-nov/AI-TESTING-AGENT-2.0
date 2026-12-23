/* ================================================================
   HTTP client abstraction.
   All services use these helpers — pages never call fetch directly.

   Two bases, because the backend mounts two routers: the production API
   under `/api/v1` and the demo router (which owns website, project and
   ingestion) under `/demo`. `next.config.mjs` proxies both to
   `BACKEND_URL`, so paths here are relative and no origin is hardcoded.

   Error handling lives in `./errors`, which is pure and tested
   separately. This module's job is only to make the request and attach
   the parsed result to an `ApiError`.

   Authentication (review item R-01): every request — JSON, the .xlsx
   blob and multipart uploads alike — goes through `send`, which adds
   `Authorization: Bearer <token>` when a token is stored, and turns a 401
   into "forget the token, go to /sign-in?next=<here>". Both behaviours
   are hooks so the tests can drive them without a browser.
   ================================================================ */

import { parseErrorBody, statusHint } from './errors';
import type { ErrorDiagnostic, ErrorProblem, ParsedApiError } from './errors';
import {
  browserTokenStore,
  clearToken,
  handleUnauthenticated,
  isUnauthenticated,
  parseMe,
  readToken,
  withAuthHeader,
  type MeResponse,
} from '../lib/auth';

const API_BASE = '/api/v1';
const DEMO_BASE = '/demo';

export class ApiError extends Error {
  status: number;
  statusText: string;
  /** The raw parsed body, kept so nothing technical is thrown away. */
  detail: unknown;
  /** `AppError.code`, e.g. `traceability_error`, when the payload had one. */
  code: string | null;
  /** The exception class name the backend reported. */
  type: string | null;
  /** `AppError.details` — paths, ids, counts. Never source text. */
  details: Record<string, unknown> | null;
  /** Nested findings with their field paths, flattened. */
  problems: ErrorProblem[];
  /** Whether the backend stated nothing was billed. `null` = not stated. */
  nothingWasSpent: boolean | null;
  failureReason: string | null;
  /** The backend's own classification, when it sent one. */
  diagnostic: ErrorDiagnostic | null;
  /** The run id that names the durable telemetry and capture artifacts. */
  runId: string | null;
  /** What the status means, in front of the message rather than instead of it. */
  hint: string | null;

  constructor(status: number, statusText: string, body: unknown) {
    const parsed: ParsedApiError = parseErrorBody(body, status, statusText);
    super(parsed.message);
    this.name = 'ApiError';
    this.status = status;
    this.statusText = statusText;
    this.detail = body;
    this.code = parsed.code;
    this.type = parsed.type;
    this.details = parsed.details;
    this.problems = parsed.problems;
    this.nothingWasSpent = parsed.nothingWasSpent;
    this.failureReason = parsed.failureReason;
    this.diagnostic = parsed.diagnostic;
    this.runId = parsed.runId;
    this.hint = statusHint(status);
  }
}

/** A transport failure: no response at all, so no status to read. */
export class NetworkError extends Error {
  readonly hint = statusHint(0);
  constructor(cause: unknown) {
    super(
      cause instanceof Error
        ? `Could not reach the backend: ${cause.message}`
        : 'Could not reach the backend.',
    );
    this.name = 'NetworkError';
  }
}

/**
 * A human-readable message that keeps the technical detail.
 *
 * Used by every screen's error banner. It leads with the backend's own
 * sentence and names the error code, so a traceability refusal is
 * distinguishable from a quality refusal at a glance. The problem list
 * is rendered separately by the `ApiErrorPanel` component rather than
 * crammed into one line.
 */
export function extractErrorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    const parts = [err.message];
    if (err.code && err.code !== 'request_validation_error') {
      parts.push(`(${err.code})`);
    }
    return parts.join(' ');
  }
  if (err instanceof Error) return err.message;
  return String(err);
}

/** The nested findings of an error, for a screen that wants to list them. */
export function errorProblems(err: unknown): ErrorProblem[] {
  return err instanceof ApiError ? err.problems : [];
}

// --- authentication hooks -----------------------------------------------------

export interface AuthHooks {
  /** The bearer token to send, or `null` to send none. */
  getToken: () => string | null;
  /** Called once per 401 response, before the `ApiError` is thrown. */
  onUnauthenticated: () => void;
  /** `loadSession` found the stored token rejected; drop it. */
  onTokenRejected: () => void;
}

const browserHooks: AuthHooks = {
  getToken: () => readToken(browserTokenStore()),
  onUnauthenticated: () => {
    if (typeof window === 'undefined') return;
    handleUnauthenticated({
      store: browserTokenStore(),
      currentPath: `${window.location.pathname}${window.location.search}`,
      navigate: (url) => window.location.assign(url),
    });
  },
  onTokenRejected: () => clearToken(browserTokenStore()),
};

let authHooks: AuthHooks = browserHooks;

/**
 * Replace the auth hooks (tests), or restore the browser ones with no
 * argument. Returns the hooks that were in place.
 */
export function setAuthHooks(hooks?: Partial<AuthHooks>): AuthHooks {
  const previous = authHooks;
  authHooks = hooks ? { ...browserHooks, ...hooks } : browserHooks;
  return previous;
}

/**
 * The one place a request leaves the app.
 *
 * `redirectOn401: false` is for `GET /me`, which the auth provider calls
 * to *find out* whether sign-in is needed and handles a 401 itself.
 */
async function send(
  url: string,
  init?: RequestInit,
  options: { redirectOn401?: boolean; authenticate?: boolean } = {},
): Promise<Response> {
  const authedInit =
    options.authenticate === false ? init : withAuthHeader(init, authHooks.getToken());
  let response: Response;
  try {
    response = await fetch(url, authedInit);
  } catch (cause) {
    throw new NetworkError(cause);
  }
  if (
    options.authenticate !== false &&
    isUnauthenticated(response.status) &&
    options.redirectOn401 !== false
  ) {
    authHooks.onUnauthenticated();
  }
  return response;
}

async function readBody(response: Response): Promise<unknown> {
  try {
    return await response.json();
  } catch {
    try {
      const text = await response.text();
      return text || null;
    } catch {
      return null;
    }
  }
}

async function handleResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    throw new ApiError(response.status, response.statusText, await readBody(response));
  }
  // 204 and an empty 200 both have no body; `json()` would throw on them.
  if (response.status === 204) return undefined as T;
  const text = await response.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  return handleResponse<T>(await send(url, init));
}

// --- the production API, under /api/v1 ----------------------------------------

export async function apiGet<T>(path: string): Promise<T> {
  return request<T>(`${API_BASE}${path}`);
}

export async function apiPost<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
}

/**
 * A DELETE with no body.
 *
 * Added for aborting a walkthrough, which is the first endpoint in this app
 * whose verb is DELETE: it closes a browser and discards what it observed, so
 * "remove this thing" is the honest method rather than a POST named abort.
 */
export async function apiDelete<T>(path: string): Promise<T> {
  return request<T>(`${API_BASE}${path}`, { method: 'DELETE' });
}

export async function apiPut<T>(path: string, body: unknown): Promise<T> {
  return request<T>(`${API_BASE}${path}`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

/**
 * A binary download — the .xlsx export.
 *
 * Fetched rather than linked so a 404 ("nothing approved yet") surfaces
 * as the backend's own message instead of navigating the browser to a
 * JSON error page.
 */
export async function apiGetBlob(path: string): Promise<Blob> {
  const response = await send(`${API_BASE}${path}`);
  if (!response.ok) {
    throw new ApiError(response.status, response.statusText, await readBody(response));
  }
  return response.blob();
}

/**
 * `GET /api/v1/me`: who the stored token belongs to, and whether the
 * backend requires one at all. Works without a token.
 *
 * A 401 here (a stale token) does not redirect: the caller decides, since
 * on a backend that does not require auth a bad token is simply dropped.
 */
export async function getMe(): Promise<MeResponse> {
  const response = await send(`${API_BASE}/me`, undefined, { redirectOn401: false });
  return parseMe(await handleResponse<unknown>(response));
}

/**
 * `/me` with the stored token; if that token is rejected, forget it and ask
 * again without one — which is what tells the app whether sign-in is
 * required at all.
 */
export async function loadSession(): Promise<MeResponse> {
  try {
    return await getMe();
  } catch (err) {
    if (err instanceof ApiError && err.status === 401 && authHooks.getToken()) {
      authHooks.onTokenRejected();
      return getMe();
    }
    throw err;
  }
}

export function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

/**
 * Calls proxied by `next.config.mjs` straight to `backend-execution`
 * (`POST /runs`, `GET /runs/{id}`, `GET /runs/{id}/report`).
 *
 * These do not use the app session token. `backend-execution` has its own
 * bearer (`AUTH_REQUIRED` / `API_TOKENS`). Attaching the app JWT and treating
 * a 401 as "go to sign-in" hid a dead execution service behind a redirect,
 * after which the execution page replayed a cached report.
 */
export async function executionGet<T>(path: string, signal?: AbortSignal): Promise<T> {
  return handleResponse<T>(
    await send(path, { signal }, { authenticate: false, redirectOn401: false }),
  );
}

export async function executionPost<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  return handleResponse<T>(
    await send(
      path,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: body !== undefined ? JSON.stringify(body) : undefined,
        signal,
      },
      { authenticate: false, redirectOn401: false },
    ),
  );
}

// --- the demo router, under /demo ---------------------------------------------

export async function demoGet<T>(path: string): Promise<T> {
  return request<T>(`${DEMO_BASE}${path}`);
}

/** The page size `demoGetAll` asks for: the server's maximum. */
export const DEMO_PAGE_SIZE = 1000;

/**
 * Every row of a paged `/demo` list, however many pages it takes.
 *
 * The list endpoints return one page (200 rows unless asked) and the full
 * size in `X-Total-Count`. A caller that needs the whole list — reusing a
 * website by name, skipping documents already uploaded — would otherwise act
 * on the first page as if it were everything. With no header (an older
 * server) the one page is the whole list.
 */
export async function demoGetAll<T>(path: string): Promise<T[]> {
  const rows: T[] = [];
  const separator = path.includes('?') ? '&' : '?';
  for (let offset = 0; ; offset += DEMO_PAGE_SIZE) {
    const response = await send(
      `${DEMO_BASE}${path}${separator}limit=${DEMO_PAGE_SIZE}&offset=${offset}`,
    );
    const page = await handleResponse<unknown>(response);
    if (!Array.isArray(page)) {
      throw new TypeError(`expected a list from ${DEMO_BASE}${path}`);
    }
    rows.push(...(page as T[]));
    const total = Number(response.headers?.get('X-Total-Count') ?? rows.length);
    if (page.length === 0 || !Number.isFinite(total) || rows.length >= total) {
      return rows;
    }
  }
}

export async function demoPost<T>(path: string, body?: unknown): Promise<T> {
  return request<T>(`${DEMO_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
}

/**
 * Multipart upload. The Content-Type header is deliberately **not** set:
 * the browser has to add it with the boundary it generated, and setting
 * it by hand produces a body the server cannot parse.
 */
export async function demoPostForm<T>(path: string, form: FormData): Promise<T> {
  return request<T>(`${DEMO_BASE}${path}`, { method: 'POST', body: form });
}

export type { ErrorProblem, ParsedApiError };
