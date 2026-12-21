/* ================================================================
   Sign-in state for the API token (review item R-01).

   The backend authenticates every `/api/v1/*` and `/demo/*` request with
   `Authorization: Bearer <token>` when it is configured to require auth,
   and answers a missing or invalid token with a 401 whose detail code is
   `unauthenticated`. `GET /api/v1/me` works without a token and says
   whether auth is required and who the token belongs to.

   Rules this module keeps:

   - The token lives in **sessionStorage** under `qa_api_token` — never
     localStorage (it would outlive the tab) and never in a URL (it would
     land in history, logs and the Referer header).
   - A post-sign-in `next` target is only ever a same-site relative path,
     so `/sign-in?next=https://evil.example` cannot bounce a user off-site.

   Everything here is pure or takes its storage / navigation as an
   argument, so it is tested under `node --test` without a browser.
   ================================================================ */

export const TOKEN_KEY = "qa_api_token";
export const SIGN_IN_PATH = "/sign-in";

/** The subset of the Web Storage API this module uses. */
export interface TokenStore {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

/** The browser's sessionStorage, or `null` on the server / in tests. */
export function browserTokenStore(): TokenStore | null {
  try {
    if (typeof window === "undefined" || !window.sessionStorage) return null;
    return window.sessionStorage;
  } catch {
    // Storage can throw when blocked by browser privacy settings.
    return null;
  }
}

export function readToken(
  store: TokenStore | null = browserTokenStore(),
): string | null {
  if (!store) return null;
  try {
    const value = store.getItem(TOKEN_KEY);
    return value && value.trim() ? value.trim() : null;
  } catch {
    return null;
  }
}

export function writeToken(
  token: string,
  store: TokenStore | null = browserTokenStore(),
): void {
  const trimmed = token.trim();
  if (!trimmed) throw new Error("The API token is empty.");
  if (!store)
    throw new Error("Session storage is not available in this browser.");
  store.setItem(TOKEN_KEY, trimmed);
}

export function clearToken(
  store: TokenStore | null = browserTokenStore(),
): void {
  if (!store) return;
  try {
    store.removeItem(TOKEN_KEY);
  } catch {
    // Nothing to clear.
  }
}

/**
 * The request init with the bearer token added.
 *
 * Returns the init unchanged when there is no token, so an unauthenticated
 * deployment sends exactly what it sent before sign-in existed. Existing
 * headers are kept whether they were given as an object, a `Headers`
 * instance or an array of pairs — a FormData upload has none, and must
 * not gain a Content-Type here (the browser adds the boundary).
 */
export function withAuthHeader(
  init: RequestInit | undefined,
  token: string | null,
): RequestInit | undefined {
  if (!token) return init;
  const headers: Record<string, string> = {};
  const given = init?.headers;
  if (given) {
    if (typeof Headers !== "undefined" && given instanceof Headers) {
      given.forEach((value, key) => {
        headers[key] = value;
      });
    } else if (Array.isArray(given)) {
      for (const [key, value] of given) headers[key] = value;
    } else {
      Object.assign(headers, given as Record<string, string>);
    }
  }
  headers.Authorization = `Bearer ${token}`;
  return { ...init, headers };
}

/**
 * A `next` target that is safe to navigate to after sign-in, or `fallback`.
 *
 * Accepted: a path on this site — it starts with a single `/`. Rejected:
 * absolute URLs (`https://…`), protocol-relative ones (`//evil.example`),
 * backslash tricks browsers normalise to `//` (`/\evil.example`), other
 * schemes (`javascript:`), control characters, and the sign-in page
 * itself (which would loop).
 */
export function safeNextPath(
  next: string | null | undefined,
  fallback = "/",
): string {
  if (typeof next !== "string" || next.length === 0 || next.length > 2048)
    return fallback;
  if (!next.startsWith("/")) return fallback;
  if (next.startsWith("//")) return fallback;
  if (next.includes("\\")) return fallback;
  for (let i = 0; i < next.length; i += 1) {
    const code = next.charCodeAt(i);
    // Control characters: browsers strip tabs and newlines from URLs, so
    // `/\t/evil.example` would otherwise become protocol-relative.
    if (code < 0x20 || code === 0x7f) return fallback;
  }

  const base = "http://same-site.invalid";
  let parsed: URL;
  try {
    parsed = new URL(next, base);
  } catch {
    return fallback;
  }
  if (parsed.origin !== base) return fallback;
  if (
    parsed.pathname === SIGN_IN_PATH ||
    parsed.pathname.startsWith(`${SIGN_IN_PATH}/`)
  ) {
    return fallback;
  }
  return `${parsed.pathname}${parsed.search}${parsed.hash}`;
}

/** The sign-in URL that returns to `currentPath` afterwards. */
export function signInUrl(currentPath: string | null | undefined): string {
  const next = safeNextPath(currentPath, "");
  return next
    ? `${SIGN_IN_PATH}?next=${encodeURIComponent(next)}`
    : SIGN_IN_PATH;
}

/** Whether a failed response means "your token is missing or invalid". */
export function isUnauthenticated(status: number): boolean {
  return status === 401;
}

export interface UnauthenticatedDeps {
  store: TokenStore | null;
  /** The current path including the query, e.g. `/projects/1/export?x=1`. */
  currentPath: string;
  navigate: (url: string) => void;
}

/**
 * What a 401 does: forget the token and send the user to sign in.
 *
 * Returns the URL navigated to, or `null` when already on the sign-in page
 * (where a redirect would only reload it and lose what was typed).
 */
export function handleUnauthenticated(
  deps: UnauthenticatedDeps,
): string | null {
  clearToken(deps.store);
  forgetSession();
  const path = deps.currentPath.split(/[?#]/)[0];
  if (path === SIGN_IN_PATH) return null;
  const url = signInUrl(deps.currentPath);
  deps.navigate(url);
  return url;
}

// --- who is signed in ------------------------------------------------------------

/** `GET /api/v1/me`. */
export interface MeResponse {
  actor: string | null;
  auth_required: boolean;
}

export interface Session {
  actor: string | null;
  authRequired: boolean;
}

/** Narrow an unknown `/me` payload, refusing anything off-contract. */
export function parseMe(body: unknown): MeResponse {
  if (!body || typeof body !== "object") {
    throw new Error("GET /api/v1/me returned no object.");
  }
  const record = body as Record<string, unknown>;
  if (typeof record.auth_required !== "boolean") {
    throw new Error("GET /api/v1/me did not say whether auth is required.");
  }
  const actor = record.actor;
  if (actor !== null && actor !== undefined && typeof actor !== "string") {
    throw new Error("GET /api/v1/me returned a non-string actor.");
  }
  return { actor: actor ? actor : null, auth_required: record.auth_required };
}

let session: Session | null = null;
const listeners = new Set<(value: Session | null) => void>();

/** Cache what `/me` said, after sign-in or on app load. */
export function rememberSession(me: MeResponse): Session {
  session = { actor: me.actor, authRequired: me.auth_required };
  for (const listener of listeners) listener(session);
  return session;
}

export function forgetSession(): void {
  session = null;
  for (const listener of listeners) listener(session);
}

/** The cached session, or `null` before `/me` has answered. */
export function cachedSession(): Session | null {
  return session;
}

export function subscribeSession(
  listener: (value: Session | null) => void,
): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/**
 * Where the app should be, given what `/me` said.
 *
 * `null` means stay. A backend that requires auth and did not name an
 * actor for our token (none stored, or it was rejected) sends every page
 * but the sign-in page to sign in, returning here afterwards.
 */
export function redirectForSession(
  me: MeResponse,
  currentPath: string,
): string | null {
  if (!me.auth_required || me.actor) return null;
  const path = currentPath.split(/[?#]/)[0];
  if (path === SIGN_IN_PATH) return null;
  return signInUrl(currentPath);
}

/**
 * The path a redirect target lands on, as `usePathname()` will report it.
 * The app shell waits for this path before showing a page, so a protected
 * page never renders (and fires 401s) on its way to sign-in.
 */
export function arrivalPath(target: string): string {
  return target.split(/[?#]/)[0] || "/";
}

/**
 * Whether a submitted token signed someone in. A token was offered, so it
 * must name an actor - with auth off as well, or edits would carry a name
 * the backend never checked.
 */
export function signInAccepted(me: MeResponse): boolean {
  return Boolean(me.actor);
}
