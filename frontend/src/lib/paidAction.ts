/* ================================================================
   A guard around the two requests in this application that cost money.

   The defect this exists to make impossible: the processing screen used
   to POST `/projects/{id}/process` from a `useEffect` keyed on
   `projectId`. That meant a reconstruction was bought by *arriving* at
   the page — so a browser refresh bought another one, the back button
   bought another one, and React's development Strict Mode, which mounts
   every component twice on purpose, bought two on the very first visit.
   None of those is a user asking to spend money.

   The rules this module enforces:

   1. **Nothing paid starts on mount.** There is no auto-start path
      here at all; `run` has to be called from an event handler.
   2. **One in flight at a time, per project and per action.** The
      registry is module-level rather than a component ref, so a remount
      mid-request — a Strict Mode double-mount, a route change and back
      — cannot start a second one.
   3. **A completed attempt is remembered for the tab.** `wasAttempted`
      lets a screen come back from a refresh and say "a run was already
      started from this tab; here is what it produced" instead of
      offering the button again as though nothing had happened.

   `sessionStorage` is read defensively: it throws in some privacy modes,
   and a guard that crashes the page is worse than one that forgets.
   ================================================================ */

export type PaidAction = 'flow_reconstruction' | 'test_generation';

/** Requests currently in flight, keyed by action and project. */
const inFlight = new Set<string>();

function key(action: PaidAction, projectId: string): string {
  return `${action}:${projectId}`;
}

function storageKey(action: PaidAction, projectId: string): string {
  return `ai-testing-agent.paid.${action}.${projectId}`;
}

export function isInFlight(action: PaidAction, projectId: string): boolean {
  return inFlight.has(key(action, projectId));
}

/**
 * When this tab last started it, or null.
 *
 * `?? null` rather than `!== null` on the optional chain: with no
 * storage at all the chain yields `undefined`, and `undefined !== null`
 * is `true` — which would have reported an attempt that never happened.
 */
export function attemptedAt(action: PaidAction, projectId: string): string | null {
  try {
    return globalThis.sessionStorage?.getItem(storageKey(action, projectId)) ?? null;
  } catch {
    return null;
  }
}

/** Whether this tab has already started this paid action for this project. */
export function wasAttempted(action: PaidAction, projectId: string): boolean {
  return attemptedAt(action, projectId) !== null;
}

function markAttempted(action: PaidAction, projectId: string): void {
  try {
    globalThis.sessionStorage?.setItem(
      storageKey(action, projectId),
      new Date().toISOString(),
    );
  } catch {
    // Storage unavailable. The in-flight guard still holds for this page.
  }
}

/** Forget the attempt marker, so the screen offers the action again. */
export function clearAttempt(action: PaidAction, projectId: string): void {
  try {
    globalThis.sessionStorage?.removeItem(storageKey(action, projectId));
  } catch {
    // Nothing to clear.
  }
}

export class AlreadyRunningError extends Error {
  constructor(action: PaidAction) {
    super(
      action === 'flow_reconstruction'
        ? 'A flow reconstruction for this project is already running. Wait for it to finish rather than starting a second paid run.'
        : 'A test generation for this project is already running. Wait for it to finish rather than starting a second paid run.',
    );
    this.name = 'AlreadyRunningError';
  }
}

/**
 * Run one paid request, refusing to start a second while the first is in
 * flight.
 *
 * The attempt is marked *before* the request, not after: a request that
 * fails may still have been billed — a truncated response, a dropped
 * connection — so a screen must not offer a free-looking retry on the
 * strength of an error. The backend says which failures spent nothing
 * (`nothing_was_spent`), and that is what a retry affordance should be
 * conditioned on.
 */
export async function run<T>(
  action: PaidAction,
  projectId: string,
  request: () => Promise<T>,
): Promise<T> {
  const id = key(action, projectId);
  if (inFlight.has(id)) throw new AlreadyRunningError(action);
  inFlight.add(id);
  markAttempted(action, projectId);
  try {
    return await request();
  } finally {
    inFlight.delete(id);
  }
}
