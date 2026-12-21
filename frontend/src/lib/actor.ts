/**
 * Who is acting, for the human edits and approvals this UI records.
 *
 * With sign-in (review item R-01) this is the actor `GET /api/v1/me`
 * returned for the token, e.g. `human:priya`, cached by the auth provider on
 * app load and after sign-in. The backend records the authenticated actor
 * regardless of what the client sends, so the value here is for display and
 * for request bodies whose schema requires an actor field.
 *
 * The placeholder is used **only** when the backend says auth is not
 * required (or has not answered yet, which is how the app behaved before
 * sign-in existed). When auth is required and nobody is signed in there is
 * no honest name to send, so this throws; every caller is inside a
 * try/catch that shows the error.
 *
 * Never sent for AI generation: the backend records the model as the author of
 * what it generates (review item R-27). Sending a human name there made every
 * generated flow and suite look human-written.
 */
import { cachedSession, type Session } from './auth';

export const REVIEWER_PLACEHOLDER = 'human:qa-lead';

/** Pure form of `currentActor`, for tests. */
export function actorFor(session: Session | null): string {
  if (session?.actor) return session.actor;
  if (session?.authRequired) {
    throw new Error('You are not signed in. Sign in with your API token to record this change.');
  }
  return REVIEWER_PLACEHOLDER;
}

export function currentActor(): string {
  return actorFor(cachedSession());
}
