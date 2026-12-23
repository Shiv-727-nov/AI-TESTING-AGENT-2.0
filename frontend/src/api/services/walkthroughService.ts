/* ================================================================
   Walkthrough service — Phase 1 website capture.

   All endpoints live under the authenticated `/api/v1` router
   (`app/api/v1/walkthrough.py`) and proxy through `next.config.mjs`
   with Bearer auth via `client.ts`:

     POST   /api/v1/projects/{id}/walkthrough/sessions
     GET    /api/v1/projects/{id}/walkthrough/sessions
     GET    /api/v1/projects/{id}/walkthrough/sessions/{sid}
     POST   /api/v1/projects/{id}/walkthrough/sessions/{sid}/pause
     POST   /api/v1/projects/{id}/walkthrough/sessions/{sid}/resume
     POST   /api/v1/projects/{id}/walkthrough/sessions/{sid}/finish
     POST   /api/v1/projects/{id}/walkthrough/sessions/{sid}/save
     DELETE /api/v1/projects/{id}/walkthrough/sessions/{sid}
     GET    /api/v1/projects/{id}/walkthrough/sessions/{sid}/evidence
     GET    /api/v1/projects/{id}/walkthrough/sessions/{sid}/screenshots/{name}

   **This is not Phase 2 execution.** A walkthrough records what an
   operator was shown, as source evidence; an execution run drives a
   browser to check an approved test case and records a verdict. They
   share nothing in this layer, and a screen must never present one as
   the other.

   No mock data: every function returns what the backend said, or throws
   an `ApiError` carrying the backend's own message and code.
   ================================================================ */

import { apiDelete, apiGet, apiPost, apiUrl } from '../client';
import type {
  SaveWalkthroughOut,
  WalkthroughEvidenceOut,
  WalkthroughSessionListOut,
  WalkthroughSessionOut,
  WalkthroughState,
} from '../../types';

/** States from which nothing more will be observed. */
const TERMINAL: readonly WalkthroughState[] = ['finished', 'failed', 'aborted'];

export function isTerminal(state: WalkthroughState): boolean {
  return TERMINAL.includes(state);
}

/** Whether this session has evidence a reviewer could look at and save. */
export function hasReviewableEvidence(session: WalkthroughSessionOut): boolean {
  return session.state === 'finished' && session.has_capture;
}

function root(projectId: string): string {
  return `/projects/${projectId}/walkthrough/sessions`;
}

/**
 * Launch a browser at `url` and begin recording.
 *
 * Resolves only once the browser is up and the opening screen has been
 * observed, so the session it returns is really recording rather than
 * optimistically "starting". A refused target (422
 * `unsafe_walkthrough_target`) costs no browser.
 *
 * `headless` exists for automated callers. A walkthrough is a person
 * demonstrating an application, so the default is a visible window —
 * there is nothing to demonstrate to a window nobody can see.
 */
export async function startWalkthrough(
  projectId: string,
  url: string,
  options: { headless?: boolean; screenshots?: boolean } = {},
): Promise<WalkthroughSessionOut> {
  return apiPost<WalkthroughSessionOut>(root(projectId), {
    url,
    headless: options.headless ?? false,
    screenshots: options.screenshots ?? true,
  });
}

/** This project's sessions, newest first, with a suggested start URL. */
export async function listWalkthroughs(
  projectId: string,
): Promise<WalkthroughSessionListOut> {
  return apiGet<WalkthroughSessionListOut>(root(projectId));
}

/**
 * One session's live status — what a recording screen polls.
 *
 * A free read that never touches the browser: the counts come from the
 * snapshot the recording thread maintains, so polling cannot disturb a
 * recording in progress.
 */
export async function getWalkthrough(
  projectId: string,
  sessionId: string,
): Promise<WalkthroughSessionOut> {
  return apiGet<WalkthroughSessionOut>(`${root(projectId)}/${sessionId}`);
}

/**
 * Stop observing without closing the browser.
 *
 * Paused means **not recorded**: anything done while paused is discarded,
 * not deferred. That is the point — an operator pauses to sign in or reset
 * a fixture without it appearing in the evidence.
 */
export async function pauseWalkthrough(
  projectId: string,
  sessionId: string,
): Promise<WalkthroughSessionOut> {
  return apiPost<WalkthroughSessionOut>(`${root(projectId)}/${sessionId}/pause`);
}

export async function resumeWalkthrough(
  projectId: string,
  sessionId: string,
): Promise<WalkthroughSessionOut> {
  return apiPost<WalkthroughSessionOut>(`${root(projectId)}/${sessionId}/resume`);
}

/**
 * End the recording, close the browser and build the capture.
 *
 * Nothing is persisted yet — `saveWalkthrough` is the deliberate act that
 * writes it, so the evidence can be reviewed first. Resolves once the
 * capture exists and the browser is gone.
 */
export async function finishWalkthrough(
  projectId: string,
  sessionId: string,
): Promise<WalkthroughSessionOut> {
  return apiPost<WalkthroughSessionOut>(`${root(projectId)}/${sessionId}/finish`);
}

/**
 * Close the browser and throw the observations away.
 *
 * For a recording that went wrong. Afterwards there is no capture and
 * nothing can be saved, which is what an operator who walked through the
 * wrong application wants.
 */
export async function abortWalkthrough(
  projectId: string,
  sessionId: string,
): Promise<WalkthroughSessionOut> {
  return apiDelete<WalkthroughSessionOut>(`${root(projectId)}/${sessionId}`);
}

/**
 * Every observation the walkthrough recorded, in order.
 *
 * Each carries the exact `claim` that will become a source segment, so
 * what a reviewer approves is what gets stored. Every row is
 * machine-observed; nothing here was written or inferred by a model.
 */
export async function getWalkthroughEvidence(
  projectId: string,
  sessionId: string,
): Promise<WalkthroughEvidenceOut> {
  return apiGet<WalkthroughEvidenceOut>(`${root(projectId)}/${sessionId}/evidence`);
}

/**
 * Persist the capture as a source document in the project.
 *
 * Goes through the ordinary ingestion path, so the walkthrough becomes an
 * ordinary document with ordinary segments and sits beside any uploaded
 * PDF. Idempotent: a second call returns the document already written with
 * `already_saved: true` rather than doubling the project's evidence.
 */
export async function saveWalkthrough(
  projectId: string,
  sessionId: string,
): Promise<SaveWalkthroughOut> {
  return apiPost<SaveWalkthroughOut>(`${root(projectId)}/${sessionId}/save`);
}

/**
 * The URL of one review screenshot.
 *
 * A plain `<img src>` rather than a fetch: these are served behind the same
 * auth as the rest of the API through the Next proxy, and a thumbnail grid
 * that fetched each one as a blob would hold them all in memory for a
 * recording that may have dozens of screens.
 */
export function walkthroughScreenshotUrl(
  projectId: string,
  sessionId: string,
  name: string,
): string {
  return apiUrl(
    `${root(projectId)}/${sessionId}/screenshots/${encodeURIComponent(name)}`,
  );
}
