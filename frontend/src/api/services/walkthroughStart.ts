/* ================================================================
   Starting a walkthrough from project intake.

   The New Project screen's "Start Playwright Walkthrough" needs three
   things to happen in order — an application, a project inside it, and
   then the project's walkthrough screen opened with an instruction to
   begin recording. That sequence lived inside a component handler, where
   it could not be tested without rendering React, and this repository
   has no DOM renderer. It is here instead, so the one thing that can go
   wrong — creating two projects, or opening a recording screen for the
   wrong one — is covered by a test rather than by reading the JSX.

   **It starts no browser.** The recording is launched from the
   walkthrough screen, through `walkthroughService.startWalkthrough` and
   the backend session manager. This prepares the context that screen
   needs and nothing else, which is why there is still exactly one
   recorder and one place a session begins.
   ================================================================ */

import { createProjectInWebsite, createWebsite } from './projectService';

/** What intake collected, as the screen holds it. */
export interface WalkthroughIntake {
  /** The project to create. Required. */
  projectName: string;
  /** The URL the recording should open. Required, and http(s). */
  targetUrl: string;
  /** An application that already exists; ignored when `newWebsiteName` is set. */
  websiteId?: string | null;
  /** A new application to create instead. */
  newWebsiteName?: string | null;
}

/** Ids an earlier attempt already created, so a retry reuses them. */
export interface WalkthroughContext {
  websiteId: string | null;
  projectId: string | null;
}

export interface PreparedWalkthrough {
  projectId: string;
  websiteId: string;
  /** Where to send the browser: the project's walkthrough screen, recording. */
  route: string;
}

/**
 * Everything wrong with this intake, by field. Empty when it is usable.
 *
 * The URL is checked for **shape only**. Whether a server-side browser may
 * be sent there is the backend's decision
 * (`app.execution.url_safety.unsafe_reason`), which inspects the scheme,
 * the host and what it resolves to, and refuses before any browser is
 * launched. A second policy here could disagree with the one that
 * actually guards the launch, and the operator would be told different
 * things by the two.
 */
export function validateWalkthroughIntake(
  intake: WalkthroughIntake,
): Record<string, string> {
  const errors: Record<string, string> = {};
  if (!intake.projectName.trim()) errors.name = 'Project name is required';
  if (!intake.newWebsiteName?.trim() && !intake.websiteId) {
    errors.website = 'Pick an existing website, or create one';
  }

  const url = intake.targetUrl.trim();
  if (!url) {
    errors.targetUrl = 'Enter the URL the walkthrough should open';
    return errors;
  }
  let parsed: URL | null = null;
  try {
    parsed = new URL(url);
  } catch {
    parsed = null;
  }
  if (!parsed || (parsed.protocol !== 'http:' && parsed.protocol !== 'https:')) {
    errors.targetUrl = 'Enter a full http:// or https:// URL';
  }
  return errors;
}

/**
 * The walkthrough screen's address for a project, with the start intent.
 *
 * `start=1` is the instruction to begin recording on arrival — the
 * operator pressed Start on the previous screen and should not have to
 * press it again. `url` is the target they typed, carried because the
 * screen's own suggestion comes from the application's stored base URL,
 * which an *existing* application may have set to something else.
 */
export function walkthroughRoute(projectId: string, targetUrl: string): string {
  return `/projects/${projectId}/walkthrough?start=1&url=${encodeURIComponent(
    targetUrl.trim(),
  )}`;
}

/**
 * Create the application and project this walkthrough belongs to.
 *
 * **Idempotent through `context`.** A retry after a failure, or an
 * operator who starts a walkthrough and then submits the upload form,
 * must get the same project — two projects for one intake is the failure
 * this guards, and it is invisible until somebody wonders why their
 * evidence is split across two.
 *
 * Throws whatever the API threw. The caller shows it; nothing here
 * swallows a backend message.
 */
export async function prepareWalkthroughProject(
  intake: WalkthroughIntake,
  context: WalkthroughContext,
): Promise<PreparedWalkthrough> {
  const problems = validateWalkthroughIntake(intake);
  const first = Object.keys(problems)[0];
  if (first) throw new Error(problems[first]);

  const targetUrl = intake.targetUrl.trim();

  let websiteId = intake.newWebsiteName?.trim()
    ? context.websiteId
    : intake.websiteId ?? null;
  if (!websiteId) {
    websiteId = (
      await createWebsite({
        name: (intake.newWebsiteName ?? '').trim(),
        // The walkthrough screen suggests the project's own application
        // URL, so recording the entered target is what pre-fills it.
        base_url: targetUrl,
      })
    ).id;
    context.websiteId = websiteId;
  }

  let projectId = context.projectId;
  if (!projectId) {
    projectId = (
      await createProjectInWebsite({
        website_id: websiteId,
        name: intake.projectName.trim(),
      })
    ).id;
    context.projectId = projectId;
  }

  return { projectId, websiteId, route: walkthroughRoute(projectId, targetUrl) };
}
