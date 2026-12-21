/* ================================================================
   Project service — real backend integration.

   Uses the demo API, which owns the application/project/ingestion half
   of the pipeline:

     GET  /demo/websites                    list applications
     POST /demo/websites                    create an application context
     GET  /demo/projects
     GET  /demo/projects/{id}
     POST /demo/projects                    a testing scope inside one
     POST /demo/ingest/file                 multipart: project_id + file
     POST /demo/ingest/text                 pasted text
     GET  /demo/projects/{id}/documents
     GET  /demo/projects/{id}/segments

   No mock data: every function returns what the backend said, or throws
   an `ApiError` carrying the backend's own message.

   `GET /demo/websites` was previously unused, and the intake screen
   offered a hardcoded one-item dropdown instead. Picking that entry
   still POSTed a *new* website row with the same name, so every project
   created a duplicate application. Listing them is what makes
   "select an existing website" mean select.
   ================================================================ */

import { ApiError, demoGet, demoGetAll, demoPost, demoPostForm } from '../client';
import type {
  DocumentOut,
  IngestionOut,
  Project,
  ProjectOut,
  ProjectSegmentsOut,
  SourceType,
  WebsiteOut,
} from '../../types';
import { deriveStatus } from '../../lib/projectStatus';

// The stage is derived in `lib/projectStatus`, which documents why it is
// not simply `ProjectOut.status`.
function toProject(row: ProjectOut): Project {
  return {
    id: row.id,
    name: row.name,
    application_name: row.website_name,
    description: row.description ?? undefined,
    status: deriveStatus(row),
    created_at: row.created_at,
    // `ProjectOut` carries no `updated_at`; the dashboard only formats it as a
    // date, and a created date is the honest value to show rather than today's.
    updated_at: row.created_at,
    document_count: row.document_count,
    segment_count: row.segment_count,
    screen_count: row.screen_count,
    test_count: row.test_count,
  };
}

// --- websites -----------------------------------------------------------------

export async function getWebsites(): Promise<WebsiteOut[]> {
  return demoGetAll<WebsiteOut>('/websites');
}

export async function createWebsite(data: {
  name: string;
  base_url: string;
}): Promise<WebsiteOut> {
  return demoPost<WebsiteOut>('/websites', data);
}

// --- projects -----------------------------------------------------------------

export async function getProjects(): Promise<Project[]> {
  const rows = await demoGetAll<ProjectOut>('/projects');
  return rows.map(toProject);
}

export async function getProject(id: string): Promise<Project | null> {
  try {
    return toProject(await demoGet<ProjectOut>(`/projects/${id}`));
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
}

/** A testing scope inside an existing application. */
export async function createProjectInWebsite(data: {
  website_id: string;
  name: string;
  description?: string | null;
}): Promise<Project> {
  const row = await demoPost<ProjectOut>('/projects', {
    website_id: data.website_id,
    name: data.name,
    description: data.description ?? null,
  });
  return toProject(row);
}

/**
 * Create an application context and a testing scope inside it.
 *
 * Two calls because the backend models them separately: a website is the
 * application under test, a project is one testing effort against it.
 * Prefer `createProjectInWebsite` when the application already exists.
 */
export async function createProject(data: {
  name: string;
  application_name: string;
  description?: string;
  base_url?: string;
}): Promise<Project> {
  const website = await createWebsite({
    name: data.application_name,
    base_url: data.base_url || 'https://example.com',
  });
  return createProjectInWebsite({
    website_id: website.id,
    name: data.name,
    description: data.description,
  });
}

// --- ingestion ----------------------------------------------------------------

/**
 * Upload one document, walkthrough capture or audio file.
 *
 * `project_id` and `file` are the only required multipart fields;
 * `language_hint` and `input_format` are optional and deliberately left
 * unset for an ordinary document — `input_format: "transcript"` is for a
 * recorded conversation circulated as a PDF or DOCX, and setting it on a
 * specification would route it down the transcript path.
 *
 * Free of provider cost for documents. **Audio is the exception**: it is
 * transcribed, which is a paid call, so this is only ever invoked from an
 * explicit upload action.
 *
 * The response is the real ingestion result — adapter, segment count,
 * the segments themselves and the pipeline stages the input went
 * through. The intake screen used to discard it and report "Processing…"
 * forever.
 */
export async function ingestFile(
  projectId: string,
  file: File,
  options: { languageHint?: string; inputFormat?: 'transcript' } = {},
): Promise<IngestionOut> {
  const form = new FormData();
  form.append('project_id', projectId);
  form.append('file', file);
  if (options.languageHint) form.append('language_hint', options.languageHint);
  if (options.inputFormat) form.append('input_format', options.inputFormat);
  return demoPostForm<IngestionOut>('/ingest/file', form);
}

/** Paste text, Markdown, a transcript or JSON straight into ingestion. */
export async function ingestText(data: {
  project_id: string;
  filename: string;
  text: string;
  source_type?: SourceType;
  input_format?: 'transcript';
}): Promise<IngestionOut> {
  return demoPost<IngestionOut>('/ingest/text', data);
}

// --- what was persisted -------------------------------------------------------

export async function getProjectDocuments(projectId: string): Promise<DocumentOut[]> {
  return demoGetAll<DocumentOut>(`/projects/${projectId}/documents`);
}

/** Every stored segment, grouped under the document it came from. */
export async function getProjectSegments(
  projectId: string,
): Promise<ProjectSegmentsOut> {
  return demoGet<ProjectSegmentsOut>(`/projects/${projectId}/segments`);
}
