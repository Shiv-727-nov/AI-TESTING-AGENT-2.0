"use client";
/* ================================================================
   Project intake — create a website and a project, then ingest.

   Changes against the current backend:

   - **The website dropdown was a hardcoded one-item list.** Selecting
     "shopmart.com" still POSTed a *new* `/demo/websites` row with that
     name, so every project created a duplicate application and the
     dropdown never reflected reality. `GET /demo/websites` exists and is
     now what fills it; picking an existing application reuses its id.
   - **The ingestion result was discarded.** `/demo/ingest/file` returns
     the adapter it chose, the segment count, the segments themselves and
     the pipeline stages the input went through. The screen showed a
     perpetual "Processing..." badge instead. Each upload now reports what
     it actually produced, per file, including a partial result when one
     file of several fails.
   - **Upload errors lost the backend's message.** An adapter failure now
     surfaces with its code and detail, against the file that caused it.
   - **Double submit was possible.** The submit button was disabled, but
     a second Enter key in a text input re-entered the handler before the
     first state update landed; a ref guard closes that.
   - **Playwright recording is live.** The button was `disabled` with no
     handler and said so in its own copy: "There is no HTTP endpoint that
     starts it". One existed by then -
     `POST /api/v1/projects/{id}/walkthrough/sessions` - and this page had
     not been revisited. It now creates the website and project and hands
     off to that project's walkthrough screen, which is the one place a
     recording is driven from.
   - **A walkthrough-first project needed no file.** `validate()` demanded
     an upload on every path, which refused exactly the project a
     walkthrough creates: the recording is the source. Files are required
     only where they are the source.
   - Pasting a URL as a document source is still unimplemented and marked.

   Nothing here contacts an LLM for a document. **Audio is the
   exception**: `/demo/ingest/file` transcribes audio, which is a paid
   call, so audio uploads are labelled.
   ================================================================ */

import { useRouter } from "next/navigation";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Check,
  FileText,
  Link as LinkIcon,
  Loader2,
  Mic,
  Video,
  X,
} from "lucide-react";

import {
  createProjectInWebsite,
  createWebsite,
  getWebsites,
  ingestFile,
} from "../../../api/services/projectService";
import {
  prepareWalkthroughProject,
  validateWalkthroughIntake,
} from "../../../api/services/walkthroughStart";
import { extractErrorMessage } from "../../../api/client";
import ApiErrorPanel from "../../../components/feedback/ApiErrorPanel";
import type { IngestionOut, WebsiteOut } from "../../../types";

const AUDIO_EXTENSIONS = [
  ".mp3",
  ".wav",
  ".m4a",
  ".mp4",
  ".aac",
  ".ogg",
  ".opus",
  ".flac",
  ".aiff",
];

function isAudio(file: File): boolean {
  const name = file.name.toLowerCase();
  return (
    file.type.startsWith("audio/") ||
    AUDIO_EXTENSIONS.some((ext) => name.endsWith(ext))
  );
}

/**
 * `LanguageHint` on `/demo/ingest/file`, which the UI never offered.
 *
 * Audio only, and ignored for every other input. `hinglish` is an
 * application-level hint for Hindi/English code-switching rather than a
 * provider language code, which is why the list is the backend's own
 * closed set and not a locale picker. The transcript is never
 * translated.
 */
const LANGUAGE_HINTS = ["auto", "english", "hinglish", "tamil"] as const;
type LanguageHint = (typeof LANGUAGE_HINTS)[number];

/** One queued upload, and what the backend said about it. */
interface Upload {
  file: File;
  state: "queued" | "uploading" | "done" | "failed";
  result?: IngestionOut;
  error?: string;
}

export default function ProjectIntakePage() {
  const router = useRouter();

  const [websites, setWebsites] = useState<WebsiteOut[]>([]);
  const [websitesError, setWebsitesError] = useState<unknown>(null);
  const [loadingWebsites, setLoadingWebsites] = useState(true);

  const [formData, setFormData] = useState({
    websiteId: "",
    newWebsite: "",
    isNewWebsite: false,
    name: "",
    targetUrl: "",
  });

  const [uploads, setUploads] = useState<Upload[]>([]);
  /** Audio only; ignored for every other input. */
  const [languageHint, setLanguageHint] = useState<LanguageHint>("auto");
  /**
   * Whether these inputs are recorded conversations rather than
   * specifications.
   *
   * `input_format: "transcript"` is what selects the transcript
   * reconstruction path in M3 for a conversation circulated as a PDF,
   * DOCX or text file — indistinguishable from an ordinary document by
   * anything ingestion records, which is why the backend asks rather
   * than guessing. It never changes which adapter parses the bytes.
   */
  const [asTranscript, setAsTranscript] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  /** Creating the project before handing off to the recording screen. */
  const [startingWalkthrough, setStartingWalkthrough] = useState(false);
  const [errors, setErrors] = useState<Record<string, string>>({});
  const [submitError, setSubmitError] = useState<unknown>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const inFlight = useRef(false);
  // What an earlier attempt already created. A retry after a failed upload
  // reuses them instead of creating a second website and project, and sends
  // only the files that have not succeeded yet (review item R-25).
  const createdWebsiteId = useRef<string | null>(null);
  const createdProjectId = useRef<string | null>(null);

  // The read. Its state updates all happen after the request settles —
  // never synchronously inside the mount effect, whose starting state is
  // already the loading state.
  const loadWebsites = useCallback(() => {
    const run = async () => {
      const rows = await getWebsites();
      setWebsites(rows);
      setFormData((d) => ({
        ...d,
        // Default to the first existing application, or to creating one
        // when there is none — rather than to a name that may not exist.
        websiteId: rows[0]?.id ?? "",
        isNewWebsite: rows.length === 0,
      }));
    };
    return run()
      .catch((err) => {
        setWebsitesError(err);
        setFormData((d) => ({ ...d, isNewWebsite: true }));
      })
      .finally(() => {
        setLoadingWebsites(false);
      });
  }, []);

  useEffect(() => {
    loadWebsites();
  }, [loadWebsites]);

  /**
   * The project context both paths need: a name, and an application.
   *
   * Shared so the walkthrough path cannot drift from the upload path about
   * what a project needs to exist - they create the same two rows through
   * the same two calls.
   */
  const validateContext = (errs: Record<string, string>): void => {
    if (!formData.name.trim()) errs.name = "Project name is required";
    if (formData.isNewWebsite) {
      if (!formData.newWebsite.trim())
        errs.website = "Website name is required";
    } else if (!formData.websiteId) {
      errs.website = "Pick an existing website, or create one";
    }
  };

  const validate = (): boolean => {
    const errs: Record<string, string> = {};
    validateContext(errs);
    // A project needs *a* source, and on this path the source is a file.
    // A walkthrough-first project is validated by `validateWalkthrough`
    // instead: its recording is the source, and demanding an upload here
    // refused the very project the walkthrough exists to create.
    if (uploads.length === 0) errs.files = "Add at least one file to ingest";
    setErrors(errs);
    return Object.keys(errs).length === 0;
  };

  /** The intake this screen holds, in the shape the shared module reads. */
  const walkthroughIntake = () => ({
    projectName: formData.name,
    targetUrl: formData.targetUrl,
    websiteId: formData.isNewWebsite ? null : formData.websiteId,
    newWebsiteName: formData.isNewWebsite ? formData.newWebsite : null,
  });

  /**
   * The website and the project, created once however many times this runs.
   *
   * Both entry points call it, and both reuse `createdWebsiteId` /
   * `createdProjectId`, so a retry after a failure - or an operator who
   * starts a walkthrough and then submits the upload form - gets the same
   * project rather than a duplicate.
   */
  const ensureProject = async (): Promise<string> => {
    let websiteId = formData.isNewWebsite
      ? createdWebsiteId.current
      : formData.websiteId;
    if (!websiteId) {
      websiteId = (
        await createWebsite({
          name: formData.newWebsite.trim(),
          base_url: formData.targetUrl.trim() || "https://example.com",
        })
      ).id;
      createdWebsiteId.current = websiteId;
    }
    if (!createdProjectId.current) {
      createdProjectId.current = (
        await createProjectInWebsite({
          website_id: websiteId,
          name: formData.name.trim(),
        })
      ).id;
    }
    return createdProjectId.current;
  };

  /**
   * Create the project and open its walkthrough screen, recording.
   *
   * The sequence lives in `api/services/walkthroughStart`, which is what the
   * frontend tests exercise - this handler is the part that cannot be tested
   * without a DOM renderer, so it holds as little as possible. The browser
   * itself is launched by the backend session manager from the walkthrough
   * screen, which is the one place a recording begins.
   */
  const handleStartWalkthrough = async () => {
    if (inFlight.current) return;
    const problems = validateWalkthroughIntake(walkthroughIntake());
    setErrors(problems);
    if (Object.keys(problems).length > 0) return;
    inFlight.current = true;
    setStartingWalkthrough(true);
    setSubmitError(null);
    try {
      const prepared = await prepareWalkthroughProject(walkthroughIntake(), {
        websiteId: createdWebsiteId.current,
        projectId: createdProjectId.current,
      });
      createdWebsiteId.current = prepared.websiteId;
      createdProjectId.current = prepared.projectId;
      router.push(prepared.route);
    } catch (err) {
      setSubmitError(err);
      setStartingWalkthrough(false);
      inFlight.current = false;
    }
    // On success the route change unmounts this page, so the flags are left
    // set: clearing them would re-enable a button on a page that is going
    // away, and a second click would create a second project.
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (inFlight.current) return;
    if (!validate()) return;
    inFlight.current = true;
    setSubmitting(true);
    setErrors({});
    setSubmitError(null);

    try {
      // 1 and 2. The application context and the testing scope inside it,
      //    created once however many retries - and shared with the
      //    walkthrough path, so the two cannot disagree about what a
      //    project needs or create two of them.
      const project = { id: await ensureProject() };

      // 3. Ingest each file, keeping what each one produced. A failure on
      //    one file does not discard the successes before it: the project
      //    and those documents exist, and pretending otherwise would send
      //    the user back to create a duplicate project.
      let failed = 0;
      for (let i = 0; i < uploads.length; i += 1) {
        if (uploads[i].state === "done") continue; // stored by an earlier attempt
        setUploads((prev) =>
          prev.map((u, j) => (j === i ? { ...u, state: "uploading" } : u)),
        );
        try {
          const result = await ingestFile(project.id, uploads[i].file, {
            // Both are optional and sent only when the reviewer chose
            // them: an unset `input_format` is what keeps every ordinary
            // document on the path it already takes.
            ...(isAudio(uploads[i].file) && languageHint !== "auto"
              ? { languageHint }
              : {}),
            ...(asTranscript ? { inputFormat: "transcript" as const } : {}),
          });
          setUploads((prev) =>
            prev.map((u, j) => (j === i ? { ...u, state: "done", result } : u)),
          );
        } catch (err) {
          failed += 1;
          const message = extractErrorMessage(err);
          setUploads((prev) =>
            prev.map((u, j) =>
              j === i ? { ...u, state: "failed", error: message } : u,
            ),
          );
        }
      }

      if (failed > 0) {
        setSubmitError(
          new Error(
            `${failed} of ${uploads.length} file(s) failed to ingest. The project was created and the successful documents are stored — review the table below, then continue when you are ready.`,
          ),
        );
        return;
      }

      // Flow reconstruction is a paid step and is **not** started here.
      // The next screen reads what exists and waits for an explicit action.
      router.push(`/projects/${project.id}/processing`);
    } catch (err) {
      setSubmitError(err);
    } finally {
      setSubmitting(false);
      inFlight.current = false;
    }
  };

  const handleFileSelect = (e: React.ChangeEvent<HTMLInputElement>) => {
    // Copied now: `files` is a live list, and resetting the input below empties
    // it before React runs the state update, which then queued nothing.
    const picked = Array.from(e.target.files ?? []);
    if (picked.length === 0) return;
    setUploads((prev) => [
      ...prev,
      ...picked.map((file): Upload => ({ file, state: "queued" })),
    ]);
    // Reset the input so re-picking the same file fires onChange again.
    e.target.value = "";
  };

  const removeUpload = (index: number) => {
    setUploads((prev) => prev.filter((_, i) => i !== index));
  };

  const formatSize = (bytes: number) => {
    if (bytes > 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    return `${(bytes / 1024).toFixed(1)} KB`;
  };

  const anyAudio = uploads.some((u) => isAudio(u.file));
  const ingested = uploads.filter((u) => u.state === "done");
  const totalSegments = ingested.reduce(
    (sum, u) => sum + (u.result?.segment_count ?? 0),
    0,
  );

  return (
    <div className="page-intake max-w-4xl mx-auto p-6">
      <form onSubmit={handleSubmit} className="flex flex-col gap-10">
        {submitError != null && (
          <ApiErrorPanel
            error={submitError}
            title="Project intake"
            onDismiss={() => setSubmitError(null)}
          />
        )}

        {/* Top Details */}
        <div className="flex flex-col gap-6 mt-4">
          <div className="flex items-start gap-4">
            <div className="w-32 pt-2 text-right font-medium">Website</div>
            <div className="flex-1">
              <div className="flex items-center gap-4">
                {!formData.isNewWebsite ? (
                  <select
                    className={`input max-w-md w-64 ${errors.website ? "input-error" : ""}`}
                    value={formData.websiteId}
                    onChange={(e) =>
                      setFormData((d) => ({ ...d, websiteId: e.target.value }))
                    }
                    disabled={loadingWebsites}
                  >
                    {loadingWebsites && (
                      <option value="">Loading applications…</option>
                    )}
                    {!loadingWebsites && websites.length === 0 && (
                      <option value="">No application exists yet</option>
                    )}
                    {websites.map((website) => (
                      <option key={website.id} value={website.id}>
                        {website.name} ({website.project_count} project
                        {website.project_count === 1 ? "" : "s"})
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    className={`input max-w-md w-64 ${errors.website ? "input-error" : ""}`}
                    type="text"
                    placeholder="e.g. acme.com"
                    value={formData.newWebsite}
                    onChange={(e) =>
                      setFormData((d) => ({ ...d, newWebsite: e.target.value }))
                    }
                  />
                )}
                <button
                  type="button"
                  className="text-text-secondary hover:text-text hover:underline text-sm font-medium"
                  onClick={() =>
                    setFormData((d) => ({
                      ...d,
                      isNewWebsite: !d.isNewWebsite,
                    }))
                  }
                  disabled={!formData.isNewWebsite && websites.length === 0}
                >
                  {formData.isNewWebsite
                    ? "Pick an existing one"
                    : "+ New website"}
                </button>
              </div>
              {errors.website && (
                <p className="form-error mt-1">{errors.website}</p>
              )}
              <p className="text-text-muted text-xs mt-2">
                A website can have many projects — one per screen or per
                multi-screen flow (checkout, signup, settings, etc). Picking an
                existing one reuses it rather than creating a second application
                with the same name.
              </p>
              {websitesError != null && (
                <p className="form-error mt-1">
                  Existing applications could not be listed (
                  {extractErrorMessage(websitesError)}). You can still create a
                  new one.
                </p>
              )}
            </div>
          </div>

          <div className="flex items-start gap-4">
            <div className="w-32 pt-2 text-right font-medium">Project name</div>
            <div className="flex-1">
              <input
                className={`input max-w-md w-96 ${errors.name ? "input-error" : ""}`}
                type="text"
                placeholder="e.g. Checkout flow v2"
                value={formData.name}
                onChange={(e) =>
                  setFormData((d) => ({ ...d, name: e.target.value }))
                }
              />
              {errors.name && <p className="form-error mt-1">{errors.name}</p>}
            </div>
          </div>
        </div>

        {/* Option A - Record Walkthrough */}
        <div className="flex flex-col gap-4">
          <h3 className="font-bold text-[15px]">
            Option A — Record a walkthrough live
          </h3>
          <div className="card">
            <div className="card-body">
              <div className="flex justify-between items-start mb-6">
                <div>
                  <div className="flex items-center gap-2 mb-2">
                    <div className="w-3 h-3 rounded-full bg-primary flex items-center justify-center">
                      <div className="w-1.5 h-1.5 rounded-full bg-surface"></div>
                    </div>
                    <span className="font-bold text-[14px]">
                      Record walkthrough with Playwright
                    </span>
                  </div>
                  <p className="text-text-secondary text-[13px] max-w-2xl pl-5">
                    Opens the target in a real Chromium window and records
                    what you do: every screen, its controls, each
                    interaction and each navigation. Nothing is stored until
                    you finish and review the capture, and the recording
                    becomes this project&apos;s source evidence — no terminal,
                    no upload.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-primary font-semibold whitespace-nowrap"
                  onClick={handleStartWalkthrough}
                  disabled={startingWalkthrough || submitting}
                >
                  {startingWalkthrough ? (
                    <span className="inline-flex items-center gap-2">
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Creating project…
                    </span>
                  ) : (
                    "Start Playwright Walkthrough"
                  )}
                </button>
              </div>

              <div className="flex flex-col gap-2 pl-5">
                <div className="flex items-center gap-4">
                  <span className="font-medium text-[13px]">Target URL</span>
                  <input
                    className="input flex-1 max-w-md"
                    type="url"
                    placeholder="https://staging.yourapp.com"
                    value={formData.targetUrl}
                    onChange={(e) =>
                      setFormData((d) => ({ ...d, targetUrl: e.target.value }))
                    }
                  />
                </div>
                {errors.targetUrl && (
                  <p className="form-error">{errors.targetUrl}</p>
                )}
                <p className="text-text-secondary text-[12px]">
                  The project is created first, then its walkthrough screen
                  opens and starts recording. A target a server-side browser
                  must not be sent to is refused before any browser launches.
                </p>
              </div>
            </div>
          </div>
        </div>

        <hr className="border-border-strong" />

        {/* Option B - Provide requirements another way */}
        <div className="flex flex-col gap-4">
          <h3 className="font-bold text-[15px]">
            Option B — Provide requirements another way
          </h3>

          <div className="grid grid-cols-4 gap-4 mb-2">
            <button
              type="button"
              className="card p-6 flex flex-col items-center justify-center hover:bg-surface-alt transition-colors cursor-pointer text-text hover:border-primary"
              onClick={() => fileInputRef.current?.click()}
            >
              <FileText className="text-primary mb-3" size={26} />
              <span className="font-bold text-[13px]">Upload PDF</span>
              <span className="text-text-muted text-xs mt-1">
                or DOCX, TXT, MD, JSON
              </span>
            </button>
            <button
              type="button"
              className="card p-6 flex flex-col items-center justify-center hover:bg-surface-alt transition-colors cursor-pointer text-text hover:border-primary"
              onClick={() => fileInputRef.current?.click()}
            >
              <Mic className="text-warning mb-3" size={26} />
              <span className="font-bold text-[13px]">Upload audio</span>
              <span className="text-text-muted text-xs mt-1">
                transcribed — paid
              </span>
            </button>
            <button
              type="button"
              className="card p-6 flex flex-col items-center justify-center hover:bg-surface-alt transition-colors cursor-pointer text-text hover:border-primary"
              onClick={() => fileInputRef.current?.click()}
            >
              <Video className="text-info mb-3" size={26} />
              <span className="font-bold text-[13px]">Walkthrough capture</span>
              <span className="text-text-muted text-xs mt-1">
                *.walkthrough.json
              </span>
            </button>
            <div className="card p-6 flex flex-col items-center justify-center text-text opacity-60">
              <LinkIcon className="text-success mb-3" size={26} />
              <span className="font-bold text-[13px]">Paste URL</span>
              <span className="text-text-muted text-xs mt-1">
                no endpoint for this
              </span>
            </div>
          </div>

          <label className="border border-dashed border-border-strong rounded-lg p-10 flex flex-col items-center justify-center bg-transparent cursor-pointer hover:bg-surface-alt transition-colors mb-4">
            <span className="text-[13px] text-text-secondary mb-1">
              Drag and drop your file here, or{" "}
              <span className="text-primary underline font-medium">
                browse files
              </span>
            </span>
            <span className="text-xs text-text-muted">
              Documents: PDF, DOCX, TXT, MD, JSON, .vtt/.srt. Walkthrough:
              *.walkthrough.json. Audio: MP3, WAV, M4A, AAC, OGG, FLAC
            </span>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept=".pdf,.docx,.txt,.md,.json,.vtt,.srt,.transcript,.mp3,.wav,.m4a,.mp4,.aac,.ogg,.opus,.flac,.aiff"
              onChange={handleFileSelect}
              className="hidden"
            />
          </label>

          {anyAudio && (
            <p className="text-warning text-xs">
              One or more selected files are audio. Audio is transcribed by the
              provider on upload, which <strong>costs money</strong>. Documents
              do not.
            </p>
          )}

          {/* Ingestion options the backend accepts and the UI never offered. */}
          {uploads.length > 0 && (
            <div className="card">
              <div className="card-body flex flex-col gap-4">
                <label className="flex items-start gap-3 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={asTranscript}
                    onChange={(e) => setAsTranscript(e.target.checked)}
                    className="mt-1"
                  />
                  <span className="text-[13px]">
                    <strong>These inputs are recorded conversations.</strong>
                    <span className="block text-text-secondary text-xs mt-1">
                      Sends <code>input_format=transcript</code>, which selects
                      the transcript reconstruction path. Set it for a QA
                      walkthrough or interview circulated as a PDF, DOCX or text
                      file — nothing ingestion records can tell such a document
                      from a specification, so it has to be stated. Leave it off
                      for a specification. It never changes which adapter parses
                      the file.
                    </span>
                  </span>
                </label>

                {anyAudio && (
                  <div className="flex items-start gap-4">
                    <div className="w-32 pt-2 text-right font-medium text-[13px]">
                      Spoken language
                    </div>
                    <div className="flex-1">
                      <select
                        className="input max-w-md w-56"
                        value={languageHint}
                        onChange={(e) =>
                          setLanguageHint(e.target.value as LanguageHint)
                        }
                      >
                        {LANGUAGE_HINTS.map((hint) => (
                          <option key={hint} value={hint}>
                            {hint === "auto" ? "auto-detect" : hint}
                          </option>
                        ))}
                      </select>
                      <p className="text-text-muted text-xs mt-2">
                        Audio only; ignored for every other input.{" "}
                        <code>hinglish</code> is an application-level hint for
                        Hindi/English code-switching, not a provider language
                        code. The transcript is never translated — each
                        utterance becomes one segment, keeping its timestamps,
                        any speaker label the provider reported, and the
                        language spoken.
                      </p>
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        <div className="flex flex-col gap-2 -mt-4">
          <h3 className="font-bold text-[15px]">
            Target application URL (optional for now, required for Phase 2)
          </h3>
          <div className="flex items-center gap-4 mt-2">
            <span className="w-32 text-[13px] text-right font-medium">
              Application URL
            </span>
            <input
              className="input flex-1 max-w-md"
              type="url"
              placeholder="https://staging.yourapp.com"
              value={formData.targetUrl}
              onChange={(e) =>
                setFormData((d) => ({ ...d, targetUrl: e.target.value }))
              }
            />
          </div>
        </div>

        {/* Upload history — what ingestion actually produced */}
        <div className="flex flex-col gap-4 mt-4">
          <h3 className="font-bold text-[15px]">
            Files to ingest
            {ingested.length > 0 &&
              ` — ${totalSegments} source segment(s) stored so far`}
          </h3>

          <div className="table-wrapper">
            <table className="data-table">
              <thead>
                <tr>
                  <th>File name</th>
                  <th>Size</th>
                  <th>Status</th>
                  <th>Adapter</th>
                  <th>Segments</th>
                  <th>Pipeline</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {uploads.length === 0 ? (
                  <tr>
                    <td
                      colSpan={7}
                      className="py-8 text-center text-text-muted italic"
                    >
                      No files selected yet
                      {errors.files && (
                        <p className="form-error mt-1 not-italic">
                          {errors.files}
                        </p>
                      )}
                    </td>
                  </tr>
                ) : (
                  uploads.map((upload, i) => (
                    <tr key={`${upload.file.name}-${i}`}>
                      <td>
                        {upload.file.name}
                        {isAudio(upload.file) && (
                          <>
                            {" "}
                            <span className="badge badge-warning">
                              audio — paid
                            </span>
                          </>
                        )}
                      </td>
                      <td>{formatSize(upload.file.size)}</td>
                      <td>
                        {upload.state === "queued" && (
                          <span className="badge badge-neutral">
                            not sent yet
                          </span>
                        )}
                        {upload.state === "uploading" && (
                          <span className="badge badge-info">
                            <Loader2 className="animate-spin w-3 h-3 mr-1" />{" "}
                            Ingesting…
                          </span>
                        )}
                        {upload.state === "done" && (
                          <span className="badge badge-success">
                            <Check className="w-3 h-3 mr-1" /> Ingested
                          </span>
                        )}
                        {upload.state === "failed" && (
                          <span className="badge badge-error">
                            <AlertCircle className="w-3 h-3 mr-1" /> Failed
                          </span>
                        )}
                      </td>
                      <td className="text-xs">
                        {upload.result?.adapter ?? (
                          <span className="text-text-muted">—</span>
                        )}
                      </td>
                      <td>
                        {upload.result ? (
                          upload.result.segment_count
                        ) : (
                          <span className="text-text-muted">—</span>
                        )}
                      </td>
                      <td className="text-xs text-text-secondary">
                        {upload.result?.pipeline.join(" → ") ?? "—"}
                        {upload.error && (
                          <div className="form-error">{upload.error}</div>
                        )}
                      </td>
                      <td className="text-right">
                        <button
                          type="button"
                          className="text-text-muted hover:text-error"
                          onClick={() => removeUpload(i)}
                          disabled={upload.state === "uploading"}
                          title="Remove from the queue. An already-ingested document is not deleted."
                        >
                          <X size={16} />
                        </button>
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>

          {ingested.length > 0 && (
            <p className="text-text-muted text-xs">
              Segment counts come from the backend&rsquo;s own ingestion
              response. Confirm them before paying for a reconstruction: a
              multi-page document that yields one segment per page has not been
              split into paragraphs, and the reconstruction would be asked about
              page-sized blobs.
            </p>
          )}
        </div>

        <div className="flex justify-end items-center gap-4 mb-8">
          <button
            type="button"
            className="btn btn-secondary font-semibold"
            onClick={() => router.push('/dashboard')}
          >
            Cancel
          </button>
          <button
            type="submit"
            className="btn btn-primary font-semibold flex items-center gap-2"
            disabled={submitting}
          >
            {submitting ? (
              <>
                <Loader2 className="animate-spin w-4 h-4" /> Creating and
                ingesting…
              </>
            ) : (
              "Create project and ingest →"
            )}
          </button>
        </div>
      </form>
    </div>
  );
}
