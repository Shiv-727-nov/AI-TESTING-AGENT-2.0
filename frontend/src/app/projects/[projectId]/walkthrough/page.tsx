"use client";
/* ================================================================
   Website walkthrough — record a live visit as source evidence.

   The capability existed in the backend as a recorder driven from a
   terminal (`python -m app.walkthrough.record`, which blocks on
   `input()`), an ingestion adapter and a capture contract. None of it
   was reachable from the application, so the one input a tester would
   most naturally reach for — "let me just show you the site" — had no
   screen at all.

   **This is not Phase 2 execution.** Execution drives a browser to check
   an approved test case and records a verdict; a walkthrough drives a
   browser so a person can *show* the application, and records what was
   observed. Nothing here passes or fails anything, and the two must
   never be presented as one feature.

   The shape of the screen follows the shape of the work:

     1. Start      — a URL, validated server-side before a browser opens.
     2. Record     — live counts while the operator drives the window.
     3. Review     — every observation, with the exact claim that will be
                     stored, plus the screenshots and the navigation map.
     4. Save       — persist it as an ordinary source document.

   Review sits between finishing and saving deliberately: the evidence is
   what every later generated claim is traced to, so it is read before it
   is committed, not after.

   Everything on this screen is free. No provider is contacted and no
   tokens are spent — the AI step is flow reconstruction, which this
   screen hands off to once a walkthrough is saved.
   ================================================================ */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams, useRouter, useSearchParams } from 'next/navigation';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Circle,
  Eye,
  Globe,
  Loader,
  MousePointerClick,
  Pause,
  Play,
  RefreshCw,
  Save,
  Square,
  Trash2,
} from 'lucide-react';

import {
  abortWalkthrough,
  finishWalkthrough,
  getWalkthrough,
  getWalkthroughEvidence,
  hasReviewableEvidence,
  isTerminal,
  listWalkthroughs,
  pauseWalkthrough,
  resumeWalkthrough,
  saveWalkthrough,
  startWalkthrough,
  walkthroughScreenshotUrl,
} from '../../../../api/services/walkthroughService';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import type {
  SaveWalkthroughOut,
  WalkthroughEvidenceOut,
  WalkthroughObservation,
  WalkthroughSessionOut,
  WalkthroughState,
} from '../../../../types';

/** How often a live recording's status is re-read. */
const POLL_MS = 1500;

const STATE_BADGE: Record<WalkthroughState, string> = {
  starting: 'badge-info',
  recording: 'badge-success',
  paused: 'badge-warning',
  finishing: 'badge-info',
  finished: 'badge-success',
  failed: 'badge-error',
  aborted: 'badge-neutral',
};

const STATE_LABEL: Record<WalkthroughState, string> = {
  starting: 'Starting',
  recording: 'Recording',
  paused: 'Paused — not recording',
  finishing: 'Finishing',
  finished: 'Finished',
  failed: 'Failed',
  aborted: 'Aborted',
};

const KIND_BADGE: Record<WalkthroughObservation['kind'], string> = {
  screen: 'badge-info',
  action: 'badge-success',
  navigation: 'badge-neutral',
};

function formatElapsed(seconds: number): string {
  const total = Math.max(0, Math.floor(seconds));
  const minutes = Math.floor(total / 60);
  return `${minutes}:${String(total % 60).padStart(2, '0')}`;
}

export default function WalkthroughPage() {
  const router = useRouter();
  const params = useParams<{ projectId: string }>();
  const search = useSearchParams();
  const projectId = params?.projectId;

  /* **The hand-off from New Project.** `?start=1` is an intent the operator
     expressed there by pressing Start Playwright Walkthrough; `?url=` is the
     target they typed. Read once on mount: `autoStarted` makes this
     at-most-once per arrival, and the query is stripped as soon as it is
     read so a refresh cannot launch a second browser. */
  const autoStart = search?.get('start') === '1';
  const autoStartUrl = search?.get('url') ?? '';
  const autoStarted = useRef(false);

  const [session, setSession] = useState<WalkthroughSessionOut | null>(null);
  const [past, setPast] = useState<WalkthroughSessionOut[]>([]);
  const [evidence, setEvidence] = useState<WalkthroughEvidenceOut | null>(null);
  const [saved, setSaved] = useState<SaveWalkthroughOut | null>(null);
  const [url, setUrl] = useState('');
  const [suggested, setSuggested] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);

  // The evidence read is keyed by session so a stale response from a
  // previous recording cannot overwrite the current one.
  const shownFor = useRef<string | null>(null);

  const active = session !== null && !isTerminal(session.state);
  const reviewable = session !== null && hasReviewableEvidence(session);

  /* The read. Like every other screen here, its state updates all happen
     after the request settles — never synchronously inside the mount
     effect, whose starting state is already the loading state. */
  const loadList = useCallback(() => {
    if (!projectId) return Promise.resolve();
    const run = async () => {
      const listing = await listWalkthroughs(projectId);
      setSuggested(listing.suggested_url);
      setUrl((current) => current || listing.suggested_url || '');
      const live = listing.sessions.find(
        (s) => s.session_id === listing.active_session_id,
      );
      const newest = live ?? listing.sessions[0] ?? null;
      setSession(newest);
      setPast(listing.sessions.filter((s) => s.session_id !== newest?.session_id));
    };
    return run();
  }, [projectId]);

  useEffect(() => {
    loadList()
      .catch(setError)
      .finally(() => setLoading(false));
  }, [loadList]);

  /* Poll only while something is actually recording. A finished session
     cannot change, so polling it would be a request per second for an
     answer that is already known. */
  useEffect(() => {
    if (!projectId || !session || isTerminal(session.state)) return;
    const id = session.session_id;
    const timer = setInterval(() => {
      getWalkthrough(projectId, id)
        .then(setSession)
        .catch((err) => {
          setError(err);
          clearInterval(timer);
        });
    }, POLL_MS);
    return () => clearInterval(timer);
  }, [projectId, session]);

  /* Read the evidence as soon as there is some. */
  useEffect(() => {
    if (!projectId || !session || !hasReviewableEvidence(session)) return;
    if (shownFor.current === session.session_id) return;
    shownFor.current = session.session_id;
    getWalkthroughEvidence(projectId, session.session_id)
      .then(setEvidence)
      .catch(setError);
  }, [projectId, session]);

  const run = useCallback(
    async (label: string, action: () => Promise<void>) => {
      setBusy(label);
      setError(null);
      try {
        await action();
      } catch (err) {
        setError(err);
      } finally {
        setBusy(null);
      }
    },
    [],
  );

  const onStart = () =>
    run('start', async () => {
      if (!projectId) return;
      setEvidence(null);
      setSaved(null);
      shownFor.current = null;
      setSession(await startWalkthrough(projectId, url.trim()));
    });

  /* Start on arrival when New Project said to, and only then. Depends on
     `loading` so it runs after the listing has settled - that listing is
     what says whether a session is already recording, and starting over a
     live one would be refused by the backend as a second session for the
     project. */
  useEffect(() => {
    if (!autoStart || loading || autoStarted.current) return;
    autoStarted.current = true;
    const target = autoStartUrl.trim() || url.trim();
    // **Deferred by one task, and cancellable.** A launch started in the
    // effect body cannot be called off: a screen unmounted between mount and
    // the POST landing - a back-navigation, a development double render -
    // leaves a Chromium window nobody is watching. The cleanup below cancels
    // it while cancelling is still free. It also keeps this screen's rule
    // that no state update happens synchronously inside an effect.
    const launch = setTimeout(() => {
      // Strip the intent before launching: the browser takes seconds to come
      // up, and a refresh in that window must not ask for another.
      router.replace(`/projects/${projectId}/walkthrough`);
      if (active) return; // returning to a recording already in progress
      run('start', async () => {
        if (!projectId) return;
        setEvidence(null);
        setSaved(null);
        shownFor.current = null;
        const started = await startWalkthrough(projectId, target);
        setUrl(target);
        setSession(started);
      });
    }, 0);
    return () => clearTimeout(launch);
  }, [autoStart, autoStartUrl, loading, active, projectId, router, run, url]);

  const onPause = () =>
    run('pause', async () => {
      if (!projectId || !session) return;
      setSession(await pauseWalkthrough(projectId, session.session_id));
    });

  const onResume = () =>
    run('resume', async () => {
      if (!projectId || !session) return;
      setSession(await resumeWalkthrough(projectId, session.session_id));
    });

  const onFinish = () =>
    run('finish', async () => {
      if (!projectId || !session) return;
      setSession(await finishWalkthrough(projectId, session.session_id));
    });

  const onAbort = () =>
    run('abort', async () => {
      if (!projectId || !session) return;
      setSession(await abortWalkthrough(projectId, session.session_id));
      setEvidence(null);
    });

  const onSave = () =>
    run('save', async () => {
      if (!projectId || !session) return;
      const result = await saveWalkthrough(projectId, session.session_id);
      setSaved(result);
      setSession(await getWalkthrough(projectId, session.session_id));
    });

  /** The navigation map: which screen led to which, and what caused it. */
  const navigations = useMemo(
    () => (evidence?.observations ?? []).filter((o) => o.kind === 'navigation'),
    [evidence],
  );
  const interactions = useMemo(
    () => (evidence?.observations ?? []).filter((o) => o.kind === 'action'),
    [evidence],
  );
  const claimByIndex = useMemo(() => {
    const map = new Map<number, WalkthroughObservation>();
    for (const o of evidence?.observations ?? []) map.set(o.index, o);
    return map;
  }, [evidence]);

  if (loading) {
    return (
      <div className="loading-state">
        <Loader size={20} className="animate-spin" />
        <span>Reading this project&rsquo;s walkthroughs&hellip;</span>
      </div>
    );
  }

  return (
    <div className="sources-page">
      {error != null && (
        <ApiErrorPanel error={error} title="Walkthrough" onDismiss={() => setError(null)} />
      )}

      {/* --- 1. Start ------------------------------------------------- */}
      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Globe size={15} /> Record a website walkthrough
          </h2>
          {session && (
            <span className={`badge ${STATE_BADGE[session.state]}`}>
              {STATE_LABEL[session.state]}
            </span>
          )}
        </div>
        <div className="card-body">
          <p className="text-text-secondary text-xs">
            A browser opens on this machine and you drive it. Every screen you
            visit, every control you use and every navigation that follows is
            recorded as <strong>source evidence</strong> — the same kind of
            evidence an uploaded PDF produces, and traceable in the same way.
            This is not test execution: nothing is checked, and nothing passes
            or fails.
          </p>
          <p className="text-text-muted text-xs mt-2">
            <strong>Values you type are never recorded.</strong> The capture has
            no field for them, so a password or token has nowhere to live, and
            query strings are stripped from every URL it keeps. Visible page
            text <em>is</em> captured, so avoid walking through a screen that is
            displaying a live credential.
          </p>

          {!active && (
            <div className="flex items-center gap-2 mt-3">
              <input
                className="input"
                type="url"
                style={{ flex: 1 }}
                placeholder="https://app.example.com/login"
                value={url}
                onChange={(e) => setUrl(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && url.trim()) onStart();
                }}
                disabled={busy !== null}
              />
              <button
                className="btn btn-primary btn-sm"
                onClick={onStart}
                disabled={busy !== null || url.trim() === ''}
              >
                {busy === 'start' ? (
                  <Loader size={14} className="animate-spin" />
                ) : (
                  <Play size={14} />
                )}
                {busy === 'start' ? 'Opening the browser…' : 'Start walkthrough'}
              </button>
            </div>
          )}
          {!active && suggested && url.trim() !== suggested && (
            <button
              className="btn btn-ghost btn-sm mt-2"
              onClick={() => setUrl(suggested)}
              disabled={busy !== null}
            >
              Use this project&rsquo;s application URL ({suggested})
            </button>
          )}
          {busy === 'start' && (
            <p className="text-text-muted text-xs mt-2">
              A window is opening. It may take a few seconds, and recording
              starts as soon as the first screen loads.
            </p>
          )}
        </div>
      </div>

      {/* --- 2. Record ------------------------------------------------- */}
      {session && !isTerminal(session.state) && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              {session.state === 'paused' ? (
                <>
                  <Pause size={15} /> Paused
                </>
              ) : (
                <>
                  <Circle size={15} /> Recording
                </>
              )}
            </h2>
            <span className="text-text-muted text-xs">
              {formatElapsed(session.elapsed_seconds)} elapsed
            </span>
          </div>
          <div className="card-body">
            <p className="text-text-secondary text-xs">
              Use the browser window that opened. Come back here when you are
              done. {session.state === 'paused' && (
                <strong>
                  While paused, nothing you do is recorded — it is discarded, not
                  saved for later.
                </strong>
              )}
            </p>

            <div className="stats-grid mt-3">
              <div className="stat-card">
                <div className="stat-card-content">
                  <span className="stat-card-value">{session.counts.screens}</span>
                  <span className="stat-card-label">screens seen</span>
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-card-content">
                  <span className="stat-card-value">{session.counts.actions}</span>
                  <span className="stat-card-label">actions recorded</span>
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-card-content">
                  <span className="stat-card-value">{session.counts.navigations}</span>
                  <span className="stat-card-label">navigations</span>
                </div>
              </div>
              <div className="stat-card">
                <div className="stat-card-content">
                  <span className="stat-card-value">{session.screenshots.length}</span>
                  <span className="stat-card-label">screenshots</span>
                </div>
              </div>
            </div>

            {session.current_url && (
              <p className="text-text-muted text-xs mt-3">
                Currently on <code>{session.current_url}</code>
              </p>
            )}

            <div className="flex items-center gap-2 mt-3">
              {session.state === 'paused' ? (
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={onResume}
                  disabled={busy !== null}
                >
                  <Play size={14} /> Resume recording
                </button>
              ) : (
                <button
                  className="btn btn-secondary btn-sm"
                  onClick={onPause}
                  disabled={busy !== null}
                >
                  <Pause size={14} /> Pause
                </button>
              )}
              <button
                className="btn btn-primary btn-sm"
                onClick={onFinish}
                disabled={busy !== null}
              >
                {busy === 'finish' ? (
                  <Loader size={14} className="animate-spin" />
                ) : (
                  <Square size={14} />
                )}
                Finish and review
              </button>
              <button
                className="btn btn-danger btn-sm"
                onClick={onAbort}
                disabled={busy !== null}
                title="Close the browser and throw away everything it observed"
              >
                <Trash2 size={14} /> Discard
              </button>
            </div>
          </div>
        </div>
      )}

      {/* --- failed / aborted ------------------------------------------- */}
      {session?.state === 'failed' && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              <AlertTriangle size={15} /> This walkthrough failed
            </h2>
          </div>
          <div className="card-body">
            <p className="text-text-secondary text-xs">
              {session.error ?? 'The recording ended without producing any evidence.'}
            </p>
            <p className="text-text-muted text-xs mt-2">
              Nothing was saved to this project. The browser has been closed.
              Start again above when you are ready.
            </p>
          </div>
        </div>
      )}

      {session?.state === 'aborted' && (
        <div className="card">
          <div className="card-body">
            <p className="text-text-secondary text-xs">
              This walkthrough was discarded. Nothing it observed was kept, and
              nothing was saved to the project.
            </p>
          </div>
        </div>
      )}

      {/* --- 3. Review -------------------------------------------------- */}
      {reviewable && evidence && (
        <>
          <div className="card">
            <div className="card-header">
              <h2 className="card-title">
                <Eye size={15} /> Review what was observed
              </h2>
              <button
                className="btn btn-secondary btn-sm"
                onClick={() => {
                  if (!projectId || !session) return;
                  getWalkthroughEvidence(projectId, session.session_id)
                    .then(setEvidence)
                    .catch(setError);
                }}
              >
                <RefreshCw size={14} /> Reload
              </button>
            </div>
            <div className="card-body">
              <p className="text-text-secondary text-xs">
                Every row below was <strong>observed by the browser</strong>.
                None of it was written or inferred by a model, and the sentence
                shown is exactly the text that will be stored as a source
                segment — not a summary of it.
              </p>
              <div className="sources-meta mt-2">
                <span className="badge badge-neutral">
                  started at: {evidence.start_url}
                </span>
                <span className="badge badge-neutral">
                  screens: {evidence.counts.screen ?? 0}
                </span>
                <span className="badge badge-neutral">
                  actions: {evidence.counts.action ?? 0}
                </span>
                <span className="badge badge-neutral">
                  navigations: {evidence.counts.navigation ?? 0}
                </span>
                <span className="badge badge-neutral">
                  capture version: {evidence.capture_version}
                </span>
              </div>
              {evidence.screens.length > 0 && (
                <p className="text-text-muted text-xs mt-2">
                  Distinct screens, in the order first seen:{' '}
                  {evidence.screens.map((key) => (
                    <code key={key} style={{ marginRight: 6 }}>
                      {key}
                    </code>
                  ))}
                </p>
              )}
            </div>

            <div className="table-wrapper">
              <table className="data-table data-table-compact">
                <thead>
                  <tr>
                    <th style={{ width: '3.5rem' }}>#</th>
                    <th style={{ width: '7rem' }}>Kind</th>
                    <th style={{ width: '9rem' }}>Screen</th>
                    <th>Observation, as it will be stored</th>
                  </tr>
                </thead>
                <tbody>
                  {evidence.observations.map((o) => (
                    <tr key={o.index}>
                      <td>{o.index}</td>
                      <td>
                        <span className={`badge ${KIND_BADGE[o.kind]}`}>{o.kind}</span>
                      </td>
                      <td>
                        <code>
                          {o.kind === 'navigation'
                            ? `${o.from_screen_key} → ${o.to_screen_key}`
                            : (o.screen_key ?? '—')}
                        </code>
                      </td>
                      <td>{o.claim}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          {/* Interaction history, read as a sequence rather than a table. */}
          {interactions.length > 0 && (
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <MousePointerClick size={15} /> Interaction history (
                  {interactions.length})
                </h2>
              </div>
              <div className="card-body">
                <p className="text-text-secondary text-xs">
                  What was done, in the order it was done. The control is
                  recorded; what was typed into it is not.
                </p>
                <ol className="text-xs mt-2" style={{ paddingLeft: 18 }}>
                  {interactions.map((o) => (
                    <li key={o.index} style={{ marginBottom: 4 }}>
                      {o.claim}
                    </li>
                  ))}
                </ol>
              </div>
            </div>
          )}

          {/* The navigation relationships, with the act that caused each. */}
          {navigations.length > 0 && (
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <ArrowRight size={15} /> Navigation history ({navigations.length})
                </h2>
              </div>
              <div className="table-wrapper">
                <table className="data-table data-table-compact">
                  <thead>
                    <tr>
                      <th style={{ width: '10rem' }}>From</th>
                      <th style={{ width: '10rem' }}>To</th>
                      <th>Caused by</th>
                    </tr>
                  </thead>
                  <tbody>
                    {navigations.map((o) => {
                      const trigger =
                        o.trigger_index === null ? null : claimByIndex.get(o.trigger_index);
                      return (
                        <tr key={o.index}>
                          <td>
                            <code>{o.from_screen_key}</code>
                          </td>
                          <td>
                            <code>{o.to_screen_key}</code>
                          </td>
                          <td>
                            {trigger ? (
                              trigger.claim
                            ) : (
                              <span className="text-text-muted">
                                no recorded action — the browser navigated on its own
                              </span>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Screenshots: for a human, never part of the stored capture. */}
          {evidence.screenshots.length > 0 && projectId && (
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  Captured screens ({evidence.screenshots.length})
                </h2>
              </div>
              <div className="card-body">
                <p className="text-text-secondary text-xs">
                  One image per screen, kept so you can check the recording
                  covered what you meant to show. They are{' '}
                  <strong>not</strong> part of the stored evidence and are never
                  sent to a model.
                </p>
                <div
                  className="mt-3"
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))',
                    gap: 12,
                  }}
                >
                  {evidence.screenshots.map((name) => (
                    <a
                      key={name}
                      href={walkthroughScreenshotUrl(projectId, evidence.session_id, name)}
                      target="_blank"
                      rel="noreferrer"
                      title={name}
                    >
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={walkthroughScreenshotUrl(projectId, evidence.session_id, name)}
                        alt={`Walkthrough screen ${name}`}
                        loading="lazy"
                        style={{
                          width: '100%',
                          border: '1px solid var(--color-border)',
                          borderRadius: 'var(--radius-md)',
                        }}
                      />
                    </a>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* --- 4. Save ------------------------------------------------ */}
          <div className="card">
            <div className="card-header">
              <h2 className="card-title">
                <Save size={15} /> Save as a source for this project
              </h2>
            </div>
            <div className="card-body">
              {session.saved || saved ? (
                <>
                  <p className="text-text-secondary text-xs">
                    <CheckCircle2 size={14} /> Saved. This walkthrough is now a
                    source document in the project
                    {saved ? (
                      <>
                        {' '}
                        — <code>{saved.filename}</code> with{' '}
                        <strong>{saved.segment_count}</strong> source segment(s)
                      </>
                    ) : null}
                    . It sits alongside any uploaded documents and is cited the
                    same way.
                  </p>
                  <div className="flex items-center gap-2 mt-3">
                    <button
                      className="btn btn-secondary btn-sm"
                      onClick={() => router.push(`/projects/${projectId}/sources`)}
                    >
                      View the stored segments
                    </button>
                    <button
                      className="btn btn-primary btn-sm"
                      onClick={() => router.push(`/projects/${projectId}/processing`)}
                    >
                      Reconstruct the flow from this evidence <ArrowRight size={14} />
                    </button>
                  </div>
                  <p className="text-text-muted text-xs mt-2">
                    Flow reconstruction is the paid step; it is started
                    explicitly from that screen, not from here.
                  </p>
                </>
              ) : (
                <>
                  <p className="text-text-secondary text-xs">
                    Saving persists the observations above as source segments.
                    Nothing has been written to the project yet.
                  </p>
                  <div className="flex items-center gap-2 mt-3">
                    <button
                      className="btn btn-primary btn-sm"
                      onClick={onSave}
                      disabled={busy !== null}
                    >
                      {busy === 'save' ? (
                        <Loader size={14} className="animate-spin" />
                      ) : (
                        <Save size={14} />
                      )}
                      Save {evidence.observations.length} observation(s)
                    </button>
                  </div>
                </>
              )}
            </div>
          </div>
        </>
      )}

      {/* --- earlier sessions in this process ----------------------------- */}
      {past.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Earlier walkthroughs in this session</h2>
          </div>
          <div className="card-body">
            <p className="text-text-muted text-xs">
              Live recordings belong to the running backend, so this list is
              cleared when it restarts. A walkthrough that was{' '}
              <em>saved</em> is a stored document and is unaffected.
            </p>
          </div>
          <div className="table-wrapper">
            <table className="data-table data-table-compact">
              <thead>
                <tr>
                  <th style={{ width: '9rem' }}>State</th>
                  <th>Started at</th>
                  <th style={{ width: '7rem' }}>Observations</th>
                  <th style={{ width: '7rem' }}>Saved</th>
                </tr>
              </thead>
              <tbody>
                {past.map((s) => (
                  <tr key={s.session_id}>
                    <td>
                      <span className={`badge ${STATE_BADGE[s.state]}`}>
                        {STATE_LABEL[s.state]}
                      </span>
                    </td>
                    <td>
                      <code>{s.start_url}</code>
                    </td>
                    <td>{s.counts.observations}</td>
                    <td>
                      {s.saved ? (
                        <span className="badge badge-success">yes</span>
                      ) : (
                        <span className="text-text-muted">no</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {!session && (
        <div className="card">
          <div className="empty-state">
            <h3>No walkthrough recorded yet</h3>
            <p className="text-text-secondary text-xs">
              Enter the address of the application above and a browser will open
              for you to walk through it. You can also upload documents instead,
              or do both — a project may hold a walkthrough and a specification
              side by side.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
