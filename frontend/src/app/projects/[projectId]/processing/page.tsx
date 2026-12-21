"use client";
/* ================================================================
   Flow reconstruction — the first of the two paid steps.

   **This screen used to spend money by being visited.** The POST to
   `/projects/{id}/process` lived in a `useEffect` keyed on `projectId`,
   so a refresh bought a second reconstruction, the back button bought a
   third, and React's development Strict Mode — which mounts every
   component twice on purpose — bought two on the first visit. The
   progress bar was a 200ms timer counting to 90% regardless of what the
   backend was doing, and the only error the screen could show was a
   fixed sentence about "backend logs or your LLM API Key", with the real
   422 payload going to `console.error`.

   What it does now:

   - On mount it makes **free reads only** (`GET /projects/{id}/flow`,
     `GET /demo/projects/{id}`) to find out what the project already has.
   - Reconstruction starts only from the button, guarded by
     `lib/paidAction` so neither a double click nor a remount mid-request
     can start a second run.
   - A refresh after a run re-reads the stored flow instead of re-firing.
   - The whole response is shown — version, counts, traceability, the
     coverage metrics under their own names, and the estimated spend with
     its basis.
   - Dismissing an error retries nothing.

   The card, the step list and the progress styling are unchanged; the
   progress bar now reflects the real states instead of a timer.
   ================================================================ */

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useParams, useRouter } from 'next/navigation';
import {
  AlertTriangle,
  CheckCircle2,
  Circle,
  FileText,
  Loader2,
} from 'lucide-react';

import { getCurrentFlow, reconstructFlow } from '../../../../api/services/flowService';
import { getProject } from '../../../../api/services/projectService';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import TraceabilityPanel from '../../../../components/traceability/TraceabilityPanel';
import SourceCoveragePanel from '../../../../components/traceability/SourceCoveragePanel';
import {
  AlreadyRunningError,
  attemptedAt,
  run as runPaid,
} from '../../../../lib/paidAction';
import { describeSpend } from '../../../../lib/budget';
import type {
  FlowVersionDetail,
  Project,
  ReconstructResponse,
} from '../../../../types';

type Phase = 'checking' | 'idle' | 'running' | 'done' | 'error';

function extractMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export default function ProcessingPage() {
  const router = useRouter();
  const params = useParams<{ projectId: string }>();
  const projectId = params?.projectId;

  const [phase, setPhase] = useState<Phase>('checking');
  const [project, setProject] = useState<Project | null>(null);
  const [existingFlow, setExistingFlow] = useState<FlowVersionDetail | null>(null);
  const [result, setResult] = useState<ReconstructResponse | null>(null);
  const [error, setError] = useState<unknown>(null);
  /** Guards the click handler itself, beside the module-level guard. */
  const submitting = useRef(false);

  const previousAttempt = projectId ? attemptedAt('flow_reconstruction', projectId) : null;

  /**
   * Free: two GETs, no provider contact, safe on mount.
   *
   * Its state updates all happen after the reads settle — never
   * synchronously inside the mount effect, whose starting phase is already
   * `checking`.
   */
  const inspect = useCallback(() => {
    if (!projectId) return Promise.resolve();
    return Promise.all([
      getCurrentFlow(projectId),
      getProject(projectId).catch(() => null),
    ]).then(
      ([flow, row]) => {
        setExistingFlow(flow);
        setProject(row);
        setPhase(flow ? 'done' : 'idle');
      },
      (err) => {
        setError(err);
        setPhase('error');
      },
    );
  }, [projectId]);

  useEffect(() => {
    inspect();
  }, [inspect]);

  /**
   * The paid action. Only ever reached from the button below.
   *
   * No retry loop and no automatic re-run on failure: a reconstruction
   * that failed may still have been billed, and the backend states which
   * failures spent nothing rather than leaving the UI to guess.
   */
  const startReconstruction = async () => {
    if (!projectId || submitting.current) return;
    submitting.current = true;
    setPhase('running');
    setError(null);
    try {
      const response = await runPaid('flow_reconstruction', projectId, () =>
        reconstructFlow(projectId, {}),
      );
      setResult(response);
      setPhase('done');
      // Re-read the stored artifact rather than trusting the summary: the
      // flow review screen reads the same endpoint, and a mismatch here
      // would be a mismatch there.
      //
      // Its own try (review item R-29): the paid run has already succeeded,
      // so a failed *read* must not turn the screen red. Shown as "run
      // failed", it invited a second paid reconstruction of a flow that
      // already exists.
      try {
        setExistingFlow(await getCurrentFlow(projectId));
      } catch (readErr) {
        setError(
          new Error(
            `The flow was generated and saved, but this page could not load it (${extractMessage(readErr)}). Do not run it again - open Flow review or refresh this page.`,
          ),
        );
      }
    } catch (err) {
      setError(err);
      setPhase(err instanceof AlreadyRunningError ? 'running' : 'error');
    } finally {
      submitting.current = false;
    }
  };

  const spend = describeSpend(result?.budget);

  const step = phase === 'running' ? 2 : phase === 'done' ? 3 : 1;
  const progress =
    phase === 'checking' ? 5
      : phase === 'idle' ? 10
      : phase === 'running' ? 60
      : 100;

  return (
    <div
      className="flex flex-col items-center bg-gray-50 font-sans w-full py-8"
      style={{ minHeight: 'calc(100vh - 60px)' }}
    >
      <div className="w-full max-w-3xl bg-white border border-gray-200 rounded-xl shadow-sm p-10 flex flex-col items-center mx-4">
        <div
          className={`h-16 w-16 rounded-full flex items-center justify-center mb-6 ${
            phase === 'error'
              ? 'bg-red-50 text-red-600'
              : phase === 'done'
                ? 'bg-green-50 text-green-600'
                : 'bg-blue-50 text-blue-600'
          }`}
        >
          {phase === 'running' || phase === 'checking' ? (
            <Loader2 size={32} className="animate-spin" />
          ) : phase === 'done' ? (
            <CheckCircle2 size={32} />
          ) : phase === 'error' ? (
            <AlertTriangle size={32} />
          ) : (
            <FileText size={32} />
          )}
        </div>

        <h1 className="text-2xl font-bold text-gray-900 mb-2 text-center">
          {phase === 'checking' && 'Checking what this project already has…'}
          {phase === 'idle' && 'Ready to reconstruct the flow'}
          {phase === 'running' && 'Reconstructing the application flow…'}
          {phase === 'done' && 'Flow reconstructed'}
          {phase === 'error' && 'Flow reconstruction did not complete'}
        </h1>

        <div className="flex items-center text-gray-500 mb-8 space-x-2 text-sm font-medium">
          <FileText size={18} />
          <span>
            {project
              ? `${project.document_count} document(s), ${project.segment_count} source segment(s)`
              : 'Ingested document(s)'}
          </span>
          <span>&rarr;</span>
          <span>LLM reconstruction</span>
        </div>

        {/* Progress bar — the real states, not a timer. */}
        <div className="w-full bg-gray-100 rounded-full h-2.5 mb-4 overflow-hidden">
          <div
            className={`h-full rounded-full transition-all duration-300 ease-out ${
              phase === 'error' ? 'bg-red-500' : phase === 'done' ? 'bg-green-600' : 'bg-blue-600'
            }`}
            style={{ width: `${progress}%` }}
          />
        </div>

        <p className="text-gray-500 text-sm font-medium mb-8 text-center">
          {phase === 'checking' && 'Reading the project — no provider call'}
          {phase === 'idle' && 'Step 1 of 3 — input ingested, nothing spent yet'}
          {phase === 'running' &&
            'Step 2 of 3 — one request, as long as the provider takes. Do not reload this page.'}
          {phase === 'done' && 'Step 3 of 3 — flow stored and ready for review'}
          {phase === 'error' && 'The run stopped. Read the payload below before retrying.'}
        </p>

        {/* Step list */}
        <div className="w-full max-w-md mx-auto mb-8 space-y-6">
          <div className={`flex items-center space-x-4 ${step > 1 ? 'text-gray-500' : 'text-gray-900 font-medium'}`}>
            {step > 1 ? (
              <CheckCircle2 size={22} className="text-green-500" />
            ) : (
              <Circle size={22} className="text-gray-300" />
            )}
            <span className="text-base">Input ingested</span>
          </div>

          <div className={`flex items-center space-x-4 ${step === 2 ? 'text-gray-900 font-medium' : step > 2 ? 'text-gray-500' : 'text-gray-400'}`}>
            {step > 2 ? (
              <CheckCircle2 size={22} className="text-green-500" />
            ) : step === 2 ? (
              <Loader2 size={22} className="text-blue-600 animate-spin" />
            ) : (
              <Circle size={22} className="text-gray-200" />
            )}
            <span className="text-base">LLM reconstructing the application flow</span>
          </div>

          <div className={`flex items-center space-x-4 ${step === 3 ? 'text-gray-900 font-medium' : 'text-gray-400'}`}>
            {step === 3 ? (
              <CheckCircle2 size={22} className="text-green-500" />
            ) : (
              <Circle size={22} className="text-gray-200" />
            )}
            <span className="text-base">Flow stored, ready for review</span>
          </div>
        </div>

        {error != null && (
          <div className="w-full mb-6">
            <ApiErrorPanel
              error={error}
              title="Flow reconstruction"
              onDismiss={() => {
                // Dismiss only clears the banner. It never retries, because a
                // retry is a second paid call.
                setError(null);
                setPhase(existingFlow ? 'done' : 'idle');
              }}
            />
          </div>
        )}

        {/* The paid action, or what already exists. */}
        {phase === 'idle' && (
          <div className="w-full flex flex-col items-center gap-3">
            {previousAttempt && (
              <p className="text-amber-700 text-xs text-center max-w-md">
                A reconstruction was already started from this tab at{' '}
                {new Date(previousAttempt).toLocaleTimeString()} and this project
                still has no stored flow. Check the budget before paying again.
              </p>
            )}
            <button
              onClick={startReconstruction}
              className="px-6 py-2.5 bg-amber-600 text-white rounded-lg text-sm font-semibold hover:bg-amber-700 disabled:opacity-60 transition-colors shadow-sm"
              title="Sends one request to the configured LLM provider. This costs money."
            >
              Start flow reconstruction (paid)
            </button>
            <p className="text-gray-500 text-xs text-center max-w-md">
              This sends the project&rsquo;s source segments to the configured
              provider. Nothing is spent until you press it, and nothing on this
              page starts it by itself.
            </p>
            <button
              onClick={() => router.push(`/projects/${projectId}/budget`)}
              className="text-blue-600 hover:underline text-xs font-medium"
            >
              Check the budget first
            </button>
          </div>
        )}

        {phase === 'done' && existingFlow && (
          <div className="w-full flex flex-col items-center gap-4">
            <div className="text-sm text-gray-600 text-center">
              <strong>{existingFlow.flow.name}</strong> &mdash; v
              {existingFlow.version_no}{' '}
              ({existingFlow.origin === 'ai_generated' ? 'AI generated' : 'human edited'}),{' '}
              {existingFlow.screen_count} screen(s), {existingFlow.rule_count} rule(s),
              citing {existingFlow.cited_segment_count} source segment(s)
            </div>
            <button
              onClick={() => router.push(`/projects/${projectId}/flow-review`)}
              className="px-6 py-2.5 bg-blue-600 text-white rounded-lg text-sm font-semibold hover:bg-blue-700 transition-colors shadow-sm"
            >
              Review the flow &rarr;
            </button>
          </div>
        )}

        {phase === 'running' && (
          <p className="text-gray-500 text-xs text-center max-w-md">
            One request is in flight. Reloading would abandon the response: the
            run is rolled back server-side on a client disconnect, so the money
            would be spent and nothing persisted.
          </p>
        )}

        <button
          onClick={() => router.push('/dashboard')}
          disabled={phase === 'running'}
          className="mt-8 px-8 py-2.5 border border-gray-300 rounded-lg text-sm font-medium text-gray-700 hover:bg-gray-50 disabled:opacity-50 transition-colors w-full max-w-[220px]"
        >
          {phase === 'running' ? 'Running…' : 'Back to projects'}
        </button>
      </div>

      {/* Everything the run reported. Only present after an actual run. */}
      {result && (
        <div className="w-full max-w-3xl mx-4 mt-6 flex flex-col gap-4">
          {spend && (
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">What this run cost</h2>
              </div>
              <div className="card-body">
                <div className="spend-grid">
                  {spend.rows.map((row) => (
                    <div key={row.label} className="spend-row">
                      <span className="spend-row-label">{row.label}</span>
                      <span className="spend-row-value">{row.value}</span>
                    </div>
                  ))}
                </div>
                <p className="spend-basis">{spend.basis}</p>
              </div>
            </div>
          )}

          <div className="card">
            <div className="card-header">
              <h2 className="card-title">Traceability of the generated flow</h2>
            </div>
            <div className="card-body">
              <TraceabilityPanel report={result.traceability} />
              <p className="text-text-secondary text-xs mt-3">
                Run {result.processing_run_id} &mdash; status{' '}
                <code>{result.status}</code> &mdash; {result.llm.provider}/
                {result.llm.model}, {result.llm.tokens.input_tokens} in /{' '}
                {result.llm.tokens.output_tokens} out
                {result.llm.latency_ms !== null && `, ${result.llm.latency_ms} ms`}
              </p>
            </div>
          </div>

          {result.source_coverage && (
            <div className="card">
              <div className="card-body">
                <SourceCoveragePanel
                  report={result.source_coverage}
                  traceability={result.traceability.coverage}
                />
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
