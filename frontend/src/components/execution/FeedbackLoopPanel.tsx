"use client";

import React, { useEffect, useMemo, useState } from 'react';
import { useRouter } from 'next/navigation';
import {
  CheckCircle2,
  Clock,
  RefreshCw,
  Send,
  AlertTriangle,
  ArrowRight,
  Camera,
} from 'lucide-react';
import { demoGet, extractErrorMessage } from '../../api/client';
import { isUuid } from '../../api/services/executionService';
import {
  computeEngineCompletion,
  getRunFeedbackBundle,
  uploadFeedbackLoop,
  type FeedbackSelectionMode,
  type FeedbackUploadResponse,
} from '../../api/services/feedbackLoopService';

interface FeedbackLoopPanelProps {
  projectId: string;
  runId: string | null;
  reportData: Record<string, unknown> | null;
  pwPassed: number;
  pwFailed: number;
  apiPassed: number;
  apiFailed: number;
}

export default function FeedbackLoopPanel({
  projectId,
  runId,
  reportData,
  pwPassed,
  pwFailed,
  apiPassed,
  apiFailed,
}: FeedbackLoopPanelProps) {
  const router = useRouter();
  const [selection, setSelection] = useState<FeedbackSelectionMode>(
    pwFailed + apiFailed > 0 ? 'failed' : 'all',
  );
  const [notes, setNotes] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [uploaded, setUploaded] = useState<FeedbackUploadResponse | null>(null);
  const [targetProjectId, setTargetProjectId] = useState<string>(isUuid(projectId) ? projectId : '');
  const [projectOptions, setProjectOptions] = useState<Array<{ id: string; name: string }>>([]);

  const needsProjectPicker = !isUuid(projectId);

  useEffect(() => {
    if (!needsProjectPicker) {
      return;
    }
    let active = true;
    demoGet<Array<{ id?: string; name?: string }>>('/projects')
      .then((list) => {
        if (!active || !Array.isArray(list)) return;
        const valid = list
          .filter((item): item is { id: string; name: string } =>
            typeof item?.id === 'string' && isUuid(item.id),
          )
          .map((item) => ({ id: item.id, name: String(item.name || item.id) }));
        setProjectOptions(valid);
        if (valid.length > 0) {
          setTargetProjectId((prev) => prev || valid[0].id);
        }
      })
      .catch(() => {
        if (active) setProjectOptions([]);
      });
    return () => {
      active = false;
    };
  }, [needsProjectPicker]);

  const effectiveProjectId = isUuid(projectId) ? projectId : targetProjectId;
  const completion = useMemo(() => computeEngineCompletion(reportData), [reportData]);

  const totalPassed = pwPassed + apiPassed;
  const totalFailed = pwFailed + apiFailed;
  const totalCases = totalPassed + totalFailed;

  const canSubmit = Boolean(
    runId && isUuid(effectiveProjectId) && completion.all_engines_completed && !submitting,
  );

  const choices: Array<{
    mode: FeedbackSelectionMode;
    title: string;
    description: string;
    count: number;
    accent: string;
  }> = [
    {
      mode: 'failed',
      title: 'Failed test cases only',
      description: 'Send failed cases, errors, and failure screenshots to repair and strengthen assertions.',
      count: totalFailed,
      accent: 'border-red-300 bg-red-50/70 text-red-900',
    },
    {
      mode: 'passed',
      title: 'Passed test cases only',
      description: 'Expand boundary, negative, and resilience coverage around already-passing flows.',
      count: totalPassed,
      accent: 'border-emerald-300 bg-emerald-50/70 text-emerald-900',
    },
    {
      mode: 'all',
      title: 'Both passed & failed',
      description: 'Send the full execution matrix, screenshots, k6 metrics, and security findings.',
      count: totalCases,
      accent: 'border-blue-300 bg-blue-50/70 text-blue-900',
    },
  ];

  const handleSend = async () => {
    if (!runId || !completion.all_engines_completed) return;
    if (!isUuid(effectiveProjectId)) {
      setError('Select a Phase 1 project UUID first before uploading feedback (this report was opened under a local non-UUID route).');
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      const bundle = await getRunFeedbackBundle(runId, selection);
      const response = await uploadFeedbackLoop(effectiveProjectId, bundle, notes);
      setUploaded(response);
      if (typeof window !== 'undefined') {
        localStorage.setItem(
          `latest_feedback_${effectiveProjectId}`,
          JSON.stringify({
            feedback_id: response.feedback_id,
            source_run_id: response.source_run_id,
            baseline_run_id: response.baseline_run_id || response.source_run_id,
            next_iteration_no: response.next_iteration_no,
            selection_mode: response.selection_mode,
          }),
        );
      }
    } catch (err) {
      const msg = extractErrorMessage(err);
      const isProxyDown = /\b500\b|\b502\b|\b503\b|\b504\b|ECONNREFUSED|Internal Server Error/i.test(msg);
      setError(
        isProxyDown
          ? `${msg} — verify backend-execution is running on port 8000 (started from your PowerShell window) and try again.`
          : msg,
      );
    } finally {
      setSubmitting(false);
    }
  };

  const engineLabels: Array<{ key: keyof typeof completion.engines; label: string }> = [
    { key: 'playwright', label: 'Playwright UI' },
    { key: 'api', label: 'REST API' },
    { key: 'k6', label: 'k6 Load' },
    { key: 'security', label: 'Security (ZAP / Audit)' },
  ];

  return (
    <div className="card bg-white border border-gray-200 rounded-xl p-6 shadow-sm space-y-5 mb-10">
      <div className="flex flex-wrap items-start justify-between gap-4 border-b border-gray-100 pb-4">
        <div>
          <h2 className="text-lg font-bold text-gray-900 flex items-center gap-2">
            <RefreshCw size={18} className="text-blue-600" />
            <span>Feedback Loop — Send Execution Report to Phase 1 Test Generation</span>
          </h2>
          <p className="text-xs text-gray-500 mt-1 max-w-3xl">
            Once all enabled execution engines finish (Playwright, REST API, k6, and Security/ZAP),
            choose which test cases to send back to Phase 1 with their existing test cases, error details,
            and screenshots. Generation then continues in Test Review alongside your full project documents.
          </p>
        </div>
        {runId && (
          <span className="text-xs font-mono px-2.5 py-1 rounded-lg bg-gray-100 border border-gray-200 text-gray-700">
            run: {runId}
          </span>
        )}
      </div>

      {/* Engine completion gates */}
      <div className="flex flex-wrap gap-2">
        {engineLabels.map(({ key, label }) => {
          const state = completion.engines[key];
          const tone = !state.enabled
            ? 'bg-gray-50 border-gray-200 text-gray-500'
            : state.finished
              ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
              : 'bg-amber-50 border-amber-200 text-amber-800';
          return (
            <span
              key={key}
              className={`inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full border ${tone}`}
            >
              {state.finished ? <CheckCircle2 size={13} /> : <Clock size={13} />}
              <span>{label}:</span>
              <span className="font-mono">{state.status}</span>
            </span>
          );
        })}
      </div>

      {!runId && (
        <div className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
          <AlertTriangle size={15} className="shrink-0" />
          <span>
            No persisted <code>run_id</code> is attached to this report view yet. Run an execution or
            pick a completed run in the comparison panel below.
          </span>
        </div>
      )}

      {runId && !completion.all_engines_completed && (
        <div className="flex items-center gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
          <Clock size={15} className="shrink-0" />
          <span>
            Waiting for all enabled engines to finish before starting the feedback loop. Pending:{' '}
            <strong>{completion.pending_engines.join(', ')}</strong>.
          </span>
        </div>
      )}

      {/* Explicit user prompt for Failed / Passed / Both */}
      <div className="space-y-2">
        <div className="text-xs font-semibold uppercase tracking-wide text-gray-600">
          Which test cases should be sent into the next test-generation iteration?
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          {choices.map((choice) => {
            const active = selection === choice.mode;
            return (
              <button
                key={choice.mode}
                type="button"
                onClick={() => setSelection(choice.mode)}
                className={`text-left rounded-xl border-2 p-4 transition-all ${
                  active
                    ? `${choice.accent} shadow-sm`
                    : 'border-gray-200 bg-gray-50/40 text-gray-700 hover:border-gray-300'
                }`}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="text-sm font-bold">{choice.title}</span>
                  <span className="text-xs font-mono font-bold px-2 py-0.5 rounded bg-white/80 border border-current/20">
                    {choice.count}
                  </span>
                </div>
                <p className="text-xs opacity-85 leading-snug">{choice.description}</p>
              </button>
            );
          })}
        </div>
      </div>

      <div className="flex flex-col md:flex-row md:items-end gap-3">
        {needsProjectPicker && (
          <div className="md:w-64">
            <label
              htmlFor="feedback-target-project"
              className="block text-xs font-semibold text-gray-600 mb-1"
            >
              Target Phase 1 project
            </label>
            <select
              id="feedback-target-project"
              value={targetProjectId}
              onChange={(e) => setTargetProjectId(e.target.value)}
              className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-xs"
            >
              {projectOptions.length === 0 && (
                <option value="">No Phase 1 projects found</option>
              )}
              {projectOptions.map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.name}
                </option>
              ))}
            </select>
          </div>
        )}
        <div className="flex-1">
          <label
            htmlFor="feedback-loop-notes"
            className="block text-xs font-semibold text-gray-600 mb-1"
          >
            Optional notes for Phase 1 test generation
          </label>
          <input
            id="feedback-loop-notes"
            type="text"
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="Describe priorities for the next iteration (optional)"
            className="w-full rounded-lg border border-gray-300 px-3 py-2 text-xs focus:outline-none focus:ring-2 focus:ring-blue-500"
          />
        </div>
        <button
          type="button"
          disabled={!canSubmit}
          onClick={handleSend}
          className={`inline-flex items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold transition-colors ${
            canSubmit
              ? 'bg-blue-600 hover:bg-blue-700 text-white shadow-sm'
              : 'bg-gray-200 text-gray-500 cursor-not-allowed'
          }`}
        >
          <Send size={15} />
          <span>{submitting ? 'Uploading bundle...' : 'Send to Phase 1 Test Generation'}</span>
        </button>
      </div>

      <div className="flex items-center gap-1.5 text-[11px] text-gray-500">
        <Camera size={12} />
        <span>
          Includes selected test cases, step failures, REST API outcomes, k6 metrics, Security/ZAP
          findings, and redacted screenshot references.
        </span>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800">
          <strong>Feedback upload failed:</strong> {error}
        </div>
      )}

      {uploaded && (
        <div className="rounded-lg border border-emerald-200 bg-emerald-50 px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="text-xs text-emerald-900">
            <strong>Uploaded to Phase 1</strong> (feedback ID{' '}
            <code className="font-mono">{uploaded.feedback_id}</code>, mode{' '}
            <strong>{uploaded.selection_mode}</strong>, iteration{' '}
            {uploaded.iteration_no} → {uploaded.next_iteration_no}). Ready to generate in Test Review.
          </div>
          <button
            type="button"
            onClick={() =>
              router.push(
                `/projects/${encodeURIComponent(effectiveProjectId)}/test-review?feedback=${encodeURIComponent(uploaded.feedback_id)}`,
              )
            }
            className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 hover:bg-emerald-800 text-white text-xs font-semibold px-3.5 py-2"
          >
            <span>Open in Test Review</span>
            <ArrowRight size={13} />
          </button>
        </div>
      )}
    </div>
  );
}
