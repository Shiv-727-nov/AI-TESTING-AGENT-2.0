"use client";
/* ================================================================
   Phase 2 Execution Runner & History — wired to Manager /api/v1/execution APIs.

   Uses:
     - POST /api/v1/projects/{id}/tests/execute
     - GET  /api/v1/projects/{id}/tests/executions
     - GET  /api/v1/projects/{id}/tests/executions/{run_id}
     - GET  /api/v1/projects/{id}/execution/readiness
   ================================================================ */

import React, { Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useParams, useRouter, useSearchParams } from 'next/navigation';
import {
  AlertTriangle,
  ArrowRight,
  Camera,
  CheckCircle2,
  Loader2,
  Play,
  RefreshCw,
  Settings,
  ShieldAlert,
  X,
} from 'lucide-react';

import {
  executeApprovedTests,
  getExecutionReadiness,
  getExecutionRun,
  listExecutionRuns,
  resolveEvidenceUrl,
} from '../../../../api/services/executionService';
import { getProject } from '../../../../api/services/projectService';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import {
  collectRunCases,
  filterRunCases,
  statusBadgeClass,
  summarizeRunCases,
  type ExecutionFilter,
} from '../../../../lib/execution';
import type {
  ExecutionReadinessResponse,
  ExecutionRunRecord,
  Project,
} from '../../../../types';

function ExecutionPageInner() {
  const params = useParams<{ projectId: string }>();
  const projectId = params?.projectId ?? '';
  const router = useRouter();
  const searchParams = useSearchParams();
  const requestedRunId = searchParams.get('run_id');
  const autostartParam = searchParams.get('autostart') === '1';

  const [project, setProject] = useState<Project | null>(null);
  const [readiness, setReadiness] = useState<ExecutionReadinessResponse | null>(null);
  const [runs, setRuns] = useState<ExecutionRunRecord[]>([]);
  const [activeRun, setActiveRun] = useState<ExecutionRunRecord | null>(null);

  const [loading, setLoading] = useState(true);
  const [isDispatching, setIsDispatching] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [statusFilter, setStatusFilter] = useState<ExecutionFilter>('all');
  const [selectedPhoto, setSelectedPhoto] = useState<string | null>(null);

  const autoStartedRef = useRef(false);

  const loadState = useCallback(
    async (isLive: () => boolean = () => true, focusRunId?: string | null) => {
      if (!projectId) {
        setLoading(false);
        return;
      }
      try {
        const [proj, ready, history, pinned] = await Promise.all([
          getProject(projectId),
          getExecutionReadiness(projectId),
          listExecutionRuns(projectId, { limit: 25, offset: 0 }).catch(() => null),
          focusRunId ? getExecutionRun(projectId, focusRunId) : Promise.resolve(null),
        ]);
        if (!isLive()) return;
        setProject(proj);
        setReadiness(ready);
        const list = history?.runs ?? [];
        setRuns(list);
        if (pinned) {
          setActiveRun(pinned);
        } else if (list.length > 0) {
          setActiveRun(list[0]);
        } else {
          setActiveRun(null);
        }
      } catch (err) {
        if (!isLive()) return;
        setError(err);
      } finally {
        if (isLive()) setLoading(false);
      }
    },
    [projectId],
  );

  const handleDispatch = useCallback(async () => {
    if (!projectId || isDispatching) return;
    setIsDispatching(true);
    setError(null);
    try {
      const result = await executeApprovedTests(projectId);
      setActiveRun(result);
      // Reload run history & readiness so timestamps, active advisory locks, and summaries align.
      const [history, ready] = await Promise.all([
        listExecutionRuns(projectId, { limit: 25, offset: 0 }).catch(() => null),
        getExecutionReadiness(projectId).catch(() => null),
      ]);
      if (history?.runs) setRuns(history.runs);
      if (ready) setReadiness(ready);
    } catch (err) {
      setError(err);
    } finally {
      setIsDispatching(false);
    }
  }, [projectId, isDispatching]);

  useEffect(() => {
    let live = true;
    Promise.resolve()
      .then(() => (live ? loadState(() => live, requestedRunId) : undefined))
      .then(() => {
        if (!live) return;
        if (autostartParam && !autoStartedRef.current) {
          autoStartedRef.current = true;
          // Clear ?autostart=1 immediately so browser refreshes do not re-trigger dispatch.
          router.replace(`/projects/${projectId}/execution`);
          void handleDispatch();
        }
      });
    return () => {
      live = false;
    };
  }, [loadState, requestedRunId, autostartParam, projectId, router, handleDispatch]);

  const handleSelectRun = async (runId: string) => {
    if (!runId) return;
    setError(null);
    try {
      const run = await getExecutionRun(projectId, runId);
      if (run) {
        setActiveRun(run);
      }
    } catch (err) {
      setError(err);
    }
  };

  const allCases = useMemo(() => collectRunCases(activeRun), [activeRun]);
  const summary = useMemo(() => summarizeRunCases(activeRun), [activeRun]);
  const filteredCases = useMemo(
    () => filterRunCases(allCases, statusFilter),
    [allCases, statusFilter],
  );

  if (loading && !activeRun && !isDispatching) {
    return (
      <div className="loading-state">
        <Loader2 size={20} className="animate-spin" />
        <span>Loading execution runs and readiness...</span>
      </div>
    );
  }

  const blockingFindings = (readiness?.findings ?? []).filter((f) => f.blocking);

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-bold text-gray-900">
              {isDispatching ? 'Executing Approved Suite...' : 'Execution'}
            </h1>
            {project && <span className="badge badge-neutral">{project.name}</span>}
            {activeRun && (
              <span
                className={`badge ${
                  activeRun.lifecycle === 'completed'
                    ? 'badge-success'
                    : activeRun.lifecycle === 'partial'
                      ? 'badge-warning'
                      : 'badge-neutral'
                }`}
              >
                {activeRun.lifecycle}
              </span>
            )}
          </div>
          <p className="text-sm text-gray-500 mt-1">
            {isDispatching
              ? 'Dispatching eligible QA cases to the Playwright runner and recording verified verdicts...'
              : activeRun
                ? `Run ${activeRun.run_id} · Suite v${activeRun.suite_version_no} · Mode: ${activeRun.runner_mode}`
                : 'No persisted execution run selected yet.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {runs.length > 0 && (
            <select
              className="input text-xs font-mono"
              value={activeRun?.run_id ?? ''}
              onChange={(e) => void handleSelectRun(e.target.value)}
              disabled={isDispatching}
              aria-label="Select execution run"
            >
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  v{r.suite_version_no} · {r.lifecycle} ·{' '}
                  {r.started_at ? new Date(r.started_at).toLocaleString() : r.run_id.slice(0, 8)}
                </option>
              ))}
            </select>
          )}

          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => void loadState(() => true, activeRun?.run_id)}
            disabled={isDispatching}
          >
            <RefreshCw size={14} />
            Refresh
          </button>

          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => void handleDispatch()}
            disabled={isDispatching || !readiness || !readiness.ready}
            title={
              readiness && !readiness.ready
                ? 'Execution blocked by readiness findings — review Execution Setup'
                : 'Dispatch eligible QA cases via POST /api/v1/projects/{id}/tests/execute'
            }
          >
            {isDispatching ? (
              <>
                <Loader2 size={14} className="animate-spin" />
                Running...
              </>
            ) : (
              <>
                <Play size={14} />
                Run Approved Tests
              </>
            )}
          </button>
        </div>
      </div>

      {error != null && (
        <ApiErrorPanel
          error={error}
          title="Execution"
          onDismiss={() => setError(null)}
        />
      )}

      {/* Blocking readiness notice */}
      {!isDispatching && blockingFindings.length > 0 && (
        <div className="space-y-2">
          {blockingFindings.map((finding, idx) => (
            <div key={idx} className="alert alert-error" role="alert">
              <ShieldAlert size={15} className="shrink-0 mt-0.5" />
              <div className="text-xs">
                <strong className="uppercase mr-1.5">[{finding.code}]</strong>
                <span>{finding.message}</span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Partial execution warning if runner timed out or disconnected */}
      {activeRun?.interrupted && (
        <div className="flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
          <AlertTriangle size={15} className="text-amber-600 shrink-0 mt-0.5" />
          <div>
            <strong>Partial Run ({activeRun.interrupted}):</strong>{' '}
            Cases completed before interruption were preserved cleanly; remaining cases were marked accordingly without retrying state-changing browser actions.
          </div>
        </div>
      )}

      {/* Active run metadata strip */}
      {activeRun && (
        <div className="card">
          <div className="card-body flex flex-wrap gap-x-6 gap-y-2 text-xs text-gray-600">
            <span>
              <strong>Suite:</strong> v{activeRun.suite_version_no} (Flow v{activeRun.flow_version_no})
            </span>
            <span>
              <strong>Tier:</strong> <code>{activeRun.tier}</code>
            </span>
            <span>
              <strong>Mode:</strong> <code>{activeRun.runner_mode}</code>
            </span>
            {activeRun.environment_label && (
              <span>
                <strong>Environment:</strong> {activeRun.environment_label}
              </span>
            )}
            {activeRun.base_url_override && (
              <span>
                <strong>Base URL Override:</strong>{' '}
                <code className="text-blue-700">{activeRun.base_url_override}</code>
              </span>
            )}
            {activeRun.requested_by && (
              <span>
                <strong>Actor:</strong> <code>{activeRun.requested_by}</code>
              </span>
            )}
            {activeRun.developer_unsupported.length > 0 && (
              <span>
                <strong>Developer Unsupported:</strong> {activeRun.developer_unsupported.length} case(s)
              </span>
            )}
          </div>
        </div>
      )}

      {/* KPI Stat Cards */}
      {activeRun && (
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
          <div className="card p-4 text-center">
            <div className="text-2xl font-bold text-gray-900">{summary.total}</div>
            <div className="text-xs text-gray-500 mt-1">Total Accounted</div>
          </div>
          <div className="card p-4 text-center">
            <div className="text-2xl font-bold text-emerald-600">{summary.passed}</div>
            <div className="text-xs text-gray-500 mt-1">Passed</div>
          </div>
          <div className="card p-4 text-center">
            <div className="text-2xl font-bold text-red-600">{summary.failed}</div>
            <div className="text-xs text-gray-500 mt-1">Failed</div>
          </div>
          <div className="card p-4 text-center">
            <div className="text-2xl font-bold text-amber-600">
              {summary.blocked + summary.inconclusive}
            </div>
            <div className="text-xs text-gray-500 mt-1">Blocked / Inconclusive</div>
          </div>
          <div className="card p-4 text-center">
            <div className="text-2xl font-bold text-red-700">{summary.errors}</div>
            <div className="text-xs text-gray-500 mt-1">Automation / Env Errors</div>
          </div>
        </div>
      )}

      {/* Empty state if never run */}
      {!activeRun && !isDispatching && (
        <div className="card">
          <div className="card-body">
            <div className="empty-state">
              <Play size={28} className="text-text-muted" />
              <h3>No execution runs recorded yet</h3>
              <p className="text-text-secondary text-sm max-w-md">
                {readiness?.ready
                  ? 'Your approved QA suite is ready. Click "Run Approved Tests" to dispatch eligible cases and record verified results.'
                  : 'Review Execution Setup first to configure a valid target URL and check readiness.'}
              </p>
              <div className="flex gap-2 mt-2">
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={() => router.push(`/projects/${projectId}/execution-setup`)}
                >
                  <Settings size={14} />
                  Execution Setup
                </button>
                {readiness?.ready && (
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    onClick={() => void handleDispatch()}
                  >
                    <Play size={14} />
                    Run Approved Tests
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Test Matrix Results & Evidence Breakdown */}
      {activeRun && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Test Matrix Results &amp; Evidence Breakdown</h2>
            <div className="flex flex-wrap items-center gap-1.5 text-xs">
              {(
                [
                  ['all', `All (${summary.total})`],
                  ['passed', `Passed (${summary.passed})`],
                  ['failed', `Failed (${summary.failed})`],
                  ['blocked', `Blocked (${summary.blocked + summary.inconclusive})`],
                  ['errors', `Errors (${summary.errors})`],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setStatusFilter(key)}
                  className={`btn btn-sm ${
                    statusFilter === key ? 'btn-primary' : 'btn-secondary'
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="card-body space-y-4">
            {filteredCases.map((item) => (
              <div
                key={item.test_id}
                className="border border-gray-200 rounded-xl p-4 space-y-3 bg-white"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs font-bold text-blue-700 bg-blue-50 border border-blue-200 px-2 py-0.5 rounded">
                      {item.test_id}
                    </span>
                    <span className={`badge ${statusBadgeClass(item.status)}`}>
                      {item.status}
                    </span>
                    {item.failure_classification && (
                      <span className="badge badge-neutral">
                        {item.failure_classification}
                      </span>
                    )}
                    {!item.dispatched && (
                      <span className="badge badge-neutral">Not Dispatched</span>
                    )}
                  </div>
                  {item.qualification && (
                    <span className="text-xs text-gray-500">{item.qualification}</span>
                  )}
                </div>

                {item.detail && (
                  <p className="text-xs text-gray-700">{item.detail}</p>
                )}

                {item.diagnosis && (
                  <div className="bg-amber-50/70 border border-amber-200 rounded-lg p-3 text-xs space-y-1">
                    <div className="font-semibold text-amber-900">
                      Diagnosis: <code>{item.diagnosis.cause}</code>
                    </div>
                    <div className="text-amber-800">{item.diagnosis.detail}</div>
                    {item.diagnosis.evidence && item.diagnosis.evidence.length > 0 && (
                      <div className="text-[11px] font-mono text-amber-900">
                        Evidence: {item.diagnosis.evidence.join(' | ')}
                      </div>
                    )}
                  </div>
                )}

                {item.verified_assertions && item.verified_assertions.length > 0 && (
                  <div className="flex flex-wrap items-center gap-1.5 text-xs">
                    <CheckCircle2 size={13} className="text-emerald-600" />
                    <span className="text-gray-600 font-medium">Verified:</span>
                    {item.verified_assertions.map((a, idx) => (
                      <span key={idx} className="badge badge-success">
                        {a}
                      </span>
                    ))}
                  </div>
                )}

                {/* Step Outcomes */}
                {item.steps && item.steps.length > 0 && (
                  <div className="space-y-1.5 border-t border-gray-100 pt-3">
                    <div className="text-xs font-semibold text-gray-500 uppercase tracking-wider">
                      Step Execution Sequence
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2">
                      {item.steps.map((st, idx) => {
                        const passed = st.status === 'passed';
                        return (
                          <div
                            key={idx}
                            className={`p-2 rounded-lg border text-xs ${
                              passed
                                ? 'bg-gray-50 border-gray-200 text-gray-800'
                                : 'bg-red-50 border-red-200 text-red-900'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="font-mono font-bold text-gray-600">
                                Step {st.step}
                              </span>
                              <span className="font-mono font-semibold text-blue-700">
                                {st.action}
                              </span>
                              <span className={passed ? 'text-emerald-600 font-bold' : 'text-red-600 font-bold'}>
                                {passed ? 'PASS' : st.status.toUpperCase()}
                              </span>
                            </div>
                            {st.selector && (
                              <div className="text-[11px] font-mono text-gray-500 truncate mt-1">
                                {st.selector}
                                {typeof st.candidates === 'number' ? ` (${st.candidates} match)` : ''}
                              </div>
                            )}
                            {st.error && (
                              <div className="text-[11px] text-red-700 mt-1">{st.error}</div>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Captured Evidence Photos */}
                {item.screenshots && item.screenshots.length > 0 && (
                  <div className="space-y-2 border-t border-gray-100 pt-3">
                    <div className="text-xs font-semibold text-gray-500 uppercase tracking-wider flex items-center gap-1.5">
                      <Camera size={13} className="text-gray-400" />
                      <span>Captured Evidence Photos ({item.screenshots.length})</span>
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-2.5">
                      {item.screenshots.map((imgPath, imgIdx) => {
                        const resolvedUrl = resolveEvidenceUrl(imgPath);
                        return (
                          <button
                            key={imgIdx}
                            type="button"
                            onClick={() => setSelectedPhoto(resolvedUrl)}
                            className="relative aspect-video bg-gray-100 border border-gray-200 hover:border-blue-500 rounded-lg overflow-hidden cursor-pointer group"
                          >
                            <img
                              src={resolvedUrl}
                              alt={`Evidence ${item.test_id} #${imgIdx + 1}`}
                              className="w-full h-full object-cover"
                            />
                            <div className="absolute inset-0 bg-gray-900/50 opacity-0 group-hover:opacity-100 flex items-center justify-center text-white text-[10px] font-semibold transition-opacity">
                              View Photo
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            ))}

            {filteredCases.length === 0 && (
              <div className="text-center text-gray-500 py-8 text-xs italic">
                No execution cases match this filter.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Footer */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-gray-200 pb-8">
        <button
          type="button"
          className="btn btn-secondary"
          onClick={() => router.push(`/projects/${projectId}/execution-setup`)}
        >
          ← Execution Setup
        </button>

        <button
          type="button"
          className="btn btn-dark"
          onClick={() =>
            router.push(
              activeRun
                ? `/projects/${projectId}/report?run_id=${encodeURIComponent(activeRun.run_id)}`
                : `/projects/${projectId}/report`,
            )
          }
        >
          View Developer Report
          <ArrowRight size={15} />
        </button>
      </div>

      {/* Evidence Lightbox */}
      {selectedPhoto && (
        <div
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4 cursor-pointer"
          onClick={() => setSelectedPhoto(null)}
        >
          <div
            className="relative max-w-4xl max-h-[90vh] bg-white border border-gray-200 rounded-2xl overflow-hidden p-3 shadow-2xl space-y-2"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex justify-between items-center px-3 py-1.5 border-b border-gray-100 text-xs font-semibold text-gray-700">
              <span>Captured Evidence Photo</span>
              <button
                type="button"
                onClick={() => setSelectedPhoto(null)}
                className="text-gray-400 hover:text-gray-900 p-1 rounded-lg"
                aria-label="Close photo preview"
              >
                <X size={16} />
              </button>
            </div>
            <div className="max-h-[80vh] overflow-auto flex items-center justify-center p-1 bg-gray-50 rounded-xl">
              <img
                src={selectedPhoto}
                alt="Captured evidence preview"
                className="max-h-[75vh] w-auto object-contain rounded-lg shadow-sm"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function ExecutionPage() {
  return (
    <Suspense
      fallback={
        <div className="loading-state">
          <Loader2 size={20} className="animate-spin" />
          <span>Loading execution view...</span>
        </div>
      }
    >
      <ExecutionPageInner />
    </Suspense>
  );
}
