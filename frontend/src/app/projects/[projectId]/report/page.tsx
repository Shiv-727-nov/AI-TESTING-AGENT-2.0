"use client";
/* ================================================================
   Phase 2 Developer Report — wired to Manager /api/v1/execution/developer-report.

   Keeps developer cases (explicitly UNSUPPORTED for browser execution),
   real QA defects (FAILED), and non-defect QA failures (AUTOMATION_ERROR,
   ENVIRONMENT_ERROR, INCONCLUSIVE) clearly separated per backend contract.
   ================================================================ */

import React, { Suspense, useCallback, useEffect, useState } from 'react';
import { useParams, useRouter, useSearchParams } from 'next/navigation';
import {
  AlertTriangle,
  ArrowLeft,
  Camera,
  CheckCircle2,
  Download,
  FileText,
  Info,
  Loader2,
  Play,
  RefreshCw,
  Wrench,
  X,
} from 'lucide-react';

import {
  getDeveloperReport,
  listExecutionRuns,
  resolveEvidenceUrl,
} from '../../../../api/services/executionService';
import { getProject } from '../../../../api/services/projectService';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import { statusBadgeClass } from '../../../../lib/execution';
import type {
  CaseExecutionRecord,
  DeveloperReportResponse,
  ExecutionRunRecord,
  Project,
} from '../../../../types';

function QaFindingCard({
  item,
  onSelectPhoto,
}: {
  item: CaseExecutionRecord;
  onSelectPhoto: (url: string) => void;
}) {
  return (
    <div className="border border-gray-200 rounded-xl p-4 space-y-2.5 bg-white">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono text-xs font-bold text-blue-700 bg-blue-50 border border-blue-200 px-2 py-0.5 rounded">
            {item.test_id}
          </span>
          <span className={`badge ${statusBadgeClass(item.status)}`}>{item.status}</span>
          {item.failure_classification && (
            <span className="badge badge-neutral">{item.failure_classification}</span>
          )}
        </div>
        {item.qualification && (
          <span className="text-xs text-gray-500">{item.qualification}</span>
        )}
      </div>

      {item.detail && <p className="text-xs text-gray-800">{item.detail}</p>}

      {item.diagnosis && (
        <div className="bg-amber-50/70 border border-amber-200 rounded-lg p-3 text-xs space-y-1">
          <div className="font-semibold text-amber-900">
            Diagnosis: <code>{item.diagnosis.cause}</code>
            {item.diagnosis.objective_unverified && (
              <span className="ml-2 badge badge-warning">Objective Unverified</span>
            )}
          </div>
          <div className="text-amber-800">{item.diagnosis.detail}</div>
          {item.diagnosis.evidence && item.diagnosis.evidence.length > 0 && (
            <div className="text-[11px] font-mono text-amber-900">
              Evidence: {item.diagnosis.evidence.join(' | ')}
            </div>
          )}
        </div>
      )}

      {item.steps && item.steps.length > 0 && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 pt-1">
          {item.steps.map((st, idx) => {
            const passed = st.status === 'passed';
            return (
              <div
                key={idx}
                className={`p-2 rounded border text-xs ${
                  passed
                    ? 'bg-gray-50 border-gray-200 text-gray-800'
                    : 'bg-red-50 border-red-200 text-red-900'
                }`}
              >
                <div className="flex justify-between gap-2">
                  <span className="font-mono font-bold">Step {st.step}</span>
                  <span className="font-mono text-blue-700">{st.action}</span>
                  <span className={passed ? 'text-emerald-600 font-bold' : 'text-red-600 font-bold'}>
                    {st.status.toUpperCase()}
                  </span>
                </div>
                {st.error && <div className="text-[11px] text-red-700 mt-1">{st.error}</div>}
              </div>
            );
          })}
        </div>
      )}

      {item.screenshots && item.screenshots.length > 0 && (
        <div className="space-y-1.5 pt-1">
          <div className="text-[11px] font-semibold text-gray-500 uppercase flex items-center gap-1">
            <Camera size={12} /> Captured Evidence ({item.screenshots.length})
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 gap-2">
            {item.screenshots.map((imgPath, idx) => {
              const resolvedUrl = resolveEvidenceUrl(imgPath);
              return (
                <button
                  key={idx}
                  type="button"
                  onClick={() => onSelectPhoto(resolvedUrl)}
                  className="aspect-video bg-gray-100 border border-gray-200 hover:border-blue-500 rounded overflow-hidden cursor-pointer"
                >
                  <img
                    src={resolvedUrl}
                    alt={`Evidence ${item.test_id} #${idx + 1}`}
                    className="w-full h-full object-cover"
                  />
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}

function ReportPageInner() {
  const params = useParams<{ projectId: string }>();
  const projectId = params?.projectId ?? '';
  const router = useRouter();
  const searchParams = useSearchParams();
  const initialRunId = searchParams.get('run_id');

  const [project, setProject] = useState<Project | null>(null);
  const [runs, setRuns] = useState<ExecutionRunRecord[]>([]);
  const [report, setReport] = useState<DeveloperReportResponse | null>(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [selectedPhoto, setSelectedPhoto] = useState<string | null>(null);

  const loadReport = useCallback(
    async (isLive: () => boolean = () => true, runId?: string | null) => {
      if (!projectId) {
        setLoading(false);
        return;
      }
      setError(null);
      try {
        const [proj, history, devReport] = await Promise.all([
          getProject(projectId),
          listExecutionRuns(projectId, { limit: 25, offset: 0 }).catch(() => null),
          getDeveloperReport(projectId, { run_id: runId ?? null }),
        ]);
        if (!isLive()) return;
        setProject(proj);
        setRuns(history?.runs ?? []);
        setReport(devReport);
      } catch (err) {
        if (!isLive()) return;
        setError(err);
      } finally {
        if (isLive()) setLoading(false);
      }
    },
    [projectId],
  );

  useEffect(() => {
    let live = true;
    Promise.resolve().then(() => {
      if (live) void loadReport(() => live, initialRunId);
    });
    return () => {
      live = false;
    };
  }, [loadReport, initialRunId]);

  const handleSelectRun = (runId: string) => {
    setLoading(true);
    void loadReport(() => true, runId || null);
  };

  const handleDownloadJson = () => {
    if (!report) return;
    const blob = new Blob([JSON.stringify(report, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `developer-report-v${report.suite_version_no}${
      report.run_id ? `-${report.run_id.slice(0, 8)}` : ''
    }.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (loading) {
    return (
      <div className="loading-state">
        <Loader2 size={20} className="animate-spin" />
        <span>Loading developer report...</span>
      </div>
    );
  }

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-bold text-gray-900">Developer Report</h1>
            {project && <span className="badge badge-neutral">{project.name}</span>}
            {report && (
              <>
                <span className="badge badge-info">
                  Suite v{report.suite_version_no}
                </span>
                <span className="badge badge-neutral">
                  Flow v{report.flow_version_no}
                </span>
              </>
            )}
          </div>
          <p className="text-sm text-gray-500 mt-1">
            {report?.run_id
              ? `Pinned to run ${report.run_id}`
              : 'Consolidated developer findings and suite status.'}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {runs.length > 0 && (
            <select
              className="input text-xs font-mono"
              value={report?.run_id ?? ''}
              onChange={(e) => handleSelectRun(e.target.value)}
              aria-label="Filter developer report by run"
            >
              <option value="">Latest run for approved suite</option>
              {runs.map((r) => (
                <option key={r.run_id} value={r.run_id}>
                  v{r.suite_version_no} · {r.lifecycle} · {r.run_id.slice(0, 8)}
                </option>
              ))}
            </select>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => {
              setLoading(true);
              void loadReport(() => true, report?.run_id ?? initialRunId);
            }}
          >
            <RefreshCw size={14} />
            Refresh
          </button>
          {report && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={handleDownloadJson}
            >
              <Download size={14} />
              Download .json
            </button>
          )}
        </div>
      </div>

      {error != null && (
        <ApiErrorPanel
          error={error}
          title="Developer Report"
          onDismiss={() => setError(null)}
        />
      )}

      {/* Missing approved suite / 404 */}
      {!report && error == null && (
        <div className="card">
          <div className="card-body">
            <div className="empty-state">
              <FileText size={28} className="text-text-muted" />
              <h3>No approved suite report available</h3>
              <p className="text-text-secondary text-sm">
                Approve a test suite first (or confirm the requested run belongs to this project).
              </p>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => router.push(`/projects/${projectId}/test-review`)}
              >
                Go to Test Review
              </button>
            </div>
          </div>
        </div>
      )}

      {report && (
        <>
          {/* Honest Empty Reason Banners */}
          {report.empty_reason === 'no_run' && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
              <div className="flex items-start gap-2">
                <Info size={15} className="text-amber-600 shrink-0 mt-0.5" />
                <span>
                  Approved suite v{report.suite_version_no} has not been executed yet. Missing run data is reported honestly and never treated as passing.
                </span>
              </div>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => router.push(`/projects/${projectId}/execution`)}
              >
                <Play size={13} />
                Run Tests
              </button>
            </div>
          )}

          {report.empty_reason === 'dispatched_nothing' && (
            <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
              <AlertTriangle size={15} className="text-amber-600 shrink-0 mt-0.5" />
              <span>
                Run <code>{report.run_id}</code> dispatched zero QA cases to the browser runner.
              </span>
            </div>
          )}

          {/* Counts Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-emerald-600">
                {report.counts.qa_passed}
              </div>
              <div className="text-xs text-gray-500 mt-1">QA Passed</div>
            </div>
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-red-600">
                {report.counts.qa_defects}
              </div>
              <div className="text-xs text-gray-500 mt-1">QA Product Defects</div>
            </div>
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-amber-600">
                {report.counts.qa_not_defects}
              </div>
              <div className="text-xs text-gray-500 mt-1">Automation / Env Issues</div>
            </div>
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-gray-700">
                {report.counts.qa_blocked}
              </div>
              <div className="text-xs text-gray-500 mt-1">QA Blocked</div>
            </div>
            <div className="card p-4 text-center">
              <div className="text-2xl font-bold text-gray-900">
                {report.counts.developer_unsupported}
              </div>
              <div className="text-xs text-gray-500 mt-1">
                Dev Cases ({report.counts.developer_executed} Executed)
              </div>
            </div>
          </div>

          {/* 1. Product Defects */}
          <div className="card">
            <div className="card-header">
              <h2 className="card-title flex items-center gap-2">
                <AlertTriangle size={16} className="text-red-600" />
                QA Product Defects ({report.qa_defects.length})
              </h2>
            </div>
            <div className="card-body space-y-3">
              {report.qa_defects.map((item) => (
                <QaFindingCard
                  key={item.test_id}
                  item={item}
                  onSelectPhoto={setSelectedPhoto}
                />
              ))}
              {report.qa_defects.length === 0 && (
                <div className="text-xs text-gray-600 flex items-center gap-2 py-2">
                  {report.run ? (
                    <>
                      <CheckCircle2 size={15} className="text-emerald-600" />
                      <span>No application defects (`FAILED`) were recorded in this run.</span>
                    </>
                  ) : (
                    <span>Run tests to inspect application defect findings.</span>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* 2. Non-Defect Execution Issues */}
          <div className="card">
            <div className="card-header">
              <h2 className="card-title flex items-center gap-2">
                <Wrench size={16} className="text-amber-600" />
                Automation, Environment &amp; Inconclusive Findings ({report.qa_not_defects.length})
              </h2>
            </div>
            <div className="card-body space-y-3">
              {report.qa_not_defects.map((item) => (
                <QaFindingCard
                  key={item.test_id}
                  item={item}
                  onSelectPhoto={setSelectedPhoto}
                />
              ))}
              {report.qa_not_defects.length === 0 && (
                <div className="text-xs text-gray-500 py-2">
                  No automation, environment, or inconclusive issues recorded.
                </div>
              )}
            </div>
          </div>

          {/* 3. Developer Cases (UNSUPPORTED on browser runner) */}
          <div className="card">
            <div className="card-header">
              <h2 className="card-title">
                Developer (Unit) Test Cases ({report.developer_cases.length})
              </h2>
              <span className="badge badge-warning">
                {report.developer_support.status}
              </span>
            </div>
            <div className="card-body space-y-3 text-xs">
              <div className="rounded-lg border border-blue-200 bg-blue-50/60 px-3 py-2 text-blue-900">
                {report.developer_support.reason}
              </div>

              {report.developer_cases.map((dc) => (
                <div key={dc.test_id} className="border border-gray-200 rounded-lg p-3 space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono font-bold text-gray-800 bg-gray-100 px-2 py-0.5 rounded">
                        {dc.phase1_test_id}
                      </span>
                      <span className="font-semibold text-gray-900">{dc.name}</span>
                    </div>
                    <div className="flex items-center gap-1.5">
                      {dc.grounding && (
                        <span className="badge badge-neutral">{dc.grounding}</span>
                      )}
                      <span className="badge badge-warning">{dc.status}</span>
                    </div>
                  </div>
                  {(dc.component || dc.function_under_test || dc.file_path_hint) && (
                    <div className="font-mono text-[11px] text-gray-600">
                      {[dc.component, dc.function_under_test].filter(Boolean).join('.')}
                      {dc.file_path_hint ? ` · ${dc.file_path_hint}` : ''}
                    </div>
                  )}
                </div>
              ))}

              {report.developer_cases.length === 0 && (
                <div className="text-gray-500 py-2">
                  No developer cases present in this suite version.
                </div>
              )}
            </div>
          </div>
        </>
      )}

      {/* Footer Navigation (uses `/` for Manager's Dashboard route) */}
      <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-gray-200 pb-8">
        <button
          type="button"
          className="btn btn-secondary"
          onClick={() =>
            router.push(
              report?.run_id
                ? `/projects/${projectId}/execution?run_id=${encodeURIComponent(report.run_id)}`
                : `/projects/${projectId}/execution`,
            )
          }
        >
          <ArrowLeft size={15} />
          Back to Execution
        </button>

        <button
          type="button"
          className="btn btn-dark"
          onClick={() => router.push('/')}
        >
          Back to Dashboard
        </button>
      </div>

      {/* Lightbox */}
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

export default function ReportPage() {
  return (
    <Suspense
      fallback={
        <div className="loading-state">
          <Loader2 size={20} className="animate-spin" />
          <span>Loading developer report...</span>
        </div>
      }
    >
      <ReportPageInner />
    </Suspense>
  );
}
