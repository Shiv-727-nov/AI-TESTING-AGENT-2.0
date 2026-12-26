"use client";

import React, { useEffect, useState } from 'react';
import {
  GitCompare,
  Loader2,
  Camera,
  ShieldAlert,
  TrendingUp,
  TrendingDown,
  Minus,
} from 'lucide-react';
import { extractErrorMessage } from '../../api/client';
import { listExecutionRuns } from '../../api/services/executionService';
import {
  compareExecutionRuns,
  type DeltaChange,
  type RunComparisonResult,
} from '../../api/services/feedbackLoopService';

interface RunComparisonPanelProps {
  currentRunId: string | null;
  normalizeEvidencePath: (url: string) => string;
  onPreviewPhoto: (url: string) => void;
}

interface RunOption {
  run_id: string;
  status: string;
  app_url?: string;
  has_report?: boolean;
  created_at?: string | null;
  lineage?: {
    parent_run_id?: string | null;
    baseline_run_id?: string | null;
    iteration_no?: number | null;
  };
}

function formatDelta(val: number | null | undefined, suffix = ''): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—';
  const sign = val > 0 ? '+' : '';
  return `${sign}${val}${suffix}`;
}

function changeBadgeClass(change: DeltaChange): string {
  switch (change) {
    case 'FIXED':
      return 'bg-emerald-100 text-emerald-800 border-emerald-200';
    case 'REGRESSED':
      return 'bg-red-100 text-red-800 border-red-200';
    case 'STILL_FAILING':
      return 'bg-amber-100 text-amber-800 border-amber-200';
    case 'STILL_PASSING':
      return 'bg-gray-100 text-gray-700 border-gray-200';
    case 'NEW':
      return 'bg-blue-100 text-blue-800 border-blue-200';
    case 'REMOVED':
      return 'bg-purple-100 text-purple-800 border-purple-200';
    default:
      return 'bg-gray-100 text-gray-700 border-gray-200';
  }
}

export default function RunComparisonPanel({
  currentRunId,
  normalizeEvidencePath,
  onPreviewPhoto,
}: RunComparisonPanelProps) {
  const [runs, setRuns] = useState<RunOption[]>([]);
  const [loadingRuns, setLoadingRuns] = useState(true);
  const [beforeRunId, setBeforeRunId] = useState('');
  const [afterRunId, setAfterRunId] = useState(currentRunId || '');
  const [comparing, setComparing] = useState(false);
  const [comparison, setComparison] = useState<RunComparisonResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    listExecutionRuns(25)
      .then((list) => {
        if (!active) return;
        const withReports = list.filter((r) => r.has_report !== false);
        setRuns(withReports);
        const preferredAfter =
          (currentRunId && withReports.some((r) => r.run_id === currentRunId) && currentRunId) ||
          withReports[0]?.run_id ||
          '';
        setAfterRunId((prev) => prev || preferredAfter);
        const afterMeta = withReports.find((r) => r.run_id === preferredAfter);
        const lineageBefore =
          afterMeta?.lineage?.parent_run_id || afterMeta?.lineage?.baseline_run_id || '';
        const preferredBefore =
          (lineageBefore && withReports.some((r) => r.run_id === lineageBefore) && lineageBefore) ||
          withReports.find((r) => r.run_id !== preferredAfter)?.run_id ||
          '';
        setBeforeRunId((prev) => prev || preferredBefore);
      })
      .catch(() => {
        if (active) setRuns([]);
      })
      .finally(() => {
        if (active) setLoadingRuns(false);
      });
    return () => {
      active = false;
    };
  }, [currentRunId]);

  const handleCompare = async () => {
    if (!beforeRunId || !afterRunId) return;
    setComparing(true);
    setError(null);
    try {
      const result = await compareExecutionRuns(beforeRunId, afterRunId);
      setComparison(result);
    } catch (err) {
      const msg = extractErrorMessage(err);
      const isProxyDown = /\b500\b|\b502\b|\b503\b|\b504\b|ECONNREFUSED|Internal Server Error/i.test(msg);
      setError(
        isProxyDown
          ? `${msg} — verify backend-execution is running on port 8000 (started from your PowerShell window) and try again.`
          : msg,
      );
      setComparison(null);
    } finally {
      setComparing(false);
    }
  };

  const verdictBadge = comparison
    ? comparison.verdict === 'improved'
      ? { label: 'Improved', cls: 'bg-emerald-100 text-emerald-800 border-emerald-200', icon: <TrendingUp size={14} /> }
      : comparison.verdict === 'regressed'
        ? { label: 'Regressed', cls: 'bg-red-100 text-red-800 border-red-200', icon: <TrendingDown size={14} /> }
        : comparison.verdict === 'mixed'
          ? { label: 'Mixed', cls: 'bg-amber-100 text-amber-800 border-amber-200', icon: <GitCompare size={14} /> }
          : { label: 'Unchanged', cls: 'bg-gray-100 text-gray-700 border-gray-200', icon: <Minus size={14} /> }
    : null;

  return (
    <div className="card bg-white border border-gray-200 rounded-xl p-6 shadow-sm space-y-5 mb-10">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-gray-100 pb-4">
        <div>
          <h2 className="text-lg font-bold text-gray-900 flex items-center gap-2">
            <GitCompare size={18} className="text-indigo-600" />
            <span>Before vs. After Run Comparison</span>
          </h2>
          <p className="text-xs text-gray-500 mt-1">
            Compare any two execution runs side-by-side across Playwright outcomes, screenshots,
            REST API checks, k6 latency/error rate, and Security/ZAP findings.
          </p>
        </div>
        {verdictBadge && (
          <span
            className={`inline-flex items-center gap-1.5 text-xs font-bold px-3 py-1 rounded-full border ${verdictBadge.cls}`}
          >
            {verdictBadge.icon}
            <span>{verdictBadge.label}</span>
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 md:grid-cols-[1fr_1fr_auto] gap-3 items-end">
        <div>
          <label
            htmlFor="compare-before-run"
            className="block text-xs font-semibold text-gray-600 mb-1"
          >
            Before (baseline run)
          </label>
          <select
            id="compare-before-run"
            value={beforeRunId}
            onChange={(e) => setBeforeRunId(e.target.value)}
            disabled={loadingRuns || runs.length === 0}
            className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-xs font-mono"
          >
            {runs.length === 0 && <option value="">No completed runs found</option>}
            {runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_id}
                {r.lineage?.iteration_no ? ` (iter ${r.lineage.iteration_no})` : ''} · {r.status}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label
            htmlFor="compare-after-run"
            className="block text-xs font-semibold text-gray-600 mb-1"
          >
            After (re-executed run)
          </label>
          <select
            id="compare-after-run"
            value={afterRunId}
            onChange={(e) => setAfterRunId(e.target.value)}
            disabled={loadingRuns || runs.length === 0}
            className="w-full rounded-lg border border-gray-300 bg-white px-3 py-2 text-xs font-mono"
          >
            {runs.length === 0 && <option value="">No completed runs found</option>}
            {runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.run_id}
                {r.lineage?.iteration_no ? ` (iter ${r.lineage.iteration_no})` : ''} · {r.status}
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          onClick={handleCompare}
          disabled={!beforeRunId || !afterRunId || comparing}
          className={`inline-flex items-center justify-center gap-2 rounded-xl px-5 py-2 text-xs font-semibold ${
            beforeRunId && afterRunId && !comparing
              ? 'bg-indigo-600 hover:bg-indigo-700 text-white'
              : 'bg-gray-200 text-gray-500 cursor-not-allowed'
          }`}
        >
          {comparing ? <Loader2 size={14} className="animate-spin" /> : <GitCompare size={14} />}
          <span>{comparing ? 'Comparing...' : 'Compare Runs'}</span>
        </button>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-800">
          {error}
        </div>
      )}

      {comparison && (
        <div className="space-y-6 pt-2">
          {/* Summary delta cards */}
          <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <div className="rounded-xl border border-gray-200 bg-gray-50 p-3.5">
              <div className="text-[11px] text-gray-500 font-medium">Pass Rate</div>
              <div className="text-lg font-bold text-gray-900">
                {comparison.summary_delta.before_pass_rate}% → {comparison.summary_delta.after_pass_rate}%
              </div>
              <div
                className={`text-xs font-mono font-semibold ${
                  comparison.summary_delta.pass_rate_delta > 0
                    ? 'text-emerald-700'
                    : comparison.summary_delta.pass_rate_delta < 0
                      ? 'text-red-700'
                      : 'text-gray-500'
                }`}
              >
                {formatDelta(comparison.summary_delta.pass_rate_delta, '%')}
              </div>
            </div>
            <div className="rounded-xl border border-gray-200 bg-gray-50 p-3.5">
              <div className="text-[11px] text-gray-500 font-medium">Passed</div>
              <div className="text-lg font-bold text-gray-900">
                {comparison.summary_delta.before_passed} → {comparison.summary_delta.after_passed}
              </div>
              <div className="text-xs font-mono text-gray-600">
                {formatDelta(comparison.summary_delta.passed_delta)}
              </div>
            </div>
            <div className="rounded-xl border border-gray-200 bg-gray-50 p-3.5">
              <div className="text-[11px] text-gray-500 font-medium">Failed</div>
              <div className="text-lg font-bold text-gray-900">
                {comparison.summary_delta.before_failed} → {comparison.summary_delta.after_failed}
              </div>
              <div className="text-xs font-mono text-gray-600">
                {formatDelta(comparison.summary_delta.failed_delta)}
              </div>
            </div>
            <div className="rounded-xl border border-gray-200 bg-gray-50 p-3.5">
              <div className="text-[11px] text-gray-500 font-medium">k6 Avg / p95 (ms)</div>
              <div className="text-sm font-bold text-gray-900 mt-0.5">
                {String(comparison.k6_delta.before.avg_response_time ?? '—')} →{' '}
                {String(comparison.k6_delta.after.avg_response_time ?? '—')}
              </div>
              <div className="text-[11px] font-mono text-gray-600">
                avg {formatDelta(comparison.k6_delta.avg_response_time_delta, 'ms')} · p95{' '}
                {formatDelta(comparison.k6_delta.p95_response_time_delta, 'ms')}
              </div>
            </div>
            <div className="rounded-xl border border-gray-200 bg-gray-50 p-3.5">
              <div className="text-[11px] text-gray-500 font-medium flex items-center gap-1">
                <ShieldAlert size={12} /> Security Findings
              </div>
              <div className="text-lg font-bold text-gray-900">
                {comparison.security_delta.before_count} → {comparison.security_delta.after_count}
              </div>
              <div className="text-[11px] font-mono text-gray-600">
                {comparison.security_delta.resolved.length} resolved ·{' '}
                {comparison.security_delta.new.length} new
              </div>
            </div>
          </div>

          {/* Playwright classification chips */}
          <div className="flex flex-wrap gap-2 text-xs">
            <span className="px-2.5 py-1 rounded-full border bg-emerald-50 border-emerald-200 text-emerald-800 font-semibold">
              FIXED: {comparison.playwright_counts.fixed}
            </span>
            <span className="px-2.5 py-1 rounded-full border bg-red-50 border-red-200 text-red-800 font-semibold">
              REGRESSED: {comparison.playwright_counts.regressed}
            </span>
            <span className="px-2.5 py-1 rounded-full border bg-amber-50 border-amber-200 text-amber-800 font-semibold">
              STILL FAILING: {comparison.playwright_counts.still_failing}
            </span>
            <span className="px-2.5 py-1 rounded-full border bg-gray-50 border-gray-200 text-gray-700 font-semibold">
              STILL PASSING: {comparison.playwright_counts.still_passing}
            </span>
            <span className="px-2.5 py-1 rounded-full border bg-blue-50 border-blue-200 text-blue-800 font-semibold">
              NEW: {comparison.playwright_counts.new}
            </span>
            <span className="px-2.5 py-1 rounded-full border bg-purple-50 border-purple-200 text-purple-800 font-semibold">
              REMOVED: {comparison.playwright_counts.removed}
            </span>
          </div>

          {/* Side-by-side Playwright delta rows */}
          <div className="border border-gray-200 rounded-xl overflow-hidden">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-gray-50 border-b border-gray-200 uppercase text-gray-500">
                  <tr>
                    <th className="p-3">Test Case</th>
                    <th className="p-3">Change</th>
                    <th className="p-3">Before</th>
                    <th className="p-3">After</th>
                    <th className="p-3">Screenshots (Before / After)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-gray-100">
                  {comparison.playwright_deltas.map((row) => {
                    const beforeShot = row.before_screenshots[0]
                      ? normalizeEvidencePath(row.before_screenshots[0])
                      : '';
                    const afterShot = row.after_screenshots[0]
                      ? normalizeEvidencePath(row.after_screenshots[0])
                      : '';
                    return (
                      <tr key={row.key} className="align-top hover:bg-gray-50/50">
                        <td className="p-3">
                          <div className="font-mono font-bold text-blue-700">{row.test_id}</div>
                          <div className="text-gray-700 max-w-xs">{row.name}</div>
                        </td>
                        <td className="p-3">
                          <span
                            className={`inline-block px-2 py-0.5 rounded border font-bold text-[10px] ${changeBadgeClass(row.change)}`}
                          >
                            {row.change}
                          </span>
                        </td>
                        <td className="p-3 max-w-xs">
                          <div className="font-mono font-semibold text-gray-800">
                            {row.before_status || '—'}
                          </div>
                          {row.before_error && (
                            <div className="text-[11px] text-red-700 font-mono mt-0.5 break-words">
                              {row.before_error}
                            </div>
                          )}
                        </td>
                        <td className="p-3 max-w-xs">
                          <div className="font-mono font-semibold text-gray-800">
                            {row.after_status || '—'}
                          </div>
                          {row.after_error && (
                            <div className="text-[11px] text-red-700 font-mono mt-0.5 break-words">
                              {row.after_error}
                            </div>
                          )}
                        </td>
                        <td className="p-3">
                          <div className="flex items-center gap-2">
                            {beforeShot ? (
                              <button
                                type="button"
                                onClick={() => onPreviewPhoto(beforeShot)}
                                className="w-16 h-10 rounded border border-gray-200 overflow-hidden hover:border-blue-500"
                                title="View Before Screenshot"
                              >
                                <img
                                  src={beforeShot}
                                  alt={`${row.test_id} before`}
                                  className="w-full h-full object-cover"
                                />
                              </button>
                            ) : (
                              <span className="w-16 h-10 rounded border border-dashed border-gray-200 flex items-center justify-center text-[10px] text-gray-400">
                                <Camera size={12} />
                              </span>
                            )}
                            <span className="text-gray-400">→</span>
                            {afterShot ? (
                              <button
                                type="button"
                                onClick={() => onPreviewPhoto(afterShot)}
                                className="w-16 h-10 rounded border border-gray-200 overflow-hidden hover:border-blue-500"
                                title="View After Screenshot"
                              >
                                <img
                                  src={afterShot}
                                  alt={`${row.test_id} after`}
                                  className="w-full h-full object-cover"
                                />
                              </button>
                            ) : (
                              <span className="w-16 h-10 rounded border border-dashed border-gray-200 flex items-center justify-center text-[10px] text-gray-400">
                                <Camera size={12} />
                              </span>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                  {comparison.playwright_deltas.length === 0 && (
                    <tr>
                      <td colSpan={5} className="p-5 text-center text-gray-500 italic">
                        No Playwright test cases present in either run.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Security diff summary */}
          {(comparison.security_delta.resolved.length > 0 ||
            comparison.security_delta.new.length > 0 ||
            comparison.security_delta.persistent.length > 0) && (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
              <div className="rounded-lg border border-emerald-200 bg-emerald-50/40 p-3 space-y-1.5">
                <div className="font-bold text-emerald-800">
                  Resolved Security Findings ({comparison.security_delta.resolved.length})
                </div>
                {comparison.security_delta.resolved.map((f, i) => (
                  <div key={i} className="text-emerald-900">
                    [{f.risk_level}] {f.description}
                  </div>
                ))}
              </div>
              <div className="rounded-lg border border-red-200 bg-red-50/40 p-3 space-y-1.5">
                <div className="font-bold text-red-800">
                  New Security Findings ({comparison.security_delta.new.length})
                </div>
                {comparison.security_delta.new.map((f, i) => (
                  <div key={i} className="text-red-900">
                    [{f.risk_level}] {f.description}
                  </div>
                ))}
              </div>
              <div className="rounded-lg border border-gray-200 bg-gray-50 p-3 space-y-1.5">
                <div className="font-bold text-gray-800">
                  Persistent Findings ({comparison.security_delta.persistent.length})
                </div>
                {comparison.security_delta.persistent.map((f, i) => (
                  <div key={i} className="text-gray-700">
                    [{f.risk_level}] {f.description}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
