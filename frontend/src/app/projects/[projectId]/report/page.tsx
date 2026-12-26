"use client";

import React, { useState, useEffect } from 'react';
import { useParams, useRouter } from 'next/navigation';
import {
  Download,
  ExternalLink,
  ArrowLeft,
  ShieldAlert,
  Loader2,
  FileCode,
  X,
  Globe,
  Camera,
} from 'lucide-react';
import FeedbackLoopPanel from '../../../../components/execution/FeedbackLoopPanel';
import RunComparisonPanel from '../../../../components/execution/RunComparisonPanel';

interface ZapFinding {
  risk_level: string;
  description: string;
  affected_url: string;
  owasp_ref?: string;
}

interface PlaywrightStep {
  step: number | string;
  action: string;
  status: string;
}

interface PlaywrightReportTest {
  test_id: string;
  name: string;
  status: string;
  error?: string;
  steps?: PlaywrightStep[];
  screenshots?: string[];
  video_url?: string;
}

interface ApiReportItem {
  test_id?: string;
  name?: string;
  method?: string;
  url?: string;
  status?: string;
  status_code?: number;
  response_time_ms?: number;
  response_body_snippet?: string;
  error?: string;
}

function normalizeEvidencePath(rawUrl: string): string {
  if (!rawUrl) return '';
  if (rawUrl.startsWith('http://') || rawUrl.startsWith('https://')) {
    try {
      const parsed = new URL(rawUrl);
      if (parsed.pathname.startsWith('/evidence/')) {
        return `${parsed.pathname}${parsed.search}`;
      }
    } catch {
      return rawUrl;
    }
    return rawUrl;
  }
  const clean = rawUrl.startsWith('/') ? rawUrl : `/${rawUrl}`;
  return clean.startsWith('/evidence/') ? clean : `/evidence${clean}`;
}

export default function ReportPage() {
  const { projectId } = useParams() as { projectId: string };
  const router = useRouter();

  const [loading, setLoading] = useState(true);
  const [reportData, setReportData] = useState<Record<string, unknown> | null>(null);
  const [reportUrls, setReportUrls] = useState<{
    pdf?: string;
    html?: string;
    json?: string;
  }>({});
  const [statusFilter, setStatusFilter] = useState<
    'all' | 'passed' | 'failed' | 'blocked' | 'skipped'
  >('all');
  const [selectedPhoto, setSelectedPhoto] = useState<string | null>(null);
  const [currentRunId, setCurrentRunId] = useState<string | null>(null);

  useEffect(() => {
    async function loadReport() {
      setLoading(true);

      let localReportStr = '';
      let storedRunId: string | null = null;
      if (typeof window !== 'undefined') {
        storedRunId =
          localStorage.getItem(`active_run_id_${projectId}`) ||
          localStorage.getItem('latest_active_run_id') ||
          null;
      }

      // Always fetch the authoritative latest report from the database-backed server first.
      try {
        const res = await fetch('/report/latest', { cache: 'no-store' });
        if (res.ok) {
          const serverReport = (await res.json()) as Record<string, unknown>;
          const serverData = (serverReport.data as Record<string, unknown>) || null;
          setCurrentRunId(
            (typeof serverReport.run_id === 'string' && serverReport.run_id) ||
              (serverData && typeof serverData.run_id === 'string' ? serverData.run_id : null) ||
              storedRunId,
          );
          setReportData(serverData);
          setReportUrls({
            pdf: typeof serverReport.pdf_url === 'string' ? serverReport.pdf_url : undefined,
            html: typeof serverReport.html_url === 'string' ? serverReport.html_url : undefined,
            json: typeof serverReport.json_url === 'string' ? serverReport.json_url : undefined,
          });
          setLoading(false);
          return;
        }
      } catch (err) {
        console.error('Failed to fetch latest report:', err);
      }

      if (typeof window !== 'undefined') {
        localReportStr =
          localStorage.getItem(`execution_report_${projectId}`) ||
          localStorage.getItem('latest_execution_report') ||
          '';
      }

      if (localReportStr) {
        try {
          const parsed = JSON.parse(localReportStr) as Record<string, unknown>;
          const data = (parsed.report_data || parsed.data || parsed) as Record<string, unknown>;
          const urls = (parsed.report_urls as { pdf?: string; html?: string; json?: string }) || {
            pdf: typeof parsed.pdf_url === 'string' ? parsed.pdf_url : undefined,
            html: typeof parsed.html_url === 'string' ? parsed.html_url : undefined,
            json: typeof parsed.json_url === 'string' ? parsed.json_url : undefined,
          };
          const resolvedRunId =
            (typeof parsed.run_id === 'string' && parsed.run_id) ||
            (typeof data.run_id === 'string' && data.run_id) ||
            storedRunId;
          setCurrentRunId(resolvedRunId);
          setReportData(data);
          setReportUrls(urls);
        } catch (e) {
          console.error('Error parsing stored report:', e);
        }
      }
      setLoading(false);
    }

    loadReport();
  }, [projectId]);

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center h-full min-h-[400px] text-gray-500">
        <Loader2 className="animate-spin text-cyan-600 mb-3" size={32} />
        <p className="text-sm">Loading execution report data...</p>
      </div>
    );
  }

  const summary = ((reportData?.summary as Record<string, unknown>) || {}) as Record<
    string,
    unknown
  >;
  const details = ((reportData?.details as Record<string, unknown>) || {}) as Record<
    string,
    unknown
  >;
  const pwTests = (Array.isArray(details.playwright)
    ? details.playwright
    : []) as PlaywrightReportTest[];
  const pwPassed =
    typeof summary.playwright_tests_passed === 'number'
      ? summary.playwright_tests_passed
      : pwTests.filter((t) => t.status === 'passed').length;
  const pwBlocked =
    typeof summary.playwright_tests_blocked === 'number'
      ? summary.playwright_tests_blocked
      : pwTests.filter((t) => t.status === 'blocked').length;
  const pwSkipped =
    typeof summary.playwright_tests_skipped === 'number'
      ? summary.playwright_tests_skipped
      : pwTests.filter((t) => t.status === 'skipped').length;
  const pwFailed =
    typeof summary.playwright_tests_failed === 'number'
      ? summary.playwright_tests_failed
      : pwTests.filter(
          (t) => t.status !== 'passed' && t.status !== 'blocked' && t.status !== 'skipped',
        ).length;
  const pwTotal =
    typeof summary.playwright_tests_run === 'number'
      ? summary.playwright_tests_run
      : pwTests.length;

  const totalTests = Number(summary.total_tests_run ?? pwTotal);
  const passedTests = Number(summary.total_tests_passed ?? pwPassed);
  const blockedTests = Number(summary.total_tests_blocked ?? pwBlocked);
  const skippedTests = Number(summary.total_tests_skipped ?? pwSkipped);
  const failedTests =
    typeof summary.total_tests_blocked === 'number' ||
    typeof summary.playwright_tests_blocked === 'number'
      ? Number(summary.total_tests_failed ?? pwFailed)
      : Math.max(0, Number(summary.total_tests_failed ?? 0) - blockedTests - skippedTests);
  const evaluatedTests = Math.max(0, totalTests - skippedTests);
  const passRateNumber =
    evaluatedTests > 0 ? Math.round((passedTests / evaluatedTests) * 100) : null;
  const passRate = passRateNumber === null ? '—' : `${passRateNumber}%`;
  const executionTime = summary.total_execution_time_seconds
    ? `${summary.total_execution_time_seconds}s`
    : 'Live';

  const summaryStats = [
    { label: 'Total tests', value: String(totalTests), tone: 'text-gray-900' },
    {
      label: 'Passed',
      value: String(passedTests),
      tone: passedTests > 0 ? 'text-emerald-700' : 'text-gray-900',
    },
    {
      label: 'Failed',
      value: String(failedTests),
      tone: failedTests > 0 ? 'text-red-700' : 'text-gray-900',
    },
    {
      label: 'Blocked',
      value: String(blockedTests),
      tone: blockedTests > 0 ? 'text-amber-700' : 'text-gray-900',
    },
    {
      label: 'Skipped',
      value: String(skippedTests),
      tone: skippedTests > 0 ? 'text-slate-600' : 'text-gray-900',
    },
    {
      label: 'Pass rate',
      value: passRate,
      tone:
        passRateNumber === null
          ? 'text-gray-900'
          : failedTests > 0
            ? 'text-red-700'
            : 'text-emerald-700',
    },
  ];

  const filteredPlaywrightResults = pwTests.filter((t) => {
    if (statusFilter === 'passed') return t.status === 'passed';
    if (statusFilter === 'blocked') return t.status === 'blocked';
    if (statusFilter === 'skipped') return t.status === 'skipped';
    if (statusFilter === 'failed')
      return t.status !== 'passed' && t.status !== 'blocked' && t.status !== 'skipped';
    return true;
  });

  const apiDetails = (details.api as Record<string, unknown> | undefined) || {};
  const apiResultsList = (Array.isArray(apiDetails.results)
    ? apiDetails.results
    : []) as ApiReportItem[];
  const apiPassed =
    typeof summary.api_tests_passed === 'number'
      ? summary.api_tests_passed
      : apiResultsList.filter((a) => a.status === 'passed').length;
  const apiTotal =
    typeof summary.api_tests_run === 'number' ? summary.api_tests_run : apiResultsList.length;

  const k6Details = (details.k6 as Record<string, unknown> | undefined) || {};
  const k6Metrics = (k6Details.metrics as Record<string, unknown> | undefined) || {};
  const k6Duration = (k6Metrics.http_req_duration as Record<string, unknown> | undefined) || {};
  const k6Status = String(summary.k6_status || k6Details.status || 'not_run');
  const k6Mode = String(summary.k6_engine_mode || k6Details.engine_mode || '');
  const k6AvgNumber =
    typeof summary.k6_avg_response_time === 'number'
      ? summary.k6_avg_response_time
      : typeof k6Duration.avg === 'number'
        ? k6Duration.avg
        : null;
  const k6Avg = k6AvgNumber === null ? '—' : `${Math.round(k6AvgNumber)} ms`;
  const k6Reqs =
    typeof k6Details.total_requests === 'number' ? k6Details.total_requests : null;
  const k6P95 =
    typeof summary.k6_p95_response_time === 'number'
      ? summary.k6_p95_response_time
      : typeof k6Details.p95_response_time === 'number'
        ? k6Details.p95_response_time
        : null;
  const k6Targets = Array.isArray(k6Details.targets_tested) ? k6Details.targets_tested.length : 0;
  const k6Tone =
    k6Status === 'passed'
      ? 'text-emerald-700'
      : k6Status === 'failed' || k6Status === 'error'
        ? 'text-red-700'
        : 'text-gray-900';

  const zapDetails = (details.zap as Record<string, unknown> | undefined) || {};
  const zapList: ZapFinding[] = Array.isArray(zapDetails.findings)
    ? (zapDetails.findings as ZapFinding[])
    : [];
  const zapCount =
    typeof summary.zap_findings_count === 'number'
      ? summary.zap_findings_count
      : zapList.length;
  const zapStatus = String(summary.zap_status || zapDetails.status || 'not_run');
  const zapMode = String(summary.zap_engine_mode || zapDetails.engine_mode || '');
  const zapError = typeof zapDetails.error === 'string' ? zapDetails.error : '';
  const zapFinished = zapStatus === 'completed' || zapStatus === 'passed';
  const zapActiveExecuted = zapDetails.active_scan_executed === true;
  const mediumFindings = zapList.filter((z) => z.risk_level?.toLowerCase() === 'medium').length;
  const lowFindings = zapList.filter((z) => z.risk_level?.toLowerCase() === 'low').length;
  const highFindings = zapList.filter((z) => z.risk_level?.toLowerCase() === 'high').length;
  const zapTone =
    zapStatus === 'failed' || zapStatus === 'error' || zapStatus === 'rejected' || highFindings > 0
      ? 'text-red-700'
      : mediumFindings > 0
        ? 'text-amber-700'
        : zapFinished
          ? 'text-emerald-700'
          : 'text-gray-900';

  const categoryStats = [
    {
      label: 'Functional UI',
      value: `${pwPassed} / ${Math.max(0, pwTotal - pwSkipped)} pass`,
      sub:
        pwBlocked > 0 || pwSkipped > 0
          ? `${pwFailed} failed · ${pwBlocked} blocked · ${pwSkipped} skipped`
          : undefined,
      tone: pwTotal === 0 ? 'text-gray-900' : pwFailed === 0 && pwPassed > 0 ? 'text-emerald-700' : 'text-red-700',
    },
    {
      label: 'REST API Testing',
      value: `${apiPassed} / ${apiTotal} pass`,
      sub: `${apiTotal} endpoints checked`,
      tone: apiTotal === 0 ? 'text-gray-900' : apiPassed === apiTotal ? 'text-emerald-700' : 'text-red-700',
    },
    {
      label: 'Load test (k6)',
      value: k6Avg,
      sub: `Status: ${k6Status}${k6Mode ? ` · ${k6Mode}` : ''}${
        k6Reqs !== null ? ` · ${k6Reqs} reqs` : ''
      }${k6P95 !== null ? ` · p95 ${k6P95} ms` : ''}${
        k6Targets > 0 ? ` · ${k6Targets} ${k6Targets === 1 ? 'page' : 'pages'}` : ''
      }`,
      tone: k6Tone,
    },
    {
      label: 'Security scan (ZAP)',
      value: `${zapCount} findings`,
      sub: `Status: ${zapStatus}${zapMode ? ` · ${zapMode}` : ''}${
        zapFinished ? (zapActiveExecuted ? ' · active scan executed' : ' · passive only') : ''
      }${
        zapList.length > 0 ? ` · ${highFindings} high, ${mediumFindings} medium, ${lowFindings} low` : ''
      }`,
      tone: zapTone,
    },
  ];

  return (
    <div className="report-page p-8 max-w-5xl mx-auto font-sans">
      {/* Header */}
      <div className="report-header flex flex-wrap items-center justify-between gap-4 mb-8">
        <div>
          <h1 className="report-title text-2xl font-bold text-gray-900">
            Execution Report — Project {projectId}
          </h1>
          <p className="text-xs text-gray-500 font-mono mt-1">
            Total execution time: {executionTime}
          </p>
        </div>
        <div className="report-header-actions flex items-center gap-3">
          {reportUrls.pdf && (
            <a
              href={normalizeEvidencePath(reportUrls.pdf)}
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-secondary flex items-center gap-2 text-xs"
            >
              <Download size={14} /> Download PDF
            </a>
          )}
          {reportUrls.html && (
            <a
              href={normalizeEvidencePath(reportUrls.html)}
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-secondary flex items-center gap-2 text-xs"
            >
              <ExternalLink size={14} /> View HTML
            </a>
          )}
          {reportUrls.json && (
            <a
              href={normalizeEvidencePath(reportUrls.json)}
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-secondary flex items-center gap-2 text-xs"
            >
              <FileCode size={14} /> Raw JSON
            </a>
          )}
        </div>
      </div>

      {/* Summary stats */}
      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-6 gap-4 mb-6">
        {summaryStats.map((s) => (
          <div
            key={s.label}
            className="card p-5 bg-white border border-gray-200 rounded-xl shadow-sm"
          >
            <span className="block text-xs text-gray-500 font-medium mb-1">{s.label}</span>
            <span className={`text-3xl font-bold ${s.tone}`}>{s.value}</span>
          </div>
        ))}
      </div>

      {/* Category breakdown */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        {categoryStats.map((c) => (
          <div
            key={c.label}
            className="card p-5 bg-white border border-gray-200 rounded-xl shadow-sm"
          >
            <span className="block text-xs text-gray-500 font-medium mb-1">{c.label}</span>
            <span className={`text-xl font-bold ${c.tone || 'text-gray-900'}`}>{c.value}</span>
            {c.sub && <span className="block text-xs text-gray-400 mt-1">{c.sub}</span>}
          </div>
        ))}
      </div>

      <hr className="border-gray-200 my-8" />

      {/* Test Matrix Results & Evidence Breakdown */}
      <div className="card bg-white border border-gray-200 rounded-xl p-6 shadow-sm space-y-6 mb-10">
        <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-gray-100 pb-4">
          <h3 className="text-lg font-bold text-gray-900 flex items-center gap-2">
            <span>Test Matrix Results &amp; Evidence Breakdown</span>
          </h3>

          {/* Status Filter */}
          <div className="flex flex-wrap items-center gap-1.5 bg-gray-100 p-1 rounded-lg border border-gray-200 text-xs">
            <button
              onClick={() => setStatusFilter('all')}
              className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                statusFilter === 'all'
                  ? 'bg-white text-gray-900 shadow-sm'
                  : 'text-gray-600 hover:text-gray-900'
              }`}
            >
              All ({pwTests.length})
            </button>
            <button
              onClick={() => setStatusFilter('passed')}
              className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                statusFilter === 'passed'
                  ? 'bg-emerald-600 text-white shadow-sm'
                  : 'text-gray-600 hover:text-gray-900'
              }`}
            >
              Passed ({pwPassed})
            </button>
            <button
              onClick={() => setStatusFilter('failed')}
              className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                statusFilter === 'failed'
                  ? 'bg-red-600 text-white shadow-sm'
                  : 'text-gray-600 hover:text-gray-900'
              }`}
            >
              Failed ({pwFailed})
            </button>
            <button
              onClick={() => setStatusFilter('blocked')}
              className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                statusFilter === 'blocked'
                  ? 'bg-amber-600 text-white shadow-sm'
                  : 'text-gray-600 hover:text-gray-900'
              }`}
            >
              Blocked ({pwBlocked})
            </button>
            <button
              onClick={() => setStatusFilter('skipped')}
              className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                statusFilter === 'skipped'
                  ? 'bg-slate-600 text-white shadow-sm'
                  : 'text-gray-600 hover:text-gray-900'
              }`}
            >
              Skipped ({pwSkipped})
            </button>
          </div>
        </div>

        {/* Individual Test Cards */}
        <div className="space-y-4">
          {filteredPlaywrightResults.map((pwRes, idx) => {
            const isPassed = pwRes.status === 'passed';
            const isBlocked = pwRes.status === 'blocked';
            const isSkipped = pwRes.status === 'skipped';
            return (
              <div
                key={idx}
                className={`bg-white border rounded-xl p-5 space-y-4 shadow-sm transition-all ${
                  isPassed
                    ? 'border-gray-200 hover:border-emerald-400'
                    : isBlocked
                      ? 'border-amber-300 bg-amber-50/20'
                      : isSkipped
                        ? 'border-slate-200 bg-slate-50/40'
                        : 'border-red-200 bg-red-50/10'
                }`}
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-3">
                    <span className="font-mono text-xs font-bold text-blue-700 bg-blue-50 border border-blue-200 px-2 py-0.5 rounded-lg">
                      {pwRes.test_id}
                    </span>
                    {pwRes.name && (
                      <span className="text-sm font-semibold text-gray-900">{pwRes.name}</span>
                    )}
                    <span
                      className={`text-xs font-bold uppercase px-2 py-0.5 rounded-lg border ${
                        isPassed
                          ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
                          : isBlocked
                            ? 'bg-amber-100 border-amber-300 text-amber-900'
                            : isSkipped
                              ? 'bg-slate-100 border-slate-300 text-slate-700'
                              : 'bg-red-50 border-red-200 text-red-700'
                      }`}
                    >
                      {pwRes.status}
                    </span>
                  </div>
                </div>

                {/* Error / Block / Skip details */}
                {pwRes.error && (
                  <div
                    className={`border p-3 rounded-lg text-xs font-mono ${
                      isBlocked
                        ? 'bg-amber-50 border-amber-300 text-amber-900'
                        : isSkipped
                          ? 'bg-slate-50 border-slate-200 text-slate-700'
                          : 'bg-red-50 border-red-200 text-red-700'
                    }`}
                  >
                    <strong>
                      {isBlocked
                        ? 'Blocked (Site / Anti-Bot / Access Gate):'
                        : isSkipped
                          ? 'Skipped (Non-Executable / Manual):'
                          : 'Failure Reason:'}
                    </strong>{' '}
                    {pwRes.error}
                  </div>
                )}

                {/* Step Execution Sequence */}
                {pwRes.steps && pwRes.steps.length > 0 && (
                  <div className="space-y-2 border-t border-gray-100 pt-3">
                    <div className="text-xs font-semibold text-gray-500 uppercase tracking-wider">
                      Step Execution Sequence
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-2">
                      {pwRes.steps.map((st, stepIdx) => {
                        const stepPassed = st.status === 'passed';
                        const stepBlocked = st.status === 'blocked';
                        return (
                          <div
                            key={stepIdx}
                            className={`p-2.5 rounded-lg border text-xs flex items-center justify-between ${
                              stepPassed
                                ? 'bg-gray-50 border-gray-200 text-gray-800'
                                : stepBlocked
                                  ? 'bg-amber-50 border-amber-200 text-amber-900'
                                  : 'bg-red-50 border-red-200 text-red-800'
                            }`}
                          >
                            <span className="font-mono font-bold text-gray-500">
                              Step {st.step}
                            </span>
                            <span className="font-mono font-semibold text-blue-700">
                              {st.action}
                            </span>
                            <span
                              className={
                                stepPassed
                                  ? 'text-emerald-600 font-bold'
                                  : stepBlocked
                                    ? 'text-amber-700 font-bold'
                                    : 'text-red-600 font-bold'
                              }
                            >
                              {stepPassed ? '✓' : stepBlocked ? '—' : '✕'}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Captured Evidence Photos Grid */}
                {pwRes.screenshots && pwRes.screenshots.length > 0 && (
                  <div className="space-y-2 border-t border-gray-100 pt-3">
                    <div className="text-xs font-semibold text-gray-500 uppercase tracking-wider flex items-center gap-1.5">
                      <Camera size={13} className="text-gray-400" />
                      <span>Captured Evidence Photos ({pwRes.screenshots.length})</span>
                    </div>
                    <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-8 gap-2.5">
                      {pwRes.screenshots.map((imgUrl, imgIdx) => {
                        const fullImg = normalizeEvidencePath(imgUrl);
                        return (
                          <div
                            key={imgIdx}
                            onClick={() => setSelectedPhoto(fullImg)}
                            className="relative aspect-video bg-gray-100 border border-gray-200 hover:border-blue-500 rounded-lg overflow-hidden cursor-pointer transition-all transform hover:scale-105 group shadow-sm"
                          >
                            <img
                              src={fullImg}
                              alt={`Evidence ${imgIdx + 1}`}
                              className="w-full h-full object-cover"
                            />
                            <div className="absolute inset-0 bg-gray-900/50 opacity-0 group-hover:opacity-100 flex items-center justify-center text-white text-[10px] font-semibold transition-opacity">
                              View Photo
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            );
          })}

          {filteredPlaywrightResults.length === 0 && (
            <div className="p-8 text-center text-gray-400 text-sm italic">
              No test cases match the selected filter.
            </div>
          )}
        </div>
      </div>

      {/* REST API Endpoint Test Results Matrix */}
      {apiResultsList.length > 0 && (
        <div className="card bg-white border border-gray-200 rounded-xl p-6 shadow-sm space-y-4 mb-10">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-gray-100 pb-4">
            <h3 className="text-lg font-bold text-gray-900 flex items-center gap-2">
              <Globe className="text-blue-600" size={20} />
              <span>REST API Endpoint Test Results</span>
            </h3>
            <span className="text-xs font-mono px-2.5 py-1 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-700 font-bold">
              {apiPassed} / {apiTotal} Endpoints Passed
            </span>
          </div>

          <div className="space-y-3">
            {apiResultsList.map((apiItem, aIdx) => {
              const isApiPass = apiItem.status === 'passed';
              return (
                <div
                  key={aIdx}
                  className="bg-gray-50 border border-gray-200 p-4 rounded-xl space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="flex items-center gap-2">
                      <span
                        className={`font-mono font-bold px-2 py-0.5 rounded border ${
                          apiItem.method === 'GET'
                            ? 'bg-blue-50 text-blue-700 border-blue-200'
                            : apiItem.method === 'POST'
                              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                              : apiItem.method === 'DELETE'
                                ? 'bg-red-50 text-red-700 border-red-200'
                                : 'bg-amber-50 text-amber-700 border-amber-200'
                        }`}
                      >
                        {apiItem.method}
                      </span>
                      <span className="font-bold text-gray-900">
                        {apiItem.name || apiItem.test_id}
                      </span>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className="font-mono text-gray-500">
                        {apiItem.response_time_ms}ms
                      </span>
                      <span
                        className={`px-2 py-0.5 rounded font-bold uppercase text-[10px] border ${
                          isApiPass
                            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                            : 'bg-red-50 text-red-700 border-red-200'
                        }`}
                      >
                        HTTP {apiItem.status_code} ({apiItem.status})
                      </span>
                    </div>
                  </div>

                  <div className="text-[11px] font-mono text-gray-600 truncate">
                    <code>{apiItem.url}</code>
                  </div>

                  {apiItem.response_body_snippet && (
                    <div className="bg-white border border-gray-200 p-2.5 rounded-lg text-[11px] font-mono text-gray-800 overflow-x-auto max-h-24">
                      {apiItem.response_body_snippet}
                    </div>
                  )}

                  {apiItem.error && (
                    <div className="bg-red-50 border border-red-200 text-red-700 p-2 rounded-lg text-xs font-mono">
                      {apiItem.error}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Security findings (OWASP ZAP) */}
      <h2 className="text-lg font-bold text-gray-900 mb-4 flex items-center gap-2">
        <ShieldAlert size={20} className="text-amber-500" />
        <span>Security Findings (OWASP Baseline Scan)</span>
      </h2>

      <div className="card bg-white border border-gray-200 rounded-xl overflow-hidden shadow-sm mb-10">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="bg-gray-50 border-b border-gray-200 text-xs text-gray-500 uppercase">
              <tr>
                <th className="p-3.5 pl-5 w-28">Severity</th>
                <th className="p-3.5">Finding Description</th>
                <th className="p-3.5">Target Scope / URL</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-gray-100">
              {zapList.map((f, i) => (
                <tr key={i} className="hover:bg-gray-50/50">
                  <td className="p-3.5 pl-5">
                    <span
                      className={`px-2 py-0.5 rounded text-xs font-semibold ${
                        f.risk_level?.toLowerCase() === 'high'
                          ? 'bg-red-100 text-red-700'
                          : f.risk_level?.toLowerCase() === 'medium'
                            ? 'bg-amber-100 text-amber-800'
                            : 'bg-gray-100 text-gray-700'
                      }`}
                    >
                      {f.risk_level}
                    </span>
                  </td>
                  <td className="p-3.5 font-medium text-gray-900">{f.description}</td>
                  <td className="p-3.5 text-gray-500 font-mono text-xs">{f.affected_url}</td>
                </tr>
              ))}
              {zapList.length === 0 && (
                <tr>
                  <td colSpan={3} className="p-6 text-center text-gray-500 italic">
                    {zapFinished
                      ? 'Scan completed. No findings were reported.'
                      : zapError || `Security scan did not complete (${zapStatus}).`}
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Feedback Loop Prompt (Phase 2 -> Phase 1) */}
      <FeedbackLoopPanel
        projectId={projectId}
        runId={currentRunId}
        reportData={reportData}
        pwPassed={pwPassed}
        pwFailed={pwFailed + pwBlocked}
        apiPassed={apiPassed}
        apiFailed={Math.max(0, apiTotal - apiPassed)}
      />

      {/* Before vs. After Run Comparison */}
      <RunComparisonPanel
        currentRunId={currentRunId}
        normalizeEvidencePath={normalizeEvidencePath}
        onPreviewPhoto={setSelectedPhoto}
      />

      {/* Footer actions */}
      <div className="flex items-center justify-between pt-4 border-t border-gray-200">
        <button
          className="btn btn-secondary flex items-center gap-2 text-sm text-gray-700"
          onClick={() => router.push(`/projects/${projectId}/execution`)}
        >
          <ArrowLeft size={16} /> Back to execution
        </button>
        <button
          className="btn btn-dark text-sm px-5 py-2.5 rounded-xl font-semibold shadow-md"
          onClick={() => router.push('/dashboard')}
        >
          Back to Dashboard
        </button>
      </div>

      {/* Modal Lightbox for Evidence Photo Full View */}
      {selectedPhoto && (
        <div
          className="fixed inset-0 z-50 bg-black/60 backdrop-blur-sm flex items-center justify-center p-4 animate-in fade-in duration-200 cursor-pointer"
          onClick={() => setSelectedPhoto(null)}
        >
          <div
            className="relative max-w-4xl max-h-[90vh] bg-white border border-gray-200 rounded-2xl overflow-hidden p-3 shadow-2xl space-y-2"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex justify-between items-center px-3 py-1.5 border-b border-gray-100 text-xs font-semibold text-gray-700">
              <span>Captured Evidence Photo — Full Resolution</span>
              <button
                onClick={() => setSelectedPhoto(null)}
                className="text-gray-400 hover:text-gray-900 p-1 rounded-lg"
              >
                <X size={16} />
              </button>
            </div>
            <div className="max-h-[80vh] overflow-auto flex items-center justify-center p-1 bg-gray-50 rounded-xl">
              <img
                src={selectedPhoto}
                alt="Enlarged screenshot capture"
                className="max-h-[75vh] w-auto object-contain rounded-lg shadow-sm"
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
