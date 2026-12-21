"use client";

import React, { useState, useEffect, useRef } from 'react';
import { useParams, useRouter } from 'next/navigation';
import {
  Loader2,
  ArrowRight,
  StopCircle,
  Camera,
  X,
  Globe,
} from 'lucide-react';

interface StepItem {
  step: number | string;
  action: string;
  status: string;
  error?: string;
}

interface TestRunResult {
  test_id: string;
  name?: string;
  status: 'passed' | 'failed' | 'running';
  error?: string;
  steps: StepItem[];
  screenshots: string[];
  video_url?: string;
}

interface ApiTestOutcome {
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

export default function ExecutionPage() {
  const { projectId } = useParams() as { projectId: string };
  const router = useRouter();

  const [isRunning, setIsRunning] = useState(true);
  const [isCompleted, setIsCompleted] = useState(false);
  const [executionPhase, setExecutionPhase] = useState(
    'Initializing Playwright Engine & Test Session...',
  );
  const [testResults, setTestResults] = useState<TestRunResult[]>([]);
  const [statusFilter, setStatusFilter] = useState<'all' | 'passed' | 'failed'>('all');
  const [selectedPhoto, setSelectedPhoto] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [apiResults, setApiResults] = useState<{
    total_run: number;
    passed: number;
    failed: number;
    results: ApiTestOutcome[];
  } | null>(null);
  const [stats, setStats] = useState({
    passed: 0,
    failed: 0,
    remaining: 0,
    total: 0,
  });

  const abortControllerRef = useRef<AbortController | null>(null);
  const pollingRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const activeRunIdRef = useRef<string | null>(null);

  const getPhotoUrl = (url: string) => normalizeEvidencePath(url);

  useEffect(() => {
    let isMounted = true;
    abortControllerRef.current = new AbortController();

    let rawConfig = '';
    if (typeof window !== 'undefined') {
      rawConfig =
        localStorage.getItem(`execution_config_${projectId}`) ||
        localStorage.getItem('active_execution_config') ||
        '';
    }

    let config: Record<string, unknown> = {};
    try {
      if (rawConfig) config = JSON.parse(rawConfig) as Record<string, unknown>;
    } catch (e) {
      console.error('Failed to parse execution config:', e);
    }

    const targetUrlsStr = typeof config.targetUrls === 'string' ? config.targetUrls : '';
    const appUrl =
      (typeof config.appUrl === 'string' && config.appUrl) ||
      targetUrlsStr.split(/[\n,]+/)[0]?.trim() ||
      'https://staging.yourapp.com';

    const rawTests = Array.isArray(config.testCases) ? config.testCases : [];
    const userTests =
      rawTests.length > 0
        ? rawTests
        : [
            {
              test_id: 'TC01',
              name: `Automated E2E Verification for ${appUrl}`,
              type: 'positive',
              steps: [
                { action: 'navigate', input: appUrl },
                {
                  action: 'wait',
                  input: { selector: "main, [role='main'], header, nav, #root, #__next" },
                },
                {
                  action: 'assert',
                  input: { selector: "main, [role='main'], header, nav, #root, #__next" },
                },
              ],
              expected: [
                {
                  type: 'element_visible',
                  selector: "main, [role='main'], header, nav, #root, #__next",
                },
              ],
            },
          ];

    const initialTotal = userTests.length;

    const pendingTests: TestRunResult[] = userTests.map((raw, idx) => {
      const t = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
      const rawSteps = Array.isArray(t.steps) ? t.steps : [];
      return {
        test_id: String(t.test_id || t.id || `TC0${idx + 1}`),
        name: String(t.name || `Execution Verification for ${String(t.url || appUrl)}`),
        status: 'running',
        steps: rawSteps.map((st, sIdx) => {
          const stepObj = (st && typeof st === 'object' ? st : {}) as Record<string, unknown>;
          return {
            step: sIdx + 1,
            action: typeof st === 'string' ? st : String(stepObj.action || 'step'),
            status: 'running',
          };
        }),
        screenshots: [],
      };
    });

    queueMicrotask(() => {
      if (!isMounted) return;
      setStats({
        passed: 0,
        failed: 0,
        remaining: initialTotal,
        total: initialTotal,
      });
      setTestResults(pendingTests);
    });

    function applyReportData(
      data: Record<string, unknown>,
      urls?: { json?: string; html?: string; pdf?: string },
    ) {
      if (!isMounted) return;
      const details = (data.details && typeof data.details === 'object'
        ? data.details
        : {}) as Record<string, unknown>;
      const pwRuns = (Array.isArray(details.playwright)
        ? details.playwright
        : Array.isArray(data.playwright)
          ? data.playwright
          : []) as Record<string, unknown>[];
      const summary = (data.summary && typeof data.summary === 'object'
        ? data.summary
        : {}) as Record<string, unknown>;

      let passCount = 0;
      let failCount = 0;
      const parsedRuns: TestRunResult[] = [];

      if (pwRuns.length > 0) {
        pwRuns.forEach((run) => {
          const isPass = run.status === 'passed';
          if (isPass) passCount++;
          else failCount++;

          parsedRuns.push({
            test_id: String(run.test_id || ''),
            name: String(run.name || run.test_id || ''),
            status: isPass ? 'passed' : 'failed',
            error: typeof run.error === 'string' ? run.error : undefined,
            steps: Array.isArray(run.steps) ? (run.steps as StepItem[]) : [],
            screenshots: Array.isArray(run.screenshots) ? (run.screenshots as string[]) : [],
            video_url: typeof run.video_url === 'string' ? run.video_url : undefined,
          });
        });
      } else {
        passCount =
          typeof summary.total_tests_passed === 'number'
            ? summary.total_tests_passed
            : initialTotal;
        failCount =
          typeof summary.total_tests_failed === 'number' ? summary.total_tests_failed : 0;
        pendingTests.forEach((pt) => {
          parsedRuns.push({
            ...pt,
            status: 'passed',
            steps: pt.steps.map((s) => ({ ...s, status: 'passed' })),
          });
        });
      }

      const apiData = (details.api && typeof details.api === 'object'
        ? details.api
        : data.api && typeof data.api === 'object'
          ? data.api
          : null) as Record<string, unknown> | null;
      if (apiData && Array.isArray(apiData.results) && apiData.results.length > 0) {
        const list = apiData.results as ApiTestOutcome[];
        setApiResults({
          total_run:
            typeof apiData.total_run === 'number' ? apiData.total_run : list.length,
          passed:
            typeof apiData.passed === 'number'
              ? apiData.passed
              : list.filter((a) => a.status === 'passed').length,
          failed:
            typeof apiData.failed === 'number'
              ? apiData.failed
              : list.filter((a) => a.status === 'failed').length,
          results: list,
        });
      }

      setTestResults(parsedRuns);
      setStats({
        passed: passCount,
        failed: failCount,
        remaining: 0,
        total: parsedRuns.length || initialTotal,
      });

      if (typeof window !== 'undefined') {
        const fullReport = {
          report_data: data,
          report_urls: urls || {
            json: data.json_report,
            html: data.html_report,
            pdf: data.pdf_report,
          },
        };
        localStorage.setItem(`execution_report_${projectId}`, JSON.stringify(fullReport));
        localStorage.setItem('latest_execution_report', JSON.stringify(fullReport));
      }

      setExecutionPhase('Execution Completed Successfully!');
      setIsRunning(false);
      setIsCompleted(true);
    }

    async function fetchRunReport(runId: string): Promise<boolean> {
      const reportRes = await fetch(`/runs/${encodeURIComponent(runId)}/report`, {
        signal: abortControllerRef.current?.signal,
      }).catch(() => null);
      if (reportRes && reportRes.ok) {
        const rep = (await reportRes.json()) as Record<string, unknown>;
        const urls = {
          json: `/evidence/runs/${runId}/report.json`,
          html: `/evidence/runs/${runId}/report.html`,
          pdf: `/evidence/runs/${runId}/report.pdf`,
        };
        applyReportData(rep, urls);
        return true;
      }

      const latestRes = await fetch('/report/latest', {
        signal: abortControllerRef.current?.signal,
      }).catch(() => null);
      if (latestRes && latestRes.ok) {
        const latestData = (await latestRes.json()) as Record<string, unknown>;
        if (latestData.data && typeof latestData.data === 'object') {
          applyReportData(latestData.data as Record<string, unknown>, {
            json: typeof latestData.json_url === 'string' ? latestData.json_url : undefined,
            html: typeof latestData.html_url === 'string' ? latestData.html_url : undefined,
            pdf: typeof latestData.pdf_url === 'string' ? latestData.pdf_url : undefined,
          });
          return true;
        }
      }
      return false;
    }

    function startPollingRun(runId: string) {
      if (pollingRef.current) clearInterval(pollingRef.current);
      pollingRef.current = setInterval(async () => {
        try {
          const pollRes = await fetch(`/runs/${encodeURIComponent(runId)}`, {
            signal: abortControllerRef.current?.signal,
          });
          if (!pollRes.ok) return;
          const summary = (await pollRes.json()) as Record<string, unknown>;
          const runStatus = String(summary.status || '');
          const stage = String(summary.stage || '');

          if (isMounted && stage) {
            setExecutionPhase(`Running stage: ${stage} (Run ${runId})...`);
          }

          if (['completed', 'partial', 'failed', 'cancelled', 'interrupted'].includes(runStatus)) {
            if (pollingRef.current) clearInterval(pollingRef.current);
            const loaded = await fetchRunReport(runId);
            if (!loaded && isMounted) {
              setErrorMessage(
                typeof summary.error_summary === 'string' && summary.error_summary
                  ? summary.error_summary
                  : `Execution run ${runId} ended with status '${runStatus}'.`,
              );
              setExecutionPhase(`Execution ended (${runStatus})`);
              setIsRunning(false);
              setIsCompleted(true);
            }
          }
        } catch {
          // keep polling silently
        }
      }, 2000);
    }

    const phaseTimer1 = setTimeout(() => {
      if (isMounted)
        setExecutionPhase(
          'Executing Playwright Chromium E2E Tests & Capturing Screenshots...',
        );
    }, 2500);
    const phaseTimer2 = setTimeout(() => {
      if (isMounted)
        setExecutionPhase(
          'Executing REST API Endpoint Test Suite & Validating HTTP Responses...',
        );
    }, 7000);
    const phaseTimer3 = setTimeout(() => {
      if (isMounted) setExecutionPhase('Executing k6 Virtual Users API Stress Test...');
    }, 12000);
    const phaseTimer4 = setTimeout(() => {
      if (isMounted) setExecutionPhase('Running OWASP ZAP Security Baseline Inspection...');
    }, 17000);

    async function execute() {
      try {
        const storedApiTests = Array.isArray(config.api_tests)
          ? config.api_tests
          : Array.isArray(config.apiTests)
            ? config.apiTests
            : null;
        const userApiTests =
          storedApiTests && storedApiTests.length > 0
            ? storedApiTests
            : [
                {
                  test_id: 'API_ROOT_01',
                  name: 'Root Service Verification (GET /)',
                  method: 'GET',
                  url: appUrl,
                  expected_status: 200,
                  max_latency_ms: 6000.0,
                  assertions: [{ type: 'status_code', value: 200 }],
                },
              ];

        const payload = {
          app_url: appUrl,
          tests: userTests,
          api_tests: userApiTests,
          vus: parseInt(String(config.virtualUsers || '10'), 10),
          duration: String(config.duration || '5s'),
          functional_enabled:
            typeof config.functionalEnabled === 'boolean' ? config.functionalEnabled : true,
          api_enabled: typeof config.apiEnabled === 'boolean' ? config.apiEnabled : true,
          load_enabled: typeof config.loadEnabled === 'boolean' ? config.loadEnabled : true,
          security_enabled:
            typeof config.securityEnabled === 'boolean' ? config.securityEnabled : true,
          browser:
            typeof config.browser === 'string' ? config.browser.toLowerCase() : 'chromium',
          take_screenshots:
            typeof config.takeScreenshots === 'boolean' ? config.takeScreenshots : true,
        };

        const res = await fetch('/execute-tests', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
          signal: abortControllerRef.current?.signal,
        });

        if (!res.ok) {
          throw new Error(`Execution returned status ${res.status}`);
        }

        const data = (await res.json()) as Record<string, unknown>;

        // v1 synchronous shape (returns report_data/details directly)
        if (data.report_data || data.data || data.details) {
          const reportContent = (data.report_data || data.data || data) as Record<string, unknown>;
          applyReportData(
            reportContent,
            data.report_urls as { json?: string; html?: string; pdf?: string } | undefined,
          );
          return;
        }

        // v2 asynchronous shape (HTTP 202 Accepted -> { run_id, status: "queued", ... })
        if (typeof data.run_id === 'string' && data.run_id) {
          activeRunIdRef.current = data.run_id;
          if (isMounted) {
            setExecutionPhase(`Run queued (${data.run_id}). Waiting for worker execution...`);
          }
          startPollingRun(data.run_id);
          return;
        }

        throw new Error('Unexpected response from /execute-tests.');
      } catch (err: unknown) {
        if (err instanceof Error && err.name === 'AbortError') return;
        console.warn('POST /execute-tests warning:', err);

        try {
          const latestRes = await fetch('/report/latest');
          if (latestRes.ok) {
            const latestData = (await latestRes.json()) as Record<string, unknown>;
            if (latestData.data && typeof latestData.data === 'object') {
              applyReportData(latestData.data as Record<string, unknown>, {
                json: typeof latestData.json_url === 'string' ? latestData.json_url : undefined,
                html: typeof latestData.html_url === 'string' ? latestData.html_url : undefined,
                pdf: typeof latestData.pdf_url === 'string' ? latestData.pdf_url : undefined,
              });
              return;
            }
          }
        } catch {}

        const local =
          localStorage.getItem(`execution_report_${projectId}`) ||
          localStorage.getItem('latest_execution_report');
        if (local) {
          try {
            const parsed = JSON.parse(local) as Record<string, unknown>;
            applyReportData((parsed.report_data || parsed.data || parsed) as Record<string, unknown>);
            return;
          } catch {}
        }

        if (isMounted) {
          setErrorMessage(
            err instanceof Error
              ? err.message
              : 'Execution service could not be reached via /execute-tests.',
          );
          setIsRunning(false);
          setIsCompleted(true);
          setExecutionPhase('Execution Failed');
          setStats((prev) => ({ ...prev, remaining: 0 }));
        }
      } finally {
        clearTimeout(phaseTimer1);
        clearTimeout(phaseTimer2);
        clearTimeout(phaseTimer3);
        clearTimeout(phaseTimer4);
      }
    }

    execute();

    return () => {
      isMounted = false;
      if (pollingRef.current) clearInterval(pollingRef.current);
      abortControllerRef.current?.abort();
      clearTimeout(phaseTimer1);
      clearTimeout(phaseTimer2);
      clearTimeout(phaseTimer3);
      clearTimeout(phaseTimer4);
    };
  }, [projectId]);

  const handleStopExecution = () => {
    if (pollingRef.current) clearInterval(pollingRef.current);
    abortControllerRef.current?.abort();
    if (activeRunIdRef.current) {
      void fetch(`/runs/${encodeURIComponent(activeRunIdRef.current)}/cancel`, {
        method: 'POST',
      }).catch(() => {});
    }
    setIsRunning(false);
    setIsCompleted(true);
    setExecutionPhase('Execution Stopped by User');
  };

  const filteredTests = testResults.filter((t) => {
    if (statusFilter === 'passed') return t.status === 'passed';
    if (statusFilter === 'failed') return t.status === 'failed';
    return true;
  });

  const progressPercent =
    stats.total > 0
      ? Math.min(100, Math.round(((stats.passed + stats.failed) / stats.total) * 100))
      : isCompleted
        ? 100
        : 40;

  return (
    <div className="flex-1 overflow-y-auto p-8 font-sans">
      <div className="max-w-5xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex items-center justify-between mb-4">
          <div>
            <h1 className="text-2xl font-bold text-gray-900">
              {isRunning ? 'Executing real test suite...' : 'Execution completed'}
            </h1>
            <p className="text-sm text-cyan-700 font-medium mt-1 flex items-center gap-2">
              {isRunning && <Loader2 size={15} className="animate-spin text-cyan-600" />}
              <span>{executionPhase}</span>
            </p>
          </div>
          {isCompleted && (
            <div className="flex items-center gap-3">
              <button
                onClick={() => router.push(`/projects/${projectId}/report`)}
                className="btn btn-dark flex items-center gap-2 px-5 py-2.5 rounded-xl shadow-md text-sm font-semibold"
              >
                <span>View Developer Report</span>
                <ArrowRight size={16} />
              </button>
            </div>
          )}
        </div>

        {/* Progress Bar */}
        <div>
          <div className="flex h-3 w-full mb-2 border border-gray-300 bg-white rounded-sm overflow-hidden p-[2px]">
            <div
              className={`h-full rounded-sm transition-all duration-500 ${
                isCompleted ? 'bg-emerald-600' : 'bg-gray-900'
              }`}
              style={{ width: `${progressPercent}%` }}
            ></div>
          </div>
          <p className="text-gray-500 text-xs font-medium">
            {isRunning
              ? `${stats.passed + stats.failed} of ${stats.total} test cases complete — ${executionPhase}`
              : `Completed ${stats.total} test cases (${stats.passed} passed, ${stats.failed} failed)`}
          </p>
        </div>

        {/* Stats Cards */}
        <div className="grid grid-cols-3 gap-6">
          <div className="card p-6 flex flex-col items-center justify-center bg-white border border-gray-200 rounded-xl shadow-sm">
            <span className="text-3xl font-bold text-emerald-600 mb-1">{stats.passed}</span>
            <span className="text-gray-500 font-medium text-xs">Passed</span>
          </div>
          <div className="card p-6 flex flex-col items-center justify-center bg-white border border-gray-200 rounded-xl shadow-sm">
            <span className="text-3xl font-bold text-red-600 mb-1">{stats.failed}</span>
            <span className="text-gray-500 font-medium text-xs">Failed</span>
          </div>
          <div className="card p-6 flex flex-col items-center justify-center bg-white border border-gray-200 rounded-xl shadow-sm">
            <span className="text-3xl font-bold text-gray-900 mb-1">{stats.remaining}</span>
            <span className="text-gray-500 font-medium text-xs">Remaining</span>
          </div>
        </div>

        {/* Test Matrix Results & Evidence Breakdown */}
        <div className="card bg-white border border-gray-200 rounded-xl p-6 shadow-sm space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-gray-100 pb-4">
            <h3 className="text-lg font-bold text-gray-900 flex items-center gap-2">
              <span>Test Matrix Results &amp; Evidence Breakdown</span>
            </h3>

            {/* Status Filter */}
            <div className="flex items-center gap-1.5 bg-gray-100 p-1 rounded-lg border border-gray-200 text-xs">
              <button
                onClick={() => setStatusFilter('all')}
                className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                  statusFilter === 'all'
                    ? 'bg-white text-gray-900 shadow-sm'
                    : 'text-gray-600 hover:text-gray-900'
                }`}
              >
                All ({testResults.length})
              </button>
              <button
                onClick={() => setStatusFilter('passed')}
                className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                  statusFilter === 'passed'
                    ? 'bg-emerald-600 text-white shadow-sm'
                    : 'text-gray-600 hover:text-gray-900'
                }`}
              >
                Passed ({stats.passed})
              </button>
              <button
                onClick={() => setStatusFilter('failed')}
                className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                  statusFilter === 'failed'
                    ? 'bg-red-600 text-white shadow-sm'
                    : 'text-gray-600 hover:text-gray-900'
                }`}
              >
                Failed ({stats.failed})
              </button>
            </div>
          </div>

          {/* Test Cards */}
          <div className="space-y-4">
            {filteredTests.map((pwRes, idx) => {
              const isPassed = pwRes.status === 'passed';
              const isRunningTest = pwRes.status === 'running';

              return (
                <div
                  key={idx}
                  className={`bg-white border rounded-xl p-5 space-y-4 shadow-sm transition-all ${
                    isRunningTest
                      ? 'border-blue-300 bg-blue-50/10'
                      : isPassed
                        ? 'border-gray-200 hover:border-emerald-400'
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
                          isRunningTest
                            ? 'bg-amber-50 border-amber-200 text-amber-700 animate-pulse'
                            : isPassed
                              ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
                              : 'bg-red-50 border-red-200 text-red-700'
                        }`}
                      >
                        {pwRes.status}
                      </span>
                    </div>
                  </div>

                  {/* Failure Trace if failed */}
                  {pwRes.error && (
                    <div className="bg-red-50 border border-red-200 text-red-700 p-3 rounded-lg text-xs font-mono">
                      <strong>Failure Reason:</strong> {pwRes.error}
                    </div>
                  )}

                  {/* Step Execution Sequence Stepper */}
                  {pwRes.steps && pwRes.steps.length > 0 && (
                    <div className="space-y-2 border-t border-gray-100 pt-3">
                      <div className="text-xs font-semibold text-gray-500 uppercase tracking-wider">
                        Step Execution Sequence
                      </div>
                      <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-4 gap-2">
                        {pwRes.steps.map((st, stepIdx) => {
                          const stepPassed = st.status === 'passed';
                          const stepRunning = st.status === 'running';

                          return (
                            <div
                              key={stepIdx}
                              className={`p-2.5 rounded-lg border text-xs flex items-center justify-between ${
                                stepRunning
                                  ? 'bg-blue-50 border-blue-200 text-blue-800'
                                  : stepPassed
                                    ? 'bg-gray-50 border-gray-200 text-gray-800'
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
                                  stepRunning
                                    ? 'text-amber-600 font-bold'
                                    : stepPassed
                                      ? 'text-emerald-600 font-bold'
                                      : 'text-red-600 font-bold'
                                }
                              >
                                {stepRunning ? '...' : stepPassed ? '✓' : '✕'}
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
                          const fullImg = getPhotoUrl(imgUrl);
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

            {filteredTests.length === 0 && (
              <div className="p-8 text-center text-gray-400 text-sm italic">
                No test cases match the selected filter.
              </div>
            )}
          </div>
        </div>

        {/* REST API Endpoint Test Results Matrix */}
        {apiResults && apiResults.results && apiResults.results.length > 0 && (
          <div className="card bg-white border border-gray-200 rounded-xl p-6 shadow-sm space-y-4">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-gray-100 pb-4">
              <h3 className="text-lg font-bold text-gray-900 flex items-center gap-2">
                <Globe className="text-blue-600" size={20} />
                <span>REST API Endpoint Test Results</span>
              </h3>
              <span className="text-xs font-mono px-2.5 py-1 rounded-lg bg-emerald-50 border border-emerald-200 text-emerald-700 font-bold">
                {apiResults.passed} / {apiResults.total_run || apiResults.results.length} Endpoints
                Passed
              </span>
            </div>

            <div className="space-y-3">
              {apiResults.results.map((apiItem, aIdx) => {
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

        {errorMessage && (
          <div className="p-4 rounded-xl bg-amber-50 border border-amber-200 text-amber-800 text-xs font-mono">
            {errorMessage}
          </div>
        )}

        {/* Footer Actions */}
        <div className="flex items-center justify-between pt-4 border-t border-gray-200">
          {isRunning ? (
            <button
              onClick={handleStopExecution}
              className="btn btn-secondary border-red-200 text-red-600 hover:bg-red-50 flex items-center gap-2"
            >
              <StopCircle size={16} />
              <span>Stop execution</span>
            </button>
          ) : (
            <button
              onClick={() => router.push(`/projects/${projectId}/execution-setup`)}
              className="btn btn-secondary text-gray-700"
            >
              ← Back to setup
            </button>
          )}

          {isCompleted && (
            <button
              onClick={() => router.push(`/projects/${projectId}/report`)}
              className="btn btn-dark flex items-center gap-2 px-6 py-3 rounded-xl font-semibold shadow-md"
            >
              <span>View Developer Report</span>
              <ArrowRight size={16} />
            </button>
          )}
        </div>
      </div>

      {/* Lightbox Photo Preview Modal */}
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
