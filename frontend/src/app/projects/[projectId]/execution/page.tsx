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
import { extractErrorMessage } from '../../../../api/client';
import {
  cancelExecutionRun,
  getExecutionReport,
  getExecutionRun,
  interpretExecutionReport,
  isTerminalRunStatus,
  normalizePlaywrightRowStatus,
  startExecutionRun,
  type EngineEvidence,
  type ExecutionRunAccepted,
} from '../../../../api/services/executionService';
import LivePlaywrightViewer from '../../../../components/execution/LivePlaywrightViewer';

// Deduplicate React StrictMode double-mounts so a single click on "Run all tests"
// only dispatches one POST /runs request and both mounts share its hitl_access_token.
const inFlightRunStarts = new Map<string, Promise<ExecutionRunAccepted>>();

interface StepItem {
  step: number | string;
  action: string;
  status: string;
  error?: string;
}

interface TestRunResult {
  test_id: string;
  name?: string;
  status: 'passed' | 'failed' | 'running' | 'cancelled' | 'blocked' | 'skipped';
  failure_classification?: string;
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

function delay(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const timer = setTimeout(resolve, ms);
    if (!signal) return;
    const onAbort = () => {
      clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    if (signal.aborted) {
      onAbort();
      return;
    }
    signal.addEventListener('abort', onAbort, { once: true });
  });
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
  const [statusFilter, setStatusFilter] = useState<
    'all' | 'passed' | 'failed' | 'blocked' | 'skipped'
  >('all');
  const [selectedPhoto, setSelectedPhoto] = useState<string | null>(null);
  const [showLiveViewer, setShowLiveViewer] = useState(false);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [headedDesktopMode, setHeadedDesktopMode] = useState(true);
  const [activeHitl, setActiveHitl] = useState<{
    session_id: string;
    challenge_kind?: string;
    prompt_message?: string;
    test_id: string;
  } | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [engines, setEngines] = useState<{ k6: EngineEvidence | null; security: EngineEvidence | null }>({
    k6: null,
    security: null,
  });
  const [apiResults, setApiResults] = useState<{
    total_run: number;
    passed: number;
    failed: number;
    results: ApiTestOutcome[];
  } | null>(null);
  const [stats, setStats] = useState({
    passed: 0,
    failed: 0,
    blocked: 0,
    skipped: 0,
    remaining: 0,
    total: 0,
  });

  const abortControllerRef = useRef<AbortController | null>(null);
  const activeRunIdRef = useRef<string | null>(null);
  const hitlTokenRef = useRef<string | null>(null);
  const autoOpenedHitlSessionRef = useRef<string | null>(null);
  const wasAutoOpenedForHitlRef = useRef<boolean>(false);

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
      (typeof config.appUrl === 'string' && config.appUrl.trim()) ||
      targetUrlsStr.split(/[\n,]+/)[0]?.trim() ||
      '';

    const functionalEnabled =
      typeof config.functionalEnabled === 'boolean' ? config.functionalEnabled : true;
    const isHeadedMode =
      typeof config.liveBrowser === 'boolean' ? config.liveBrowser : true;
    queueMicrotask(() => {
      if (isMounted) setHeadedDesktopMode(isHeadedMode);
    });
    const userTests = Array.isArray(config.testCases) ? config.testCases : [];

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

    let settled = false;

    queueMicrotask(() => {
      if (!isMounted || settled) return;
      setStats({
        passed: 0,
        failed: 0,
        blocked: 0,
        skipped: 0,
        remaining: initialTotal,
        total: initialTotal,
      });
      setTestResults(pendingTests);
    });

    function markRemainingStopped(message: string, terminalStatus: 'cancelled' | 'blocked') {
      settled = true;
      if (!isMounted) return;
      setTestResults((prev) => {
        const base = prev.length > 0 ? prev : pendingTests;
        const next = base.map((test) =>
          test.status === 'running'
            ? {
                ...test,
                status: terminalStatus,
                error: test.error || message,
                steps: test.steps.map((step) =>
                  step.status === 'running' ? { ...step, status: terminalStatus, error: message } : step,
                ),
              }
            : test,
        );
        setStats({
          passed: next.filter((t) => t.status === 'passed').length,
          failed: next.filter((t) => t.status === 'failed').length,
          blocked: next.filter((t) => t.status === 'blocked').length,
          skipped: next.filter((t) => t.status === 'skipped').length,
          remaining: 0,
          total: next.length,
        });
        return next;
      });
      setErrorMessage(message);
      setExecutionPhase(terminalStatus === 'cancelled' ? 'Execution cancelled' : 'Execution blocked');
      setIsRunning(false);
      setIsCompleted(true);
    }

    function failPending(message: string) {
      settled = true;
      if (!isMounted) return;
      setTestResults(
        pendingTests.map((test) => ({
          ...test,
          status: 'failed',
          error: message,
          steps: test.steps.map((step) => ({ ...step, status: 'failed', error: message })),
        })),
      );
      setStats({
        passed: 0,
        failed: pendingTests.length,
        blocked: 0,
        skipped: 0,
        remaining: 0,
        total: pendingTests.length,
      });
      setErrorMessage(message);
      setExecutionPhase('Execution failed');
      setIsRunning(false);
      setIsCompleted(true);
    }

    function applyReportData(
      data: Record<string, unknown>,
      runStatus: string,
      urls?: { json?: string; html?: string; pdf?: string },
    ) {
      settled = true;
      if (!isMounted) return;
      const interpreted = interpretExecutionReport(data);
      setEngines({ k6: interpreted.k6, security: interpreted.security });

      if (interpreted.api) {
        setApiResults({
          total_run: interpreted.api.total_run,
          passed: interpreted.api.passed,
          failed: interpreted.api.failed,
          results: interpreted.api.results as ApiTestOutcome[],
        });
      }

      const parsedRuns: TestRunResult[] = interpreted.playwright.map((run) => ({
        test_id: run.test_id,
        name: run.name,
        status: run.status,
        failure_classification: run.failure_classification,
        error: run.error,
        steps: run.steps,
        screenshots: run.screenshots,
        video_url: run.video_url,
      }));

      const functionalMissing = functionalEnabled && parsedRuns.length === 0;
      if (functionalMissing) {
        const message =
          'The execution service finished without Playwright results. Nothing was marked passed.';
        failPending(message);
      } else {
        setTestResults(parsedRuns);
        setStats({
          passed: interpreted.passed,
          failed: interpreted.failed,
          blocked: interpreted.blocked,
          skipped: interpreted.skipped,
          remaining: 0,
          total: parsedRuns.length,
        });
      }

      if (typeof window !== 'undefined' && interpreted.hasPlaywright) {
        const fullReport = {
          run_id: activeRunIdRef.current || (typeof data.run_id === 'string' ? data.run_id : undefined),
          report_data: data,
          report_urls: urls || {
            json: data.json_report,
            html: data.html_report,
            pdf: data.pdf_report,
          },
          source: 'backend-execution',
        };
        localStorage.setItem(`execution_report_${projectId}`, JSON.stringify(fullReport));
        localStorage.setItem('latest_execution_report', JSON.stringify(fullReport));
      }

      const engineNote = [
        interpreted.k6 ? `k6 ${interpreted.k6.engine_mode}/${interpreted.k6.status}` : null,
        interpreted.security
          ? `security ${interpreted.security.engine_mode}/${interpreted.security.status}`
          : null,
      ]
        .filter(Boolean)
        .join('; ');

      if (runStatus === 'completed' && !functionalMissing) {
        setExecutionPhase(
          engineNote ? `Execution completed (${engineNote})` : 'Execution completed',
        );
      } else if (!functionalMissing) {
        setErrorMessage((current) => current || `Execution ended with status '${runStatus}'.`);
        setExecutionPhase(
          engineNote
            ? `Execution ended (${runStatus}; ${engineNote})`
            : `Execution ended (${runStatus})`,
        );
      }
      setIsRunning(false);
      setIsCompleted(true);
    }

    async function loadReport(runId: string, runStatus: string, errorSummary?: string): Promise<boolean> {
      const signal = abortControllerRef.current?.signal;
      for (let attempt = 0; attempt < 8; attempt += 1) {
        try {
          const report = await getExecutionReport(runId, signal);
          applyReportData(report, runStatus, {
            json: `/evidence/runs/${runId}/report.json`,
            html: `/evidence/runs/${runId}/report.html`,
            pdf: `/evidence/runs/${runId}/report.pdf`,
          });
          if (errorSummary && runStatus !== 'completed' && isMounted) {
            setErrorMessage(errorSummary);
          }
          return true;
        } catch (err) {
          if (err instanceof Error && err.name === 'AbortError') return false;
          const status = typeof err === 'object' && err && 'status' in err ? Number(err.status) : 0;
          if (status !== 409 || attempt === 7) {
            if (isMounted) {
              setErrorMessage(
                errorSummary ||
                  extractErrorMessage(err) ||
                  `Run ${runId} ended (${runStatus}) and the report could not be loaded.`,
              );
            }
            return false;
          }
          await delay(1000, signal);
        }
      }
      return false;
    }

    async function pollRun(runId: string) {
      const signal = abortControllerRef.current?.signal;
      let consecutiveFailures = 0;
      while (isMounted && signal && !signal.aborted) {
        try {
          const summary = await getExecutionRun(runId, signal);
          consecutiveFailures = 0;
          if (isMounted && Array.isArray(summary.hitl_sessions)) {
            const hitl = summary.hitl_sessions.find(
              (s) => s.status === 'awaiting_human' || s.status === 'verified_resuming',
            );
            if (hitl) {
              setActiveHitl({
                session_id: hitl.session_id,
                challenge_kind: hitl.challenge_kind,
                prompt_message: hitl.prompt_message,
                test_id: hitl.test_id,
              });
              if (autoOpenedHitlSessionRef.current !== hitl.session_id) {
                autoOpenedHitlSessionRef.current = hitl.session_id;
                wasAutoOpenedForHitlRef.current = true;
                setShowLiveViewer(true);
              }
            } else {
              setActiveHitl(null);
              if (wasAutoOpenedForHitlRef.current) {
                wasAutoOpenedForHitlRef.current = false;
                setTimeout(() => {
                  if (isMounted) setShowLiveViewer(false);
                }, 1200);
              }
            }
          }
          if (isMounted && Array.isArray(summary.live_playwright_results) && summary.live_playwright_results.length > 0) {
            const liveById = new Map(
              summary.live_playwright_results.map((item) => [item.test_id, item]),
            );
            const merged = pendingTests.map((base) => {
              const live = liveById.get(base.test_id);
              if (!live) return base;
              return {
                test_id: live.test_id,
                name: live.name || base.name,
                status: normalizePlaywrightRowStatus(live.status),
                failure_classification: live.failure_classification,
                error: live.error || undefined,
                steps: Array.isArray(live.steps) ? live.steps : base.steps,
                screenshots: Array.isArray(live.screenshots) ? live.screenshots : [],
              };
            });
            for (const live of summary.live_playwright_results) {
              if (!pendingTests.some((t) => t.test_id === live.test_id)) {
                merged.push({
                  test_id: live.test_id,
                  name: live.name || live.test_id,
                  status: normalizePlaywrightRowStatus(live.status),
                  failure_classification: live.failure_classification,
                  error: live.error || undefined,
                  steps: Array.isArray(live.steps) ? live.steps : [],
                  screenshots: Array.isArray(live.screenshots) ? live.screenshots : [],
                });
              }
            }
            const livePassed = merged.filter((t) => t.status === 'passed').length;
            const liveFailed = merged.filter((t) => t.status === 'failed').length;
            const liveBlocked = merged.filter((t) => t.status === 'blocked').length;
            const liveSkipped = merged.filter((t) => t.status === 'skipped').length;
            const liveRemaining = merged.filter((t) => t.status === 'running').length;
            setTestResults(merged);
            setStats({
              passed: livePassed,
              failed: liveFailed,
              blocked: liveBlocked,
              skipped: liveSkipped,
              remaining: liveRemaining,
              total: merged.length,
            });
          }
          if (isMounted && summary.stage) {
            const doneCount = Array.isArray(summary.live_playwright_results)
              ? summary.live_playwright_results.length
              : 0;
            const progressNote =
              summary.stage === 'playwright' && doneCount > 0
                ? ` (${doneCount}/${pendingTests.length || doneCount} tests finished)`
                : '';
            setExecutionPhase(`Running stage: ${summary.stage}${progressNote} (run ${runId})`);
          }
          if (isTerminalRunStatus(summary.status)) {
            if (summary.status === 'cancelled' && summary.has_report === false) {
              markRemainingStopped(
                summary.error_summary ||
                  `Execution run ${runId} was cancelled before finishing.`,
                'cancelled',
              );
              return;
            }
            if (summary.has_report === false && summary.status !== 'completed') {
              failPending(
                summary.error_summary ||
                  `Execution run ${runId} ended with status '${summary.status}' and produced no report.`,
              );
              return;
            }
            const loaded = await loadReport(runId, summary.status, summary.error_summary);
            if (!loaded && isMounted) {
              failPending(
                summary.error_summary ||
                  `Execution run ${runId} ended with status '${summary.status}' and no report was returned.`,
              );
            }
            return;
          }
        } catch (err) {
          if (err instanceof Error && err.name === 'AbortError') return;
          consecutiveFailures += 1;
          if (consecutiveFailures >= 5) {
            failPending(
              `Lost contact with backend-execution while polling GET /runs/${runId}. ${extractErrorMessage(err)}`,
            );
            return;
          }
        }
        try {
          await delay(2000, signal);
        } catch {
          return;
        }
      }
    }

    async function execute() {
      if (!appUrl) {
        failPending(
          'No target URL was saved from execution setup. Paste a URL and click Execute again.',
        );
        return;
      }
      if (functionalEnabled && userTests.length === 0) {
        failPending(
          'No functional test cases were saved. Add cases in execution setup before running.',
        );
        return;
      }
      try {
        const apiEnabled = typeof config.apiEnabled === 'boolean' ? config.apiEnabled : true;
        const storedApiTests = Array.isArray(config.api_tests)
          ? config.api_tests
          : Array.isArray(config.apiTests)
            ? config.apiTests
            : [];
        const userApiTests = apiEnabled
          ? storedApiTests.filter((item) => {
              if (!item || typeof item !== 'object') return false;
              const url = (item as { url?: unknown }).url;
              return typeof url === 'string' && url.trim().length > 0;
            })
          : [];

        const rawSuiteObj =
          config.rawTestSuite && typeof config.rawTestSuite === 'object'
            ? (config.rawTestSuite as Record<string, unknown>)
            : null;
        const embeddedFlow =
          rawSuiteObj && rawSuiteObj.flow && typeof rawSuiteObj.flow === 'object'
            ? (rawSuiteObj.flow as Record<string, unknown>)
            : undefined;
        const embeddedRoutes =
          rawSuiteObj && rawSuiteObj.screen_routes && typeof rawSuiteObj.screen_routes === 'object'
            ? (rawSuiteObj.screen_routes as Record<string, string>)
            : undefined;

        const idempotencyKey =
          typeof config.runIdempotencyKey === 'string' && config.runIdempotencyKey.trim()
            ? config.runIdempotencyKey.trim()
            : `proj_${projectId}_${appUrl}_${userTests.length}`;

        const payload = {
          idempotency_key: idempotencyKey,
          app_url: appUrl,
          tests: userTests,
          ...(rawSuiteObj ? { raw_test_suite: rawSuiteObj } : {}),
          ...(embeddedFlow ? { flow: embeddedFlow } : {}),
          ...(embeddedRoutes ? { screen_routes: embeddedRoutes } : {}),
          ...(typeof config.parentRunId === 'string' && config.parentRunId.trim()
            ? { parent_run_id: config.parentRunId.trim() }
            : {}),
          ...(typeof config.baselineRunId === 'string' && config.baselineRunId.trim()
            ? { baseline_run_id: config.baselineRunId.trim() }
            : {}),
          ...(typeof config.iterationNo === 'number' && Number.isFinite(config.iterationNo)
            ? { iteration_no: Math.max(1, Math.trunc(config.iterationNo)) }
            : {}),
          ...(typeof config.selectionMode === 'string' && config.selectionMode.trim()
            ? { selection_mode: config.selectionMode.trim() }
            : {}),
          api_tests: userApiTests,
          vus: parseInt(String(config.virtualUsers || '2'), 10) || 2,
          duration: String(config.duration || '5s'),
          functional_enabled: functionalEnabled,
          api_enabled: apiEnabled,
          load_enabled: typeof config.loadEnabled === 'boolean' ? config.loadEnabled : true,
          security_enabled:
            typeof config.securityEnabled === 'boolean' ? config.securityEnabled : true,
          discovery_enabled:
            typeof config.discoveryEnabled === 'boolean' ? config.discoveryEnabled : false,
          hitl_enabled:
            typeof config.hitlEnabled === 'boolean' ? config.hitlEnabled : true,
          browser:
            typeof config.browser === 'string' ? config.browser.toLowerCase() : 'chromium',
          headless: !isHeadedMode,
          take_screenshots:
            typeof config.takeScreenshots === 'boolean' ? config.takeScreenshots : true,
          security_config: {
            scan_mode:
              typeof config.securityScanMode === 'string' && config.securityScanMode.trim()
                ? config.securityScanMode.trim()
                : 'passive_http_audit',
            allow_active_scan:
              typeof config.allowActiveScan === 'boolean' ? config.allowActiveScan : false,
            fail_on_risk:
              typeof config.failOnRisk === 'string' && config.failOnRisk.trim()
                ? config.failOnRisk.trim()
                : 'none',
          },
          ...(config.safety && typeof config.safety === 'object'
            ? { safety: config.safety }
            : (() => {
                try {
                  const host = new URL(
                    appUrl.includes('://') ? appUrl : `https://${appUrl}`,
                  ).hostname;
                  return host ? { safety: { allowed_hosts: [host] } } : {};
                } catch {
                  return {};
                }
              })()),
        };

        setExecutionPhase('Queueing run on backend-execution POST /runs...');
        let startPromise = inFlightRunStarts.get(idempotencyKey);
        if (!startPromise) {
          startPromise = startExecutionRun(payload).catch((err) => {
            inFlightRunStarts.delete(idempotencyKey);
            throw err;
          });
          inFlightRunStarts.set(idempotencyKey, startPromise);
        }
        const accepted = await startPromise;
        if (!isMounted) return;
        activeRunIdRef.current = accepted.run_id;
        setActiveRunId(accepted.run_id);
        hitlTokenRef.current = accepted.hitl_access_token || null;
        if (typeof window !== 'undefined') {
          localStorage.setItem(`active_run_id_${projectId}`, accepted.run_id);
          localStorage.setItem('latest_active_run_id', accepted.run_id);
          if (accepted.hitl_access_token) {
            localStorage.setItem(`active_hitl_token_${projectId}`, accepted.hitl_access_token);
            localStorage.setItem('latest_active_hitl_token', accepted.hitl_access_token);
          } else {
            localStorage.removeItem(`active_hitl_token_${projectId}`);
            localStorage.removeItem('latest_active_hitl_token');
          }
        }
        if (isMounted) {
          setExecutionPhase(
            `Run queued (${accepted.run_id}, ${accepted.status}). Polling GET /runs/${accepted.run_id}`,
          );
        }
        await pollRun(accepted.run_id);
      } catch (err: unknown) {
        if (err instanceof Error && err.name === 'AbortError') return;
        failPending(
          `Could not start a run on backend-execution (POST /runs). ${extractErrorMessage(err)}`,
        );
      }
    }

    execute();

    return () => {
      isMounted = false;
      abortControllerRef.current?.abort();
    };
  }, [projectId]);

  const handleStopExecution = () => {
    abortControllerRef.current?.abort();
    if (activeRunIdRef.current) {
      const runId = activeRunIdRef.current;
      void cancelExecutionRun(runId).catch((err: unknown) => {
        setErrorMessage(`Stop was requested, but POST /runs/${runId}/cancel failed. ${extractErrorMessage(err)}`);
      });
    }
    setIsRunning(false);
    setIsCompleted(true);
    setExecutionPhase('Execution Stopped by User');
    setTestResults((prev) => {
      const stopMsg = 'Execution stopped by user before this test completed.';
      const next = prev.map((test) =>
        test.status === 'running'
          ? {
              ...test,
              status: 'cancelled' as const,
              error: test.error || stopMsg,
              steps: test.steps.map((step) =>
                step.status === 'running' ? { ...step, status: 'cancelled', error: stopMsg } : step,
              ),
            }
          : test,
      );
      setStats({
        passed: next.filter((t) => t.status === 'passed').length,
        failed: next.filter((t) => t.status === 'failed').length,
        blocked: next.filter((t) => t.status === 'blocked').length,
        skipped: next.filter((t) => t.status === 'skipped').length,
        remaining: 0,
        total: next.length,
      });
      return next;
    });
  };

  const filteredTests = testResults.filter((t) => {
    if (statusFilter === 'passed') return t.status === 'passed';
    if (statusFilter === 'failed') return t.status === 'failed';
    if (statusFilter === 'blocked') return t.status === 'blocked';
    if (statusFilter === 'skipped') return t.status === 'skipped';
    return true;
  });

  const finishedCount = stats.passed + stats.failed + stats.blocked + stats.skipped;
  const progressPercent =
    stats.total > 0
      ? Math.min(100, Math.round((finishedCount / stats.total) * 100))
      : 0;

  return (
    <div className="flex-1 overflow-y-auto p-8 font-sans">
      <div className="max-w-5xl mx-auto space-y-6">
        {/* Header */}
        <div className="flex items-center justify-between mb-4">
          <div>
            <h1 className="text-2xl font-bold text-gray-900">
              {isRunning
                ? 'Executing real test suite...'
                : stats.failed > 0
                  ? 'Execution finished with failures'
                  : stats.passed > 0
                    ? 'Execution passed'
                    : 'Execution finished'}
            </h1>
            <p className="text-sm text-cyan-700 font-medium mt-1 flex items-center gap-2">
              {isRunning && <Loader2 size={15} className="animate-spin text-cyan-600" />}
              <span>{executionPhase}</span>
            </p>
          </div>
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => {
                wasAutoOpenedForHitlRef.current = false;
                setShowLiveViewer(true);
              }}
              className={`px-4 py-2 rounded-xl border text-xs font-semibold transition-colors cursor-pointer ${
                activeHitl
                  ? 'border-amber-300 bg-amber-50 text-amber-800 hover:bg-amber-100 animate-pulse'
                  : 'border-blue-200 bg-blue-50 text-blue-700 hover:bg-blue-100'
              }`}
            >
              {activeHitl
                ? `Open Live Playwright View (${activeHitl.challenge_kind || 'HITL'})`
                : 'Open Live Playwright View'}
            </button>
            {isCompleted && (
              <button
                onClick={() => router.push(`/projects/${projectId}/report`)}
                className="btn btn-dark flex items-center gap-2 px-5 py-2.5 rounded-xl shadow-md text-sm font-semibold"
              >
                <span>View Developer Report</span>
                <ArrowRight size={16} />
              </button>
            )}
          </div>
        </div>

        {/* Standalone Desktop Browser HITL Notice */}
        {activeHitl && (
          <div className="rounded-xl border border-amber-300 bg-amber-50 px-5 py-3.5 text-sm text-amber-950 shadow-sm flex flex-wrap items-center justify-between gap-3">
            <div>
              <strong>
                {activeHitl.prompt_message || 'Credentials / verification required:'}
              </strong>{' '}
              {headedDesktopMode
                ? 'Complete login / email / phone / OTP directly inside the popped-up Chromium window or use the Live Chromium Viewer. Execution will continue automatically once verified.'
                : 'Enter your email, phone, OTP, or credentials inside the Live Chromium Viewer below. Execution will resume automatically once verified.'}
            </div>
            <button
              type="button"
              onClick={() => {
                wasAutoOpenedForHitlRef.current = false;
                setShowLiveViewer(true);
              }}
              className="px-3 py-1.5 rounded-lg border border-amber-400 bg-white text-xs font-semibold text-amber-900 hover:bg-amber-100"
            >
              Open Chromium Popup View
            </button>
          </div>
        )}

        {/* Progress Bar */}
        <div>
          <div className="flex h-3 w-full mb-2 border border-gray-300 bg-white rounded-sm overflow-hidden p-[2px]">
            <div
              className={`h-full rounded-sm transition-all duration-500 ${
                !isCompleted
                  ? 'bg-gray-900'
                  : stats.failed > 0
                    ? 'bg-red-600'
                    : stats.passed > 0
                      ? 'bg-emerald-600'
                      : 'bg-gray-400'
              }`}
              style={{ width: `${progressPercent}%` }}
            ></div>
          </div>
          <p className="text-gray-500 text-xs font-medium">
            {isRunning
              ? `${finishedCount} of ${stats.total} test cases complete — ${executionPhase}`
              : `Completed ${stats.total} test cases (${stats.passed} passed, ${stats.failed} failed, ${stats.blocked} blocked, ${stats.skipped} skipped)`}
          </p>
        </div>

        {/* Stats Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
          <div className="card p-5 flex flex-col items-center justify-center bg-white border border-gray-200 rounded-xl shadow-sm">
            <span className="text-3xl font-bold text-emerald-600 mb-1">{stats.passed}</span>
            <span className="text-gray-500 font-medium text-xs">Passed</span>
          </div>
          <div className="card p-5 flex flex-col items-center justify-center bg-white border border-gray-200 rounded-xl shadow-sm">
            <span className="text-3xl font-bold text-red-600 mb-1">{stats.failed}</span>
            <span className="text-gray-500 font-medium text-xs">Failed</span>
          </div>
          <div className="card p-5 flex flex-col items-center justify-center bg-white border border-gray-200 rounded-xl shadow-sm">
            <span className="text-3xl font-bold text-amber-600 mb-1">{stats.blocked}</span>
            <span className="text-gray-500 font-medium text-xs">Blocked</span>
          </div>
          <div className="card p-5 flex flex-col items-center justify-center bg-white border border-gray-200 rounded-xl shadow-sm">
            <span className="text-3xl font-bold text-slate-600 mb-1">{stats.skipped}</span>
            <span className="text-gray-500 font-medium text-xs">Skipped</span>
          </div>
          <div className="card p-5 flex flex-col items-center justify-center bg-white border border-gray-200 rounded-xl shadow-sm col-span-2 sm:col-span-1">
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
            <div className="flex flex-wrap items-center gap-1.5 bg-gray-100 p-1 rounded-lg border border-gray-200 text-xs">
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
              <button
                onClick={() => setStatusFilter('blocked')}
                className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                  statusFilter === 'blocked'
                    ? 'bg-amber-600 text-white shadow-sm'
                    : 'text-gray-600 hover:text-gray-900'
                }`}
              >
                Blocked ({stats.blocked})
              </button>
              <button
                onClick={() => setStatusFilter('skipped')}
                className={`px-3 py-1.5 rounded-md font-semibold transition-colors ${
                  statusFilter === 'skipped'
                    ? 'bg-slate-600 text-white shadow-sm'
                    : 'text-gray-600 hover:text-gray-900'
                }`}
              >
                Skipped ({stats.skipped})
              </button>
            </div>
          </div>

          {/* Test Cards */}
          <div className="space-y-4">
            {filteredTests.map((pwRes, idx) => {
              const isPassed = pwRes.status === 'passed';
              const isRunningTest = pwRes.status === 'running';
              const isBlockedTest = pwRes.status === 'blocked';
              const isSkippedTest = pwRes.status === 'skipped';
              const isStoppedTest = pwRes.status === 'cancelled' || isBlockedTest;

              return (
                <div
                  key={idx}
                  className={`bg-white border rounded-xl p-5 space-y-4 shadow-sm transition-all ${
                    isRunningTest
                      ? 'border-blue-300 bg-blue-50/10'
                      : isPassed
                        ? 'border-gray-200 hover:border-emerald-400'
                        : isBlockedTest
                          ? 'border-amber-300 bg-amber-50/20'
                          : isSkippedTest
                            ? 'border-slate-200 bg-slate-50/40'
                            : isStoppedTest
                              ? 'border-amber-200 bg-amber-50/10'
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
                              : isBlockedTest
                                ? 'bg-amber-100 border-amber-300 text-amber-900'
                                : isSkippedTest
                                  ? 'bg-slate-100 border-slate-300 text-slate-700'
                                  : isStoppedTest
                                    ? 'bg-amber-50 border-amber-200 text-amber-800'
                                    : 'bg-red-50 border-red-200 text-red-700'
                        }`}
                      >
                        {pwRes.status}
                      </span>
                    </div>
                  </div>

                  {/* Failure / Block / Skip Reason */}
                  {pwRes.error && (
                    <div
                      className={`border p-3 rounded-lg text-xs font-mono ${
                        isBlockedTest
                          ? 'bg-amber-50 border-amber-300 text-amber-900'
                          : isSkippedTest
                            ? 'bg-slate-50 border-slate-200 text-slate-700'
                            : isStoppedTest
                              ? 'bg-amber-50 border-amber-200 text-amber-800'
                              : 'bg-red-50 border-red-200 text-red-700'
                      }`}
                    >
                      <strong>
                        {isBlockedTest
                          ? 'Blocked (Site / Anti-Bot / Access Gate):'
                          : isSkippedTest
                            ? 'Skipped (Non-Executable / Manual):'
                            : isStoppedTest
                              ? 'Status Note:'
                              : 'Failure Reason:'}
                      </strong>{' '}
                      {pwRes.error}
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
                          const stepStopped = st.status === 'cancelled' || st.status === 'blocked';

                          return (
                            <div
                              key={stepIdx}
                              className={`p-2.5 rounded-lg border text-xs flex items-center justify-between ${
                                stepRunning
                                  ? 'bg-blue-50 border-blue-200 text-blue-800'
                                  : stepPassed
                                    ? 'bg-gray-50 border-gray-200 text-gray-800'
                                    : stepStopped
                                      ? 'bg-amber-50 border-amber-200 text-amber-800'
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
                                      : stepStopped
                                        ? 'text-amber-700 font-bold'
                                        : 'text-red-600 font-bold'
                                }
                              >
                                {stepRunning ? '...' : stepPassed ? '✓' : stepStopped ? '—' : '✕'}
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

        {(engines.k6 || engines.security) && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            {engines.k6 && (
              <div className="rounded-xl border border-gray-200 bg-white p-4 text-xs">
                <div className="font-semibold text-gray-900">k6 load test</div>
                <div className="mt-1 font-mono text-gray-700">
                  {engines.k6.engine_mode} · {engines.k6.status}
                </div>
                {engines.k6.error && (
                  <div className="mt-2 font-mono text-red-700">{engines.k6.error}</div>
                )}
              </div>
            )}
            {engines.security && (
              <div className="rounded-xl border border-gray-200 bg-white p-4 text-xs">
                <div className="font-semibold text-gray-900">Passive HTTP security audit</div>
                <div className="mt-1 font-mono text-gray-700">
                  {engines.security.engine_mode} · {engines.security.status}
                  {typeof engines.security.findings === 'number'
                    ? ` · ${engines.security.findings} findings`
                    : ''}
                </div>
                {engines.security.error && (
                  <div className="mt-2 font-mono text-red-700">{engines.security.error}</div>
                )}
              </div>
            )}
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

      {/* Inline Live Playwright Execution Viewer Modal */}
      {showLiveViewer && (
        <div
          className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => {
            wasAutoOpenedForHitlRef.current = false;
            setShowLiveViewer(false);
          }}
        >
          <div className="w-full max-w-7xl" onClick={(e) => e.stopPropagation()}>
            <LivePlaywrightViewer
              projectId={projectId}
              initialRunId={activeRunId}
              inline
              onClose={() => {
                wasAutoOpenedForHitlRef.current = false;
                setShowLiveViewer(false);
              }}
            />
          </div>
        </div>
      )}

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
