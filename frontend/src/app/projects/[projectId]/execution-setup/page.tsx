"use client";

import React, { useState, useEffect, ChangeEvent } from 'react';
import { useParams, useRouter } from 'next/navigation';
import {
  PlayCircle,
  Zap,
  Lock,
  FileText,
  Globe,
  Code,
  CheckCircle2,
  Loader2,
  ChevronDown,
  ChevronUp,
  Plus,
  Trash2,
  Info,
} from 'lucide-react';
import { ApiError, NetworkError, extractErrorMessage } from '../../../../api/client';
import {
  getExecutionConfig,
  isUuid,
  saveExecutionConfig,
  toOriginOrNull,
} from '../../../../api/services/executionService';

interface ParsedStep {
  action: string;
  input?: string | Record<string, unknown>;
}

interface ParsedExpected {
  type: string;
  selector?: string;
  value?: string;
}

interface ParsedTestCase {
  test_id: string;
  id?: string;
  name: string;
  url?: string;
  type?: string;
  steps: ParsedStep[];
  expected?: ParsedExpected[];
}

interface ApiTestConfig {
  test_id: string;
  name: string;
  method: 'GET' | 'POST' | 'PUT' | 'DELETE';
  url: string;
  expected_status: number;
}

function toParsedTestCase(raw: unknown, index: number, fallbackUrl: string): ParsedTestCase {
  const tc = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const testId =
    typeof tc.test_id === 'string' && tc.test_id
      ? tc.test_id
      : typeof tc.id === 'string' && tc.id
        ? tc.id
        : `TC_${index + 1}`;
  const name =
    typeof tc.name === 'string' && tc.name
      ? tc.name
      : typeof tc.title === 'string' && tc.title
        ? tc.title
        : `Test Case ${index + 1}`;
  return {
    test_id: testId,
    name,
    url: typeof tc.url === 'string' ? tc.url : fallbackUrl,
    type: typeof tc.type === 'string' ? tc.type : 'positive',
    steps: Array.isArray(tc.steps) ? (tc.steps as ParsedStep[]) : [],
    expected: Array.isArray(tc.expected) ? (tc.expected as ParsedExpected[]) : [],
  };
}

export default function ExecutionSetupPage() {
  const { projectId } = useParams() as { projectId: string };
  const router = useRouter();
  const [isSaving, setIsSaving] = useState(false);

  // Feeding & Document Parsing State
  const [targetUrlsInput, setTargetUrlsInput] = useState('');
  const [uploadedFile, setUploadedFile] = useState<{
    file: File;
    name: string;
    size: number;
    count?: number;
  } | null>(null);
  const [pastedText, setPastedText] = useState('');
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [backendNotice, setBackendNotice] = useState<string | null>(null);
  const [testCases, setTestCases] = useState<ParsedTestCase[]>([]);
  const [rawTestSuite, setRawTestSuite] = useState<Record<string, unknown> | null>(null);
  const [rawJsonText, setRawJsonText] = useState('');
  const [showJsonEditor, setShowJsonEditor] = useState(false);
  const [showTestCards, setShowTestCards] = useState(true);

  const [config, setConfig] = useState({
    appUrl: '',
    environment: '',
    username: '',
    password: '',
    loginUrl: '',

    // Functional tests
    functionalEnabled: true,
    browser: 'Chromium',
    liveBrowser: true,
    takeScreenshots: true,
    recordVideo: true,
    captureNetwork: true,

    // Stress / load testing
    loadEnabled: true,
    virtualUsers: '50',
    duration: '60s',
    rampUp: '10s',

    // REST API testing
    apiEnabled: true,

    // Security scan
    securityEnabled: true,
    securityScanMode: 'passive_http_audit',
    secHeaders: true,
    secAuthless: true,
    secInjection: true,
    secBaseline: true,
  });

  const [apiTests, setApiTests] = useState<ApiTestConfig[]>([]);

  useEffect(() => {
    let active = true;

    async function hydrateExecutionConfig() {
      let localHasAppUrl = false;
      let localHasEnvironment = false;

      if (typeof window !== 'undefined') {
        const storedRaw = localStorage.getItem(`execution_config_${projectId}`);
        if (storedRaw) {
          try {
            const parsed = JSON.parse(storedRaw) as Record<string, unknown>;
            if (typeof parsed.appUrl === 'string' && parsed.appUrl.trim()) {
              localHasAppUrl = true;
            }
            if (typeof parsed.environment === 'string' && parsed.environment.trim()) {
              localHasEnvironment = true;
            }
            if (active) {
              setConfig((prev) => ({
                ...prev,
                appUrl: typeof parsed.appUrl === 'string' ? parsed.appUrl : prev.appUrl,
                environment:
                  typeof parsed.environment === 'string' ? parsed.environment : prev.environment,
                username: typeof parsed.username === 'string' ? parsed.username : prev.username,
                password: typeof parsed.password === 'string' ? parsed.password : prev.password,
                loginUrl: typeof parsed.loginUrl === 'string' ? parsed.loginUrl : prev.loginUrl,
                functionalEnabled:
                  typeof parsed.functionalEnabled === 'boolean'
                    ? parsed.functionalEnabled
                    : prev.functionalEnabled,
                browser: typeof parsed.browser === 'string' ? parsed.browser : prev.browser,
                liveBrowser:
                  typeof parsed.liveBrowser === 'boolean' ? parsed.liveBrowser : prev.liveBrowser,
                takeScreenshots:
                  typeof parsed.takeScreenshots === 'boolean'
                    ? parsed.takeScreenshots
                    : prev.takeScreenshots,
                recordVideo:
                  typeof parsed.recordVideo === 'boolean' ? parsed.recordVideo : prev.recordVideo,
                captureNetwork:
                  typeof parsed.captureNetwork === 'boolean'
                    ? parsed.captureNetwork
                    : prev.captureNetwork,
                loadEnabled:
                  typeof parsed.loadEnabled === 'boolean' ? parsed.loadEnabled : prev.loadEnabled,
                virtualUsers:
                  typeof parsed.virtualUsers === 'string' ? parsed.virtualUsers : prev.virtualUsers,
                duration: typeof parsed.duration === 'string' ? parsed.duration : prev.duration,
                rampUp: typeof parsed.rampUp === 'string' ? parsed.rampUp : prev.rampUp,
                apiEnabled:
                  typeof parsed.apiEnabled === 'boolean' ? parsed.apiEnabled : prev.apiEnabled,
                securityEnabled:
                  typeof parsed.securityEnabled === 'boolean'
                    ? parsed.securityEnabled
                    : prev.securityEnabled,
                securityScanMode:
                  typeof parsed.securityScanMode === 'string' && parsed.securityScanMode.trim()
                    ? parsed.securityScanMode.trim()
                    : prev.securityScanMode,
                secHeaders:
                  typeof parsed.secHeaders === 'boolean' ? parsed.secHeaders : prev.secHeaders,
                secAuthless:
                  typeof parsed.secAuthless === 'boolean' ? parsed.secAuthless : prev.secAuthless,
                secInjection:
                  typeof parsed.secInjection === 'boolean'
                    ? parsed.secInjection
                    : prev.secInjection,
                secBaseline:
                  typeof parsed.secBaseline === 'boolean' ? parsed.secBaseline : prev.secBaseline,
              }));

              if (typeof parsed.targetUrls === 'string' && parsed.targetUrls.trim()) {
                setTargetUrlsInput(parsed.targetUrls);
              } else if (typeof parsed.appUrl === 'string' && parsed.appUrl.trim()) {
                setTargetUrlsInput(parsed.appUrl);
              }

              if (Array.isArray(parsed.testCases) && parsed.testCases.length > 0) {
                const restoredCases = parsed.testCases as ParsedTestCase[];
                setTestCases(restoredCases);
                setRawJsonText(JSON.stringify(restoredCases, null, 2));
              }
              if (parsed.rawTestSuite && typeof parsed.rawTestSuite === 'object') {
                setRawTestSuite(parsed.rawTestSuite as Record<string, unknown>);
              }

              const storedApiTests = Array.isArray(parsed.apiTests)
                ? parsed.apiTests
                : Array.isArray(parsed.api_tests)
                  ? parsed.api_tests
                  : null;
              if (storedApiTests && storedApiTests.length > 0) {
                setApiTests(storedApiTests as ApiTestConfig[]);
              }
            }
          } catch {
            // Ignore malformed local config
          }
        }
      }

      if (!isUuid(projectId)) {
        if (active) {
          setBackendNotice(
            'Project ID is not a UUID, so backend config persistence (/api/v1/projects/{id}/execution/config) is bypassed; configuration is stored in browser storage for this execution session.',
          );
        }
        return;
      }

      try {
        const remote = await getExecutionConfig(projectId);
        if (!active) return;

        if (!remote) {
          setBackendNotice(
            'Project was not found on the /api/v1 backend; runner settings will use browser storage for the execution runner.',
          );
          return;
        }

        const remoteBaseUrl =
          remote.settings?.base_url_override ?? remote.resolved.base_url_override ?? '';
        const remoteEnv =
          remote.settings?.environment_label ?? remote.resolved.environment_label ?? '';

        setConfig((prev) => ({
          ...prev,
          appUrl: !localHasAppUrl && remoteBaseUrl ? remoteBaseUrl : prev.appUrl,
          environment: !localHasEnvironment && remoteEnv ? remoteEnv : prev.environment,
        }));

        if (!localHasAppUrl && remoteBaseUrl) {
          setTargetUrlsInput((prev) => prev || remoteBaseUrl);
        }
        setBackendNotice(null);
      } catch (err: unknown) {
        if (!active) return;
        if (err instanceof NetworkError || (err instanceof ApiError && err.status === 503)) {
          setBackendNotice(
            `Backend config API unavailable (${extractErrorMessage(err)}). Target origin/environment changes will remain in browser storage for the execution runner.`,
          );
        } else {
          setBackendNotice(extractErrorMessage(err));
        }
      }
    }

    hydrateExecutionConfig();
    return () => {
      active = false;
    };
  }, [projectId]);

  const handleAddApiEndpoint = () => {
    setApiTests((prev) => [
      ...prev,
      {
        test_id: `API_0${prev.length + 1}`,
        name: `Service Endpoint ${prev.length + 1}`,
        method: 'GET',
        url: '',
        expected_status: 200,
      },
    ]);
  };

  const handleRemoveApiEndpoint = (idx: number) => {
    setApiTests((prev) => prev.filter((_, i) => i !== idx));
  };

  const handleUpdateApiEndpoint = <K extends keyof ApiTestConfig>(
    idx: number,
    field: K,
    val: ApiTestConfig[K],
  ) => {
    setApiTests((prev) => {
      const copy = [...prev];
      copy[idx] = { ...copy[idx], [field]: val };
      return copy;
    });
  };

  // Helper to extract clean HTTP(S) URLs without trailing Markdown/bracket punctuation
  const extractUrlsFromText = (text: string): string[] => {
    const urlRegex = /(https?:\/\/[^\s,;'"<>)\]]+)/g;
    const matches = (text.match(urlRegex) || []).map((u) => u.replace(/[.,;)>\]"']+$/, ''));
    return Array.from(new Set(matches.filter(Boolean)));
  };

  // Process Document or Pasted Text directly into Real Test Cases
  const processInputToTestCases = (sourceText: string) => {
    setIsAnalyzing(true);
    setErrorMsg(null);

    setTimeout(() => {
      try {
        const trimmed = sourceText.trim();
        const targetSiteMatch =
          sourceText.match(/Target site:\s*(https?:\/\/[^\s"'<>]+)/i) ||
          sourceText.match(/(https?:\/\/[^\s"'<>]+)/i);
        const derivedBaseUrl = targetSiteMatch
          ? targetSiteMatch[1].replace(/["',;)\]]+$/, '')
          : config.appUrl.trim();

        if (derivedBaseUrl && !config.appUrl.trim()) {
          setConfig((prev) => ({ ...prev, appUrl: derivedBaseUrl }));
          setTargetUrlsInput(derivedBaseUrl);
        }

        // 1. Check if raw JSON (Contract v2, legacy array, or Brain Phase 1 TestSuite envelope)
        if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
          try {
            const parsed: unknown = JSON.parse(trimmed);
            const parsedObj =
              parsed && typeof parsed === 'object' && !Array.isArray(parsed)
                ? (parsed as Record<string, unknown>)
                : null;
            const nestedSuite =
              parsedObj && parsedObj.test_suite && typeof parsedObj.test_suite === 'object'
                ? (parsedObj.test_suite as Record<string, unknown>)
                : null;
            const isBrainSuite = Boolean(
              (nestedSuite && Array.isArray(nestedSuite.qa)) ||
                (parsedObj && Array.isArray(parsedObj.qa)),
            );

            if (isBrainSuite && parsedObj) {
              setRawTestSuite(parsedObj);
              const exportedUrl =
                (typeof parsedObj.base_url === 'string' && parsedObj.base_url.trim()) ||
                (typeof parsedObj.website_url === 'string' && parsedObj.website_url.trim()) ||
                (typeof parsedObj.target_url === 'string' && parsedObj.target_url.trim()) ||
                (typeof parsedObj.app_url === 'string' && parsedObj.app_url.trim()) ||
                (nestedSuite && typeof nestedSuite.base_url === 'string' && nestedSuite.base_url.trim()) ||
                derivedBaseUrl;
              if (exportedUrl && !config.appUrl.trim()) {
                setConfig((prev) => ({ ...prev, appUrl: exportedUrl }));
                setTargetUrlsInput(exportedUrl);
              }
              const qaArray = (
                nestedSuite && Array.isArray(nestedSuite.qa)
                  ? nestedSuite.qa
                  : Array.isArray(parsedObj.qa)
                    ? parsedObj.qa
                    : []
              ) as unknown[];

              void fetch('/parse-text', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                  text: trimmed,
                  target_url: exportedUrl || config.appUrl.trim(),
                  filename: 'brain_suite.json',
                  auto_crawl: false,
                }),
                signal: AbortSignal.timeout(6000),
              })
                .then(async (res) => {
                  if (res.ok) {
                    const data = (await res.json()) as { test_cases?: ParsedTestCase[] };
                    if (Array.isArray(data.test_cases) && data.test_cases.length > 0) {
                      setTestCases(data.test_cases);
                      setRawJsonText(JSON.stringify(data.test_cases, null, 2));
                      setIsAnalyzing(false);
                      return;
                    }
                  }
                  const fallback = qaArray.map((tc, i) => toParsedTestCase(tc, i, exportedUrl));
                  setTestCases(fallback);
                  setRawJsonText(JSON.stringify(fallback, null, 2));
                  setIsAnalyzing(false);
                })
                .catch(() => {
                  const fallback = qaArray.map((tc, i) => toParsedTestCase(tc, i, exportedUrl));
                  setTestCases(fallback);
                  setRawJsonText(JSON.stringify(fallback, null, 2));
                  setIsAnalyzing(false);
                });
              return;
            }

            setRawTestSuite(null);
            const rawList = Array.isArray(parsed)
              ? parsed
              : parsedObj && Array.isArray(parsedObj.tests)
                ? (parsedObj.tests as unknown[])
                : parsedObj && Array.isArray(parsedObj.ui_tests)
                  ? (parsedObj.ui_tests as unknown[])
                  : [parsed];
            if (rawList.length > 0) {
              const sanitized = rawList.map((tc, i) => toParsedTestCase(tc, i, derivedBaseUrl));
              setTestCases(sanitized);
              setRawJsonText(JSON.stringify(sanitized, null, 2));
              setIsAnalyzing(false);
              return;
            }
          } catch {
            // Not valid JSON, continue with structured text
          }
        }
        setRawTestSuite(null);

        // 2. Parse structured TCxx rows or scenario lists
        const lines = sourceText.split(/\r?\n/);
        const extractedCases: ParsedTestCase[] = [];

        lines.forEach((line) => {
          const tcMatch = line.match(/(TC\d+)\s*(?::|-)?\s*(.+)/i);
          if (tcMatch) {
            const tcId = tcMatch[1].toUpperCase();
            const rest = tcMatch[2].trim();
            const lowerRest = rest.toLowerCase();
            const lineUrlMatch = rest.match(/(https?:\/\/[^\s,;'"<>)\]]+)/i);
            const testUrl = lineUrlMatch
              ? lineUrlMatch[1].replace(/[.,;)>\]"']+$/, '')
              : derivedBaseUrl;

            const steps: ParsedStep[] = [];
            if (testUrl) {
              steps.push({ action: 'navigate', input: testUrl });
            }

            if (lowerRest.includes('login') || lowerRest.includes('auth')) {
              if (config.username.trim()) {
                steps.push({
                  action: 'fill',
                  input: {
                    selector: "input[type='email'], input[name*='user']",
                    value: config.username.trim(),
                  },
                });
              }
              if (config.password) {
                steps.push({
                  action: 'fill',
                  input: {
                    selector: "input[type='password'], input[name*='pass']",
                    value: config.password,
                  },
                });
              }
              steps.push({
                action: 'click',
                input: { selector: "button[type='submit'], button:has-text('Login')" },
              });
            } else {
              steps.push({
                action: 'wait',
                input: { selector: "main, [role='main'], header, nav, #root, #__next" },
              });
              steps.push({
                action: 'assert',
                input: { selector: "main, [role='main'], header, nav, #root, #__next" },
              });
            }

            extractedCases.push({
              test_id: tcId,
              name: `${tcId}: ${rest.split('\t')[0].slice(0, 60)}`,
              type:
                lowerRest.includes('error') || lowerRest.includes('invalid')
                  ? 'negative'
                  : 'positive',
              url: testUrl,
              steps,
              expected: [
                {
                  type: 'element_visible',
                  selector: "main, [role='main'], header, nav, #root, #__next",
                },
              ],
            });
          }
        });

        if (extractedCases.length > 0) {
          setTestCases(extractedCases);
          setRawJsonText(JSON.stringify(extractedCases, null, 2));
          setIsAnalyzing(false);
          return;
        }

        // 3. Extract embedded URLs if no TC table found
        const foundUrls = extractUrlsFromText(sourceText);
        const activeUrls =
          foundUrls.length > 0 ? foundUrls : derivedBaseUrl ? [derivedBaseUrl] : [];

        const generated: ParsedTestCase[] = activeUrls.map((url, idx) => ({
          test_id: `T_URL_${idx + 1}`,
          name: `Page Verification: ${url}`,
          type: 'positive',
          url,
          steps: [
            { action: 'navigate', input: url },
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
        }));

        setTestCases(generated);
        setRawJsonText(JSON.stringify(generated, null, 2));
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : String(err);
        setErrorMsg(`Parsing error: ${message}`);
      } finally {
        setIsAnalyzing(false);
      }
    }, 200);
  };

  // Handle File Upload
  const handleFileUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setUploadedFile({
      file,
      name: file.name,
      size: file.size,
    });

    setIsAnalyzing(true);
    setErrorMsg(null);

    try {
      let rawEnvelope: Record<string, unknown> | null = null;
      if (file.name.toLowerCase().endsWith('.json')) {
        try {
          const parsedJson: unknown = JSON.parse(await file.text());
          if (parsedJson && typeof parsedJson === 'object' && !Array.isArray(parsedJson)) {
            const obj = parsedJson as Record<string, unknown>;
            if (
              (obj.test_suite && typeof obj.test_suite === 'object') ||
              Array.isArray(obj.qa)
            ) {
              rawEnvelope = obj;
              setRawTestSuite(obj);
              const fileBaseUrl =
                (typeof obj.base_url === 'string' && obj.base_url.trim()) ||
                (typeof obj.website_url === 'string' && obj.website_url.trim()) ||
                (typeof obj.target_url === 'string' && obj.target_url.trim()) ||
                (typeof obj.app_url === 'string' && obj.app_url.trim()) ||
                '';
              if (fileBaseUrl && !config.appUrl.trim()) {
                setConfig((prev) => ({ ...prev, appUrl: fileBaseUrl }));
                setTargetUrlsInput(fileBaseUrl);
              }
            } else {
              setRawTestSuite(null);
            }
          } else {
            setRawTestSuite(null);
          }
        } catch {
          setRawTestSuite(null);
        }
      } else {
        setRawTestSuite(null);
      }

      const formData = new FormData();
      formData.append('file', file);
      const effectiveTargetUrl =
        config.appUrl.trim() ||
        (rawEnvelope && typeof rawEnvelope.base_url === 'string' ? rawEnvelope.base_url.trim() : '');
      if (effectiveTargetUrl) {
        formData.append('target_url', effectiveTargetUrl);
      }

      // Proxy through Next.js rewrite `/parse-document` to the execution backend
      const res = await fetch('/parse-document', {
        method: 'POST',
        body: formData,
        signal: AbortSignal.timeout(6000),
      }).catch(() => null);

      if (res && res.ok) {
        const data = await res.json();
        if (data.target_url && !config.appUrl.trim()) {
          setConfig((prev) => ({ ...prev, appUrl: data.target_url }));
          setTargetUrlsInput(data.target_url);
        }
        if (data.test_cases && data.test_cases.length > 0) {
          setTestCases(data.test_cases);
          setRawJsonText(JSON.stringify(data.test_cases, null, 2));
          setUploadedFile({
            file,
            name: file.name,
            size: file.size,
            count: data.test_cases.length,
          });
          setIsAnalyzing(false);
          return;
        }
      }

      // Fallback: Read client-side
      const text = await file.text().catch(() => '');
      if (text) {
        processInputToTestCases(text);
      } else {
        setErrorMsg('Document loaded. You can parse or enter custom test scenarios below.');
      }
    } catch {
      try {
        const text = await file.text();
        processInputToTestCases(text);
      } catch {
        setErrorMsg(`Uploaded: ${file.name}. Ready for execution.`);
      }
    } finally {
      setIsAnalyzing(false);
    }
  };

  // Crawl and Extract Handler
  const handleCrawlAndExtract = async () => {
    setIsAnalyzing(true);
    setErrorMsg(null);

    const inputUrls: string[] = targetUrlsInput
      .split(/[\n,]+/)
      .map((u) => u.trim())
      .filter((u) => u.length > 0);

    if (inputUrls.length > 0 && inputUrls[0] !== config.appUrl) {
      setConfig((prev) => ({ ...prev, appUrl: inputUrls[0] }));
    }

    if (pastedText.trim()) {
      processInputToTestCases(pastedText.trim());
      return;
    }

    if (inputUrls.length > 0) {
      setRawTestSuite(null);
      const multiPageTests: ParsedTestCase[] = inputUrls.map((url: string, idx: number) => {
        let path = '/';
        try {
          path = new URL(url).pathname || '/';
        } catch {
          path = url;
        }
        return {
          test_id: `T_PAGE_${idx + 1}`,
          name: `Open ${url}`,
          type: 'positive',
          url,
          steps: [
            { action: 'navigate', input: url },
            { action: 'wait', input: { selector: 'body' } },
          ],
          expected: [
            { type: 'element_visible', selector: 'body' },
            { type: 'url_contains', value: path },
          ],
        };
      });

      setTestCases(multiPageTests);
      setRawJsonText(JSON.stringify(multiPageTests, null, 2));
      setIsAnalyzing(false);
    } else {
      setIsAnalyzing(false);
    }
  };

  const handleRunAll = async () => {
    setIsSaving(true);
    setErrorMsg(null);
    try {
      const resolvedApiTests = config.apiEnabled
        ? apiTests
            .map((a) => ({
              ...a,
              url: (a.url || '').trim(),
            }))
            .filter((a) => a.url.length > 0)
        : [];
      const runIdempotencyKey =
        typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
          ? `ui_${crypto.randomUUID()}`
          : `ui_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
      const lineagePayload: Record<string, unknown> = {};
      if (typeof window !== 'undefined') {
        try {
          const rawLineage = localStorage.getItem(`feedback_lineage_${projectId}`);
          if (rawLineage) {
            const parsedLineage = JSON.parse(rawLineage) as Record<string, unknown>;
            if (typeof parsedLineage.parentRunId === 'string') {
              lineagePayload.parentRunId = parsedLineage.parentRunId;
            }
            if (typeof parsedLineage.baselineRunId === 'string') {
              lineagePayload.baselineRunId = parsedLineage.baselineRunId;
            }
            if (typeof parsedLineage.iterationNo === 'number') {
              lineagePayload.iterationNo = parsedLineage.iterationNo;
            }
            if (typeof parsedLineage.selectionMode === 'string') {
              lineagePayload.selectionMode = parsedLineage.selectionMode;
            }
          }
        } catch {
          // Ignore malformed lineage cache.
        }
      }
      const activePayload = {
        ...config,
        ...lineagePayload,
        testCases,
        rawTestSuite,
        targetUrls: targetUrlsInput,
        api_tests: resolvedApiTests,
        apiTests: resolvedApiTests,
        runIdempotencyKey,
      };
      if (typeof window !== 'undefined') {
        localStorage.setItem(`execution_config_${projectId}`, JSON.stringify(activePayload));
        localStorage.setItem('active_execution_config', JSON.stringify(activePayload));
      }

      if (isUuid(projectId)) {
        try {
          await saveExecutionConfig(projectId, {
            base_url_override: toOriginOrNull(config.appUrl),
            environment_label: config.environment.trim() || null,
          });
        } catch (err: unknown) {
          if (err instanceof ApiError && err.status === 422) {
            setErrorMsg(extractErrorMessage(err));
            setIsSaving(false);
            return;
          }
          if (
            err instanceof NetworkError ||
            (err instanceof ApiError && (err.status === 404 || err.status === 503))
          ) {
            console.warn('Backend execution config persistence skipped:', err);
          } else {
            throw err;
          }
        }
      }

      router.push(`/projects/${projectId}/execution`);
    } catch (error: unknown) {
      console.error('Failed to save execution config:', error);
      setErrorMsg(extractErrorMessage(error));
      setIsSaving(false);
    }
  };

  return (
    <div className="flex flex-col font-sans text-gray-900 h-full">
      <div className="p-8 max-w-[1200px] w-full mx-auto flex-1 overflow-y-auto">
        <h1 className="text-2xl font-bold text-gray-900 mb-1">Execution setup</h1>
        <p className="text-gray-500 mb-6">
          Configure how the approved tests will run against your live application
        </p>

        {backendNotice && (
          <div className="mb-6 flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-800">
            <Info size={15} className="mt-0.5 shrink-0 text-amber-600" />
            <span>{backendNotice}</span>
          </div>
        )}

        {/* Step 1: Input Feeding & Test Specification */}
        <section className="mb-10 bg-white text-gray-900 rounded-xl p-6 shadow-sm border border-gray-200">
          <div className="flex items-center justify-between border-b border-gray-200 pb-4 mb-6">
            <h2 className="text-base font-bold text-gray-900 flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full bg-blue-600"></span>
              Step 1: Provide Target URL(s) or Documents
            </h2>
            <span className="text-xs text-gray-500 font-mono">
              Supports Single &amp; Multiple Pages
            </span>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
            {/* Target Application URL(s) */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-xs font-semibold text-gray-700">
                <Globe size={14} className="text-blue-600" />
                Target Application URL(s)
              </label>
              <textarea
                rows={3}
                value={targetUrlsInput}
                onChange={(e) => {
                  setTargetUrlsInput(e.target.value);
                  const firstUrl = e.target.value.split(/[\n,]+/)[0]?.trim();
                  if (firstUrl) {
                    setConfig((prev) => ({ ...prev, appUrl: firstUrl }));
                  }
                }}
                placeholder="Enter live target website URL(s), separated by newlines or commas"
                className="w-full bg-white border border-gray-300 rounded-lg px-3 py-2 text-gray-900 font-mono text-xs focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500 transition-colors"
              />
              <p className="text-[11px] text-gray-500">
                Enter single or multiple URLs (separated by newlines or commas).
              </p>
            </div>

            {/* Document Upload */}
            <div className="space-y-2">
              <label className="flex items-center gap-2 text-xs font-semibold text-gray-700">
                <FileText size={14} className="text-blue-600" />
                Upload Requirements Document / Test Suite (.pdf, .txt, .json, .md, .docx)
              </label>
              <div className="border-2 border-dashed border-gray-300 hover:border-blue-500 bg-gray-50/50 rounded-xl p-4 text-center transition-colors">
                <input
                  type="file"
                  accept=".pdf,.txt,.json,.md,.doc,.docx"
                  onChange={handleFileUpload}
                  className="hidden"
                  id="doc-upload"
                />
                <label
                  htmlFor="doc-upload"
                  className="cursor-pointer flex flex-col items-center justify-center gap-1.5 py-1"
                >
                  <span className="text-2xl">📁</span>
                  <span className="text-gray-700 font-medium text-xs">
                    {uploadedFile ? (
                      <span className="text-blue-600 font-bold">
                        📄 {uploadedFile.name}{' '}
                        {uploadedFile.count !== undefined
                          ? `(${uploadedFile.count} Tests Extracted)`
                          : ''}
                      </span>
                    ) : (
                      'Click to select or drag & drop document'
                    )}
                  </span>
                  <span className="text-[11px] text-gray-500">
                    {uploadedFile?.count
                      ? `Successfully extracted & loaded ${uploadedFile.count} tests`
                      : 'Extracts test cases & URLs directly from file'}
                  </span>
                </label>
              </div>
            </div>
          </div>

          {/* Pasted Text */}
          <div className="space-y-2 mb-6">
            <label className="flex items-center gap-2 text-xs font-semibold text-gray-700">
              <Code size={14} className="text-blue-600" />
              Or Paste Test Case Scenarios / Requirements Text
            </label>
            <textarea
              rows={3}
              value={pastedText}
              onChange={(e) => {
                setPastedText(e.target.value);
                processInputToTestCases(e.target.value);
              }}
              placeholder="Paste exported test suite JSON or test scenario specifications"
              className="w-full bg-white border border-gray-300 rounded-lg p-3 text-gray-900 font-mono text-xs focus:outline-none focus:ring-1 focus:ring-blue-500 focus:border-blue-500 transition-colors"
            />
          </div>

          {/* Action Button: Parse Inputs & Discover Multi-Page Tests */}
          <button
            onClick={handleCrawlAndExtract}
            disabled={isAnalyzing || (!targetUrlsInput.trim() && !pastedText.trim() && !uploadedFile)}
            className="w-full btn btn-secondary hover:bg-gray-100 disabled:opacity-50 text-gray-900 font-semibold py-2.5 px-4 rounded-lg border border-gray-300 text-xs flex items-center justify-center gap-2 shadow-sm"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="w-4 h-4 animate-spin text-blue-600" />
                <span>Parsing Input &amp; Discovering Multi-Page Tests...</span>
              </>
            ) : (
              <>
                <span>Parse Inputs &amp; Discover Multi-Page Tests</span>
              </>
            )}
          </button>

          {/* Loaded Test Cases Feedback */}
          {testCases.length > 0 && (
            <div className="mt-6 pt-5 border-t border-gray-200">
              <div className="flex items-center justify-between mb-3">
                <div className="flex items-center gap-2">
                  <CheckCircle2 size={16} className="text-emerald-600" />
                  <span className="text-xs font-bold text-gray-900">
                    Loaded {testCases.length} Test Cases Ready for Execution
                  </span>
                </div>
                <div className="flex items-center gap-2">
                  <button
                    onClick={() => setShowJsonEditor(!showJsonEditor)}
                    className="text-[11px] font-semibold px-2.5 py-1 rounded-lg border border-gray-300 bg-white text-gray-700 hover:bg-gray-50"
                  >
                    {showJsonEditor ? 'Visual Cards' : 'Edit Raw JSON'}
                  </button>
                  <button
                    onClick={() => setShowTestCards(!showTestCards)}
                    className="text-gray-500 hover:text-gray-900"
                  >
                    {showTestCards ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                  </button>
                </div>
              </div>

              {showTestCards &&
                (showJsonEditor ? (
                  <textarea
                    rows={8}
                    value={rawJsonText}
                    onChange={(e) => {
                      setRawJsonText(e.target.value);
                      try {
                        const parsed = JSON.parse(e.target.value);
                        if (Array.isArray(parsed)) {
                          setTestCases(parsed);
                          setRawTestSuite(null);
                        }
                      } catch {}
                    }}
                    className="w-full bg-gray-50 border border-gray-300 rounded-lg p-3 text-emerald-700 font-mono text-xs focus:outline-none"
                  />
                ) : (
                  <div className="max-h-48 overflow-y-auto space-y-2 pr-1">
                    {testCases.slice(0, 10).map((tc, idx) => (
                      <div
                        key={idx}
                        className="bg-gray-50 border border-gray-200 p-2.5 rounded-lg flex items-center justify-between text-xs"
                      >
                        <div className="flex items-center gap-2 truncate">
                          <span className="font-mono text-blue-700 font-bold bg-blue-50 border border-blue-200 px-1.5 py-0.5 rounded text-[11px]">
                            {tc.test_id}
                          </span>
                          <span className="text-gray-800 truncate">{tc.name}</span>
                        </div>
                        <span className="text-[10px] uppercase font-mono px-2 py-0.5 rounded bg-gray-200 text-gray-700 font-medium">
                          {tc.type || 'E2E'}
                        </span>
                      </div>
                    ))}
                    {testCases.length > 10 && (
                      <div className="text-center text-[11px] text-gray-500 py-1">
                        + {testCases.length - 10} more test cases loaded
                      </div>
                    )}
                  </div>
                ))}
            </div>
          )}

          {errorMsg && (
            <div className="mt-4 p-3 bg-red-50 border border-red-200 rounded-lg text-red-700 text-xs">
              {errorMsg}
            </div>
          )}
        </section>

        {/* What to run */}
        <section className="mb-10">
          <h2 className="text-lg font-bold text-gray-900 mb-6">What to run</h2>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
            {/* Functional tests */}
            <div className="card flex flex-col h-full bg-white border border-gray-200 rounded-xl shadow-sm">
              <div className="card-body flex flex-col h-full p-5">
                <div className="flex items-center gap-2 mb-2">
                  <PlayCircle className="text-blue-500" size={18} />
                  <h3 className="text-base font-bold text-gray-900">Functional tests</h3>
                </div>
                <p className="text-xs text-gray-500 mb-6 h-8">
                  Playwright runs approved scenarios against the live browser UI
                </p>

                <div className="space-y-3 mt-auto">
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.functionalEnabled}
                      onChange={(e) =>
                        setConfig({ ...config, functionalEnabled: e.target.checked })
                      }
                      className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                    />
                    <span className="text-sm font-medium text-gray-900">Enabled</span>
                  </label>

                  <div className="flex items-center gap-2 text-xs text-gray-700 pl-6 mt-1 mb-2">
                    <span>Browser:</span>
                    <select
                      value={config.browser}
                      onChange={(e) => setConfig({ ...config, browser: e.target.value })}
                      className="border border-gray-300 rounded px-2 py-1 text-xs bg-white"
                    >
                      <option value="Chromium">Chromium</option>
                      <option value="Firefox">Firefox</option>
                      <option value="WebKit">WebKit</option>
                    </select>
                  </div>

                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.takeScreenshots}
                      onChange={(e) =>
                        setConfig({ ...config, takeScreenshots: e.target.checked })
                      }
                      className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                    />
                    <span className="text-xs text-gray-700">Take screenshots</span>
                  </label>
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.recordVideo}
                      onChange={(e) => setConfig({ ...config, recordVideo: e.target.checked })}
                      className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                    />
                    <span className="text-xs text-gray-700">Record video on failure</span>
                  </label>
                  <label className="flex items-center gap-2 cursor-pointer pt-1">
                    <input
                      type="checkbox"
                      checked={config.liveBrowser}
                      onChange={(e) => setConfig({ ...config, liveBrowser: e.target.checked })}
                      className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                    />
                    <span className="text-xs font-medium text-blue-700">
                      Show live browser window (headed)
                    </span>
                  </label>
                </div>
              </div>
            </div>

            {/* REST API testing */}
            <div className="card flex flex-col h-full bg-white border border-gray-200 rounded-xl shadow-sm">
              <div className="card-body flex flex-col h-full p-5">
                <div className="flex items-center gap-2 mb-2">
                  <Globe className="text-cyan-500" size={18} />
                  <h3 className="text-base font-bold text-gray-900">REST API testing</h3>
                </div>
                <p className="text-xs text-gray-500 mb-6 h-8">
                  Direct HTTP client verifies status codes, response time &amp; schemas
                </p>

                <div className="space-y-3 mt-auto">
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.apiEnabled}
                      onChange={(e) => setConfig({ ...config, apiEnabled: e.target.checked })}
                      className="rounded border-gray-300 text-cyan-600 focus:ring-cyan-500"
                    />
                    <span className="text-sm font-medium text-gray-900">Enabled</span>
                  </label>

                  <div className="text-xs text-gray-600 pl-6 space-y-1">
                    <div>• Status code assertion (200 OK)</div>
                    <div>• Latency check (&lt; 6000ms)</div>
                    <div>• Response body inspection</div>
                  </div>
                </div>
              </div>
            </div>

            {/* Stress / load testing */}
            <div className="card flex flex-col h-full bg-white border border-gray-200 rounded-xl shadow-sm">
              <div className="card-body flex flex-col h-full p-5">
                <div className="flex items-center gap-2 mb-2">
                  <Zap className="text-orange-500" size={18} />
                  <h3 className="text-base font-bold text-gray-900">Stress / load testing</h3>
                </div>
                <p className="text-xs text-gray-500 mb-6 h-8">
                  k6 sends traffic to endpoints under simulated concurrency
                </p>

                <div className="space-y-3 mt-auto">
                  <label className="flex items-center gap-2 cursor-pointer mb-2">
                    <input
                      type="checkbox"
                      checked={config.loadEnabled}
                      onChange={(e) => setConfig({ ...config, loadEnabled: e.target.checked })}
                      className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                    />
                    <span className="text-sm font-medium text-gray-900">Enabled</span>
                  </label>

                  <div className="flex items-center gap-2 text-xs text-gray-700 pl-6">
                    <span className="w-20">Virtual users:</span>
                    <input
                      type="number"
                      value={config.virtualUsers}
                      onChange={(e) => setConfig({ ...config, virtualUsers: e.target.value })}
                      className="input w-16 !p-1 !px-2 text-xs"
                    />
                  </div>
                  <div className="flex items-center gap-2 text-xs text-gray-700 pl-6">
                    <span className="w-20">Duration:</span>
                    <input
                      type="text"
                      value={config.duration}
                      onChange={(e) => setConfig({ ...config, duration: e.target.value })}
                      className="input w-16 !p-1 !px-2 text-xs"
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* Security scan */}
            <div className="card flex flex-col h-full bg-white border border-gray-200 rounded-xl shadow-sm">
              <div className="card-body flex flex-col h-full p-5">
                <div className="flex items-center gap-2 mb-2">
                  <Lock className="text-amber-500" size={18} />
                  <h3 className="text-base font-bold text-gray-900">Security scan</h3>
                </div>
                <p className="text-xs text-gray-500 mb-6 h-8">
                  OWASP ZAP baseline scanner audits security headers &amp; CORS
                </p>

                <div className="space-y-3 mt-auto">
                  <label className="flex items-center gap-2 cursor-pointer mb-2">
                    <input
                      type="checkbox"
                      checked={config.securityEnabled}
                      onChange={(e) =>
                        setConfig({ ...config, securityEnabled: e.target.checked })
                      }
                      className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                    />
                    <span className="text-sm font-medium text-gray-900">Enabled</span>
                  </label>

                  <div className="flex items-center gap-2 text-xs text-gray-700 pl-6 mb-1">
                    <span>Mode:</span>
                    <select
                      value={config.securityScanMode}
                      onChange={(e) => setConfig({ ...config, securityScanMode: e.target.value })}
                      className="border border-gray-300 rounded px-2 py-1 text-xs bg-white"
                    >
                      <option value="passive_http_audit">Passive HTTP Audit</option>
                      <option value="zap_baseline">OWASP ZAP Daemon</option>
                    </select>
                  </div>

                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.secHeaders}
                      onChange={(e) => setConfig({ ...config, secHeaders: e.target.checked })}
                      className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                    />
                    <span className="text-xs text-gray-700">Missing headers</span>
                  </label>
                  <label className="flex items-center gap-2 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={config.secAuthless}
                      onChange={(e) => setConfig({ ...config, secAuthless: e.target.checked })}
                      className="rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                    />
                    <span className="text-xs text-gray-700">Auth-less endpoints</span>
                  </label>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* REST API Endpoints Specification & Verification */}
        {config.apiEnabled && (
          <section className="mb-10 bg-white text-gray-900 rounded-xl p-6 shadow-sm border border-gray-200">
            <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4 border-b border-gray-200 pb-4 mb-6">
              <div>
                <h2 className="text-base font-bold text-gray-900 flex items-center gap-2">
                  <Globe className="text-blue-600" size={18} />
                  <span>REST API Test Endpoints ({apiTests.length})</span>
                </h2>
                <p className="text-xs text-gray-500 mt-1">
                  Endpoints verified for HTTP status codes, latency thresholds, and payload headers
                </p>
              </div>
              <button
                type="button"
                onClick={handleAddApiEndpoint}
                className="btn btn-secondary border border-gray-300 text-gray-800 text-xs flex items-center gap-1.5 px-3 py-1.5 rounded-lg shrink-0 hover:bg-gray-50"
              >
                <Plus size={14} /> Add API Endpoint
              </button>
            </div>

            <div className="space-y-3">
              {apiTests.map((apiItem, idx) => (
                <div
                  key={idx}
                  className="bg-gray-50 border border-gray-200 rounded-lg p-3.5 flex flex-col md:flex-row items-start md:items-center gap-3"
                >
                  <div className="flex items-center gap-2 shrink-0">
                    <span className="font-mono text-xs text-gray-500 w-16">{apiItem.test_id}</span>
                    <select
                      value={apiItem.method}
                      onChange={(e) =>
                        handleUpdateApiEndpoint(
                          idx,
                          'method',
                          e.target.value as ApiTestConfig['method'],
                        )
                      }
                      className="bg-white border border-gray-300 text-blue-700 font-mono font-bold text-xs rounded-lg px-2 py-1.5 focus:outline-none"
                    >
                      <option value="GET">GET</option>
                      <option value="POST">POST</option>
                      <option value="PUT">PUT</option>
                      <option value="DELETE">DELETE</option>
                    </select>
                  </div>

                  <div className="flex-1 w-full flex flex-col sm:flex-row gap-2">
                    <input
                      type="text"
                      placeholder="Endpoint Name (e.g. Service Health)"
                      value={apiItem.name}
                      onChange={(e) => handleUpdateApiEndpoint(idx, 'name', e.target.value)}
                      className="w-full sm:w-1/3 bg-white border border-gray-300 text-gray-900 text-xs rounded-lg px-2.5 py-1.5 focus:outline-none focus:border-blue-500"
                    />
                    <input
                      type="text"
                      placeholder={
                        config.appUrl ? `${config.appUrl}/api/v1` : 'Enter API endpoint URL'
                      }
                      value={apiItem.url}
                      onChange={(e) => handleUpdateApiEndpoint(idx, 'url', e.target.value)}
                      className="w-full sm:w-2/3 bg-white border border-gray-300 font-mono text-gray-900 text-xs rounded-lg px-2.5 py-1.5 focus:outline-none focus:border-blue-500"
                    />
                  </div>

                  <div className="flex items-center gap-2 shrink-0 w-full md:w-auto justify-between md:justify-end">
                    <div className="flex items-center gap-1.5 text-xs text-gray-600">
                      <span>Expect:</span>
                      <input
                        type="number"
                        value={apiItem.expected_status}
                        onChange={(e) =>
                          handleUpdateApiEndpoint(
                            idx,
                            'expected_status',
                            parseInt(e.target.value, 10) || 200,
                          )
                        }
                        className="w-16 bg-white border border-gray-300 text-emerald-700 font-mono font-bold text-xs rounded-lg px-2 py-1.5 focus:outline-none"
                      />
                    </div>
                    {apiTests.length > 0 && (
                      <button
                        type="button"
                        onClick={() => handleRemoveApiEndpoint(idx)}
                        className="text-gray-400 hover:text-red-600 p-1 rounded transition-colors"
                        title="Remove endpoint"
                      >
                        <Trash2 size={15} />
                      </button>
                    )}
                  </div>
                </div>
              ))}
            </div>
          </section>
        )}

        {/* Footer Actions */}
        <div className="flex justify-end gap-4 pb-12 pt-4">
          <button
            onClick={() => router.push(`/projects/${projectId}/export`)}
            className="btn bg-white border border-gray-300 text-gray-700 hover:bg-gray-50"
          >
            ← Back to export
          </button>
          <button onClick={handleRunAll} disabled={isSaving} className="btn btn-dark">
            {isSaving ? 'Saving...' : 'Run all tests →'}
          </button>
        </div>
      </div>
    </div>
  );
}
