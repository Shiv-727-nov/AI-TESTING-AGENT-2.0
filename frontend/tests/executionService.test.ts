/* ================================================================
   Contract tests for executionService against mocked fetch.
   ================================================================ */

import { test, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';

import { ApiError, setAuthHooks } from '../src/api/client.ts';
import * as executionService from '../src/api/services/executionService.ts';

interface Recorded {
  url: string;
  method: string;
  body: unknown;
}

let recorded: Recorded[] = [];
let respond: (url: string, init?: RequestInit) => {
  status?: number;
  statusText?: string;
  body?: unknown;
};
const realFetch = globalThis.fetch;

function jsonResponse(status: number, body: unknown, statusText = ''): Response {
  const text = body === undefined ? '' : JSON.stringify(body);
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText,
    json: async () => {
      if (!text) throw new Error('no body');
      return JSON.parse(text);
    },
    text: async () => text,
  } as unknown as Response;
}

beforeEach(() => {
  recorded = [];
  respond = () => ({ status: 200, body: {} });
  setAuthHooks({
    getToken: () => 'test-bearer-token',
    onUnauthenticated: () => {},
    onTokenRejected: () => {},
  });
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    recorded.push({
      url,
      method: init?.method ?? 'GET',
      body:
        init?.body && typeof init.body === 'string'
          ? JSON.parse(init.body)
          : init?.body,
    });
    const planned = respond(url, init);
    return jsonResponse(planned.status ?? 200, planned.body, planned.statusText ?? '');
  }) as typeof fetch;
});

afterEach(() => {
  globalThis.fetch = realFetch;
  setAuthHooks();
});

const PROJECT = 'aa9628e5-3bf4-477e-894f-41565f88fb9d';

test('getExecutionConfig reads /api/v1/projects/{id}/execution/config and returns null on 404', async () => {
  respond = () => ({ status: 200, body: { project_id: PROJECT, settings: null } });
  const data = await executionService.getExecutionConfig(PROJECT);
  assert.equal(recorded[0].method, 'GET');
  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/execution/config`);
  assert.equal(data?.project_id, PROJECT);

  recorded = [];
  respond = () => ({ status: 404, statusText: 'Not Found', body: { detail: 'not found' } });
  assert.equal(await executionService.getExecutionConfig(PROJECT), null);
});

test('saveExecutionConfig PUTs only ExecutionSettings fields to /api/v1/projects/{id}/execution/config', async () => {
  respond = () => ({
    status: 200,
    body: {
      project_id: PROJECT,
      settings: {
        base_url_override: 'https://staging.example.com',
        environment_label: 'Staging',
      },
    },
  });

  await executionService.saveExecutionConfig(PROJECT, {
    base_url_override: 'https://staging.example.com',
    environment_label: 'Staging',
  });

  assert.equal(recorded.length, 1);
  assert.equal(recorded[0].method, 'PUT');
  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/execution/config`);
  assert.deepEqual(recorded[0].body, {
    base_url_override: 'https://staging.example.com',
    environment_label: 'Staging',
  });
});

test('saveExecutionConfig propagates 422 validation errors from the backend', async () => {
  respond = () => ({
    status: 422,
    statusText: 'Unprocessable Content',
    body: { detail: 'invalid base URL' },
  });

  await assert.rejects(
    executionService.saveExecutionConfig(PROJECT, { base_url_override: 'ftp://bad' }),
    (err: unknown) => err instanceof ApiError && err.status === 422,
  );
});

test('toOriginOrNull extracts http(s) origin without path/query/fragment', () => {
  assert.equal(
    executionService.toOriginOrNull('https://app.domain.com/login?next=/home#top'),
    'https://app.domain.com',
  );
  assert.equal(
    executionService.toOriginOrNull('http://localhost:3000/dashboard'),
    'http://localhost:3000',
  );
  assert.equal(executionService.toOriginOrNull('ftp://files.example.com'), null);
  assert.equal(executionService.toOriginOrNull('   '), null);
  assert.equal(executionService.toOriginOrNull('not a url'), null);
});

test('startExecutionRun posts to /runs and requires a run_id', async () => {
  respond = () => ({
    status: 202,
    body: {
      run_id: 'run_local_1',
      status: 'queued',
      status_url: '/runs/run_local_1',
      hitl_access_token: 'tok_hitl_123',
    },
  });
  const accepted = await executionService.startExecutionRun({
    app_url: 'http://127.0.0.1:8765',
    tests: [],
    discovery_enabled: false,
    security_config: { scan_mode: 'passive_http_audit', allow_active_scan: false },
  });
  assert.equal(recorded[0].method, 'POST');
  assert.equal(recorded[0].url, '/runs');
  const posted = recorded[0].body as { discovery_enabled?: boolean };
  assert.equal(posted.discovery_enabled, false);
  assert.equal(accepted.run_id, 'run_local_1');
  assert.equal(accepted.report_url, '/runs/run_local_1/report');
  assert.equal(accepted.hitl_access_token, 'tok_hitl_123');

  recorded = [];
  respond = () => ({ status: 200, body: { status: 'queued' } });
  await assert.rejects(
    executionService.startExecutionRun({ app_url: 'http://127.0.0.1:9' }),
    /run_id/,
  );
});

test('getExecutionRun and getExecutionReport poll the live run endpoints', async () => {
  respond = (url) => {
    if (url.endsWith('/report')) {
      return { status: 200, body: { run_id: 'run_local_1', details: { playwright: [] } } };
    }
    return {
      status: 200,
      body: {
        run_id: 'run_local_1',
        status: 'running',
        stage: 'playwright',
        hitl_sessions: [{ session_id: 'hitl_1', test_id: 'TC01', status: 'awaiting_human' }],
        live_frame: { seq: 3, test_id: 'TC01', step: 'Step 1: navigate', page_url: 'https://example.com', browser: 'chromium' },
        live_playwright_results: [{ test_id: 'TC01', status: 'passed', screenshots: ['/evidence/a.png'] }],
      },
    };
  };
  const status = await executionService.getExecutionRun('run_local_1');
  assert.equal(recorded[0].url, '/runs/run_local_1');
  assert.equal(status.stage, 'playwright');
  assert.equal(status.hitl_sessions?.[0]?.session_id, 'hitl_1');
  assert.equal(status.live_frame?.seq, 3);
  assert.equal(status.live_playwright_results?.[0]?.test_id, 'TC01');
  const report = await executionService.getExecutionReport('run_local_1');
  assert.equal(recorded[1].url, '/runs/run_local_1/report');
  assert.equal(report.run_id, 'run_local_1');
});

test('interpretExecutionReport does not invent passed cases when Playwright results are absent', () => {
  const missing = executionService.interpretExecutionReport({
    summary: { total_tests_passed: 4, total_tests_failed: 0 },
  });
  assert.equal(missing.hasPlaywright, false);
  assert.equal(missing.playwright.length, 0);
  assert.equal(missing.passed, 0);

  const real = executionService.interpretExecutionReport({
    details: {
      playwright: [
        { test_id: 'TC01', name: 'home', status: 'failed', error: 'timeout', steps: [], screenshots: [] },
        { test_id: 'TC02', name: 'waf', status: 'blocked', failure_classification: 'site_blocked', error: 'HTTP 403 WAF', steps: [], screenshots: [] },
        { test_id: 'TC03', name: 'manual', status: 'skipped', error: 'manual_only', steps: [], screenshots: [] },
        { test_id: 'TC04', name: 'ok', status: 'passed', steps: [], screenshots: [] },
      ],
      k6: { status: 'passed', engine_mode: 'k6_cli' },
      zap: { status: 'passed', engine_mode: 'passive_http_audit', findings: [{ id: 'hsts' }] },
    },
  });
  assert.equal(real.hasPlaywright, true);
  assert.equal(real.passed, 1);
  assert.equal(real.failed, 1);
  assert.equal(real.blocked, 1);
  assert.equal(real.skipped, 1);
  assert.equal(real.playwright[0].status, 'failed');
  assert.equal(real.playwright[1].status, 'blocked');
  assert.equal(real.playwright[2].status, 'skipped');
  assert.equal(real.playwright[3].status, 'passed');
  assert.equal(real.k6?.engine_mode, 'k6_cli');
  assert.equal(real.security?.engine_mode, 'passive_http_audit');
  assert.equal(real.security?.findings, 1);
});

test('isTerminalRunStatus recognises worker terminal states', () => {
  assert.equal(executionService.isTerminalRunStatus('completed'), true);
  assert.equal(executionService.isTerminalRunStatus('running'), false);
});

test('isUuid validates UUID strings accurately', () => {
  assert.equal(executionService.isUuid(PROJECT), true);
  assert.equal(executionService.isUuid('proj-001'), false);
});
