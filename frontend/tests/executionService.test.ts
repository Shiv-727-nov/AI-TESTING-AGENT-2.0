/* ================================================================
   Contract & helper tests for Phase 2 executionService + lib/execution
   against mocked fetch matching Manager app/api/v1/execution.py.
   ================================================================ */

import { test, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';

import { ApiError, setAuthHooks } from '../src/api/client.ts';
import * as executionService from '../src/api/services/executionService.ts';
import {
  buildExecutionConfigPayload,
  collectRunCases,
  filterRunCases,
  statusBadgeClass,
  summarizeRunCases,
} from '../src/lib/execution.ts';
import type { ExecutionRunRecord } from '../src/types/index.ts';

interface Recorded {
  url: string;
  method: string;
  body: unknown;
  headers: Record<string, string> | undefined;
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
    const headersObj =
      init?.headers instanceof Headers
        ? Object.fromEntries(init.headers.entries())
        : Array.isArray(init?.headers)
          ? Object.fromEntries(init.headers)
          : (init?.headers as Record<string, string> | undefined);
    recorded.push({
      url,
      method: init?.method ?? 'GET',
      body:
        init?.body && typeof init.body === 'string'
          ? JSON.parse(init.body)
          : init?.body,
      headers: headersObj,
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
const RUN_ID = '11111111-2222-4333-8444-555555555555';

test('getExecutionConfig reads /api/v1/projects/{id}/execution/config with Bearer auth and returns null on 404', async () => {
  respond = () => ({ status: 200, body: { project_id: PROJECT, settings: null } });
  const data = await executionService.getExecutionConfig(PROJECT);
  assert.equal(recorded[0].method, 'GET');
  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/execution/config`);
  assert.equal(recorded[0].headers?.Authorization, 'Bearer test-bearer-token');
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
        include_exploratory: true,
        timeout_seconds: 90,
        max_concurrency: 2,
        environment_label: 'Staging',
      },
    },
  });

  await executionService.saveExecutionConfig(PROJECT, {
    base_url_override: 'https://staging.example.com',
    include_exploratory: true,
    timeout_seconds: 90,
    max_concurrency: 2,
    environment_label: 'Staging',
  });

  assert.equal(recorded.length, 1);
  assert.equal(recorded[0].method, 'PUT');
  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/execution/config`);
  assert.deepEqual(recorded[0].body, {
    base_url_override: 'https://staging.example.com',
    include_exploratory: true,
    timeout_seconds: 90,
    max_concurrency: 2,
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

test('getExecutionReadiness, executeApprovedTests, listExecutionRuns, getExecutionRun, and getDeveloperReport hit declared Manager endpoints', async () => {
  respond = () => ({ status: 200, body: { project_id: PROJECT, ready: true } });
  await executionService.getExecutionReadiness(PROJECT);
  assert.equal(recorded.at(-1)?.method, 'GET');
  assert.equal(recorded.at(-1)?.url, `/api/v1/projects/${PROJECT}/execution/readiness`);

  respond = () => ({ status: 200, body: { run_id: RUN_ID } });
  await executionService.executeApprovedTests(PROJECT);
  assert.equal(recorded.at(-1)?.method, 'POST');
  assert.equal(recorded.at(-1)?.url, `/api/v1/projects/${PROJECT}/tests/execute`);
  assert.equal(recorded.at(-1)?.body, undefined);

  await executionService.executeApprovedTests(PROJECT, { include_exploratory: true });
  assert.equal(
    recorded.at(-1)?.url,
    `/api/v1/projects/${PROJECT}/tests/execute?include_exploratory=true`,
  );

  respond = () => ({ status: 200, body: { runs: [], run_count: 0, total_run_count: 0, offset: 0 } });
  await executionService.listExecutionRuns(PROJECT, { suite_version_no: 2, limit: 10, offset: 20 });
  assert.equal(recorded.at(-1)?.method, 'GET');
  assert.equal(
    recorded.at(-1)?.url,
    `/api/v1/projects/${PROJECT}/tests/executions?suite_version_no=2&limit=10&offset=20`,
  );

  respond = () => ({ status: 200, body: { run_id: RUN_ID } });
  await executionService.getExecutionRun(PROJECT, RUN_ID);
  assert.equal(recorded.at(-1)?.url, `/api/v1/projects/${PROJECT}/tests/executions/${RUN_ID}`);

  respond = () => ({ status: 404, body: { detail: 'missing' } });
  assert.equal(await executionService.getExecutionRun(PROJECT, RUN_ID), null);

  respond = () => ({ status: 200, body: { project_id: PROJECT, run_id: RUN_ID } });
  await executionService.getDeveloperReport(PROJECT, { run_id: RUN_ID });
  assert.equal(
    recorded.at(-1)?.url,
    `/api/v1/projects/${PROJECT}/execution/developer-report?run_id=${RUN_ID}`,
  );
});

test('resolveEvidenceUrl keeps evidence paths routed through Next.js proxy instead of hardcoded :8000', () => {
  assert.equal(
    executionService.resolveEvidenceUrl('/evidence/run1/step1.png'),
    '/evidence/run1/step1.png',
  );
  assert.equal(
    executionService.resolveEvidenceUrl('http://localhost:8000/evidence/run1/step1.png'),
    '/evidence/run1/step1.png',
  );
  assert.equal(
    executionService.resolveEvidenceUrl('run1/step1.png'),
    '/evidence/run1/step1.png',
  );
  assert.equal(
    executionService.resolveEvidenceUrl('https://cdn.example.com/img.png'),
    'https://cdn.example.com/img.png',
  );
  assert.equal(executionService.resolveEvidenceUrl('  '), '');
});

test('toOriginOrNull & isUuid helpers match backend ExecutionSettings origin rules', () => {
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
  assert.equal(executionService.isUuid(PROJECT), true);
  assert.equal(executionService.isUuid('proj-001'), false);
});

test('buildExecutionConfigPayload enforces origin-only URLs and numeric bounds', () => {
  assert.equal(
    buildExecutionConfigPayload({
      baseUrlInput: 'https://staging.example.com/app',
      includeExploratory: false,
      timeoutInput: '',
      maxConcurrencyInput: '',
      environmentLabelInput: '',
    }).ok,
    false,
  );
  assert.equal(
    buildExecutionConfigPayload({
      baseUrlInput: 'https://user:pass@staging.example.com',
      includeExploratory: false,
      timeoutInput: '',
      maxConcurrencyInput: '',
      environmentLabelInput: '',
    }).ok,
    false,
  );
  assert.equal(
    buildExecutionConfigPayload({
      baseUrlInput: '',
      includeExploratory: false,
      timeoutInput: '901',
      maxConcurrencyInput: '',
      environmentLabelInput: '',
    }).ok,
    false,
  );
  assert.equal(
    buildExecutionConfigPayload({
      baseUrlInput: '',
      includeExploratory: false,
      timeoutInput: '',
      maxConcurrencyInput: '9',
      environmentLabelInput: '',
    }).ok,
    false,
  );

  const valid = buildExecutionConfigPayload({
    baseUrlInput: 'https://staging.example.com/',
    includeExploratory: true,
    timeoutInput: '180',
    maxConcurrencyInput: '4',
    environmentLabelInput: '  Staging  ',
  });
  assert.equal(valid.ok, true);
  assert.deepEqual(valid.payload, {
    base_url_override: 'https://staging.example.com',
    include_exploratory: true,
    timeout_seconds: 180,
    max_concurrency: 4,
    environment_label: 'Staging',
  });
});

test('collectRunCases, summarizeRunCases, filterRunCases, and statusBadgeClass handle both live and stored runs', () => {
  const liveRun: ExecutionRunRecord = {
    run_id: RUN_ID,
    project_id: PROJECT,
    suite_version_no: 1,
    flow_version_no: 1,
    tier: 'execution_ready',
    lifecycle: 'completed',
    started_at: '2026-12-20T10:00:00Z',
    completed_at: '2026-12-20T10:01:00Z',
    runner_contract_version: 1,
    runner_mode: 'http',
    base_url_override: null,
    environment_label: null,
    requested_by: 'human:priya',
    target: null,
    developer_unsupported: [],
    interrupted: null,
    statuses: { PASSED: 1, FAILED: 1, BLOCKED: 1, AUTOMATION_ERROR: 1 },
    results: [
      { test_id: 'TC-1', status: 'PASSED', detail: 'ok', dispatched: true, source_refs: [] },
      { test_id: 'TC-2', status: 'FAILED', detail: 'bad', dispatched: true, source_refs: [] },
      {
        test_id: 'TC-3',
        status: 'AUTOMATION_ERROR',
        detail: 'locator',
        dispatched: true,
        source_refs: [],
      },
    ],
    not_eligible: [
      { test_id: 'TC-4', status: 'BLOCKED', detail: 'withheld', dispatched: false, source_refs: [] },
      { test_id: 'TC-3', status: 'AUTOMATION_ERROR', detail: 'dup', dispatched: true, source_refs: [] },
    ],
  };

  const cases = collectRunCases(liveRun);
  assert.equal(cases.length, 4);
  assert.deepEqual(summarizeRunCases(liveRun), {
    total: 4,
    passed: 1,
    failed: 1,
    blocked: 1,
    inconclusive: 0,
    errors: 1,
    dispatched: 3,
  });
  assert.equal(filterRunCases(cases, 'errors').length, 1);
  assert.equal(statusBadgeClass('PASSED'), 'badge-success');
  assert.equal(statusBadgeClass('UNSUPPORTED'), 'badge-warning');
  assert.equal(statusBadgeClass('AUTOMATION_ERROR'), 'badge-error');
});
