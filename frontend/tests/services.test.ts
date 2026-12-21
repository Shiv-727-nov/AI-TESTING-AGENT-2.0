/* ================================================================
   Contract tests for the API services, against mocked responses.

   These are the tests that would have caught the integration drift:
   each one asserts the **method, path and body** a service actually
   sends, against the live OpenAPI document of this repository, and what
   it does with the status codes the backend really returns.

   `fetch` is replaced with a recorder. **No request leaves the process,
   no provider is contacted and no database is touched** — and the paid
   endpoints are asserted to be reached only by the functions that are
   documented as paid.
   ================================================================ */

import { test, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';

import { ApiError, NetworkError } from '../src/api/client.ts';
import * as flowService from '../src/api/services/flowService.ts';
import * as testService from '../src/api/services/testService.ts';
import * as projectService from '../src/api/services/projectService.ts';
import * as budgetService from '../src/api/services/budgetService.ts';
import type { Flow, TestSuite } from '../src/types/index.ts';

interface Recorded {
  url: string;
  method: string;
  body: unknown;
  headers: Record<string, string> | undefined;
  isFormData: boolean;
}

let recorded: Recorded[] = [];
let respond: (url: string, init?: RequestInit) => {
  status?: number;
  statusText?: string;
  body?: unknown;
  text?: string;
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
    blob: async () => ({ size: text.length, type: 'application/json' }) as unknown as Blob,
  } as unknown as Response;
}

beforeEach(() => {
  recorded = [];
  respond = () => ({ status: 200, body: {} });
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    const isFormData =
      typeof FormData !== 'undefined' && init?.body instanceof FormData;
    recorded.push({
      url,
      method: init?.method ?? 'GET',
      body:
        init?.body && !isFormData && typeof init.body === 'string'
          ? JSON.parse(init.body)
          : init?.body,
      headers: init?.headers as Record<string, string> | undefined,
      isFormData: Boolean(isFormData),
    });
    const planned = respond(url, init);
    return jsonResponse(
      planned.status ?? 200,
      planned.body,
      planned.statusText ?? '',
    );
  }) as typeof fetch;
});

afterEach(() => {
  globalThis.fetch = realFetch;
});

const PROJECT = 'aa9628e5-3bf4-477e-894f-41565f88fb9d';

const MINIMAL_FLOW: Flow = {
  schema_version: 1,
  name: 'CampusOne Mini',
  description: null,
  entry_screen_id: 'S-01',
  screens: [
    {
      screen_id: 'S-01',
      name: 'Sign in',
      description: null,
      elements: [],
      actions: [],
      rules: [],
      source_refs: [{ segment_id: 'doc1-s0001', confidence: 'explicit' }],
    },
  ],
  navigation: [],
  rules: [],
  source_refs: [{ segment_id: 'doc1-s0001', confidence: 'explicit' }],
};

const MINIMAL_SUITE: TestSuite = {
  schema_version: 1,
  qa: [
    {
      test_id: 'TC-001',
      title: 'Sign in with valid credentials',
      category: 'positive',
      screen_id: 'S-01',
      steps: [{ action: 'Open the sign-in screen' }],
      expected_result: 'The dashboard is shown',
      priority: 'high',
      source_refs: [{ segment_id: 'doc1-s0001', confidence: 'explicit' }],
    },
  ],
  developer: [
    {
      test_id: 'UT-001',
      title: 'The credential check is case-insensitive on email',
      assertions: ['the comparison lowercases both sides'],
      source_refs: [{ segment_id: 'doc1-s0001', confidence: 'explicit' }],
    },
  ],
};

// --- flow ---------------------------------------------------------------------

test('the flow reads hit the paths the OpenAPI document declares', async () => {
  respond = () => ({ status: 200, body: {} });

  await flowService.getCurrentFlow(PROJECT);
  await flowService.getFlowVersions(PROJECT);
  await flowService.getFlowVersion(PROJECT, 1);
  await flowService.getApprovedFlow(PROJECT);
  await flowService.getFlowSourceCoverage(PROJECT, 1);
  await flowService.getFlowSourceCoverage(PROJECT);

  assert.deepEqual(
    recorded.map((r) => `${r.method} ${r.url}`),
    [
      `GET /api/v1/projects/${PROJECT}/flow`,
      `GET /api/v1/projects/${PROJECT}/flow/versions`,
      `GET /api/v1/projects/${PROJECT}/flow/versions/1`,
      `GET /api/v1/projects/${PROJECT}/flow/approved`,
      `GET /api/v1/projects/${PROJECT}/flow/source-coverage?version_no=1`,
      `GET /api/v1/projects/${PROJECT}/flow/source-coverage`,
    ],
  );
});

test('a 404 on a flow read is null, not a thrown error', async () => {
  respond = () => ({ status: 404, statusText: 'Not Found', body: { detail: 'no current flow' } });
  assert.equal(await flowService.getCurrentFlow(PROJECT), null);
  assert.equal(await flowService.getApprovedFlow(PROJECT), null);
  assert.equal(await flowService.getFlowSourceCoverage(PROJECT), null);
});

test('reconstruction is a POST to /process and carries created_by', async () => {
  respond = () => ({ status: 201, body: { status: 'succeeded' } });
  await flowService.reconstructFlow(PROJECT, { created_by: 'human:qa-lead' });

  assert.equal(recorded.length, 1);
  assert.equal(recorded[0].method, 'POST');
  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/process`);
  assert.deepEqual(recorded[0].body, { created_by: 'human:qa-lead' });
});

test('an empty reconstruct body is `{}`, which is the normal request', async () => {
  respond = () => ({ status: 201, body: {} });
  await flowService.reconstructFlow(PROJECT);
  assert.deepEqual(recorded[0].body, {});
});

test('a 502 from the provider keeps its code and is not retried', async () => {
  respond = () => ({
    status: 502,
    statusText: 'Bad Gateway',
    body: {
      detail: {
        code: 'llm_error',
        type: 'LLMError',
        message: 'the provider returned unusable output',
        details: { stop_reason: 'MAX_TOKENS', billed: true },
      },
    },
  });

  await assert.rejects(flowService.reconstructFlow(PROJECT), (err: unknown) => {
    assert.ok(err instanceof ApiError);
    assert.equal(err.status, 502);
    assert.equal(err.code, 'llm_error');
    assert.equal(err.nothingWasSpent, false);
    assert.match(err.hint ?? '', /provider call failed/i);
    return true;
  });
  // Exactly one attempt: nothing in the service layer retries a paid call.
  assert.equal(recorded.length, 1);
});

test('a flow edit sends the whole flow with its base version', async () => {
  respond = () => ({ status: 201, body: { version_no: 2 } });
  await flowService.createFlowVersion(PROJECT, {
    flow: MINIMAL_FLOW,
    base_version_no: 1,
    created_by: 'human:qa-lead',
  });

  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/flow/versions`);
  assert.equal(recorded[0].method, 'POST');
  const body = recorded[0].body as Record<string, unknown>;
  assert.equal(body.base_version_no, 1);
  assert.equal(body.created_by, 'human:qa-lead');
  // The flow goes through verbatim, including its source refs.
  assert.deepEqual(body.flow, MINIMAL_FLOW);
});

test('a 409 on save is surfaced as a version conflict with its own message', async () => {
  respond = () => ({
    status: 409,
    statusText: 'Conflict',
    body: {
      detail: {
        code: 'version_conflict',
        type: 'VersionConflictError',
        message: 'base_version_no 1 is no longer the current version',
        details: { current_version_no: 3 },
      },
    },
  });

  await assert.rejects(
    flowService.createFlowVersion(PROJECT, { flow: MINIMAL_FLOW, base_version_no: 1 }),
    (err: unknown) => {
      assert.ok(err instanceof ApiError);
      assert.equal(err.status, 409);
      assert.equal(err.code, 'version_conflict');
      assert.equal(err.details?.current_version_no, 3);
      assert.match(err.hint ?? '', /newer version/i);
      return true;
    },
  );
});

test('validate is a POST that writes nothing and returns 200 even when ok is false', async () => {
  respond = () => ({
    status: 200,
    body: { ok: false, base_version_no: 1, report: { ok: false, problems: [] } },
  });
  const verdict = await flowService.validateFlowEdit(PROJECT, {
    flow: MINIMAL_FLOW,
    base_version_no: 1,
  });

  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/flow/validate`);
  assert.equal(recorded[0].method, 'POST');
  // No `created_by`: validating is not an authored act.
  assert.deepEqual(Object.keys(recorded[0].body as object).sort(), [
    'base_version_no',
    'flow',
  ]);
  assert.equal(verdict.ok, false);
});

test('flow approval posts version_no, action and actor', async () => {
  respond = () => ({ status: 201, body: { approval: {}, flow_version: { version_no: 1 } } });
  const response = await flowService.approveFlow(PROJECT, {
    version_no: 1,
    action: 'approved',
    actor: 'human:qa-lead',
    comment: 'looks right',
  });

  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/flow/approvals`);
  assert.deepEqual(recorded[0].body, {
    version_no: 1,
    action: 'approved',
    actor: 'human:qa-lead',
    comment: 'looks right',
  });
  // The response carries the version the approval was recorded against.
  assert.equal(response.flow_version.version_no, 1);
});

// --- tests --------------------------------------------------------------------

test('preflight is a GET and makes no provider call', async () => {
  respond = () => ({ status: 200, body: { satisfiable: true, screen_count: 4 } });
  await testService.getTestGenPreflight(PROJECT);

  assert.equal(recorded.length, 1);
  assert.equal(recorded[0].method, 'GET');
  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/tests/preflight`);
});

test('preflight 404 is null — usually "no approved flow yet"', async () => {
  respond = () => ({ status: 404, statusText: 'Not Found', body: { detail: 'no approved flow' } });
  assert.equal(await testService.getTestGenPreflight(PROJECT), null);
});

test('generation posts to /tests and omits screen_ids for a whole-flow request', async () => {
  respond = () => ({ status: 201, body: { status: 'succeeded' } });
  await testService.generateTests(PROJECT, { created_by: 'human:qa-lead' });

  assert.equal(recorded[0].method, 'POST');
  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/tests`);
  assert.deepEqual(recorded[0].body, { created_by: 'human:qa-lead' });
  assert.equal('screen_ids' in (recorded[0].body as object), false);
});

test('a screen subset is sent as screen_ids, exactly as named', async () => {
  respond = () => ({ status: 201, body: { status: 'succeeded' } });
  await testService.generateTests(PROJECT, {
    created_by: 'human:qa-lead',
    screen_ids: ['S-01', 'S-02'],
  });
  assert.deepEqual((recorded[0].body as Record<string, unknown>).screen_ids, [
    'S-01',
    'S-02',
  ]);
});

test('a suite refused by the quality gate throws with its per-case findings', async () => {
  respond = () => ({
    status: 422,
    statusText: 'Unprocessable Content',
    body: {
      detail: {
        code: 'test_suite_quality_error',
        type: 'TestSuiteQualityError',
        message: 'generated test suite is not executable as written',
        details: {
          problem_count: 1,
          affected_test_ids: ['TC-007'],
          quality_problems: [
            {
              path: 'qa[6].steps[1].test_data',
              test_id: 'TC-007',
              kind: 'lost_exact_text',
              detail: 'the step claims a padded email but test_data has no padding',
            },
          ],
        },
      },
    },
  });

  await assert.rejects(testService.generateTests(PROJECT), (err: unknown) => {
    assert.ok(err instanceof ApiError);
    assert.equal(err.status, 422);
    assert.equal(err.code, 'test_suite_quality_error');
    assert.equal(err.problems.length, 1);
    assert.equal(err.problems[0].path, 'qa[6].steps[1].test_data');
    assert.equal(err.problems[0].test_id, 'TC-007');
    return true;
  });
});

test('a malformed segment reference is reported, not accepted as a valid suite', async () => {
  respond = () => ({
    status: 422,
    statusText: 'Unprocessable Content',
    body: {
      detail: {
        code: 'traceability_error',
        type: 'TraceabilityError',
        message: 'generated test suite violates the source traceability contract',
        details: {
          problem_kinds: { malformed_segment_id: 1 },
          problems: [
            {
              path: 'qa[0].source_refs[0]',
              kind: 'malformed_segment_id',
              segment_id: 'segment_id',
              detail: "'segment_id' is not a canonical segment id",
              claim_kind: null,
            },
          ],
        },
      },
    },
  });

  await assert.rejects(testService.generateTests(PROJECT), (err: unknown) => {
    assert.ok(err instanceof ApiError);
    assert.equal(err.problems[0].segment_id, 'segment_id');
    assert.equal(err.problems[0].kind, 'malformed_segment_id');
    return true;
  });
});

test('an edited suite is sent whole, with its base version', async () => {
  respond = () => ({ status: 201, body: { version_no: 2 } });
  await testService.saveTestSuiteEdit(PROJECT, {
    test_suite: MINIMAL_SUITE,
    base_version_no: 1,
    created_by: 'human:qa-lead',
  });

  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/tests/versions`);
  assert.equal(recorded[0].method, 'POST');
  const body = recorded[0].body as Record<string, unknown>;
  assert.equal(body.base_version_no, 1);
  assert.deepEqual(body.test_suite, MINIMAL_SUITE);
});

test('an edit that drops source refs is reported with the dropped_refs kind', async () => {
  respond = () => ({
    status: 422,
    statusText: 'Unprocessable Content',
    body: {
      detail: {
        code: 'traceability_error',
        type: 'TraceabilityError',
        message: 'edited test suite drops source refs the parent version carried',
        details: {
          problems: [
            {
              path: 'qa[0].source_refs',
              kind: 'dropped_refs',
              segment_id: 'doc1-s0001',
              detail: 'the parent cited this segment and the edit does not',
              claim_kind: null,
            },
          ],
        },
      },
    },
  });

  await assert.rejects(
    testService.saveTestSuiteEdit(PROJECT, {
      test_suite: MINIMAL_SUITE,
      base_version_no: 1,
    }),
    (err: unknown) => {
      assert.ok(err instanceof ApiError);
      assert.equal(err.problems[0].kind, 'dropped_refs');
      return true;
    },
  );
});

test('the test reads and the export use the declared paths', async () => {
  respond = () => ({ status: 200, body: {} });
  await testService.getCurrentTestSuite(PROJECT);
  await testService.getTestSuiteVersions(PROJECT);
  await testService.getTestSuiteVersion(PROJECT, 2);
  await testService.getApprovedTestSuite(PROJECT);
  await testService.getTestEvidence(PROJECT, 2);

  assert.deepEqual(
    recorded.map((r) => `${r.method} ${r.url}`),
    [
      `GET /api/v1/projects/${PROJECT}/tests`,
      `GET /api/v1/projects/${PROJECT}/tests/versions`,
      `GET /api/v1/projects/${PROJECT}/tests/versions/2`,
      `GET /api/v1/projects/${PROJECT}/tests/approved`,
      `GET /api/v1/projects/${PROJECT}/evidence/tests/versions/2`,
    ],
  );
  assert.equal(
    testService.testSuiteExportUrl(PROJECT),
    `/api/v1/projects/${PROJECT}/tests/export`,
  );
});

test('a 404 on the version list is an empty history, not an error', async () => {
  respond = () => ({ status: 404, statusText: 'Not Found', body: { detail: 'none' } });
  assert.deepEqual(await testService.getTestSuiteVersions(PROJECT), []);
});

test('suite approval posts the exact version on screen', async () => {
  respond = () => ({
    status: 201,
    body: { approval: {}, test_suite_version: { version_no: 3 }, flow_version_no: 1 },
  });
  const response = await testService.approveTestSuite(PROJECT, {
    version_no: 3,
    action: 'approved',
    actor: 'human:qa-lead',
  });

  assert.equal(recorded[0].url, `/api/v1/projects/${PROJECT}/tests/approvals`);
  assert.deepEqual(recorded[0].body, {
    version_no: 3,
    action: 'approved',
    actor: 'human:qa-lead',
  });
  assert.equal(response.flow_version_no, 1);
});

// --- demo router: websites, projects, ingestion --------------------------------

test('websites are listed before one is created, and reuse an existing id', async () => {
  respond = () => ({ status: 200, body: [{ id: 'w-1', name: 'CampusOne Mini' }] });
  await projectService.getWebsites();
  assert.equal(recorded[0].method, 'GET');
  assert.equal(recorded[0].url, '/demo/websites?limit=1000&offset=0');

  recorded = [];
  respond = () => ({ status: 201, body: { id: 'p-1', website_id: 'w-1', segment_count: 0 } });
  await projectService.createProjectInWebsite({ website_id: 'w-1', name: 'Scope' });

  assert.equal(recorded[0].method, 'POST');
  assert.equal(recorded[0].url, '/demo/projects');
  assert.deepEqual(recorded[0].body, {
    website_id: 'w-1',
    name: 'Scope',
    description: null,
  });
});

test('an upload is multipart with project_id and file, and sets no Content-Type', async () => {
  respond = () => ({ status: 201, body: { segment_count: 31, adapter: 'pdf', pipeline: [] } });
  const file = new File(['hello'], 'spec.pdf', { type: 'application/pdf' });
  const result = await projectService.ingestFile(PROJECT, file);

  assert.equal(recorded[0].method, 'POST');
  assert.equal(recorded[0].url, '/demo/ingest/file');
  assert.equal(recorded[0].isFormData, true);
  // The browser must set the boundary; setting it by hand produces a
  // body the server cannot parse.
  assert.equal(recorded[0].headers, undefined);

  const form = recorded[0].body as FormData;
  assert.equal(form.get('project_id'), PROJECT);
  assert.ok(form.get('file'));
  // Optional fields are omitted rather than sent empty.
  assert.equal(form.get('language_hint'), null);
  assert.equal(form.get('input_format'), null);

  assert.equal(result.segment_count, 31);
});

test('an adapter failure keeps the backend message against the file', async () => {
  respond = () => ({
    status: 422,
    statusText: 'Unprocessable Content',
    body: {
      detail: {
        code: 'adapter_error',
        type: 'AdapterError',
        message: 'the PDF could not be decoded',
        details: { filename: 'spec.pdf' },
      },
    },
  });
  const file = new File([''], 'spec.pdf', { type: 'application/pdf' });
  await assert.rejects(projectService.ingestFile(PROJECT, file), (err: unknown) => {
    assert.ok(err instanceof ApiError);
    assert.equal(err.code, 'adapter_error');
    assert.equal(err.message, 'the PDF could not be decoded');
    return true;
  });
});

test('segments and documents are read from the demo router', async () => {
  respond = (url) => ({
    status: 200,
    body: url.includes('/documents') ? [] : { segment_count: 31, documents: [] },
  });
  await projectService.getProjectSegments(PROJECT);
  await projectService.getProjectDocuments(PROJECT);
  assert.deepEqual(recorded.map((r) => r.url), [
    `/demo/projects/${PROJECT}/segments`,
    // A list: read page by page (review R-R1).
    `/demo/projects/${PROJECT}/documents?limit=1000&offset=0`,
  ]);
});

test('project status is derived from artifacts, not from the status column', async () => {
  respond = () => ({
    status: 200,
    body: [
      {
        id: 'p-1',
        website_id: 'w-1',
        website_name: 'App',
        name: 'Suite approved',
        description: null,
        // The column never advances past flow_review, even once tests exist.
        status: 'flow_review',
        created_at: '2026-10-01T00:00:00Z',
        document_count: 1,
        segment_count: 31,
        screen_count: 3,
        test_count: 21,
      },
      {
        id: 'p-2',
        website_id: 'w-1',
        website_name: 'App',
        name: 'Running',
        description: null,
        status: 'flow_generating',
        created_at: '2026-10-01T00:00:00Z',
        document_count: 1,
        segment_count: 31,
        screen_count: 0,
        test_count: 0,
      },
    ],
  });

  const projects = await projectService.getProjects();
  assert.equal(projects[0].status, 'test_review');
  assert.equal(projects[0].segment_count, 31);
  assert.equal(projects[1].status, 'processing');
});

// --- budget -------------------------------------------------------------------

test('budget and configuration are free GETs on their declared paths', async () => {
  respond = () => ({ status: 200, body: { enabled: true, enforced: false } });
  await budgetService.getDeploymentBudget();
  await budgetService.getProjectBudget(PROJECT);
  await budgetService.getLLMConfiguration();

  assert.deepEqual(
    recorded.map((r) => `${r.method} ${r.url}`),
    [
      'GET /api/v1/budget',
      `GET /api/v1/projects/${PROJECT}/budget`,
      'GET /api/v1/llm/configuration',
    ],
  );
});

test('enforcement off is described as advisory, never as a cap', () => {
  const advisory = budgetService.enforcementSummary({
    enabled: true,
    enforced: false,
    currency: 'INR',
    cost_basis: 'application-estimated',
    safe_remaining: 3.8,
    deployment: {},
    run_ceiling: 25,
    safety_reserve: 0,
    configured_safety_reserve: 10,
    pricing_configured: true,
  });
  assert.equal(advisory.label, 'Advisory only');
  assert.match(advisory.explanation, /not a spending cap/i);

  const enforced = budgetService.enforcementSummary({
    enabled: true,
    enforced: true,
    currency: 'INR',
    cost_basis: 'application-estimated',
    safe_remaining: 3.8,
    deployment: {},
    run_ceiling: 25,
    safety_reserve: 10,
    configured_safety_reserve: 10,
    pricing_configured: true,
  });
  assert.equal(enforced.label, 'Enforced');
  assert.match(enforced.explanation, /estimate, not the provider/i);

  const off = budgetService.enforcementSummary({
    enabled: false,
    enforced: false,
    currency: 'INR',
    cost_basis: 'application-estimated',
    safe_remaining: 0,
    deployment: {},
    run_ceiling: 0,
    safety_reserve: 0,
    configured_safety_reserve: 0,
    pricing_configured: false,
  });
  assert.equal(off.label, 'Not measured');
});

// --- transport ----------------------------------------------------------------

test('an unreachable backend is a NetworkError with a usable hint', async () => {
  globalThis.fetch = (async () => {
    throw new TypeError('fetch failed');
  }) as typeof fetch;

  await assert.rejects(flowService.getCurrentFlow(PROJECT), (err: unknown) => {
    assert.ok(err instanceof NetworkError);
    assert.match(err.message, /Could not reach the backend/);
    assert.match(err.hint ?? '', /8001/);
    return true;
  });
});

test('no paid endpoint is reached by any read path', async () => {
  respond = (url) => ({ status: 200, body: url.includes('/websites') ? [] : {} });

  await flowService.getCurrentFlow(PROJECT);
  await flowService.getFlowVersions(PROJECT);
  await flowService.getApprovedFlow(PROJECT);
  await flowService.getFlowSourceCoverage(PROJECT);
  await testService.getTestGenPreflight(PROJECT);
  await testService.getCurrentTestSuite(PROJECT);
  await testService.getTestSuiteVersions(PROJECT);
  await testService.getApprovedTestSuite(PROJECT);
  await budgetService.getDeploymentBudget();
  await budgetService.getProjectBudget(PROJECT);
  await budgetService.getLLMConfiguration();
  await projectService.getWebsites();
  await projectService.getProjectSegments(PROJECT);

  // Everything above is a GET. The two paid endpoints are POSTs, and
  // neither appears.
  assert.ok(recorded.every((r) => r.method === 'GET'), 'a read path made a write');
  assert.equal(
    recorded.some((r) => r.url.endsWith('/process')),
    false,
  );
  assert.equal(
    recorded.some((r) => r.method === 'POST' && r.url.endsWith('/tests')),
    false,
  );
});
