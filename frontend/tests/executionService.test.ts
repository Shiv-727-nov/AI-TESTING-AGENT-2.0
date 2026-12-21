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

test('isUuid validates UUID strings accurately', () => {
  assert.equal(executionService.isUuid(PROJECT), true);
  assert.equal(executionService.isUuid('proj-001'), false);
});
