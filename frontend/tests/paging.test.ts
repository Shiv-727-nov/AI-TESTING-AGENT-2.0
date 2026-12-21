/*
  `demoGetAll` walks a paged /demo list using `X-Total-Count` (review R-R1):
  the intake form reuses a website by name and skips documents already
  uploaded, so acting on the first page alone would create duplicates.
*/
import { test, afterEach } from 'node:test';
import assert from 'node:assert/strict';

import { DEMO_PAGE_SIZE, demoGetAll, setAuthHooks } from '../src/api/client.ts';

const realFetch = globalThis.fetch;

function serve(total: number | null): string[] {
  const urls: string[] = [];
  setAuthHooks({ getToken: () => null });
  globalThis.fetch = (async (input: string | URL | Request) => {
    const url = new URL(String(input), 'http://x');
    urls.push(String(input));
    const offset = Number(url.searchParams.get('offset'));
    const limit = Number(url.searchParams.get('limit'));
    const size = total ?? 3;
    const rows = Array.from({ length: Math.max(0, Math.min(limit, size - offset)) }, (_, i) => ({
      n: offset + i,
    }));
    const text = JSON.stringify(rows);
    return {
      ok: true,
      status: 200,
      statusText: '',
      headers: new Headers(total === null ? {} : { 'X-Total-Count': String(total) }),
      json: async () => JSON.parse(text),
      text: async () => text,
    } as unknown as Response;
  }) as typeof fetch;
  return urls;
}

afterEach(() => {
  globalThis.fetch = realFetch;
  setAuthHooks();
});

test('reads every page until the total is reached', async () => {
  const total = DEMO_PAGE_SIZE * 2 + 5;
  const urls = serve(total);
  const rows = await demoGetAll<{ n: number }>('/projects');
  assert.equal(rows.length, total);
  assert.equal(rows[total - 1].n, total - 1);
  assert.equal(urls.length, 3);
  assert.match(urls[1], /limit=1000&offset=1000/);
});

test('one request when everything fits in a page', async () => {
  const urls = serve(3);
  assert.equal((await demoGetAll('/websites')).length, 3);
  assert.equal(urls.length, 1);
});

test('a server that sends no total is read as one page', async () => {
  const urls = serve(null);
  assert.equal((await demoGetAll('/websites')).length, 3);
  assert.equal(urls.length, 1);
});
