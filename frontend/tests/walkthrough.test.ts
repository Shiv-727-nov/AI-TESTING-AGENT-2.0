/* ================================================================
   The New Project walkthrough hand-off, and the service it hands to.

   The defect these cover: the "Record a walkthrough live" button on New
   Project was `disabled` and carried no handler, and its own copy said
   "There is no HTTP endpoint that starts it". One existed —
   `POST /api/v1/projects/{id}/walkthrough/sessions` — and the page had
   simply never been revisited. A second blocker sat behind it: intake
   demanded at least one uploaded file on every path, which refused the
   walkthrough-first project outright, because for that project the
   recording *is* the source.

   What is asserted here is the sequence and the requests: the
   application, then the project, then the route that opens the
   recording screen for **that** project. A capture attached to the
   wrong project, or to a second project created by a double click, is
   the failure that would be invisible until somebody wondered why their
   evidence was split in two.

   `fetch` is a recorder. No request leaves the process, no browser is
   launched and no database is touched — the real browser is exercised by
   `tests/test_walkthrough_new_project.py`, which drives Playwright
   against the local fixture site.
   ================================================================ */

import { test, beforeEach, afterEach } from 'node:test';
import assert from 'node:assert/strict';

import * as walkthroughService from '../src/api/services/walkthroughService.ts';
import {
  prepareWalkthroughProject,
  validateWalkthroughIntake,
  walkthroughRoute,
} from '../src/api/services/walkthroughStart.ts';

interface Recorded {
  url: string;
  method: string;
  body: unknown;
}

let recorded: Recorded[] = [];
let respond: (url: string, init?: RequestInit) => { status?: number; body?: unknown };
const realFetch = globalThis.fetch;

function jsonResponse(status: number, body: unknown): Response {
  const text = body === undefined ? '' : JSON.stringify(body);
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: '',
    json: async () => JSON.parse(text),
    text: async () => text,
  } as unknown as Response;
}

beforeEach(() => {
  recorded = [];
  respond = () => ({ status: 200, body: {} });
  globalThis.fetch = (async (input: string | URL | Request, init?: RequestInit) => {
    const url = typeof input === 'string' ? input : String(input);
    const raw = init?.body;
    recorded.push({
      url,
      method: init?.method ?? 'GET',
      body: typeof raw === 'string' ? JSON.parse(raw) : raw,
    });
    const answer = respond(url, init);
    return jsonResponse(answer.status ?? 200, answer.body ?? {});
  }) as typeof fetch;
});

afterEach(() => {
  globalThis.fetch = realFetch;
});

/** The two creations intake makes, answered as the backend answers them. */
function answerCreation(websiteId: string, projectId: string): void {
  respond = (url) => {
    if (url.endsWith('/demo/websites')) {
      return { status: 201, body: { id: websiteId, name: 'Acme', base_url: 'http://127.0.0.1:8099/' } };
    }
    if (url.endsWith('/demo/projects')) {
      return {
        status: 201,
        body: {
          id: projectId,
          website_id: websiteId,
          name: 'Walkthrough project',
          description: null,
          status: 'draft',
          created_at: '2026-12-23T00:00:00Z',
        },
      };
    }
    return { status: 200, body: {} };
  };
}

const INTAKE = {
  projectName: 'Walkthrough project',
  targetUrl: 'http://127.0.0.1:8099/',
  websiteId: null,
  newWebsiteName: 'Acme Portal',
};

// --- 1. validation, before anything is created --------------------------------

test('intake with a name, an application and an http URL is usable', () => {
  assert.deepEqual(validateWalkthroughIntake(INTAKE), {});
});

test('a walkthrough needs a target URL, and says which field is missing', () => {
  const problems = validateWalkthroughIntake({ ...INTAKE, targetUrl: '  ' });
  assert.equal(problems.targetUrl, 'Enter the URL the walkthrough should open');
});

for (const bad of ['example.com', 'file:///etc/passwd', 'javascript:alert(1)', 'not a url']) {
  test(`a target that is not an http(s) URL is refused: ${bad}`, () => {
    const problems = validateWalkthroughIntake({ ...INTAKE, targetUrl: bad });
    assert.equal(problems.targetUrl, 'Enter a full http:// or https:// URL');
  });
}

test('a project name and an application are both required', () => {
  const problems = validateWalkthroughIntake({
    projectName: '   ',
    targetUrl: 'https://acme.test/',
    websiteId: null,
    newWebsiteName: null,
  });
  assert.equal(problems.name, 'Project name is required');
  assert.equal(problems.website, 'Pick an existing website, or create one');
});

test('an existing application satisfies the requirement without naming a new one', () => {
  const problems = validateWalkthroughIntake({
    projectName: 'A project',
    targetUrl: 'https://acme.test/',
    websiteId: 'web-1',
    newWebsiteName: null,
  });
  assert.deepEqual(problems, {});
});

test('nothing is created when the intake is unusable', async () => {
  await assert.rejects(
    () => prepareWalkthroughProject({ ...INTAKE, targetUrl: 'ftp://acme.test/' }, {
      websiteId: null,
      projectId: null,
    }),
    /http:\/\/ or https:\/\//,
  );
  assert.equal(recorded.length, 0, 'a refused target must cost no request');
});

// --- 2. the sequence ------------------------------------------------------------

test('starting a walkthrough creates the application, then the project', async () => {
  answerCreation('web-7', 'proj-7');

  const prepared = await prepareWalkthroughProject(INTAKE, {
    websiteId: null,
    projectId: null,
  });

  assert.deepEqual(
    recorded.map((r) => `${r.method} ${new URL(r.url, 'http://x').pathname}`),
    ['POST /demo/websites', 'POST /demo/projects'],
  );
  // The application records the target, which is what pre-fills the
  // walkthrough screen's suggestion.
  assert.deepEqual(recorded[0].body, {
    name: 'Acme Portal',
    base_url: 'http://127.0.0.1:8099/',
  });
  assert.deepEqual(recorded[1].body, {
    website_id: 'web-7',
    name: 'Walkthrough project',
    description: null,
  });
  assert.equal(prepared.projectId, 'proj-7');
  assert.equal(prepared.websiteId, 'web-7');
});

test('the route opens the new project’s own walkthrough screen, recording', async () => {
  answerCreation('web-7', 'proj-7');
  const prepared = await prepareWalkthroughProject(INTAKE, {
    websiteId: null,
    projectId: null,
  });

  assert.equal(
    prepared.route,
    '/projects/proj-7/walkthrough?start=1&url=http%3A%2F%2F127.0.0.1%3A8099%2F',
  );
  // The project in the path is the project just created, not the website
  // and not a project that already existed.
  assert.ok(prepared.route.startsWith(`/projects/${prepared.projectId}/walkthrough`));
});

test('an existing application is reused rather than duplicated', async () => {
  answerCreation('unused', 'proj-9');

  await prepareWalkthroughProject(
    { ...INTAKE, websiteId: 'web-existing', newWebsiteName: null },
    { websiteId: null, projectId: null },
  );

  assert.deepEqual(
    recorded.map((r) => new URL(r.url, 'http://x').pathname),
    ['/demo/projects'],
    'picking an existing application must not POST a new one',
  );
  assert.equal((recorded[0].body as { website_id: string }).website_id, 'web-existing');
});

// --- 3. one project per intake, however many clicks ------------------------------

test('a second attempt reuses what the first created', async () => {
  answerCreation('web-7', 'proj-7');
  const context = { websiteId: null as string | null, projectId: null as string | null };

  const first = await prepareWalkthroughProject(INTAKE, context);
  recorded = [];
  const second = await prepareWalkthroughProject(INTAKE, context);

  assert.equal(second.projectId, first.projectId);
  assert.equal(
    recorded.length,
    0,
    'two projects for one intake splits the evidence in half and nothing says so',
  );
});

test('a failure creating the project leaves the application reusable', async () => {
  let attempts = 0;
  respond = (url) => {
    if (url.endsWith('/demo/websites')) {
      return { status: 201, body: { id: 'web-7', name: 'Acme', base_url: 'x' } };
    }
    attempts += 1;
    if (attempts === 1) return { status: 500, body: { detail: 'boom' } };
    return {
      status: 201,
      body: {
        id: 'proj-7',
        website_id: 'web-7',
        name: 'Walkthrough project',
        description: null,
        status: 'draft',
        created_at: '2026-12-23T00:00:00Z',
      },
    };
  };
  const context = { websiteId: null as string | null, projectId: null as string | null };

  await assert.rejects(() => prepareWalkthroughProject(INTAKE, context));
  assert.equal(context.websiteId, 'web-7', 'the application was created and is remembered');

  recorded = [];
  const prepared = await prepareWalkthroughProject(INTAKE, context);
  assert.deepEqual(
    recorded.map((r) => new URL(r.url, 'http://x').pathname),
    ['/demo/projects'],
    'the retry creates only what is still missing',
  );
  assert.equal(prepared.projectId, 'proj-7');
});

// --- 4. the service the screen hands to -------------------------------------------

test('starting a session posts to the project’s session endpoint, visibly', async () => {
  respond = () => ({ status: 201, body: { session_id: 's1', state: 'recording' } });

  await walkthroughService.startWalkthrough('proj-7', 'http://127.0.0.1:8099/');

  assert.equal(recorded.length, 1);
  assert.equal(recorded[0].method, 'POST');
  assert.equal(
    new URL(recorded[0].url, 'http://x').pathname,
    '/api/v1/projects/proj-7/walkthrough/sessions',
  );
  // A walkthrough is a person demonstrating an application: a headless
  // window has nobody to demonstrate to.
  assert.deepEqual(recorded[0].body, {
    url: 'http://127.0.0.1:8099/',
    headless: false,
    screenshots: true,
  });
});

test('each lifecycle control reaches its own endpoint', async () => {
  respond = () => ({ status: 200, body: { session_id: 's1', state: 'finished' } });
  const base = '/api/v1/projects/proj-7/walkthrough/sessions/s1';

  await walkthroughService.pauseWalkthrough('proj-7', 's1');
  await walkthroughService.resumeWalkthrough('proj-7', 's1');
  await walkthroughService.finishWalkthrough('proj-7', 's1');
  await walkthroughService.saveWalkthrough('proj-7', 's1');
  await walkthroughService.abortWalkthrough('proj-7', 's1');
  await walkthroughService.getWalkthroughEvidence('proj-7', 's1');

  assert.deepEqual(
    recorded.map((r) => `${r.method} ${new URL(r.url, 'http://x').pathname}`),
    [
      `POST ${base}/pause`,
      `POST ${base}/resume`,
      `POST ${base}/finish`,
      `POST ${base}/save`,
      `DELETE ${base}`,
      `GET ${base}/evidence`,
    ],
  );
});

test('a terminal session is terminal, and only a finished one is reviewable', () => {
  assert.equal(walkthroughService.isTerminal('finished'), true);
  assert.equal(walkthroughService.isTerminal('failed'), true);
  assert.equal(walkthroughService.isTerminal('aborted'), true);
  assert.equal(walkthroughService.isTerminal('recording'), false);
  assert.equal(walkthroughService.isTerminal('paused'), false);

  const base = { session_id: 's1', has_capture: true } as never;
  assert.equal(
    walkthroughService.hasReviewableEvidence({ ...(base as object), state: 'finished' } as never),
    true,
  );
  // Aborted means the observations were thrown away: there is nothing to
  // review and nothing to save, which is what an operator who walked
  // through the wrong application asked for.
  assert.equal(
    walkthroughService.hasReviewableEvidence({ ...(base as object), state: 'aborted' } as never),
    false,
  );
  assert.equal(
    walkthroughService.hasReviewableEvidence({
      session_id: 's1',
      state: 'finished',
      has_capture: false,
    } as never),
    false,
  );
});

test('the route helper encodes a target that carries a query', () => {
  const route = walkthroughRoute('p1', 'https://acme.test/search?q=a b&x=1');
  assert.ok(route.startsWith('/projects/p1/walkthrough?start=1&url='));
  const url = new URL(`http://x${route}`).searchParams.get('url');
  assert.equal(url, 'https://acme.test/search?q=a b&x=1');
});
