/* ================================================================
   Sign-in (review item R-01).

   What these pin:

   1. Every request — JSON, the .xlsx blob, a multipart upload — carries
      `Authorization: Bearer <token>` when a token is stored, and is sent
      exactly as before when none is.
   2. A 401 clears the token and sends the user to
      `/sign-in?next=<where they were>`, once, and still throws the
      backend's error.
   3. `next` is only ever a same-site relative path: absolute,
      protocol-relative and backslash/control-character tricks fall back.
   4. The actor used in request bodies is the signed-in one, and the
      placeholder only when the backend does not require auth.
   ================================================================ */

import { test, beforeEach, afterEach, describe } from "node:test";
import assert from "node:assert/strict";

import {
  ApiError,
  apiGet,
  apiGetBlob,
  apiPost,
  demoPostForm,
  loadSession,
  setAuthHooks,
} from "../src/api/client.ts";
import {
  TOKEN_KEY,
  cachedSession,
  clearToken,
  forgetSession,
  handleUnauthenticated,
  parseMe,
  readToken,
  redirectForSession,
  rememberSession,
  safeNextPath,
  signInUrl,
  withAuthHeader,
  writeToken,
  type TokenStore,
  arrivalPath,
  signInAccepted,
} from "../src/lib/auth.ts";
import {
  REVIEWER_PLACEHOLDER,
  actorFor,
  currentActor,
} from "../src/lib/actor.ts";

function memoryStore(
  initial: Record<string, string> = {},
): TokenStore & { data: Record<string, string> } {
  const data = { ...initial };
  return {
    data,
    getItem: (key) => (key in data ? data[key] : null),
    setItem: (key, value) => {
      data[key] = value;
    },
    removeItem: (key) => {
      delete data[key];
    },
  };
}

// --- pure helpers ------------------------------------------------------------------

describe("withAuthHeader", () => {
  test("leaves the request untouched when there is no token", () => {
    assert.equal(withAuthHeader(undefined, null), undefined);
    const init = {
      method: "POST",
      headers: { "Content-Type": "application/json" },
    };
    assert.equal(withAuthHeader(init, null), init);
  });

  test("adds the bearer header and keeps the existing ones", () => {
    const out = withAuthHeader(
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      },
      "tok-1",
    );
    assert.deepEqual(out?.headers, {
      "Content-Type": "application/json",
      Authorization: "Bearer tok-1",
    });
    assert.equal(out?.method, "POST");
    assert.equal(out?.body, "{}");
  });

  test("reads Headers instances and pair arrays too", () => {
    const fromHeaders = withAuthHeader(
      { headers: new Headers({ "X-A": "1" }) },
      "t",
    );
    assert.deepEqual(fromHeaders?.headers, {
      "x-a": "1",
      Authorization: "Bearer t",
    });
    const fromPairs = withAuthHeader({ headers: [["X-B", "2"]] }, "t");
    assert.deepEqual(fromPairs?.headers, {
      "X-B": "2",
      Authorization: "Bearer t",
    });
  });
});

describe("token storage", () => {
  test("writes, reads and clears under qa_api_token, trimmed", () => {
    const store = memoryStore();
    writeToken("  abc  ", store);
    assert.equal(store.data[TOKEN_KEY], "abc");
    assert.equal(readToken(store), "abc");
    clearToken(store);
    assert.equal(readToken(store), null);
  });

  test("refuses an empty token rather than storing a blank one", () => {
    assert.throws(() => writeToken("   ", memoryStore()), /empty/);
  });

  test("with no storage (server, tests) there is simply no token", () => {
    assert.equal(readToken(null), null);
    assert.doesNotThrow(() => clearToken(null));
  });
});

describe("safeNextPath", () => {
  test("keeps a same-site path with its query and hash", () => {
    assert.equal(safeNextPath("/projects/p1/export"), "/projects/p1/export");
    assert.equal(
      safeNextPath("/projects/p1/test-review?tab=qa#TC-1"),
      "/projects/p1/test-review?tab=qa#TC-1",
    );
  });

  for (const bad of [
    "https://evil.example/",
    "http://evil.example",
    "//evil.example/path",
    "/\\evil.example",
    "\\\\evil.example",
    "/\t/evil.example",
    "javascript:alert(1)",
    "projects/p1",
    "",
    "/sign-in",
    "/sign-in?next=/x",
  ]) {
    test(`rejects ${JSON.stringify(bad)}`, () => {
      assert.equal(safeNextPath(bad), "/");
    });
  }

  test("rejects non-strings and uses the given fallback", () => {
    assert.equal(safeNextPath(null), "/");
    assert.equal(safeNextPath(undefined, "/home"), "/home");
  });

  test("signInUrl encodes a safe path and drops an unsafe one", () => {
    assert.equal(
      signInUrl("/projects/p1/export?x=1"),
      "/sign-in?next=%2Fprojects%2Fp1%2Fexport%3Fx%3D1",
    );
    assert.equal(signInUrl("//evil.example"), "/sign-in");
  });
});

describe("handleUnauthenticated", () => {
  afterEach(() => forgetSession());

  test("clears the token and the cached actor, and redirects back here afterwards", () => {
    const store = memoryStore({ [TOKEN_KEY]: "stale" });
    rememberSession({ actor: "human:priya", auth_required: true });
    const navigated: string[] = [];
    const url = handleUnauthenticated({
      store,
      currentPath: "/projects/p1/flow-review?v=2",
      navigate: (to) => navigated.push(to),
    });
    assert.equal(readToken(store), null);
    assert.equal(cachedSession(), null);
    assert.equal(url, "/sign-in?next=%2Fprojects%2Fp1%2Fflow-review%3Fv%3D2");
    assert.deepEqual(navigated, [url]);
  });

  test("does not redirect from the sign-in page itself", () => {
    const navigated: string[] = [];
    const url = handleUnauthenticated({
      store: memoryStore({ [TOKEN_KEY]: "x" }),
      currentPath: "/sign-in?next=%2F",
      navigate: (to) => navigated.push(to),
    });
    assert.equal(url, null);
    assert.deepEqual(navigated, []);
  });
});

describe("/me and the session", () => {
  afterEach(() => forgetSession());

  test("parseMe accepts the contract and refuses anything else", () => {
    assert.deepEqual(parseMe({ actor: "human:priya", auth_required: true }), {
      actor: "human:priya",
      auth_required: true,
    });
    assert.deepEqual(parseMe({ actor: null, auth_required: false }), {
      actor: null,
      auth_required: false,
    });
    assert.throws(() => parseMe({ actor: null }));
    assert.throws(() => parseMe({ actor: 7, auth_required: true }));
    assert.throws(() => parseMe(null));
  });

  test("redirectForSession sends an anonymous user to sign in only when auth is required", () => {
    assert.equal(
      redirectForSession({ actor: null, auth_required: false }, "/"),
      null,
    );
    assert.equal(
      redirectForSession({ actor: "human:priya", auth_required: true }, "/"),
      null,
    );
    assert.equal(
      redirectForSession(
        { actor: null, auth_required: true },
        "/projects/p1/export",
      ),
      "/sign-in?next=%2Fprojects%2Fp1%2Fexport",
    );
    assert.equal(
      redirectForSession({ actor: null, auth_required: true }, "/sign-in"),
      null,
    );
  });

  test("currentActor is the signed-in actor", () => {
    rememberSession({ actor: "human:priya", auth_required: true });
    assert.equal(currentActor(), "human:priya");
  });

  test("the placeholder is used only when auth is not required (or not yet known)", () => {
    assert.equal(actorFor(null), REVIEWER_PLACEHOLDER);
    assert.equal(
      actorFor({ actor: null, authRequired: false }),
      REVIEWER_PLACEHOLDER,
    );
    assert.throws(
      () => actorFor({ actor: null, authRequired: true }),
      /not signed in/,
    );
  });
});

// --- the client, against a recorded fetch -------------------------------------------

interface Sent {
  url: string;
  headers: Record<string, string> | undefined;
  isFormData: boolean;
}

describe("client", () => {
  const realFetch = globalThis.fetch;
  let sent: Sent[] = [];
  let status = 200;
  let body: unknown = {};
  let unauthenticatedCalls = 0;
  let rejectedCalls = 0;
  let token: string | null = "tok-9";

  beforeEach(() => {
    sent = [];
    status = 200;
    body = {};
    unauthenticatedCalls = 0;
    rejectedCalls = 0;
    token = "tok-9";
    setAuthHooks({
      getToken: () => token,
      onUnauthenticated: () => {
        unauthenticatedCalls += 1;
      },
      onTokenRejected: () => {
        rejectedCalls += 1;
        token = null;
      },
    });
    globalThis.fetch = (async (
      input: string | URL | Request,
      init?: RequestInit,
    ) => {
      sent.push({
        url: String(input),
        headers: init?.headers as Record<string, string> | undefined,
        isFormData: init?.body instanceof FormData,
      });
      const text = body === undefined ? "" : JSON.stringify(body);
      const currentStatus = typeof status === "number" ? status : 200;
      return {
        ok: currentStatus >= 200 && currentStatus < 300,
        status: currentStatus,
        statusText: "",
        json: async () => JSON.parse(text),
        text: async () => text,
        blob: async () => new Blob([text]),
      } as unknown as Response;
    }) as typeof fetch;
  });

  afterEach(() => {
    globalThis.fetch = realFetch;
    setAuthHooks();
  });

  test("adds the bearer header to GET, POST, the blob export and multipart uploads", async () => {
    await apiGet("/projects/p1/flow");
    await apiPost("/projects/p1/flow/approve", { version_no: 1 });
    await apiGetBlob("/projects/p1/tests/export");
    const form = new FormData();
    form.append("project_id", "p1");
    await demoPostForm("/ingest/file", form);

    assert.equal(sent.length, 4);
    for (const request of sent) {
      assert.equal(request.headers?.Authorization, "Bearer tok-9", request.url);
    }
    assert.equal(sent[1].headers?.["Content-Type"], "application/json");
    // The browser must set a multipart boundary itself.
    assert.equal(sent[3].isFormData, true);
    assert.equal(sent[3].headers?.["Content-Type"], undefined);
  });

  test("sends no Authorization header when nobody is signed in", async () => {
    token = null;
    await apiGet("/projects/p1/flow");
    assert.equal(sent[0].headers, undefined);
  });

  test("a 401 calls the sign-out hook once and still throws the backend error", async () => {
    status = 401;
    body = {
      detail: {
        code: "unauthenticated",
        message: "Missing or invalid API token.",
      },
    };
    await assert.rejects(apiGet("/projects/p1/flow"), (err: unknown) => {
      assert.ok(err instanceof ApiError);
      assert.equal(err.status, 401);
      return true;
    });
    assert.equal(unauthenticatedCalls, 1);
  });

  test("a 401 from the blob export signs out too", async () => {
    status = 401;
    body = { detail: { code: "unauthenticated", message: "nope" } };
    await assert.rejects(apiGetBlob("/projects/p1/tests/export"), ApiError);
    assert.equal(unauthenticatedCalls, 1);
  });

  test("other errors do not sign out", async () => {
    status = 403;
    body = { detail: { code: "forbidden", message: "no" } };
    await assert.rejects(apiGet("/x"), ApiError);
    assert.equal(unauthenticatedCalls, 0);
  });

  test("loadSession drops a rejected token and asks /me again without it", async () => {
    let calls = 0;
    globalThis.fetch = (async (
      input: string | URL | Request,
      init?: RequestInit,
    ) => {
      calls += 1;
      const headers = init?.headers as Record<string, string> | undefined;
      sent.push({ url: String(input), headers, isFormData: false });
      const authed = Boolean(headers?.Authorization);
      const payload = authed
        ? { detail: { code: "unauthenticated", message: "bad token" } }
        : { actor: null, auth_required: true };
      const text = JSON.stringify(payload);
      return {
        ok: !authed,
        status: authed ? 401 : 200,
        statusText: "",
        json: async () => JSON.parse(text),
        text: async () => text,
      } as unknown as Response;
    }) as typeof fetch;

    const me = await loadSession();
    assert.deepEqual(me, { actor: null, auth_required: true });
    assert.equal(calls, 2);
    assert.equal(sent[0].url, "/api/v1/me");
    assert.equal(rejectedCalls, 1);
    // `/me` reports the 401 to its caller instead of redirecting.
    assert.equal(unauthenticatedCalls, 0);
  });
});

describe("sign-in redirects and acceptance", () => {
  test("the shell waits for the path the redirect lands on", () => {
    const target = redirectForSession(
      { actor: null, auth_required: true },
      "/projects/1?tab=flow",
    );
    assert.ok(target);
    assert.equal(arrivalPath(target), "/sign-in");
    assert.equal(arrivalPath("/projects/1#x"), "/projects/1");
  });

  test("a submitted token must name an actor, with auth on or off", () => {
    assert.equal(signInAccepted({ actor: null, auth_required: false }), false);
    assert.equal(signInAccepted({ actor: null, auth_required: true }), false);
    assert.equal(
      signInAccepted({ actor: "human:priya", auth_required: false }),
      true,
    );
  });
});
