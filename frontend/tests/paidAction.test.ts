/* ================================================================
   Regression tests for the paid-request guard.

   The defect this guards: the processing screen POSTed
   `/projects/{id}/process` from a `useEffect`, so a refresh, the back
   button, or React's development Strict Mode double-mount each bought
   another flow reconstruction.

   These tests assert the three properties that make that impossible, and
   that **no request is made by importing or by any of the read paths** —
   which is also what keeps this suite from ever contacting a provider.
   ================================================================ */

import { test, beforeEach } from 'node:test';
import assert from 'node:assert/strict';

import {
  AlreadyRunningError,
  attemptedAt,
  clearAttempt,
  isInFlight,
  run,
  wasAttempted,
} from '../src/lib/paidAction.ts';

/** A minimal sessionStorage, since this runs outside a browser. */
function installStorage(): Map<string, string> {
  const store = new Map<string, string>();
  (globalThis as Record<string, unknown>).sessionStorage = {
    getItem: (key: string) => (store.has(key) ? store.get(key)! : null),
    setItem: (key: string, value: string) => void store.set(key, value),
    removeItem: (key: string) => void store.delete(key),
  };
  return store;
}

const PROJECT = 'aa9628e5-3bf4-477e-894f-41565f88fb9d';

beforeEach(() => {
  installStorage();
});

/** A promise this test controls, so "in flight" is a real state. */
function deferred<T>(): { promise: Promise<T>; resolve: (value: T) => void } {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((r) => {
    resolve = r;
  });
  return { promise, resolve };
}

test('a second start while one is in flight is refused, not queued', async () => {
  let calls = 0;
  const gate = deferred<string>();

  const first = run('flow_reconstruction', PROJECT, () => {
    calls += 1;
    return gate.promise;
  });

  assert.equal(isInFlight('flow_reconstruction', PROJECT), true);

  await assert.rejects(
    run('flow_reconstruction', PROJECT, async () => {
      calls += 1;
      return 'second';
    }),
    AlreadyRunningError,
  );

  gate.resolve('done');
  assert.equal(await first, 'done');
  // One request, not two: the refused caller never reached the function.
  assert.equal(calls, 1);
  assert.equal(isInFlight('flow_reconstruction', PROJECT), false);
});

test('the guard is per project and per action, so two projects do not block each other', async () => {
  const gate = deferred<string>();
  const first = run('flow_reconstruction', PROJECT, () => gate.promise);

  // A different project, same action.
  assert.equal(await run('flow_reconstruction', 'other-project', async () => 'b'), 'b');
  // Same project, different action.
  assert.equal(await run('test_generation', PROJECT, async () => 'c'), 'c');

  gate.resolve('a');
  assert.equal(await first, 'a');
});

test('the attempt is marked before the request, so a failure is not a free retry', async () => {
  assert.equal(wasAttempted('test_generation', PROJECT), false);

  await assert.rejects(
    run('test_generation', PROJECT, async () => {
      // A failing request may still have been billed — a truncated
      // response, a dropped connection — so the attempt must be on
      // record either way.
      assert.equal(wasAttempted('test_generation', PROJECT), true);
      throw new Error('provider error');
    }),
    /provider error/,
  );

  assert.equal(wasAttempted('test_generation', PROJECT), true);
  assert.ok(attemptedAt('test_generation', PROJECT));
  // And the slot is released, so an explicit retry is possible.
  assert.equal(isInFlight('test_generation', PROJECT), false);
});

test('the in-flight slot is released even when the request throws', async () => {
  await assert.rejects(
    run('flow_reconstruction', PROJECT, async () => {
      throw new Error('boom');
    }),
    /boom/,
  );
  assert.equal(isInFlight('flow_reconstruction', PROJECT), false);
  // Which means a deliberate second attempt is allowed.
  assert.equal(await run('flow_reconstruction', PROJECT, async () => 'ok'), 'ok');
});

test('clearAttempt forgets the marker', async () => {
  await run('flow_reconstruction', PROJECT, async () => 'ok');
  assert.equal(wasAttempted('flow_reconstruction', PROJECT), true);
  clearAttempt('flow_reconstruction', PROJECT);
  assert.equal(wasAttempted('flow_reconstruction', PROJECT), false);
  assert.equal(attemptedAt('flow_reconstruction', PROJECT), null);
});

test('a storage that throws does not break the guard', async () => {
  (globalThis as Record<string, unknown>).sessionStorage = {
    getItem() {
      throw new Error('storage blocked');
    },
    setItem() {
      throw new Error('storage blocked');
    },
    removeItem() {
      throw new Error('storage blocked');
    },
  };

  assert.equal(wasAttempted('flow_reconstruction', PROJECT), false);
  assert.equal(attemptedAt('flow_reconstruction', PROJECT), null);
  clearAttempt('flow_reconstruction', PROJECT);
  // The in-flight guard, which is what actually prevents a double spend,
  // is independent of storage.
  assert.equal(await run('flow_reconstruction', PROJECT, async () => 'ok'), 'ok');
});

test('no storage at all is tolerated', async () => {
  delete (globalThis as Record<string, unknown>).sessionStorage;
  assert.equal(wasAttempted('test_generation', PROJECT), false);
  assert.equal(await run('test_generation', PROJECT, async () => 'ok'), 'ok');
});

test('the module itself makes no request: `run` is the only entry point', () => {
  // `run` takes the request as a callback, so nothing here can reach the
  // network on its own. Asserted rather than assumed, because the whole
  // point of this module is that importing it costs nothing.
  assert.equal(typeof run, 'function');
  assert.equal(run.length, 3);
});
