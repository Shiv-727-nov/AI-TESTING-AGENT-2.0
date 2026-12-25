import test from 'node:test';
import assert from 'node:assert/strict';

import { computeEngineCompletion } from '../src/api/services/feedbackLoopService';

test('computeEngineCompletion blocks when k6 or security is still running', () => {
  const result = computeEngineCompletion({
    summary: { k6_status: 'running', zap_status: 'not_run' },
    engine_executions: [
      { engine: 'playwright', status: 'completed', engine_mode: 'playwright' },
      { engine: 'k6', status: 'running', engine_mode: 'k6_native' },
      { engine: 'zap', status: 'not_run', engine_mode: 'passive_http_audit' },
    ],
    details: {
      playwright: [{ test_id: 'T1', status: 'passed' }],
      k6: { status: 'running' },
      zap: { status: 'not_run' },
    },
  });

  assert.equal(result.all_engines_completed, false);
  assert.deepEqual(result.pending_engines.sort(), ['k6', 'security']);
});

test('computeEngineCompletion passes when all enabled engines finish and skips empty API', () => {
  const result = computeEngineCompletion({
    summary: {
      k6_status: 'passed',
      k6_engine_mode: 'k6_native',
      zap_status: 'completed',
      zap_engine_mode: 'passive_http_audit',
    },
    engine_executions: [
      { engine: 'playwright', status: 'completed', engine_mode: 'playwright' },
      { engine: 'api', status: 'skipped', engine_mode: 'rest_api' },
      { engine: 'k6', status: 'passed', engine_mode: 'k6_native' },
      { engine: 'zap', status: 'completed', engine_mode: 'passive_http_audit' },
    ],
    details: {
      playwright: [{ test_id: 'T1', status: 'failed' }],
      api: { results: [] },
      k6: { status: 'passed' },
      zap: { status: 'completed', findings: [] },
    },
  });

  assert.equal(result.all_engines_completed, true);
  assert.deepEqual(result.pending_engines, []);
  assert.equal(result.engines.api.enabled, false);
  assert.equal(result.engines.api.finished, true);
});

test('computeEngineCompletion stays false on empty report', () => {
  const result = computeEngineCompletion(null);
  assert.equal(result.all_engines_completed, false);
});
