/* ================================================================
   Regression tests for error parsing.

   One test per compatibility defect actually found, each named after
   what used to happen.

   Runner: Node's own (`node --test`), with its TypeScript type
   stripping. No test framework is installed and none is needed — the
   modules under test are pure and import only types.
   ================================================================ */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  diagnosticFromDetails,
  formatLoc,
  parseErrorBody,
  problemsFromDetails,
  statusHint,
} from '../src/api/errors.ts';

test('a plain-string detail is the message', () => {
  const parsed = parseErrorBody(
    { detail: 'project aa9628e5 not found' },
    404,
    'Not Found',
  );
  assert.equal(parsed.message, 'project aa9628e5 not found');
  assert.equal(parsed.code, null);
  assert.deepEqual(parsed.problems, []);
});

test(
  'a traceability 422 keeps its message, code and per-path problems ' +
    '(previously shown as the bare text "422 Unprocessable Content")',
  () => {
    const body = {
      detail: {
        code: 'traceability_error',
        type: 'TraceabilityError',
        message: 'generated flow violates the source traceability contract',
        details: {
          origin: 'ai_generated',
          problem_count: 2,
          problem_kinds: { malformed_segment_id: 1, missing_refs: 1 },
          problems: [
            {
              path: 'screens[0].elements[1]',
              kind: 'malformed_segment_id',
              segment_id: 'segment_id',
              detail: "'segment_id' is not a canonical segment id",
              claim_kind: 'element',
            },
            {
              path: 'screens[2].actions[0]',
              kind: 'missing_refs',
              segment_id: null,
              detail: 'an AI-originated action must cite at least one segment',
              claim_kind: 'action',
            },
          ],
          problems_truncated: false,
        },
      },
    };

    const parsed = parseErrorBody(body, 422, 'Unprocessable Content');

    assert.equal(
      parsed.message,
      'generated flow violates the source traceability contract',
    );
    assert.equal(parsed.code, 'traceability_error');
    assert.equal(parsed.type, 'TraceabilityError');
    assert.equal(parsed.problems.length, 2);

    // The malformed reference the task calls out by name must be
    // reported, with its field path, rather than presented as valid.
    const malformed = parsed.problems[0];
    assert.equal(malformed.path, 'screens[0].elements[1]');
    assert.equal(malformed.kind, 'malformed_segment_id');
    assert.equal(malformed.segment_id, 'segment_id');

    // `details` is kept whole: the message must not cost the payload.
    assert.equal(parsed.details?.problem_count, 2);
  },
);

test('a quality 422 reports quality_problems with their test ids', () => {
  const parsed = parseErrorBody(
    {
      detail: {
        code: 'test_suite_quality_error',
        type: 'TestSuiteQualityError',
        message: 'test suite cannot be approved: it is not executable as written',
        details: {
          problem_count: 1,
          affected_test_ids: ['TC-012'],
          quality_problems: [
            {
              path: 'qa[3].expected_result',
              test_id: 'TC-012',
              kind: 'vague_expected_result',
              detail: '"the system handles this correctly" is not verifiable',
            },
          ],
          problems: ['qa[3].expected_result: not verifiable'],
          problems_truncated: false,
        },
      },
    },
    422,
    'Unprocessable Content',
  );

  assert.equal(parsed.code, 'test_suite_quality_error');
  const quality = parsed.problems.find((p) => p.test_id === 'TC-012');
  assert.ok(quality, 'the per-case quality finding must survive parsing');
  assert.equal(quality.path, 'qa[3].expected_result');
  assert.equal(quality.kind, 'vague_expected_result');
});

test('a budget preflight refusal reports that nothing was spent', () => {
  const parsed = parseErrorBody(
    {
      detail: {
        code: 'budget_exceeded',
        type: 'BudgetExceededError',
        message: "the remaining LLM budget cannot cover this run's whole plan",
        details: {
          stage: 'budget_preflight',
          level: 'deployment',
          nothing_was_spent: true,
          cost_basis: 'application-estimated, not provider-billed',
        },
      },
    },
    422,
    'Unprocessable Content',
  );

  assert.equal(parsed.code, 'budget_exceeded');
  assert.equal(parsed.nothingWasSpent, true);
});

test('a billed failure is reported as billed, so a retry is not offered as free', () => {
  const parsed = parseErrorBody(
    {
      detail: {
        code: 'llm_error',
        type: 'LLMError',
        message: 'the response hit max_output_tokens mid-JSON',
        details: { failure_reason: 'output_truncated', billed: true },
      },
    },
    502,
    'Bad Gateway',
  );
  assert.equal(parsed.nothingWasSpent, false);
  assert.equal(parsed.failureReason, 'output_truncated');
});

test("FastAPI's own 422 array becomes one problem per offending field", () => {
  const parsed = parseErrorBody(
    {
      detail: [
        {
          loc: ['body', 'test_suite', 'qa', 3, 'steps'],
          msg: 'List should have at least 1 item after validation, not 0',
          type: 'too_short',
        },
        {
          loc: ['body', 'base_version_no'],
          msg: 'Input should be greater than or equal to 1',
          type: 'greater_than_equal',
        },
      ],
    },
    422,
    'Unprocessable Content',
  );

  assert.equal(parsed.code, 'request_validation_error');
  assert.equal(parsed.problems.length, 2);
  assert.equal(parsed.problems[0].path, 'test_suite.qa[3].steps');
  assert.equal(parsed.problems[1].path, 'base_version_no');
  assert.match(parsed.message, /at least 1 item/);
});

test('an unreadable body falls back to the status line rather than throwing', () => {
  const parsed = parseErrorBody(null, 500, 'Internal Server Error');
  assert.equal(parsed.message, '500 Internal Server Error');
  assert.equal(parsed.nothingWasSpent, null);
});

test('formatLoc drops the body prefix and indexes arrays', () => {
  assert.equal(formatLoc(['body', 'flow', 'screens', 0, 'name']), 'flow.screens[0].name');
  assert.equal(formatLoc(undefined), '');
  assert.equal(formatLoc(['query', 'version_no']), 'version_no');
});

test('problemsFromDetails reads prompt-ready strings as well as objects', () => {
  const problems = problemsFromDetails({
    problems: ['TC-001 cites no segment', { path: 'qa[0]', kind: 'x', detail: 'y' }],
    unknown_screen_ids: ['S-99'],
  });
  assert.equal(problems.length, 3);
  assert.ok(problems.some((p) => p.detail === 'TC-001 cites no segment'));
  assert.ok(problems.some((p) => p.kind === 'unknown_screen_ids' && p.detail === 'S-99'));
});

test('every status the API uses is explained', () => {
  for (const status of [401, 403, 404, 409, 422, 429, 502, 503, 500]) {
    assert.ok(statusHint(status), `status ${status} must have a hint`);
  }
  assert.match(statusHint(409) ?? '', /newer version/);
  assert.match(statusHint(0) ?? '', /8001/);
  assert.equal(statusHint(200), null);
});

test(
  'a failed reconstruction carries the backend classification and run reference',
  () => {
    const body = {
      detail: {
        code: 'llm_error',
        type: 'LLMError',
        message: 'provider output did not match the requested schema',
        details: {
          run_id: '2007a388-c293-4db6-a371-b7cdd1206a7d',
          failure_reason: 'validation_failed',
          output_problems: [
            {
              path: '',
              type: 'elements_below_recorded_controls',
              message: 'screens[0] declares 14 element(s); 71 were recorded',
              ctx: { screens_short: 16, elements_required: 384 },
            },
          ],
          diagnostic: {
            kind: 'schema_validation',
            summary: "The model's answer arrived complete and did not satisfy the contract.",
            retryable: false,
            repairable: true,
            remediation: ['A bounded repair round can correct this.'],
            evidence: { purpose: 'flow_reconstruction_stage1' },
          },
        },
      },
    };

    const parsed = parseErrorBody(body, 502, 'Bad Gateway');

    assert.equal(parsed.runId, '2007a388-c293-4db6-a371-b7cdd1206a7d');
    assert.equal(parsed.diagnostic?.kind, 'schema_validation');
    assert.equal(parsed.diagnostic?.retryable, false);
    assert.equal(parsed.diagnostic?.repairable, true);
    assert.deepEqual(parsed.diagnostic?.remediation, [
      'A bounded repair round can correct this.',
    ]);
    assert.equal(parsed.problems.length, 1);
    assert.equal(parsed.problems[0].kind, 'elements_below_recorded_controls');
  },
);

test('an error body with no diagnostic is unchanged, not invented', () => {
  const parsed = parseErrorBody(
    { detail: { code: 'llm_error', message: 'upstream exploded', details: {} } },
    502,
    'Bad Gateway',
  );
  assert.equal(parsed.diagnostic, null);
  assert.equal(parsed.runId, null);
  assert.equal(parsed.message, 'upstream exploded');
});

test('a malformed diagnostic is ignored rather than half-rendered', () => {
  assert.equal(diagnosticFromDetails({ diagnostic: 'schema_validation' }), null);
  assert.equal(diagnosticFromDetails({ diagnostic: { kind: 'x' } }), null);
  assert.deepEqual(
    diagnosticFromDetails({
      diagnostic: { kind: 'x', summary: 'y', remediation: ['a', 7] },
    }),
    { kind: 'x', summary: 'y', retryable: false, repairable: false, remediation: ['a'] },
  );
});
