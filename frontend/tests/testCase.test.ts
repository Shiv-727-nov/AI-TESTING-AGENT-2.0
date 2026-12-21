/* ================================================================
   Regression tests for the widened test contracts.

   Two defects these pin:

   1. The developer table used `function_under_test` as its title, and
      that field became nullable — so a case that has not inspected code
      rendered as an empty cell.
   2. An edit rebuilt from the table's own row shape would have dropped
      every field the table does not render (`objective`, `assertions`,
      `risk`, `test_type`, `behavior_support`, `tags`, `source_refs`, …).
      `TestSuite` forbids unknown keys and the edit path refuses an edit
      that drops source refs the parent carried, so such an edit would
      either be refused with `dropped_refs` or destroy the fields.
   ================================================================ */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  applyQaEdit,
  applyUnitEdit,
  behaviorSupportLabel,
  caseCategories,
  describeStep,
  describeUnitTest,
  expectedOutcomes,
  linesToSteps,
  stepsToLines,
  withQaCase,
  withUnitCase,
} from '../src/lib/testCase.ts';
import type { QATestCase, TestSuite, UnitTestCase } from '../src/types/index.ts';

/** A case carrying every field the current contract added. */
const FULL_QA: QATestCase = {
  test_id: 'TC-012',
  title: 'Locked account refuses a valid password',
  objective: 'Verify the lockout rule holds for the whole cooldown window',
  requirement_reference: 'REQ-AUTH-07',
  application_area: 'authentication',
  category: 'negative',
  test_type: ['negative', 'security', 'business_rule'],
  behavior_support: 'explicit',
  test_level: 'UI',
  screen_id: 'S-01',
  preconditions: ['an account locked less than five minutes ago'],
  test_data: {
    description: 'a locked account and its correct password',
    values: { attempts: 3, cooldown_minutes: 5 },
    secret_references: ['fixture:locked_account_password'],
  },
  steps: [
    { step_number: 1, action: 'Open the sign-in screen', target: null, test_data: null },
    {
      step_number: 2,
      action: 'Enter the correct password',
      target: 'Password field',
      test_data: '  Test@Example.com  ',
    },
    { step_number: 3, action: 'Press Sign in', target: 'Sign in button', test_data: null },
  ],
  expected_result: 'The field stays locked and the countdown is still visible',
  expected_results: [
    'The field stays locked and the countdown is still visible',
    'No session is created',
  ],
  assertions: [
    { assertion: 'The lockout message is shown', verification_method: 'UI text' },
    { assertion: 'The URL does not change', verification_method: 'URL' },
  ],
  priority: 'high',
  risk: {
    impact: 'An attacker could brute-force within the cooldown',
    likelihood: 'Low but exploited systematically',
    rationale: 'The source states the cooldown explicitly',
  },
  evidence_required: ['screenshot'],
  cleanup: [],
  automation: { automatable: null, suggested_tool: null, automation_notes: null },
  tags: ['auth', 'lockout'],
  status: 'NOT_RUN',
  actual_result: null,
  failure_classification: null,
  notes: ['The cooldown length is configurable'],
  source_refs: [
    { segment_id: 'doc1-s0004', confidence: 'explicit', start_char: 10, end_char: 48 },
    {
      segment_id: 'doc1-s0005',
      confidence: 'inferred',
      inference_reason: 'The cooldown follows from the retry limit',
      asserted_by: ['test_generation'],
    },
  ],
};

const UNGROUNDED_DEV: UnitTestCase = {
  test_id: 'UT-004',
  title: 'The cooldown comparison is inclusive at the boundary',
  component: null,
  function_under_test: null,
  framework: null,
  grounding: 'discovery_required',
  file_path_hint: null,
  setup: [],
  assertions: ['the comparison is <= rather than <'],
  mocks_needed: [],
  screen_id: 'S-01',
  status: 'NOT_RUN',
  source_refs: [{ segment_id: 'doc1-s0005', confidence: 'explicit' }],
};

// --- display ------------------------------------------------------------------

test(
  'a developer case with no implementation names falls back to its title ' +
    '(previously rendered as an empty cell)',
  () => {
    const described = describeUnitTest(UNGROUNDED_DEV);
    assert.equal(described.primary, UNGROUNDED_DEV.title);
    assert.equal(described.secondary, null);
    assert.equal(described.grounded, false);
  },
);

test('a grounded developer case shows the qualified name and its title', () => {
  const described = describeUnitTest({
    ...UNGROUNDED_DEV,
    component: 'PricingEngine',
    function_under_test: 'calculateDisplayedPrice',
    framework: 'jest',
    grounding: 'inspected',
  });
  assert.equal(described.primary, 'PricingEngine.calculateDisplayedPrice');
  assert.equal(described.secondary, UNGROUNDED_DEV.title);
  assert.equal(described.grounded, true);
});

test('a partial developer case uses whichever name it has', () => {
  assert.equal(
    describeUnitTest({ ...UNGROUNDED_DEV, function_under_test: 'applyCooldown' }).primary,
    'applyCooldown',
  );
  assert.equal(
    describeUnitTest({ ...UNGROUNDED_DEV, component: 'AuthService' }).primary,
    'AuthService',
  );
});

test('every applicable category is shown, primary first', () => {
  assert.deepEqual(caseCategories(FULL_QA), ['negative', 'security', 'business_rule']);
});

test('a case with no test_type reads as its single category', () => {
  const single = { ...FULL_QA, test_type: undefined };
  assert.deepEqual(caseCategories(single), ['negative']);
  assert.deepEqual(caseCategories({ ...FULL_QA, test_type: [] }), ['negative']);
});

test('expectedOutcomes prefers the canonical list and falls back to the prose', () => {
  assert.equal(expectedOutcomes(FULL_QA).length, 2);
  assert.deepEqual(expectedOutcomes({ ...FULL_QA, expected_results: undefined }), [
    FULL_QA.expected_result,
  ]);
});

test('behavior_support is labelled, and absence is absence rather than a default', () => {
  assert.equal(behaviorSupportLabel(FULL_QA)?.label, 'stated by source');
  assert.equal(behaviorSupportLabel({ ...FULL_QA, behavior_support: 'derived' })?.label, 'derived');
  assert.equal(
    behaviorSupportLabel({ ...FULL_QA, behavior_support: 'clarification_required' })?.label,
    'needs clarification',
  );
  assert.equal(behaviorSupportLabel({ ...FULL_QA, behavior_support: null }), null);
  assert.equal(behaviorSupportLabel({ ...FULL_QA, behavior_support: undefined }), null);
});

test('a step renders its number, target and input', () => {
  assert.equal(
    describeStep(FULL_QA.steps[1], 1),
    '2. Enter the correct password → Password field [  Test@Example.com  ]',
  );
  assert.equal(describeStep({ action: 'Scroll down' }, 4), '5. Scroll down');
});

// --- editing ------------------------------------------------------------------

test('editing a QA case keeps every field the editor does not show', () => {
  const edited = applyQaEdit(FULL_QA, {
    title: 'Locked account still refuses a valid password',
    expected_result: 'The field stays locked',
    priority: 'critical',
  });

  assert.equal(edited.title, 'Locked account still refuses a valid password');
  assert.equal(edited.priority, 'critical');

  // Everything the panel does not render survives, byte for byte.
  assert.deepEqual(edited.source_refs, FULL_QA.source_refs);
  assert.deepEqual(edited.assertions, FULL_QA.assertions);
  assert.deepEqual(edited.risk, FULL_QA.risk);
  assert.deepEqual(edited.test_data, FULL_QA.test_data);
  assert.deepEqual(edited.tags, FULL_QA.tags);
  assert.deepEqual(edited.notes, FULL_QA.notes);
  assert.equal(edited.objective, FULL_QA.objective);
  assert.equal(edited.requirement_reference, FULL_QA.requirement_reference);
  assert.equal(edited.behavior_support, FULL_QA.behavior_support);
  assert.equal(edited.test_level, FULL_QA.test_level);
  assert.equal(edited.application_area, FULL_QA.application_area);
  assert.equal(edited.status, 'NOT_RUN');
});

test('rewriting the prose outcome rewrites expected_results[0] and keeps the rest', () => {
  const edited = applyQaEdit(FULL_QA, { expected_result: 'The field stays locked' });
  assert.deepEqual(edited.expected_results, [
    'The field stays locked',
    'No session is created',
  ]);
  // The contract refuses `expected_results[0] !== expected_result`.
  assert.equal(edited.expected_results?.[0], edited.expected_result);
});

test('changing the primary category repoints test_type rather than appending', () => {
  const edited = applyQaEdit(FULL_QA, { category: 'edge' });
  assert.equal(edited.category, 'edge');
  assert.equal(edited.test_type?.[0], 'edge');
  assert.ok(edited.test_type?.includes('security'));
  assert.ok(edited.test_type?.includes('business_rule'));
  // The old primary is not silently kept as a second primary.
  assert.equal(edited.test_type?.filter((c) => c === 'edge').length, 1);
  assert.ok(!edited.test_type?.includes('negative'));
});

test('steps are renumbered from their position, which is the authority', () => {
  const edited = applyQaEdit(FULL_QA, {
    steps: [FULL_QA.steps[2], FULL_QA.steps[0]],
  });
  assert.deepEqual(edited.steps.map((s) => s.step_number), [1, 2]);
  // The target and input of each moved step travel with it.
  assert.equal(edited.steps[0].target, 'Sign in button');
});

test('a step round-trips through the line editor without losing target or input', () => {
  const lines = stepsToLines(FULL_QA.steps);
  assert.deepEqual(lines, [
    'Open the sign-in screen',
    'Enter the correct password',
    'Press Sign in',
  ]);

  lines[1] = 'Enter the correct password again';
  const steps = linesToSteps(lines, FULL_QA.steps);

  assert.equal(steps[1].action, 'Enter the correct password again');
  assert.equal(steps[1].target, 'Password field');
  // The padded input is preserved exactly: it is what the case tests.
  assert.equal(steps[1].test_data, '  Test@Example.com  ');
  assert.deepEqual(steps.map((s) => s.step_number), [1, 2, 3]);
});

test('a blank line is dropped rather than sent as an empty action', () => {
  const steps = linesToSteps(['Open the screen', '   ', 'Press Sign in'], FULL_QA.steps);
  assert.equal(steps.length, 2);
  assert.deepEqual(steps.map((s) => s.action), ['Open the screen', 'Press Sign in']);
});

test('editing a developer case keeps the fields nothing has inspected', () => {
  const edited = applyUnitEdit(UNGROUNDED_DEV, {
    assertions: ['the comparison is <= rather than <', 'the boundary minute is included'],
  });
  assert.equal(edited.assertions.length, 2);
  assert.equal(edited.component, null);
  assert.equal(edited.function_under_test, null);
  assert.equal(edited.grounding, 'discovery_required');
  assert.deepEqual(edited.source_refs, UNGROUNDED_DEV.source_refs);
});

test('an empty assertion list is refused here rather than sent and rejected', () => {
  assert.throws(
    () => applyUnitEdit(UNGROUNDED_DEV, { assertions: ['', '   '] }),
    /at least one assertion/i,
  );
});

test('replacing a case in a suite leaves every other case untouched', () => {
  const suite: TestSuite = {
    schema_version: 1,
    qa: [FULL_QA, { ...FULL_QA, test_id: 'TC-013' }],
    developer: [UNGROUNDED_DEV],
  };

  const updatedQa = withQaCase(suite, applyQaEdit(FULL_QA, { priority: 'low' }));
  assert.equal(updatedQa.qa[0].priority, 'low');
  assert.equal(updatedQa.qa[1].priority, 'high');
  assert.equal(updatedQa.developer, suite.developer);
  assert.equal(updatedQa.schema_version, 1);

  const updatedDev = withUnitCase(
    suite,
    applyUnitEdit(UNGROUNDED_DEV, { title: 'renamed' }),
  );
  assert.equal(updatedDev.developer[0].title, 'renamed');
  assert.equal(updatedDev.qa, suite.qa);
});

test('deleting a step does not move its data onto the step after it (R-26)', () => {
  const lines = stepsToLines(FULL_QA.steps);
  const without = [lines[0], ...lines.slice(2)];
  const steps = linesToSteps(without, FULL_QA.steps);

  assert.equal(steps.length, FULL_QA.steps.length - 1);
  for (const [i, step] of steps.entries()) {
    const source = FULL_QA.steps.find((s) => s.action === step.action);
    assert.ok(source, 'every kept line is an original step');
    assert.equal(step.target, source.target);
    assert.equal(step.test_data, source.test_data);
    assert.equal(step.step_number, i + 1);
  }
});

test('a new step carries no target or data it was never given (R-26)', () => {
  const lines = ['A brand new first step', ...stepsToLines(FULL_QA.steps)];
  const steps = linesToSteps(lines, FULL_QA.steps);
  assert.equal(steps[0].target, undefined);
  assert.equal(steps[0].test_data, undefined);
  assert.equal(steps[1].target, FULL_QA.steps[0].target);
});

test('step numbers have no gaps after a blank line (R-26)', () => {
  const steps = linesToSteps(['Open the screen', '   ', 'Press Sign in'], FULL_QA.steps);
  assert.deepEqual(steps.map((s) => s.step_number), [1, 2]);
});
