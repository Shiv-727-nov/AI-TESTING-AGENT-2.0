/* ================================================================
   The frontend mirror of `Flow.referenced_segment_ids()`.

   A reference a view forgets to collect shows up in the trace panel as
   "evidence could not be loaded", which looks like a backend fault and
   is not one. The generation schema now requires source references on
   screens *and* their elements, validations, actions and rules, and on
   the navigation edges, so this test walks a flow that has all of them.
   ================================================================ */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import { collectSegmentIds } from '../src/lib/flowEvidence.ts';
import type { Flow } from '../src/types/index.ts';

/** A flow with a reference in every place the contract allows one. */
const FLOW: Flow = {
  schema_version: 1,
  name: 'CampusOne Mini',
  description: 'Sign-in, enrolment and confirmation',
  entry_screen_id: 'S-01',
  source_refs: [{ segment_id: 'flow-root', confidence: 'explicit' }],
  rules: [
    {
      rule_id: 'R-FLOW-1',
      description: 'A session expires after 30 minutes of inactivity',
      source_refs: [{ segment_id: 'flow-rule', confidence: 'explicit' }],
    },
  ],
  navigation: [
    {
      from_screen_id: 'S-01',
      to_screen_id: 'S-02',
      action_id: 'A-SIGNIN',
      condition: 'credentials are valid',
      source_refs: [{ segment_id: 'nav-edge', confidence: 'inferred', inference_reason: 'implied by the outcome' }],
    },
  ],
  screens: [
    {
      screen_id: 'S-01',
      name: 'Sign in',
      description: null,
      source_refs: [{ segment_id: 'screen-1', confidence: 'explicit' }],
      elements: [
        {
          element_id: 'EL-EMAIL',
          label: 'Email',
          element_type: 'text_input',
          required: true,
          source_refs: [{ segment_id: 'element-1', confidence: 'explicit' }],
          validations: [
            {
              description: 'Must be a valid email address',
              kind: 'format',
              error_message: 'Enter a valid email',
              source_refs: [{ segment_id: 'validation-1', confidence: 'explicit' }],
            },
          ],
        },
      ],
      actions: [
        {
          action_id: 'A-SIGNIN',
          description: 'Press Sign in',
          element_id: 'EL-EMAIL',
          outcome: 'The dashboard is shown',
          source_refs: [{ segment_id: 'action-1', confidence: 'explicit' }],
        },
      ],
      rules: [
        {
          rule_id: 'R-S01-1',
          description: 'Three failures lock the field for five minutes',
          source_refs: [{ segment_id: 'screen-rule-1', confidence: 'explicit' }],
        },
      ],
    },
    {
      screen_id: 'S-02',
      name: 'Dashboard',
      description: null,
      source_refs: [{ segment_id: 'screen-2', confidence: 'explicit' }],
      elements: [],
      actions: [],
      rules: [],
    },
  ],
};

test('every place the contract allows a reference is walked', () => {
  const ids = new Set(collectSegmentIds(FLOW));
  for (const expected of [
    'flow-root',
    'flow-rule',
    'nav-edge',
    'screen-1',
    'screen-2',
    'element-1',
    'validation-1',
    'action-1',
    'screen-rule-1',
  ]) {
    assert.ok(ids.has(expected), `${expected} was not collected`);
  }
  assert.equal(ids.size, 9);
});

test('a reference cited twice is collected twice, so callers can de-duplicate', () => {
  const twice: Flow = {
    ...FLOW,
    screens: [
      { ...FLOW.screens[0], source_refs: [{ segment_id: 'flow-root', confidence: 'explicit' }] },
      FLOW.screens[1],
    ],
  };
  const ids = collectSegmentIds(twice);
  assert.equal(ids.filter((id) => id === 'flow-root').length, 2);
  // Which is why the pages pass it through a Set before requesting.
  assert.equal(new Set(ids).size, 8);
});

test('a historical flow with nullable or missing collections does not throw', () => {
  // Older stored artifacts predate some of these arrays being present on
  // every node, and the backend reads them back through a contract that
  // defaults them. The walker tolerates the same absence.
  const sparse = {
    schema_version: 1,
    name: 'Legacy',
    screens: [{ screen_id: 'S-01', name: 'Only screen' }],
  } as unknown as Flow;

  assert.deepEqual(collectSegmentIds(sparse), []);
});

test('a flow with no references at all yields an empty list, not an error', () => {
  const bare: Flow = {
    schema_version: 1,
    name: 'Bare',
    description: null,
    entry_screen_id: null,
    screens: [
      {
        screen_id: 'S-01',
        name: 'Screen',
        description: null,
        elements: [],
        actions: [],
        rules: [],
        source_refs: [],
      },
    ],
    navigation: [],
    rules: [],
    source_refs: [],
  };
  assert.deepEqual(collectSegmentIds(bare), []);
});
