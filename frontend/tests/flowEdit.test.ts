import { test } from 'node:test';
import assert from 'node:assert/strict';

import { withoutElement } from '../src/lib/flowEdit.ts';
import type { Flow } from '../src/types/index.ts';

const FLOW: Flow = {
  schema_version: 1,
  name: 'Login',
  screens: [
    {
      screen_id: 'S-01',
      name: 'Login',
      elements: [
        { element_id: 'EL-1', label: 'Email', element_type: 'text_input', validations: [], source_refs: [] },
        { element_id: 'EL-2', label: 'Sign in', element_type: 'button', validations: [], source_refs: [] },
      ],
      actions: [
        { action_id: 'A-1', description: 'Click Sign in', element_id: 'EL-2', source_refs: [] },
        { action_id: 'A-2', description: 'Type the email', element_id: 'EL-1', source_refs: [] },
      ],
      rules: [],
      source_refs: [],
    },
  ],
} as unknown as Flow;

test('removing an element unlinks the actions that named it (R-28)', () => {
  const { flow, detached } = withoutElement(FLOW, 'S-01', 'EL-2');
  const screen = flow.screens[0];

  assert.equal(detached, 1);
  assert.deepEqual(screen.elements.map((e) => e.element_id), ['EL-1']);
  assert.equal(screen.actions.length, 2, 'the action itself is kept');
  assert.equal(screen.actions[0].element_id, null);
  assert.equal(screen.actions[1].element_id, 'EL-1');
  // No action references an element that is not on the screen.
  const ids = new Set(screen.elements.map((e) => e.element_id));
  for (const action of screen.actions) {
    assert.ok(action.element_id == null || ids.has(action.element_id));
  }
});

test('the original flow is not mutated', () => {
  withoutElement(FLOW, 'S-01', 'EL-2');
  assert.equal(FLOW.screens[0].elements.length, 2);
  assert.equal(FLOW.screens[0].actions[0].element_id, 'EL-2');
});
