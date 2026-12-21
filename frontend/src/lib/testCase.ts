/* ================================================================
   Reading the current test contracts safely, and editing them without
   losing what a screen does not render.

   Two separate jobs, both of which the review screen got wrong:

   1. **Display.** `UnitTestCase.component`, `.function_under_test` and
      `.framework` became nullable when the contract stopped requiring a
      developer case to name an implementation nothing in this pipeline
      has seen. A table reading `function_under_test` as its title put
      `undefined` in the column for every such case. `describeUnitTest`
      is the honest fallback chain.

   2. **Editing.** `TestSuite` sets `extra="forbid"` and the edit path
      additionally refuses an edit that drops source refs the parent
      version carried (`dropped_refs`). So an edit has to be a patch
      *onto the artifact the backend returned*, never a case rebuilt
      from a row shape — rebuilding would drop `objective`,
      `assertions`, `risk`, `test_type`, `behavior_support` and a dozen
      other fields the screen does not show, and either fail validation
      or silently destroy them.

      `applyQaEdit` and `applyUnitEdit` exist so that constraint is
      expressed once, in one tested place.

   Pure: type-only imports, no fetch, no React.
   ================================================================ */

import type {
  QATestCase,
  QATestStep,
  QATestCategory,
  Priority,
  TestSuite,
  UnitTestCase,
} from '../types';

// --- display ------------------------------------------------------------------

/**
 * What to show for a developer case, in order of what it actually knows.
 *
 * `grounding` is reported alongside, because `discovery_required` — the
 * default for every case written without reading code — is the
 * difference between a name that was read and one that was guessed.
 */
export function describeUnitTest(testCase: UnitTestCase): {
  primary: string;
  secondary: string | null;
  grounded: boolean;
} {
  const qualified =
    testCase.component && testCase.function_under_test
      ? `${testCase.component}.${testCase.function_under_test}`
      : testCase.function_under_test || testCase.component || null;
  return {
    primary: qualified ?? testCase.title,
    secondary: qualified ? testCase.title : null,
    grounded: testCase.grounding === 'inspected',
  };
}

/**
 * Every category that applies to a QA case, primary first.
 *
 * `test_type` is filled with `[category]` by the backend when a case
 * does not carry it, so an older artifact reads as the single-category
 * case it actually was. A case that carries both is shown as both:
 * reducing "negative and boundary" to one loses coverage information.
 */
export function caseCategories(testCase: QATestCase): QATestCategory[] {
  const all = testCase.test_type && testCase.test_type.length > 0
    ? testCase.test_type
    : [testCase.category];
  // Primary first, then the rest in their given order, de-duplicated.
  const rest = all.filter((c) => c !== testCase.category);
  return [testCase.category, ...rest];
}

/** `expected_results` is canonical; `expected_result` is its first entry. */
export function expectedOutcomes(testCase: QATestCase): string[] {
  if (testCase.expected_results && testCase.expected_results.length > 0) {
    return testCase.expected_results;
  }
  return [testCase.expected_result];
}

/** One step as a line, with its number and target where it has them. */
export function describeStep(step: QATestStep, index: number): string {
  const number = step.step_number ?? index + 1;
  const target = step.target ? ` → ${step.target}` : '';
  const data = step.test_data ? ` [${step.test_data}]` : '';
  return `${number}. ${step.action}${target}${data}`;
}

/**
 * Whether a case's expected result is a stated fact, a derivation, an
 * exploration or an open question.
 *
 * `null` is the truthful reading for a suite stored before the field
 * existed: it was never asked, and inventing a value would be a claim
 * this project never made.
 */
export function behaviorSupportLabel(testCase: QATestCase): {
  label: string;
  tone: 'success' | 'info' | 'warning' | 'neutral';
} | null {
  switch (testCase.behavior_support) {
    case 'explicit':
      return { label: 'stated by source', tone: 'success' };
    case 'derived':
      return { label: 'derived', tone: 'info' };
    case 'exploratory':
      return { label: 'exploratory', tone: 'warning' };
    case 'clarification_required':
      return { label: 'needs clarification', tone: 'warning' };
    default:
      return null;
  }
}

// --- editing ------------------------------------------------------------------

/** The fields this screen lets a reviewer change on a QA case. */
export interface QaEdit {
  title?: string;
  steps?: QATestStep[];
  expected_result?: string;
  priority?: Priority;
  category?: QATestCategory;
}

/**
 * Apply an edit to one QA case, keeping every field the screen does not
 * touch.
 *
 * Two invariants the backend enforces and this honours rather than
 * discovers through a 422:
 *
 * * `expected_results[0]` must equal `expected_result` — they describe
 *   the same outcome, and two spellings of it would disagree. Changing
 *   the prose therefore rewrites the first entry and leaves the rest.
 * * `test_type` must contain the primary `category`. Changing the
 *   category therefore repoints the first entry rather than appending a
 *   second primary.
 *
 * `step_number` is left to the backend: `steps` is an ordered array and
 * the order is the authority, so re-numbering here could only disagree
 * with the position.
 */
export function applyQaEdit(testCase: QATestCase, edit: QaEdit): QATestCase {
  const next: QATestCase = { ...testCase };

  if (edit.title !== undefined) next.title = edit.title;
  if (edit.priority !== undefined) next.priority = edit.priority;

  if (edit.steps !== undefined) {
    next.steps = edit.steps.map((step, index) => ({
      ...step,
      step_number: index + 1,
    }));
  }

  if (edit.expected_result !== undefined) {
    next.expected_result = edit.expected_result;
    const existing = testCase.expected_results;
    next.expected_results =
      existing && existing.length > 1
        ? [edit.expected_result, ...existing.slice(1)]
        : [edit.expected_result];
  }

  if (edit.category !== undefined && edit.category !== testCase.category) {
    next.category = edit.category;
    const others = (testCase.test_type ?? [testCase.category]).filter(
      (c) => c !== testCase.category && c !== edit.category,
    );
    next.test_type = [edit.category, ...others];
  }

  return next;
}

/** The fields this screen lets a reviewer change on a developer case. */
export interface UnitEdit {
  title?: string;
  setup?: string[];
  assertions?: string[];
  mocks_needed?: string[];
}

/**
 * Apply an edit to one developer case, keeping the rest.
 *
 * `assertions` has `min_length=1` on the contract, so an edit that
 * empties it is refused here rather than sent and rejected — the
 * reviewer gets the reason without a round trip.
 */
export function applyUnitEdit(testCase: UnitTestCase, edit: UnitEdit): UnitTestCase {
  const next: UnitTestCase = { ...testCase };
  if (edit.title !== undefined) next.title = edit.title;
  if (edit.setup !== undefined) next.setup = edit.setup;
  if (edit.mocks_needed !== undefined) next.mocks_needed = edit.mocks_needed;
  if (edit.assertions !== undefined) {
    const kept = edit.assertions.map((a) => a.trim()).filter((a) => a.length > 0);
    if (kept.length === 0) {
      throw new Error(
        'A developer test needs at least one assertion; the contract refuses an empty list.',
      );
    }
    next.assertions = kept;
  }
  return next;
}

/** Replace one QA case in a suite, by id, leaving everything else alone. */
export function withQaCase(suite: TestSuite, updated: QATestCase): TestSuite {
  return {
    ...suite,
    qa: suite.qa.map((c) => (c.test_id === updated.test_id ? updated : c)),
  };
}

/** Replace one developer case in a suite, by id. */
export function withUnitCase(suite: TestSuite, updated: UnitTestCase): TestSuite {
  return {
    ...suite,
    developer: suite.developer.map((c) =>
      c.test_id === updated.test_id ? updated : c,
    ),
  };
}

/**
 * Lines a reviewer can edit, and back again.
 *
 * The step editor is a list of text inputs, so a step has to survive a
 * round trip through a string. `target` and `test_data` are *not*
 * encoded into that string — they would be unparseable back out, and
 * guessing a target from prose is exactly the kind of invention the
 * contract forbids — so they are preserved from the original step.
 */
export function stepsToLines(steps: QATestStep[]): string[] {
  return steps.map((step) => step.action);
}

export function linesToSteps(lines: string[], original: QATestStep[]): QATestStep[] {
  // Each kept line inherits `target` / `test_data` only from the original
  // step it really is (review item R-26). Matching by position alone gave a
  // step the target and data of whichever step used to sit there, so deleting
  // step 2 of 4 moved step 3's data onto step 4 - silently, and the data is
  // what the case tests. Numbering is also recomputed after blank lines are
  // dropped, so it never has gaps.
  const used = new Set<number>();
  const sameCount = lines.length === original.length;

  const claim = (index: number): QATestStep | undefined => {
    used.add(index);
    return original[index];
  };

  const findPrevious = (action: string, index: number): QATestStep | undefined => {
    // 1. Unchanged in place.
    if (original[index]?.action === action && !used.has(index)) return claim(index);
    // 2. Unchanged text that moved (a line above it was added or removed).
    const moved = original.findIndex((step, i) => !used.has(i) && step.action === action);
    if (moved !== -1) return claim(moved);
    // 3. Reworded in place, with no line added or removed: still that step.
    if (sameCount && original[index] && !used.has(index)) return claim(index);
    // 4. A new step. Carrying another step's target or data would invent them.
    return undefined;
  };

  const kept = lines
    .map((line, index) => ({ action: line.trim(), index }))
    .filter(({ action }) => action.length > 0);

  return kept.map(({ action, index }, position) => {
    const previous = findPrevious(action, index);
    return {
      ...(previous ?? {}),
      step_number: position + 1,
      action,
    } as QATestStep;
  });
}
