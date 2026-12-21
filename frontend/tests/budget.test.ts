/* ================================================================
   Regression tests for how money is worded.

   The requirement these pin: the UI must distinguish an
   application-estimated cost from actual provider billing, and must not
   present an advisory balance as a guaranteed spending cap. This
   deployment deliberately runs with `LLM_BUDGET_ENFORCED=false`, so the
   advisory wording is the live case, not an edge case.
   ================================================================ */

import { test } from 'node:test';
import assert from 'node:assert/strict';

import {
  budgetLevels,
  describeRemaining,
  describeSpend,
  formatMoney,
} from '../src/lib/budget.ts';
import type { BudgetReport, BudgetStatus } from '../src/types/index.ts';

const ADVISORY: BudgetStatus = {
  enabled: true,
  enforced: false,
  currency: 'INR',
  cost_basis:
    'Estimated by this application from recorded token counts; not the provider invoice.',
  safe_remaining: 3.8,
  deployment: {
    scope: 'deployment',
    cost: 389.76,
    cost_reserved: 6.44,
    calls_made: 71,
    calls_allowed: 200,
    input_tokens: 412_000,
    output_tokens: 98_000,
  },
  project: {
    scope: 'project',
    cost: 6.85,
    cost_reserved: 0,
    calls_made: 4,
    calls_allowed: 50,
    input_tokens: 16_000,
    output_tokens: 11_000,
  },
  run_ceiling: 25,
  safety_reserve: 0,
  configured_safety_reserve: 10,
  pricing_configured: true,
};

test('with enforcement off the balance is advisory, explicitly not a cap', () => {
  const remaining = describeRemaining(ADVISORY);
  assert.equal(remaining.value, '₹3.80');
  assert.equal(remaining.label, 'Advisory balance');
  assert.match(remaining.caveat, /not a spending cap/i);
  assert.match(remaining.caveat, /no ceiling will refuse a call/i);
  // The limits that do still apply are named, so "advisory" is not read
  // as "unbounded".
  assert.match(remaining.caveat, /Call, token and input-size limits still apply/i);
});

test('with enforcement on the balance is a refusal threshold, still an estimate', () => {
  const remaining = describeRemaining({ ...ADVISORY, enforced: true, safety_reserve: 10 });
  assert.equal(remaining.label, 'Remaining before a call is refused');
  assert.match(remaining.caveat, /may refuse a call/i);
  assert.match(remaining.caveat, /not the provider/i);
});

test('with the ledger off there is no balance to report, rather than zero', () => {
  const remaining = describeRemaining({ ...ADVISORY, enabled: false });
  assert.equal(remaining.value, '—');
  assert.equal(remaining.label, 'Not measured');
  assert.match(remaining.caveat, /neither recorded nor limited/i);
});

test("a run's spend carries the backend's own cost_basis sentence", () => {
  const report: BudgetReport = {
    cost_basis: 'application-estimated from recorded tokens, not provider-billed',
    run: {
      scope: 'run',
      cost: 2.08,
      calls_made: 1,
      calls_allowed: 2,
      input_tokens: 8500,
      output_tokens: 4200,
    },
    project: { cost: 6.85 },
    deployment: { cost: 396.61 },
    safe_remaining: 3.8,
  };

  const spend = describeSpend(report);
  assert.ok(spend);
  const byLabel = Object.fromEntries(spend.rows.map((r) => [r.label, r.value]));
  assert.equal(byLabel['This run (estimated)'], '₹2.08');
  assert.equal(byLabel['Provider calls this run'], '1 of 2');
  assert.equal(byLabel['Tokens this run'], '8500 in / 4200 out');
  assert.equal(byLabel['This project, cumulative'], '₹6.85');
  assert.equal(byLabel['Deployment, cumulative'], '₹396.61');
  assert.equal(byLabel['Advisory remaining'], '₹3.80');
  assert.equal(spend.basis, report.cost_basis);
});

test('an absent budget block is absence, not zero', () => {
  assert.equal(describeSpend(null), null);
  assert.equal(describeSpend(undefined), null);
  // Reporting is best-effort on the backend and must never fail a run
  // that already succeeded, so an empty block is normal.
  assert.equal(describeSpend({}), null);
});

test('a budget block without cost_basis still says it is an estimate', () => {
  const spend = describeSpend({ run: { cost: 1.5 } });
  assert.ok(spend);
  assert.match(spend.basis, /not the provider/i);
  assert.match(spend.basis, /Google Cloud billing/i);
});

test('the levels are reported separately, including held reservations', () => {
  const levels = budgetLevels(ADVISORY);
  assert.equal(levels.length, 2);
  assert.match(levels[0].name, /Deployment/);
  assert.equal(levels[1].name, 'This project');

  const deployment = Object.fromEntries(levels[0].rows.map((r) => [r.label, r.value]));
  assert.equal(deployment['Estimated spend'], '₹389.76');
  // The reservations held by calls whose outcome was never known are
  // dead weight in the ceiling, and are shown rather than folded in.
  assert.equal(deployment['Held by reservations'], '₹6.44');
  assert.equal(deployment.Calls, '71 of 200');

  const project = Object.fromEntries(levels[1].rows.map((r) => [r.label, r.value]));
  assert.equal(project['Estimated spend'], '₹6.85');
  assert.equal(project['Held by reservations'], undefined);
});

test('a project with no ledger row yields no project section', () => {
  const levels = budgetLevels({ ...ADVISORY, project: null });
  assert.equal(levels.length, 1);
});

test('formatMoney is explicit about currency and missing values', () => {
  assert.equal(formatMoney(3.8), '₹3.80');
  assert.equal(formatMoney(0), '₹0.00');
  assert.equal(formatMoney(12, 'USD'), 'USD 12.00');
  assert.equal(formatMoney(null), '—');
});
