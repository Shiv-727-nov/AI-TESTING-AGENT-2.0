/* ================================================================
   Reading the budget payloads without overstating what they are.

   Two rules this module exists to keep:

   1. **An estimate is not an invoice.** Every figure the backend
      reports is computed by `app.llm.pricing` from token counts the
      provider reported, against a rate card in configuration. It cannot
      see cache discounts, preview-model pricing, exchange-rate movement,
      or any call made before the ledger existed. The payload says so in
      `cost_basis`, and anything rendering a number has to carry that
      sentence with it.

   2. **An advisory balance is not a spending cap.** `enabled` and
      `enforced` are separate: with `LLM_BUDGET_ENFORCED=false` — which
      is this deployment's deliberate setting — spend is measured and the
      numbers are true, and *nothing will refuse a call*. The call,
      token and input-size limits still apply; the monetary ceiling does
      not.

   Pure: type-only imports, no fetch, no React.
   ================================================================ */

import type { BudgetReport, BudgetStatus } from '../types';

export interface SpendRow {
  label: string;
  value: string;
}

export interface SpendSummary {
  rows: SpendRow[];
  /** The `cost_basis` sentence, or a stand-in that says the same thing. */
  basis: string;
}

const DEFAULT_BASIS =
  'Application-estimated from recorded token counts, not the provider’s invoice. Google Cloud billing is the only authority on what was billed.';

function num(value: unknown): number | null {
  return typeof value === 'number' && Number.isFinite(value) ? value : null;
}

function int(value: unknown): number | null {
  const n = num(value);
  return n === null ? null : Math.round(n);
}

export function formatMoney(value: number | null, currency = 'INR'): string {
  if (value === null) return '—';
  const symbol = currency === 'INR' ? '₹' : `${currency} `;
  return `${symbol}${value.toFixed(2)}`;
}

function level(
  envelope: Record<string, unknown> | null | undefined,
): { cost: number | null; calls: string | null; tokens: string | null } {
  if (!envelope) return { cost: null, calls: null, tokens: null };
  const made = int(envelope.calls_made);
  const allowed = int(envelope.calls_allowed);
  const input = int(envelope.input_tokens);
  const output = int(envelope.output_tokens);
  return {
    cost: num(envelope.cost),
    calls:
      made === null
        ? null
        : allowed === null
          ? `${made}`
          : `${made} of ${allowed}`,
    tokens:
      input === null && output === null
        ? null
        : `${input ?? 0} in / ${output ?? 0} out`,
  };
}

/**
 * The `budget` block of a reconstruction or generation response, as rows
 * a card can render.
 *
 * Returns `null` when the backend omitted the block — reporting is
 * best-effort there and must never fail a run that already succeeded, so
 * its absence is normal and is shown as absence rather than as zero.
 */
export function describeSpend(
  report: BudgetReport | null | undefined,
): SpendSummary | null {
  if (!report) return null;

  const rows: SpendRow[] = [];
  const run = level(report.run as Record<string, unknown> | null);
  const deployment = level(report.deployment as Record<string, unknown> | null);
  const project = level(report.project as Record<string, unknown> | null);

  if (run.cost !== null) rows.push({ label: 'This run (estimated)', value: formatMoney(run.cost) });
  if (run.calls) rows.push({ label: 'Provider calls this run', value: run.calls });
  if (run.tokens) rows.push({ label: 'Tokens this run', value: run.tokens });
  if (project.cost !== null) {
    rows.push({ label: 'This project, cumulative', value: formatMoney(project.cost) });
  }
  if (deployment.cost !== null) {
    rows.push({ label: 'Deployment, cumulative', value: formatMoney(deployment.cost) });
  }
  const safe = num(report.safe_remaining);
  if (safe !== null) {
    rows.push({ label: 'Advisory remaining', value: formatMoney(safe) });
  }

  if (rows.length === 0) return null;
  return {
    rows,
    basis: typeof report.cost_basis === 'string' ? report.cost_basis : DEFAULT_BASIS,
  };
}

/**
 * How a remaining balance should be *worded*, given whether any ceiling
 * can actually refuse a call.
 *
 * With enforcement off there is no cap, so the number must not be called
 * one. This returns the wording rather than letting each screen invent
 * its own.
 */
export function describeRemaining(status: BudgetStatus): {
  value: string;
  label: string;
  caveat: string;
} {
  const value = formatMoney(status.safe_remaining, status.currency);
  if (!status.enabled) {
    return {
      value: '—',
      label: 'Not measured',
      caveat:
        'The ledger is off: spend is neither recorded nor limited, so there is no balance to report.',
    };
  }
  if (!status.enforced) {
    return {
      value,
      label: 'Advisory balance',
      caveat:
        'Not a spending cap. With enforcement off, no ceiling will refuse a call — this is what the ledger has measured, nothing more. Call, token and input-size limits still apply.',
    };
  }
  return {
    value,
    label: 'Remaining before a call is refused',
    caveat:
      'A ceiling may refuse a call before it is made. Still an application estimate, not the provider’s invoice.',
  };
}

/** The deployment / project / run levels as rows, for the budget screen. */
export function budgetLevels(status: BudgetStatus): {
  name: string;
  rows: SpendRow[];
}[] {
  const sections: { name: string; rows: SpendRow[] }[] = [];

  const add = (name: string, envelope: Record<string, unknown> | null | undefined) => {
    if (!envelope) return;
    const parsed = level(envelope);
    const rows: SpendRow[] = [];
    if (parsed.cost !== null) {
      rows.push({ label: 'Estimated spend', value: formatMoney(parsed.cost, status.currency) });
    }
    const reserved = num(envelope.cost_reserved);
    if (reserved !== null && reserved !== 0) {
      rows.push({
        label: 'Held by reservations',
        value: formatMoney(reserved, status.currency),
      });
    }
    if (parsed.calls) rows.push({ label: 'Calls', value: parsed.calls });
    if (parsed.tokens) rows.push({ label: 'Tokens', value: parsed.tokens });
    const scope = envelope.scope ?? envelope.level;
    if (typeof scope === 'string') rows.push({ label: 'Scope', value: scope });
    if (rows.length > 0) sections.push({ name, rows });
  };

  add('Deployment — every project, ever', status.deployment);
  add('This project', status.project);
  return sections;
}
