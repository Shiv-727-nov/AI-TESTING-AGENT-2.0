/* ================================================================
   Budget and LLM configuration — the cost checkpoint.

     GET /api/v1/budget                      deployment-wide
     GET /api/v1/projects/{id}/budget        one project, beside the total
     GET /api/v1/llm/configuration           model, endpoint, ceilings

   All three are read-only, free, secret-free and safe to call when the
   budget is already spent. None of them reserves, charges or contacts a
   provider, so a screen may load them on mount.

   None of these was wired into the UI before, which meant the two paid
   steps were offered with no way to see what was left first.

   **Every figure is this application's own estimate, never an invoice.**
   `cost_basis` says so in each payload, and the UI is required to repeat
   it: the backend computes cost from token counts the provider reported
   against a rate card in configuration, and cannot see cache discounts,
   preview pricing, exchange-rate movement, or any call made before the
   ledger existed.
   ================================================================ */

import { ApiError, apiGet } from '../client';
import type { BudgetStatus, LLMConfiguration } from '../../types';

export async function getDeploymentBudget(): Promise<BudgetStatus> {
  return apiGet<BudgetStatus>('/budget');
}

/** `null` when the project does not exist. */
export async function getProjectBudget(projectId: string): Promise<BudgetStatus | null> {
  try {
    return await apiGet<BudgetStatus>(`/projects/${projectId}/budget`);
  } catch (err) {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  }
}

export async function getLLMConfiguration(): Promise<LLMConfiguration> {
  return apiGet<LLMConfiguration>('/llm/configuration');
}

/**
 * Whether a ceiling can actually refuse a call.
 *
 * `enabled` and `enforced` are different promises and reading one for
 * the other is how an advisory number comes to look like a guarantee.
 * `enabled: true, enforced: false` — this deployment's deliberate
 * setting — means spend is measured and reported truthfully while
 * nothing will stop a call from exceeding any of it.
 */
export function enforcementSummary(status: BudgetStatus): {
  label: string;
  tone: 'success' | 'warning' | 'neutral';
  explanation: string;
} {
  if (!status.enabled) {
    return {
      label: 'Not measured',
      tone: 'neutral',
      explanation:
        'The ledger is off, so spend is neither recorded nor limited. Nothing here can be relied on as a total.',
    };
  }
  if (!status.enforced) {
    return {
      label: 'Advisory only',
      tone: 'warning',
      explanation:
        'Spend is measured and the figures below are real, but no ceiling will refuse a call. These are advisory numbers, not a spending cap.',
    };
  }
  return {
    label: 'Enforced',
    tone: 'success',
    explanation:
      'A ceiling may refuse a call before it is made. The figures below are still this application’s estimate, not the provider’s invoice.',
  };
}
