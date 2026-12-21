"use client";
/* ================================================================
   Budget and LLM configuration — the cost checkpoint.

   The workflow this backend serves is two paid steps with a human
   decision between them, and that decision is partly a money decision.
   Three free, read-only endpoints answer it, and none of them was wired
   into the UI before: `GET /api/v1/budget`,
   `GET /api/v1/projects/{id}/budget` and `GET /api/v1/llm/configuration`.

   Two things this page is careful to say, because getting them wrong is
   how an advisory number becomes a promise:

   - **An estimate is not an invoice.** Every figure is computed by the
     application from token counts the provider reported, against a rate
     card in configuration. `cost_basis` is printed, not paraphrased.
   - **`enforced: false` is not a cap.** This deployment deliberately
     runs with `LLM_BUDGET_ENFORCED=false`: spend is measured and the
     figures are real, and no ceiling will refuse a call. The call, token
     and input-size limits still apply, and they are shown separately.

   Nothing on this page writes anything or contacts a provider.
   ================================================================ */

import { useCallback, useEffect, useState } from 'react';
import { useParams, useRouter } from 'next/navigation';
import { Loader, RefreshCw, ShieldAlert, ShieldCheck, Info } from 'lucide-react';

import {
  enforcementSummary,
  getDeploymentBudget,
  getLLMConfiguration,
  getProjectBudget,
} from '../../../../api/services/budgetService';
import { budgetLevels, describeRemaining, formatMoney } from '../../../../lib/budget';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import type { BudgetStatus, LLMConfiguration } from '../../../../types';

function KeyValues({ values }: { values: Record<string, string | number | null | undefined> }) {
  const entries = Object.entries(values).filter(([, v]) => v !== null && v !== undefined);
  if (entries.length === 0) {
    return <p className="text-text-muted text-xs">Not reported.</p>;
  }
  return (
    <div className="spend-grid">
      {entries.map(([key, value]) => (
        <div key={key} className="spend-row">
          <span className="spend-row-label">{key.replace(/_/g, ' ')}</span>
          <span className="spend-row-value">{String(value)}</span>
        </div>
      ))}
    </div>
  );
}

export default function BudgetPage() {
  const router = useRouter();
  const params = useParams<{ projectId: string }>();
  const projectId = params?.projectId;

  const [projectBudget, setProjectBudget] = useState<BudgetStatus | null>(null);
  const [deployment, setDeployment] = useState<BudgetStatus | null>(null);
  const [config, setConfig] = useState<LLMConfiguration | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);

  // The read. Its state updates all happen after the request settles —
  // never synchronously inside the mount effect, whose starting state is
  // already the loading state.
  const read = useCallback(() => {
    if (!projectId) return Promise.resolve();
    const run = async () => {
      const [scoped, total, llm] = await Promise.all([
        getProjectBudget(projectId),
        getDeploymentBudget(),
        getLLMConfiguration(),
      ]);
      setProjectBudget(scoped);
      setDeployment(total);
      setConfig(llm);
    };
    return run()
      .catch((err) => {
        setError(err);
      })
      .finally(() => {
        setLoading(false);
      });
  }, [projectId]);

  /** The Refresh button: show the loading state again, then read. */
  const load = useCallback(() => {
    if (!projectId) return;
    setLoading(true);
    setError(null);
    return read();
  }, [projectId, read]);

  useEffect(() => {
    read();
  }, [read]);

  if (loading) {
    return (
      <div className="loading-state">
        <Loader size={20} className="animate-spin" />
        <span>Reading the budget and the provider configuration&hellip;</span>
      </div>
    );
  }

  const status = projectBudget ?? deployment;
  const remaining = status ? describeRemaining(status) : null;
  const enforcement = status ? enforcementSummary(status) : null;
  const limits = config?.test_generation_limits ?? {};

  return (
    <div className="budget-page">
      {error != null && (
        <ApiErrorPanel
          error={error}
          title="Budget and configuration"
          onDismiss={() => setError(null)}
        />
      )}

      <div className="card">
        <div className="card-header">
          <h2 className="card-title">Cost checkpoint</h2>
          <button className="btn btn-secondary btn-sm" onClick={load}>
            <RefreshCw size={14} />
            Refresh
          </button>
        </div>
        <div className="card-body">
          {!status ? (
            <p className="text-text-muted text-xs">
              The budget could not be read for this project.
            </p>
          ) : (
            <>
              <div className="budget-headline">
                <div className="budget-headline-figure">
                  <span className="budget-headline-value">{remaining?.value}</span>
                  <span className="budget-headline-label">{remaining?.label}</span>
                </div>
                <div
                  className={`budget-enforcement budget-enforcement-${enforcement?.tone}`}
                >
                  {status.enforced ? <ShieldCheck size={16} /> : <ShieldAlert size={16} />}
                  <div>
                    <div className="budget-enforcement-label">
                      Monetary enforcement: {enforcement?.label}
                    </div>
                    <div className="budget-enforcement-text">
                      {enforcement?.explanation}
                    </div>
                  </div>
                </div>
              </div>

              <p className="spend-basis">{remaining?.caveat}</p>
              <p className="spend-basis">{status.cost_basis}</p>

              <div className="budget-levels">
                {budgetLevels(status).map((section) => (
                  <div key={section.name} className="budget-level">
                    <div className="budget-level-name">{section.name}</div>
                    <div className="spend-grid">
                      {section.rows.map((row) => (
                        <div key={row.label} className="spend-row">
                          <span className="spend-row-label">{row.label}</span>
                          <span className="spend-row-value">{row.value}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>

              <div className="budget-level">
                <div className="budget-level-name">Ceilings as configured</div>
                <KeyValues
                  values={{
                    per_run_ceiling: formatMoney(status.run_ceiling, status.currency),
                    safety_reserve_in_force: formatMoney(
                      status.safety_reserve,
                      status.currency,
                    ),
                    safety_reserve_configured: formatMoney(
                      status.configured_safety_reserve,
                      status.currency,
                    ),
                    spend_measured: String(status.enabled),
                    rate_card_set: String(status.pricing_configured),
                  }}
                />
                {status.safety_reserve !== status.configured_safety_reserve && (
                  <p className="spend-basis">
                    The reserve in force differs from the configured one: a reserve
                    withholds availability from a ceiling that can refuse, and with
                    nothing refusing there is nothing to withhold from.
                  </p>
                )}
              </div>
            </>
          )}
        </div>
      </div>

      {config && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">What this process will call</h2>
          </div>
          <div className="card-body">
            <KeyValues
              values={{
                provider: config.provider,
                model: config.model,
                endpoint: config.endpoint,
                auth: config.auth,
                cloud_project: config.cloud_project,
                location: config.location,
              }}
            />
            {config.endpoint === 'unresolved' && (
              <p className="spend-basis">
                The provider endpoint could not be resolved from the current
                configuration. Generation would fail; finding that out here costs
                nothing.
              </p>
            )}
            <p className="spend-basis">
              Configured facts only — never a key or any other credential.
            </p>
          </div>
        </div>
      )}

      {config && Object.keys(limits).length > 0 && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Test-generation limits, as configured</h2>
          </div>
          <div className="card-body">
            <p className="text-text-secondary text-xs mb-3">
              <Info size={12} /> These are the backend&rsquo;s own numbers, read from
              this endpoint rather than assumed. They can disagree with each other:
              a case-count backstop can imply more output tokens than the response
              ceiling carries, and the effective maximum is the tighter of the two.
            </p>
            <KeyValues values={limits} />
          </div>
        </div>
      )}

      {config && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">Token ceilings and repair bounds</h2>
          </div>
          <div className="card-body">
            <div className="budget-level">
              <div className="budget-level-name">Output ceiling per purpose</div>
              <KeyValues values={config.output_token_ceilings ?? {}} />
            </div>
            <div className="budget-level">
              <div className="budget-level-name">Thinking level per purpose</div>
              <KeyValues values={config.thinking_levels ?? {}} />
            </div>
            <div className="budget-level">
              <div className="budget-level-name">Re-asks allowed per pipeline</div>
              <KeyValues values={config.repair_attempts ?? {}} />
            </div>
            <div className="budget-level">
              <div className="budget-level-name">
                Rate card, per million tokens — what estimates are computed from
              </div>
              <KeyValues values={config.pricing ?? {}} />
            </div>
          </div>
        </div>
      )}

      <div className="budget-actions">
        <button
          className="btn btn-secondary btn-sm"
          onClick={() => router.push(`/projects/${projectId}/flow-review`)}
        >
          Back to flow review
        </button>
        <button
          className="btn btn-secondary btn-sm"
          onClick={() => router.push(`/projects/${projectId}/test-review`)}
        >
          Go to test review
        </button>
      </div>
    </div>
  );
}
