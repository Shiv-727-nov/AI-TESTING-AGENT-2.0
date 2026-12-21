"use client";
/* ================================================================
   Phase 2 Execution Setup — wired to Manager /api/v1/execution APIs.

   Uses:
     - GET /api/v1/projects/{id}/execution/config
     - PUT /api/v1/projects/{id}/execution/config
     - GET /api/v1/projects/{id}/execution/readiness
     - GET /demo/projects/{id}
   ================================================================ */

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { useParams, useRouter } from 'next/navigation';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Cpu,
  Globe,
  Info,
  Loader,
  Play,
  RefreshCw,
  Save,
  Settings,
  ShieldAlert,
} from 'lucide-react';

import {
  getExecutionConfig,
  getExecutionReadiness,
  saveExecutionConfig,
} from '../../../../api/services/executionService';
import { getProject } from '../../../../api/services/projectService';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import {
  buildExecutionConfigPayload,
  statusBadgeClass,
} from '../../../../lib/execution';
import type {
  ExecutionConfigResponse,
  ExecutionReadinessResponse,
  Project,
  ReadinessCaseView,
} from '../../../../types';

type CaseFilter = 'all' | 'eligible' | 'withheld';

export default function ExecutionSetupPage() {
  const params = useParams<{ projectId: string }>();
  const projectId = params?.projectId ?? '';
  const router = useRouter();

  const [project, setProject] = useState<Project | null>(null);
  const [configData, setConfigData] = useState<ExecutionConfigResponse | null>(null);
  const [readiness, setReadiness] = useState<ExecutionReadinessResponse | null>(null);

  const [loading, setLoading] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [saveNotice, setSaveNotice] = useState<string | null>(null);

  // Form inputs aligned strictly to backend ExecutionSettings (extra="forbid")
  const [baseUrlInput, setBaseUrlInput] = useState('');
  const [environmentLabelInput, setEnvironmentLabelInput] = useState('');
  const [timeoutInput, setTimeoutInput] = useState('');
  const [maxConcurrencyInput, setMaxConcurrencyInput] = useState('');
  const [includeExploratory, setIncludeExploratory] = useState(false);

  const [caseFilter, setCaseFilter] = useState<CaseFilter>('all');
  const [expandedCaseIds, setExpandedCaseIds] = useState<Record<string, boolean>>({});
  const [showDeveloperCases, setShowDeveloperCases] = useState(false);

  const applyConfigToForm = useCallback((cfg: ExecutionConfigResponse | null) => {
    if (!cfg) return;
    const active = cfg.settings;
    setBaseUrlInput(active?.base_url_override ?? '');
    setEnvironmentLabelInput(active?.environment_label ?? '');
    setTimeoutInput(
      active?.timeout_seconds != null ? String(active.timeout_seconds) : '',
    );
    setMaxConcurrencyInput(
      active?.max_concurrency != null ? String(active.max_concurrency) : '',
    );
    setIncludeExploratory(
      active?.include_exploratory ?? cfg.resolved.include_exploratory ?? false,
    );
  }, []);

  const loadAll = useCallback(
    async (isLive: () => boolean = () => true) => {
      if (!projectId) {
        if (isLive()) setLoading(false);
        return;
      }
      try {
        const [proj, cfg, ready] = await Promise.all([
          getProject(projectId),
          getExecutionConfig(projectId),
          getExecutionReadiness(projectId),
        ]);
        if (!isLive()) return;
        setProject(proj);
        setConfigData(cfg);
        setReadiness(ready);
        applyConfigToForm(cfg);
      } catch (err) {
        if (!isLive()) return;
        setError(err);
      } finally {
        if (isLive()) setLoading(false);
      }
    },
    [projectId, applyConfigToForm],
  );

  useEffect(() => {
    let live = true;
    Promise.resolve().then(() => {
      if (live) void loadAll(() => live);
    });
    return () => {
      live = false;
    };
  }, [loadAll]);

  const handleRefresh = () => {
    setLoading(true);
    setError(null);
    setFormError(null);
    setSaveNotice(null);
    void loadAll();
  };

  const persistConfiguration = async (): Promise<boolean> => {
    setFormError(null);
    setError(null);
    setSaveNotice(null);

    const validated = buildExecutionConfigPayload({
      baseUrlInput,
      includeExploratory,
      timeoutInput,
      maxConcurrencyInput,
      environmentLabelInput,
    });

    if (!validated.ok || !validated.payload) {
      setFormError(validated.error ?? 'Invalid configuration.');
      return false;
    }

    setSaving(true);
    try {
      await saveExecutionConfig(projectId, validated.payload);
      // Re-read config + readiness so target resolution & converted runner payloads reflect saved state.
      const [freshConfig, freshReadiness] = await Promise.all([
        getExecutionConfig(projectId),
        getExecutionReadiness(projectId),
      ]);
      setConfigData(freshConfig);
      setReadiness(freshReadiness);
      applyConfigToForm(freshConfig);
      setSaveNotice('Execution configuration saved.');
      return true;
    } catch (err) {
      setError(err);
      return false;
    } finally {
      setSaving(false);
    }
  };

  const handleSaveAndProceed = async () => {
    const saved = await persistConfiguration();
    if (!saved) return;
    router.push(`/projects/${projectId}/execution?autostart=1`);
  };

  const toggleExpandedCase = (testId: string) => {
    setExpandedCaseIds((prev) => ({ ...prev, [testId]: !prev[testId] }));
  };

  const filteredCases = useMemo<ReadinessCaseView[]>(() => {
    const cases = readiness?.cases ?? [];
    if (caseFilter === 'eligible') return cases.filter((c) => c.eligible);
    if (caseFilter === 'withheld') return cases.filter((c) => !c.eligible);
    return cases;
  }, [readiness, caseFilter]);

  if (loading) {
    return (
      <div className="loading-state">
        <Loader size={20} className="animate-spin" />
        <span>Loading execution configuration and readiness...</span>
      </div>
    );
  }

  const blockingFindings = (readiness?.findings ?? []).filter((f) => f.blocking);
  const infoFindings = (readiness?.findings ?? []).filter((f) => !f.blocking);
  const capabilities = readiness?.capabilities ?? configData?.capabilities ?? null;
  const resolved = readiness?.resolved_settings ?? configData?.resolved ?? null;

  return (
    <div className="p-6 max-w-6xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-bold text-gray-900">Execution Setup</h1>
            {project && <span className="badge badge-neutral">{project.name}</span>}
            {readiness && (
              <>
                <span className="badge badge-info">
                  Suite v{readiness.suite_version_no}
                </span>
                <span className="badge badge-neutral">
                  Flow v{readiness.flow_version_no}
                </span>
              </>
            )}
          </div>
          <p className="text-sm text-gray-500 mt-1">
            Configure target URL, tier, timeout, and concurrency before dispatching your approved QA suite.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={handleRefresh}
            disabled={saving}
          >
            <RefreshCw size={14} />
            Refresh
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => void persistConfiguration()}
            disabled={saving || !configData}
          >
            <Save size={14} />
            {saving ? 'Saving...' : 'Save Settings'}
          </button>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => void handleSaveAndProceed()}
            disabled={saving || !readiness || !readiness.ready}
            title={
              !readiness
                ? 'Approve a test suite before executing'
                : !readiness.ready
                  ? 'Resolve blocking readiness issues first'
                  : 'Save configuration and start execution run'
            }
          >
            <Play size={14} />
            Save &amp; Run Approved Tests
          </button>
        </div>
      </div>

      {error != null && (
        <ApiErrorPanel
          error={error}
          title="Execution Setup"
          onDismiss={() => setError(null)}
        />
      )}

      {formError && (
        <div className="alert alert-error" role="alert">
          <AlertTriangle size={15} />
          <span>{formError}</span>
        </div>
      )}

      {saveNotice && (
        <div className="card border-emerald-200 bg-emerald-50/60">
          <div className="card-body flex items-center gap-2 text-xs text-emerald-800">
            <CheckCircle2 size={15} className="text-emerald-600 shrink-0" />
            <span>{saveNotice}</span>
          </div>
        </div>
      )}

      {!configData && error == null && (
        <div className="card">
          <div className="card-body">
            <div className="empty-state">
              <Settings size={28} className="text-text-muted" />
              <h3>Project not found</h3>
              <p className="text-text-secondary text-sm">
                Could not load execution settings for this project ID.
              </p>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => router.push('/')}
              >
                Back to Dashboard
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Pre-run readiness missing (no approved suite yet) */}
      {configData && !readiness && (
        <div className="card border-amber-200 bg-amber-50/40">
          <div className="card-body flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-start gap-3">
              <ShieldAlert size={18} className="text-amber-600 mt-0.5 shrink-0" />
              <div>
                <div className="text-sm font-semibold text-gray-900">
                  No approved test suite is ready for execution yet
                </div>
                <p className="text-xs text-gray-600 mt-1">
                  You can still save target and runner configuration below. Approve your generated test suite in Test Review before launching execution.
                </p>
              </div>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => router.push(`/projects/${projectId}/test-review`)}
            >
              Go to Test Review
              <ArrowRight size={14} />
            </button>
          </div>
        </div>
      )}

      {/* Readiness Summary Cards */}
      {readiness && (
        <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
          <div className="card">
            <div className="card-body">
              <div className="text-xs text-gray-500">QA Cases in Suite</div>
              <div className="text-2xl font-bold text-gray-900 mt-1">
                {readiness.counts.qa_total}
              </div>
              <div className="text-xs text-gray-500 mt-1">
                Tier: <code>{readiness.tier}</code>
              </div>
            </div>
          </div>
          <div className="card">
            <div className="card-body">
              <div className="text-xs text-gray-500">Executable Now</div>
              <div className="text-2xl font-bold text-emerald-600 mt-1">
                {readiness.counts.eligible}
              </div>
              <div className="text-xs text-gray-500 mt-1">
                {readiness.ready ? 'Ready to dispatch' : 'Blocked by readiness check'}
              </div>
            </div>
          </div>
          <div className="card">
            <div className="card-body">
              <div className="text-xs text-gray-500">Withheld / Blocked</div>
              <div className="text-2xl font-bold text-amber-600 mt-1">
                {readiness.counts.withheld}
              </div>
              <div className="text-xs text-gray-500 mt-1">
                Not dispatched to browser
              </div>
            </div>
          </div>
          <div className="card">
            <div className="card-body">
              <div className="text-xs text-gray-500">Developer Cases</div>
              <div className="text-2xl font-bold text-gray-700 mt-1">
                {readiness.counts.developer_unsupported}
              </div>
              <div className="text-xs text-gray-500 mt-1">
                Unsupported on browser runner
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Blocking and Info Readiness Findings */}
      {readiness && (blockingFindings.length > 0 || infoFindings.length > 0) && (
        <div className="space-y-2">
          {blockingFindings.map((finding, idx) => (
            <div key={`block-${idx}`} className="alert alert-error" role="alert">
              <ShieldAlert size={15} className="shrink-0 mt-0.5" />
              <div className="text-xs">
                <strong className="uppercase mr-1.5">[{finding.code}]</strong>
                <span>{finding.message}</span>
              </div>
            </div>
          ))}
          {infoFindings.map((finding, idx) => (
            <div
              key={`info-${idx}`}
              className="flex items-start gap-2.5 rounded-lg border border-blue-200 bg-blue-50/70 px-3.5 py-2.5 text-xs text-blue-900"
            >
              <Info size={15} className="text-blue-600 shrink-0 mt-0.5" />
              <div>
                <strong className="font-mono mr-1.5">{finding.code}:</strong>
                <span>{finding.message}</span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Target URL & Rejected Sources */}
      {readiness && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title flex items-center gap-2">
              <Globe size={16} className="text-blue-600" />
              Resolved Target Application
            </h2>
            <span
              className={`badge ${readiness.target.target ? 'badge-success' : 'badge-error'}`}
            >
              {readiness.target.target ? readiness.target.target.source : 'No target URL'}
            </span>
          </div>
          <div className="card-body space-y-2 text-xs">
            {readiness.target.target ? (
              <div>
                <span className="font-semibold text-gray-700">Fallback Start URL: </span>
                <code className="text-blue-700 font-mono">
                  {readiness.target.target.url}
                </code>
                <span className="text-gray-500 ml-2">
                  ({readiness.target.target.detail})
                </span>
              </div>
            ) : (
              <p className="text-red-700">
                No valid target URL could be resolved for cases missing an inline URL. Set Base URL Override below.
              </p>
            )}
            {readiness.target.rejected.map((rej, idx) => (
              <div key={idx} className="text-amber-800 bg-amber-50 border border-amber-200 rounded px-2.5 py-1.5">
                Ignored <code>{rej.source}</code> value <code>{rej.value}</code>: {rej.reason}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Configuration Form & Runner Capabilities */}
      {configData && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          {/* Left: Editable ExecutionSettings */}
          <div className="card">
            <div className="card-header">
              <h2 className="card-title flex items-center gap-2">
                <Settings size={16} className="text-blue-600" />
                Saved Run Configuration
              </h2>
              <span
                className={`badge ${
                  configData.settings ? 'badge-info' : 'badge-neutral'
                }`}
              >
                {configData.settings ? 'Project Override Saved' : 'Using API Defaults'}
              </span>
            </div>
            <div className="card-body space-y-4">
              <div>
                <label className="block text-xs font-semibold text-gray-700 mb-1">
                  Base URL Override (Origin Only)
                </label>
                <input
                  type="url"
                  className="input w-full text-xs font-mono"
                  placeholder="https://staging.example.com (leave blank to use suite/project default)"
                  value={baseUrlInput}
                  onChange={(e) => setBaseUrlInput(e.target.value)}
                />
                <p className="text-[11px] text-gray-500 mt-1">
                  Scheme + host[:port] only (no path, query, or credentials). Re-origins dispatched URLs without editing the exported suite.
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                <div>
                  <label className="block text-xs font-semibold text-gray-700 mb-1">
                    Environment Label
                  </label>
                  <input
                    type="text"
                    maxLength={120}
                    className="input w-full text-xs"
                    placeholder="e.g. Staging"
                    value={environmentLabelInput}
                    onChange={(e) => setEnvironmentLabelInput(e.target.value)}
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-gray-700 mb-1">
                    Per-Case Timeout (s)
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={900}
                    step="1"
                    className="input w-full text-xs font-mono"
                    placeholder={
                      resolved ? `Default (${resolved.timeout_seconds})` : '120'
                    }
                    value={timeoutInput}
                    onChange={(e) => setTimeoutInput(e.target.value)}
                  />
                </div>
                <div>
                  <label className="block text-xs font-semibold text-gray-700 mb-1">
                    Max Concurrency (1–8)
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={8}
                    step="1"
                    className="input w-full text-xs font-mono"
                    placeholder={
                      resolved ? `Default (${resolved.max_concurrency})` : '1'
                    }
                    value={maxConcurrencyInput}
                    onChange={(e) => setMaxConcurrencyInput(e.target.value)}
                  />
                </div>
              </div>

              <label className="flex items-start gap-2.5 cursor-pointer rounded-lg border border-gray-200 bg-gray-50/70 p-3">
                <input
                  type="checkbox"
                  checked={includeExploratory}
                  onChange={(e) => setIncludeExploratory(e.target.checked)}
                  className="mt-0.5 rounded border-gray-300 text-blue-600 focus:ring-blue-500"
                />
                <span className="text-xs">
                  <span className="font-semibold text-gray-900 block">
                    Include exploratory cases (`WITH_EXPLORATORY` tier)
                  </span>
                  <span className="text-gray-500">
                    Exploratory cases execute their browser steps but make no assertions, so they are always recorded as <code>INCONCLUSIVE</code>.
                  </span>
                </span>
              </label>

              <div className="text-[11px] text-gray-500 border-t border-gray-100 pt-3 flex flex-wrap justify-between gap-2">
                <span>
                  Runner mode: <code>{configData.runner_mode}</code>
                </span>
                <span>
                  Dispatch configured:{' '}
                  <strong>{configData.dispatch_configured ? 'Yes' : 'No'}</strong>
                </span>
                {configData.settings?.updated_by && (
                  <span>
                    Updated by: <code>{configData.settings.updated_by}</code>
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Right: Fixed Runner Capabilities & Non-Configurable Constraints */}
          {capabilities && (
            <div className="card">
              <div className="card-header">
                <h2 className="card-title flex items-center gap-2">
                  <Cpu size={16} className="text-blue-600" />
                  Runner Capabilities &amp; Limits
                </h2>
                <span className="badge badge-neutral">
                  Contract v{capabilities.contract_version}
                </span>
              </div>
              <div className="card-body space-y-3 text-xs">
                <div className="flex flex-wrap gap-2">
                  <span className="badge badge-info">
                    Browser: {capabilities.browser} ({capabilities.headless ? 'Headless' : 'Headed'})
                  </span>
                  <span className="badge badge-neutral">
                    Viewport: {capabilities.viewport}
                  </span>
                </div>

                <div>
                  <div className="font-semibold text-gray-700 mb-1">Always Captured</div>
                  <ul className="list-disc pl-4 space-y-0.5 text-gray-600">
                    {capabilities.always_captures.map((item) => (
                      <li key={item}>{item}</li>
                    ))}
                  </ul>
                </div>

                <div>
                  <div className="font-semibold text-gray-700 mb-1">
                    Supported Actions ({capabilities.emitted_actions.length} emitted /{' '}
                    {capabilities.actions.length} accepted)
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {capabilities.emitted_actions.map((act) => (
                      <code key={act} className="px-1.5 py-0.5 bg-gray-100 rounded text-[11px]">
                        {act}
                      </code>
                    ))}
                  </div>
                </div>

                <div>
                  <div className="font-semibold text-gray-700 mb-1">
                    Fixed / Not Configurable by Design
                  </div>
                  <div className="space-y-1.5 max-h-40 overflow-y-auto pr-1">
                    {capabilities.not_configurable.map((item) => (
                      <div key={item.setting} className="text-[11px] bg-gray-50 border border-gray-200 rounded p-2">
                        <strong className="text-gray-800">{item.setting}:</strong>{' '}
                        <span className="text-gray-600">{item.reason}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Per-Case Readiness Table */}
      {readiness && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              QA Suite Conversion &amp; Dispatch Preview ({readiness.cases.length})
            </h2>
            <div className="flex items-center gap-1.5 text-xs">
              {(['all', 'eligible', 'withheld'] as const).map((tab) => (
                <button
                  key={tab}
                  type="button"
                  onClick={() => setCaseFilter(tab)}
                  className={`btn btn-sm ${
                    caseFilter === tab ? 'btn-primary' : 'btn-secondary'
                  }`}
                >
                  {tab === 'all'
                    ? `All (${readiness.cases.length})`
                    : tab === 'eligible'
                      ? `Executable (${readiness.counts.eligible})`
                      : `Withheld (${readiness.counts.withheld})`}
                </button>
              ))}
            </div>
          </div>
          <div className="card-body space-y-2.5">
            {filteredCases.map((tc) => {
              const expanded = Boolean(expandedCaseIds[tc.test_id]);
              return (
                <div
                  key={tc.test_id}
                  className={`border rounded-lg p-3 text-xs ${
                    tc.eligible
                      ? 'border-gray-200 bg-white'
                      : 'border-amber-200 bg-amber-50/30'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        className="text-gray-500 hover:text-gray-900"
                        onClick={() => toggleExpandedCase(tc.test_id)}
                        aria-label={`Toggle details for ${tc.test_id}`}
                      >
                        {expanded ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
                      </button>
                      <span className="font-mono font-bold text-blue-700 bg-blue-50 border border-blue-200 px-1.5 py-0.5 rounded">
                        {tc.test_id}
                      </span>
                      <span className="font-semibold text-gray-900">{tc.name}</span>
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className={`badge ${statusBadgeClass(tc.eligible ? 'PASSED' : 'BLOCKED')}`}>
                        {tc.eligible ? 'EXECUTABLE' : 'WITHHELD'}
                      </span>
                      <span className="badge badge-neutral">{tc.readiness}</span>
                    </div>
                  </div>

                  {!tc.eligible && tc.reason && (
                    <div className="mt-2 text-amber-800 bg-amber-50 border border-amber-200 rounded px-2.5 py-1.5">
                      <strong>Reason:</strong> {tc.reason}
                    </div>
                  )}

                  {expanded && (
                    <div className="mt-3 pt-2.5 border-t border-gray-100 space-y-2">
                      {tc.source_refs.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1">
                          <span className="text-gray-500">Refs:</span>
                          {tc.source_refs.map((ref) => (
                            <code key={ref} className="px-1.5 py-0.5 bg-gray-100 rounded text-[10px]">
                              {ref}
                            </code>
                          ))}
                        </div>
                      )}
                      {tc.blocking_problems.length > 0 && (
                        <div className="text-red-700 space-y-1">
                          {tc.blocking_problems.map((prob, idx) => (
                            <div key={idx} className="bg-red-50 border border-red-200 rounded px-2 py-1">
                              {prob.message ?? JSON.stringify(prob)}
                            </div>
                          ))}
                        </div>
                      )}
                      {tc.runner_case && (
                        <div>
                          <div className="font-semibold text-gray-600 mb-1 flex items-center gap-1">
                            <Code2 size={12} /> Converted Runner Payload
                          </div>
                          <pre className="bg-gray-50 border border-gray-200 rounded p-2 text-[11px] overflow-x-auto max-h-52">
                            {JSON.stringify(tc.runner_case, null, 2)}
                          </pre>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              );
            })}
            {filteredCases.length === 0 && (
              <div className="text-center text-gray-500 py-6 text-xs">
                No QA cases match this filter.
              </div>
            )}
          </div>
        </div>
      )}

      {/* Developer Cases Preview (Unsupported for browser) */}
      {readiness && readiness.developer_cases.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              Developer Cases ({readiness.developer_cases.length} — Not Browser Executable)
            </h2>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => setShowDeveloperCases((prev) => !prev)}
            >
              {showDeveloperCases ? 'Hide' : 'Show'}
            </button>
          </div>
          {showDeveloperCases && (
            <div className="card-body space-y-2 text-xs">
              {readiness.developer_cases.map((dc) => (
                <div key={dc.test_id} className="border border-gray-200 rounded-lg p-3 flex flex-wrap justify-between gap-2">
                  <div>
                    <span className="font-mono font-bold text-gray-700 mr-2">
                      {dc.test_id}
                    </span>
                    <span className="font-medium text-gray-900">{dc.name}</span>
                    {(dc.component || dc.function_under_test) && (
                      <div className="text-gray-500 font-mono text-[11px] mt-0.5">
                        {[dc.component, dc.function_under_test].filter(Boolean).join('.')}
                      </div>
                    )}
                  </div>
                  <span className="badge badge-warning">UNSUPPORTED</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Footer Actions */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-8">
        <button
          type="button"
          className="btn btn-secondary"
          onClick={() => router.push(`/projects/${projectId}/export`)}
        >
          ← Back to Export
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          onClick={() => router.push(`/projects/${projectId}/execution`)}
        >
          Open Execution Runner →
        </button>
      </div>
    </div>
  );
}
