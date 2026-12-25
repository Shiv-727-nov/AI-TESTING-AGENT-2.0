"use client";
/* ================================================================
   Export — the approved suite, which is not necessarily the newest.

   Changes against the current backend:

   - The Playwright card's counts were hardcoded ("positive tests (8)",
     "negative tests (6)", "edge cases (4)", "unit tests (6)") and bore
     no relation to the suite on screen. They are now derived from the
     approved artifact, over every applicable category rather than only
     the primary one.
   - "Download .json" and "Copy API endpoint" were `alert()` mocks. The
     JSON download now serialises the artifact this page already holds —
     the approved suite with its approval and the flow version it is
     pinned to — and the copy button copies the real endpoint URL. No
     endpoint is invented for either.
   - The two exporters this backend does not implement (Playwright specs,
     Postman collection) are now plainly marked as not available rather
     than offering a button that alerts.
   - Error display goes through the shared panel, so a 404 ("nothing
     approved yet") reads as the backend's own message.
   ================================================================ */

import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { useParams, useRouter } from 'next/navigation';
import { BarChart2, Check, Copy, Plug } from 'lucide-react';

import {
  downloadTestSuiteExport,
  getApprovedTestSuite,
  getExecutionExport,
  testSuiteExportUrl,
  type ApprovedTestSuiteDetail,
} from '../../../../api/services/testService';
import { getExecutionConfig } from '../../../../api/services/executionService';
import { getFlowVersion } from '../../../../api/services/flowService';
import type { Flow } from '../../../../types';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import { caseCategories } from '../../../../lib/testCase';

export default function ExportPage() {
  const router = useRouter();
  const params = useParams<{ projectId: string }>();
  const projectId = params?.projectId;

  // The approved suite is what ships: the export endpoint serves the signed-off
  // version, not the newest, so this page reads the same artifact it downloads.
  const [approvedSuite, setApprovedSuite] = useState<ApprovedTestSuiteDetail | null>(null);
  const [pinnedFlow, setPinnedFlow] = useState<Flow | null>(null);
  const [configuredBaseUrl, setConfiguredBaseUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [downloading, setDownloading] = useState(false);
  const [downloadingExecution, setDownloadingExecution] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const [copied, setCopied] = useState(false);

  // The read. Its state updates all happen after the request settles —
  // never synchronously inside the mount effect, whose starting state is
  // already the loading state.
  const load = useCallback(() => {
    if (!projectId) return Promise.resolve();
    const run = async () => {
      const suite = await getApprovedTestSuite(projectId);
      setApprovedSuite(suite);
      if (suite) {
        const [flowDetail, execCfg] = await Promise.all([
          getFlowVersion(projectId, suite.flow_version_no).catch(() => null),
          getExecutionConfig(projectId).catch(() => null),
        ]);
        setPinnedFlow(flowDetail?.flow ?? null);
        setConfiguredBaseUrl(
          execCfg?.settings?.base_url_override ?? execCfg?.resolved?.base_url_override ?? null,
        );
      }
    };
    return run()
      .catch((err) => {
        setError(err);
      })
      .finally(() => {
        setLoading(false);
      });
  }, [projectId]);

  useEffect(() => {
    load();
  }, [load]);

  const handleExcelDownload = async () => {
    if (!projectId || downloading) return;
    setDownloading(true);
    setError(null);
    try {
      await downloadTestSuiteExport(
        projectId,
        `test-suite-v${approvedSuite?.version_no ?? 1}.xlsx`,
      );
    } catch (err) {
      setError(err);
    } finally {
      setDownloading(false);
    }
  };

  /**
   * The executable download: every case with its locators and assertions.
   *
   * **The default, because it is what "the test cases" means.** The other
   * download below serialises `GET /tests/approved`, which is the authoring
   * contract a reviewer signs off — prose actions, a control's name, a prose
   * expected result — and is deliberately not executable. Exporting that and
   * finding no selectors in it is the defect this button exists to fix.
   */
  const handleExecutionDownload = async () => {
    if (!projectId || downloadingExecution) return;
    setDownloadingExecution(true);
    setError(null);
    try {
      const payload = await getExecutionExport(projectId);
      save(
        payload,
        `execution-tests-v${approvedSuite?.version_no ?? 1}.json`,
      );
    } catch (err) {
      setError(err);
    } finally {
      setDownloadingExecution(false);
    }
  };

  /** Write a JSON payload to a file the browser downloads. */
  const save = (payload: unknown, filename: string) => {
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  /**
   * The approval record download, built from what this page already holds.
   *
   * Deliberately not a second endpoint: `GET /tests/approved` is the
   * source, and serialising its response is honest about what the file
   * contains — the approved suite, its approval record, and the flow
   * version the suite is pinned to. It is the *authoring* artifact, which
   * is why the executable download above exists beside it.
   */
  const handleJsonDownload = () => {
    if (!approvedSuite) return;
    const payload = {
      project_id: projectId,
      exported_at: new Date().toISOString(),
      source_endpoint: testSuiteExportUrl(projectId).replace('/export', '/approved'),
      test_suite_version: {
        id: approvedSuite.id,
        version_no: approvedSuite.version_no,
        origin: approvedSuite.origin,
        created_by: approvedSuite.created_by,
        created_at: approvedSuite.created_at,
        qa_count: approvedSuite.qa_count,
        developer_count: approvedSuite.developer_count,
        cited_segment_count: approvedSuite.cited_segment_count,
      },
      approval: approvedSuite.approval,
      pinned_flow_version: {
        id: approvedSuite.flow_version_id,
        version_no: approvedSuite.flow_version_no,
      },
      ...(configuredBaseUrl ? { base_url: configuredBaseUrl } : {}),
      ...(pinnedFlow ? { flow: pinnedFlow } : {}),
      test_suite: approvedSuite.test_suite,
    };
    save(payload, `test-suite-v${approvedSuite.version_no}.json`);
  };

  const handleCopyEndpoint = async () => {
    const endpoint = `${window.location.origin}${testSuiteExportUrl(projectId).replace('/export', '/approved')}`;
    try {
      await navigator.clipboard.writeText(endpoint);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard denied (an insecure origin, or a permission prompt
      // refused). Saying so beats a success message that did nothing.
      setError(new Error(`Could not write to the clipboard. The endpoint is ${endpoint}`));
    }
  };

  const screenCount = approvedSuite
    ? new Set(approvedSuite.test_suite.qa.map((c) => c.screen_id)).size
    : 0;
  const caseCount = approvedSuite
    ? approvedSuite.test_suite.qa.length + approvedSuite.test_suite.developer.length
    : 0;

  /** Real counts, over every applicable category of every approved case. */
  const categoryCounts = useMemo(() => {
    const counts: Record<string, number> = {};
    for (const testCase of approvedSuite?.test_suite.qa ?? []) {
      for (const category of caseCategories(testCase)) {
        counts[category] = (counts[category] ?? 0) + 1;
      }
    }
    return counts;
  }, [approvedSuite]);

  return (
    <div className="export-page">
      <div className="export-header">
        <h1 className="export-title">
          {loading
            ? 'Loading the approved test suite...'
            : approvedSuite
              ? 'Approved and ready to export'
              : 'Nothing approved yet'}
        </h1>
        <p className="export-subtitle">
          {approvedSuite ? (
            <>
              {caseCount} test case(s) across {screenCount} screen(s), suite v
              {approvedSuite.version_no} approved by {approvedSuite.approval.actor} on{' '}
              {new Date(approvedSuite.approval.created_at).toLocaleString()}, pinned to
              flow v{approvedSuite.flow_version_no}
            </>
          ) : loading ? (
            ''
          ) : (
            'Approve a test suite in test review before exporting. The export ships the signed-off version, not the newest one.'
          )}
        </p>
      </div>

      {error != null && (
        <ApiErrorPanel error={error} title="Export" onDismiss={() => setError(null)} />
      )}

      <div className="export-grid-2">
        {/* Excel Matrix */}
        <div className="card export-card text-center">
          <div className="card-body export-card-body">
            <div className="export-icon-wrapper excel-icon">
              <BarChart2 size={32} color="#107c41" />
            </div>
            <h3 className="export-card-title">Excel test matrix</h3>
            <p className="export-card-desc">
              Three sheets — QA cases, developer tests, and a summary naming the
              project, the suite version, the approved flow version and who signed it
              off. Every case&rsquo;s source references are carried through.
            </p>
            <button
              className="btn btn-dark"
              onClick={handleExcelDownload}
              disabled={downloading || !approvedSuite}
              title={approvedSuite ? 'Download the approved suite' : 'Nothing approved yet'}
            >
              {downloading ? 'Preparing...' : 'Download .xlsx'}
            </button>
          </div>
        </div>

        {/* Structured JSON */}
        <div className="card export-card text-center">
          <div className="card-body export-card-body">
            <div className="export-icon-wrapper json-icon">
              {'{ }'}
            </div>
            <h3 className="export-card-title">Structured JSON</h3>
            <p className="export-card-desc">
              <strong>Executable .json</strong> is every case as an executor
              consumes it: a target URL, each step with a Playwright selector
              and the screen it runs on, typed assertions, the authentication
              it needs and its execution-readiness status.{' '}
              <strong>Approval .json</strong> is the authoring contract a
              reviewer signed off — prose actions and control names — with its
              approval record and the flow version it is pinned to. Both are
              true; only the first can be run.
            </p>
            <div className="export-btn-group">
              <button
                className="btn btn-primary"
                onClick={handleExecutionDownload}
                disabled={!approvedSuite || downloadingExecution}
                title="Every case with its locators, typed assertions and readiness"
              >
                {downloadingExecution ? 'Building…' : 'Download executable .json'}
              </button>
              <button
                className="btn btn-secondary"
                onClick={handleCopyEndpoint}
                disabled={!projectId}
                title="Copies the GET endpoint this page reads"
              >
                {copied ? <Check size={14} /> : <Copy size={14} />}
                {copied ? 'Copied' : 'Copy API endpoint'}
              </button>
              <button
                className="btn btn-secondary"
                onClick={handleJsonDownload}
                disabled={!approvedSuite}
                title="The authoring contract and its approval record — not executable"
              >
                Download approval .json
              </button>
            </div>
          </div>
        </div>
      </div>

      <hr className="export-divider" />

      {/* What the approved suite actually contains. */}
      {approvedSuite && (
        <div className="export-section">
          <h2 className="export-section-title">What the approved suite contains</h2>
          <div className="card">
            <div className="card-body">
              <div className="flex flex-wrap gap-2">
                {Object.entries(categoryCounts)
                  .sort((a, b) => b[1] - a[1])
                  .map(([category, count]) => (
                    <span key={category} className="badge badge-neutral">
                      {category.replace(/_/g, ' ')}: {count}
                    </span>
                  ))}
                <span className="badge badge-info">
                  developer tests: {approvedSuite.test_suite.developer.length}
                </span>
              </div>
              <p className="text-text-secondary text-xs mt-3">
                Counted over every applicable category, so a case that is both
                negative and a boundary case appears in both totals. The sum will
                therefore exceed the QA case count.
              </p>
            </div>
          </div>
        </div>
      )}

      <hr className="export-divider" />

      <div className="export-section">
        <h2 className="export-section-title">
          Plug-in exports — not implemented by this backend yet
        </h2>
        <div className="export-grid-2">
          <div className="card export-card plugin-card">
            <div className="card-body">
              <h3 className="export-card-title plugin-title">
                <span className="plugin-icon">🎭</span> Playwright test files
              </h3>
              <p className="export-card-desc plugin-desc">
                Ready-to-run <code>.spec.ts</code> files. There is no endpoint that
                produces them: a case&rsquo;s step <code>target</code> is a control as
                the flow labels it and deliberately never a selector, so turning one
                into a runnable locator needs the Phase 2 evidence pass.
              </p>
              <button className="btn btn-secondary mt-16" disabled>
                Not available
              </button>
            </div>
          </div>

          <div className="card export-card plugin-card">
            <div className="card-body">
              <h3 className="export-card-title plugin-title">
                <span className="plugin-icon"><Plug size={16} /></span> API test collection
              </h3>
              <p className="export-card-desc plugin-desc">
                A Postman collection or OpenAPI spec. No endpoint produces one; the
                approved suite describes behaviour, not HTTP requests.
              </p>
              <button className="btn btn-secondary mt-16" disabled>
                Not available
              </button>
            </div>
          </div>
        </div>
      </div>

      <div className="budget-actions">
        <button
          className="btn btn-secondary btn-sm"
          onClick={() => router.push(`/projects/${projectId}/test-review`)}
        >
          ← Back to test review
        </button>
        <button className="btn btn-secondary btn-sm" onClick={() => router.push('/dashboard')}>
          All projects
        </button>
      </div>
    </div>
  );
}
