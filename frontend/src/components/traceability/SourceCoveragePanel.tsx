"use client";
/* ================================================================
   Source coverage, with each metric under its own name.

   The point of this panel is that there is **no single coverage
   percentage**. The approved mini-PDF flow cites 17 of its 31 segments:
   that is 100% claim coverage and 54.84% segment citation coverage at
   the same time, and requirement coverage is a third number again. A
   screen showing one of them under a generic heading would be
   misreporting the other two.

   Advisory by construction: the endpoint behind this contacts no
   provider, writes nothing, and cannot fail a flow. An uncited
   requirement is a review finding, acted on through the ordinary
   edit-and-approve workflow.
   ================================================================ */

import { AlertTriangle, CheckCircle, Info } from 'lucide-react';

import {
  coverageMetrics,
  formatRatio,
  orderedRoles,
} from '../../lib/coverage';
import type { SourceCoverageReport, TraceabilityCoverage } from '../../types';

const WARNING_LIMIT = 20;

export default function SourceCoveragePanel({
  report,
  traceability,
}: {
  report: SourceCoverageReport | null | undefined;
  /** Included so claim coverage sits beside the other metrics, named. */
  traceability?: TraceabilityCoverage | null;
}) {
  if (!report) return null;

  const metrics = coverageMetrics(report, traceability ?? null);
  const roles = orderedRoles(report.roles);
  const warnings = report.warnings.slice(0, WARNING_LIMIT);

  return (
    <div className="coverage-panel">
      <div className="coverage-panel-head">
        {report.ok ? (
          <CheckCircle size={14} className="text-success" />
        ) : (
          <AlertTriangle size={14} className="text-warning" />
        )}
        <span className="coverage-panel-title">Source coverage</span>
        {report.flow_version_no !== undefined && (
          <span className="badge badge-neutral">flow v{report.flow_version_no}</span>
        )}
        <span className="badge badge-info">advisory</span>
      </div>

      <div className="coverage-metrics">
        {metrics.map((metric) => (
          <div key={metric.key} className="coverage-metric">
            <div className="coverage-metric-value">{formatRatio(metric.ratio)}</div>
            <div className="coverage-metric-label">{metric.label}</div>
            <div className="coverage-metric-detail">{metric.detail}</div>
            <div className="coverage-metric-meaning">{metric.meaning}</div>
          </div>
        ))}
      </div>

      <p className="coverage-note">
        <Info size={12} /> {report.metrics_note}
      </p>

      {roles.length > 0 && (
        <div className="coverage-roles">
          <div className="coverage-roles-head">
            Segments by role — only the three marked <em>owed</em> are ones a flow
            is expected to represent
          </div>
          <div className="coverage-role-tags">
            {roles.map(({ role, count, flowOwes }) => (
              <span
                key={role}
                className={`badge ${flowOwes ? 'badge-info' : 'badge-neutral'}`}
                title={flowOwes ? 'The flow is expected to represent this' : 'The flow legitimately leaves this uncited'}
              >
                {role.replace(/_/g, ' ')} {count}
                {flowOwes ? ' · owed' : ''}
              </span>
            ))}
          </div>
        </div>
      )}

      {report.uncovered_requirement_ids.length > 0 && (
        <div className="coverage-list">
          <div className="coverage-list-head">
            Substantive segments no flow claim cites (
            {report.uncovered_requirement_ids.length})
          </div>
          <div className="coverage-id-tags">
            {report.uncovered_requirement_ids.map((id) => (
              <code key={id} className="source-tag">{id}</code>
            ))}
          </div>
        </div>
      )}

      {report.test_relevant_uncited_ids.length > 0 && (
        <div className="coverage-list">
          <div className="coverage-list-head">
            Test-relevant segments the flow does not cite (
            {report.test_relevant_uncited_ids.length}) — test generation reads the
            flow&rsquo;s citations, so these are invisible to it unless the
            directive policy is on
          </div>
          <div className="coverage-id-tags">
            {report.test_relevant_uncited_ids.map((id) => (
              <code key={id} className="source-tag">{id}</code>
            ))}
          </div>
        </div>
      )}

      {report.needs_review_ids.length > 0 && (
        <div className="coverage-list">
          <div className="coverage-list-head">
            Uncited and unclassified, needing a human read (
            {report.needs_review_ids.length})
          </div>
          <div className="coverage-id-tags">
            {report.needs_review_ids.map((id) => (
              <code key={id} className="source-tag">{id}</code>
            ))}
          </div>
        </div>
      )}

      {warnings.length > 0 && (
        <div className="coverage-list">
          <div className="coverage-list-head">Review findings</div>
          <ul className="coverage-warnings">
            {warnings.map((warning, i) => (
              <li key={i}>{warning}</li>
            ))}
          </ul>
          {report.warnings.length > warnings.length && (
            <p className="coverage-note">
              {report.warnings.length - warnings.length} further finding(s) not
              shown.
            </p>
          )}
        </div>
      )}
    </div>
  );
}
