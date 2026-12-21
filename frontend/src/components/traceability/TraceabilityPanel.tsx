"use client";
/* ================================================================
   The traceability verdict, as the backend reported it.

   This was previously not rendered anywhere: a reconstruction response
   and a validation response both carry a full `TraceabilityReport` —
   `ok`, the explicit/inferred split, the claim-level coverage, and every
   problem with its JSON path — and the UI read only the version counts
   beside it.

   Two things it keeps apart deliberately:

   - **explicit vs inferred.** A claim the source states and a claim
     derived from it are different kinds of assertion, and the counts are
     the only place a reviewer can see the balance at a glance.
   - **claim coverage is not requirement coverage.** The label here says
     what the number measures; the source-coverage panel reports the
     other three.
   ================================================================ */

import { CheckCircle, AlertTriangle } from 'lucide-react';

import { claimCoverageMetric, formatRatio } from '../../lib/coverage';
import type { TraceabilityReport } from '../../types';

const PROBLEM_LIMIT = 30;

export default function TraceabilityPanel({
  report,
  /** Shown when `ok` and there are no problems, instead of an empty box. */
  quiet = false,
}: {
  report: TraceabilityReport | null | undefined;
  quiet?: boolean;
}) {
  if (!report) return null;
  if (quiet && report.ok && report.problems.length === 0) return null;

  const claim = claimCoverageMetric(report.coverage);
  const shown = report.problems.slice(0, PROBLEM_LIMIT);

  return (
    <div className="trace-report">
      <div className="trace-report-head">
        {report.ok ? (
          <CheckCircle size={14} className="text-success" />
        ) : (
          <AlertTriangle size={14} className="text-error" />
        )}
        <span className="trace-report-title">
          Traceability {report.ok ? 'satisfied' : 'violated'}
        </span>
        <span className="badge badge-neutral">
          {report.origin === 'ai_generated' ? 'AI generated' : 'human edited'}
        </span>
      </div>

      <div className="trace-report-stats">
        <div className="trace-stat">
          <span className="trace-stat-value">{report.explicit_count}</span>
          <span className="trace-stat-label">explicit refs</span>
        </div>
        <div className="trace-stat">
          <span className="trace-stat-value">{report.inferred_count}</span>
          <span className="trace-stat-label">inferred refs</span>
        </div>
        <div className="trace-stat">
          <span className="trace-stat-value">{formatRatio(claim.ratio)}</span>
          <span className="trace-stat-label">claim coverage</span>
        </div>
        <div className="trace-stat">
          <span className="trace-stat-value">
            {report.coverage.cited_segment_count}/{report.coverage.allowed_segment_count}
          </span>
          <span className="trace-stat-label">segments cited / offered</span>
        </div>
      </div>

      <p className="trace-report-note">{claim.meaning}</p>

      {shown.length > 0 && (
        <div className="trace-report-problems">
          <table className="data-table data-table-compact">
            <thead>
              <tr>
                <th>Path</th>
                <th>Kind</th>
                <th>Claim</th>
                <th>Detail</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((problem, i) => (
                <tr key={`${problem.path}-${problem.kind}-${i}`}>
                  <td><code className="text-xs">{problem.path}</code></td>
                  <td><span className="badge badge-warning">{problem.kind}</span></td>
                  <td>{problem.claim_kind ?? '—'}</td>
                  <td>
                    {problem.detail}
                    {problem.segment_id && (
                      <> <code className="text-xs">{problem.segment_id}</code></>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {report.problems.length > shown.length && (
            <p className="trace-report-note">
              {report.problems.length - shown.length} further problem(s) not shown.
            </p>
          )}
        </div>
      )}
    </div>
  );
}
