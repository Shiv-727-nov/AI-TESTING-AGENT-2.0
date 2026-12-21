"use client";
/* ================================================================
   One error display for every screen.

   What it has to show, because the backend takes the trouble to send it:

   - the backend's own sentence, verbatim;
   - what the status means, so a 409 reads as "someone saved first" and
     not as a server fault;
   - the `AppError.code`, so `traceability_error`,
     `test_suite_quality_error` and `budget_exceeded` are told apart at a
     glance rather than all reading as "generation failed";
   - the nested findings **with their field paths**, which is the whole
     diagnostic value of a 422: `qa[3].steps[0]` and
     `screens[0].elements[1]` say where to look;
   - whether anything was billed, where the backend stated it.

   It deliberately keeps the raw `details` available behind a toggle
   rather than hiding it: an improved message must not cost a developer
   the payload.
   ================================================================ */

import { useState } from 'react';
import { AlertCircle, ChevronDown, ChevronRight } from 'lucide-react';

import { ApiError, NetworkError } from '../../api/client';

interface ApiErrorPanelProps {
  error: unknown;
  /** Shown above the backend's message, for context this screen owns. */
  title?: string;
  onDismiss?: () => void;
}

const PROBLEM_LIMIT = 25;

export default function ApiErrorPanel({ error, title, onDismiss }: ApiErrorPanelProps) {
  const [rawOpen, setRawOpen] = useState(false);

  if (!error) return null;

  const api = error instanceof ApiError ? error : null;
  const message =
    error instanceof Error ? error.message : String(error);
  const hint =
    api?.hint ?? (error instanceof NetworkError ? error.hint : null);
  const problems = api?.problems ?? [];
  const shown = problems.slice(0, PROBLEM_LIMIT);
  const truncatedByServer = api?.details?.problems_truncated === true;

  return (
    <div className="api-error" role="alert">
      <div className="api-error-head">
        <AlertCircle size={15} className="api-error-icon" />
        <div className="api-error-head-text">
          {title && <div className="api-error-title">{title}</div>}
          <div className="api-error-message">{message}</div>
        </div>
        {api && (
          <div className="api-error-tags">
            <span className="badge badge-error">{api.status}</span>
            {api.code && <span className="badge badge-neutral">{api.code}</span>}
          </div>
        )}
        {onDismiss && (
          <button
            type="button"
            className="api-error-dismiss"
            onClick={onDismiss}
            title="Dismiss. This does not retry anything."
            aria-label="Dismiss this error"
          >
            &times;
          </button>
        )}
      </div>

      {hint && <p className="api-error-hint">{hint}</p>}

      {api?.nothingWasSpent === true && (
        <p className="api-error-spend api-error-spend-free">
          The backend reports that <strong>nothing was spent</strong>: this was
          refused before any provider call.
        </p>
      )}
      {api?.nothingWasSpent === false && (
        <p className="api-error-spend api-error-spend-billed">
          A provider response arrived and was <strong>billed</strong> before the
          application rejected it. Retrying buys another call.
        </p>
      )}
      {api?.failureReason && (
        <p className="api-error-hint">
          Failure kind: <code>{api.failureReason}</code>
        </p>
      )}

      {api?.diagnostic && (
        <div className="api-error-diagnostic">
          <p className="api-error-hint">{api.diagnostic.summary}</p>
          {api.diagnostic.remediation.length > 0 && (
            <ul className="api-error-remediation">
              {api.diagnostic.remediation.map((line) => (
                <li key={line}>{line}</li>
              ))}
            </ul>
          )}
          <p className="api-error-hint">
            {api.diagnostic.retryable
              ? 'The same request may succeed on another attempt.'
              : 'Retrying this request unchanged will not help.'}
            {api.runId && (
              <>
                {' '}
                Diagnostic reference: <code>{api.runId}</code>
              </>
            )}
          </p>
        </div>
      )}

      {shown.length > 0 && (
        <div className="api-error-problems">
          <div className="api-error-problems-head">
            {problems.length} finding{problems.length === 1 ? '' : 's'}
            {truncatedByServer && ' (the backend capped this list)'}
          </div>
          <table className="data-table data-table-compact api-error-table">
            <thead>
              <tr>
                <th>Where</th>
                <th>Kind</th>
                <th>Detail</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((problem, i) => (
                <tr key={`${problem.path}-${problem.kind}-${i}`}>
                  <td>
                    {problem.path ? (
                      <code className="api-error-path">{problem.path}</code>
                    ) : problem.test_id ? (
                      <code className="api-error-path">{problem.test_id}</code>
                    ) : (
                      <span className="text-text-muted">—</span>
                    )}
                  </td>
                  <td>
                    <span className="badge badge-warning">{problem.kind}</span>
                  </td>
                  <td>
                    {problem.detail}
                    {problem.segment_id && (
                      <>
                        {' '}
                        <code className="api-error-path">{problem.segment_id}</code>
                      </>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          {problems.length > shown.length && (
            <p className="api-error-hint">
              {problems.length - shown.length} more not shown; the full payload is
              below.
            </p>
          )}
        </div>
      )}

      {api?.detail != null && (
        <div className="api-error-raw">
          <button
            type="button"
            className="api-error-raw-toggle"
            onClick={() => setRawOpen(!rawOpen)}
            aria-expanded={rawOpen}
          >
            {rawOpen ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
            Raw response payload
          </button>
          {rawOpen && (
            <pre className="api-error-raw-body">
              {JSON.stringify(api.detail, null, 2)}
            </pre>
          )}
        </div>
      )}
    </div>
  );
}
