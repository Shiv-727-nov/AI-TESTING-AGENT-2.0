"use client";
/* ================================================================
   Source segments — what ingestion actually produced.

   `GET /demo/projects/{id}/documents` and
   `GET /demo/projects/{id}/segments` were both unimplemented in the UI,
   which left two journeys with no screen at all: inspecting an
   ingestion result, and reading the source segments a flow is traced
   back to. Both are free reads that contact no provider.

   Why this matters before the paid step: the mini-PDF runbook's own
   instruction is to confirm the segment count *before* spending
   anything — "if you see 3, the paragraph splitter did not run and the
   reconstruction would be asked about three page-sized blobs, so stop
   rather than paying for it". That check had no home in the UI.

   Segment text is shown verbatim, never summarised: it is the evidence
   every generated claim is traced to.
   ================================================================ */

import { useCallback, useEffect, useMemo, useState } from 'react';
import { useParams, useRouter } from 'next/navigation';
import { ChevronDown, ChevronRight, FileText, Loader, RefreshCw, Search } from 'lucide-react';

import {
  getProjectDocuments,
  getProjectSegments,
} from '../../../../api/services/projectService';
import ApiErrorPanel from '../../../../components/feedback/ApiErrorPanel';
import type { DocumentOut, ProjectSegmentsOut } from '../../../../types';

function formatSeconds(value: number): string {
  const minutes = Math.floor(value / 60);
  const seconds = Math.floor(value % 60);
  return `${minutes}:${String(seconds).padStart(2, '0')}`;
}

export default function SourcesPage() {
  const router = useRouter();
  const params = useParams<{ projectId: string }>();
  const projectId = params?.projectId;

  const [segments, setSegments] = useState<ProjectSegmentsOut | null>(null);
  const [documents, setDocuments] = useState<DocumentOut[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<unknown>(null);
  const [query, setQuery] = useState('');
  const [openDocuments, setOpenDocuments] = useState<Record<string, boolean>>({});

  // The read. Its state updates all happen after the request settles —
  // never synchronously inside the mount effect, whose starting state is
  // already the loading state.
  const read = useCallback(() => {
    if (!projectId) return Promise.resolve();
    const run = async () => {
      const [grouped, docs] = await Promise.all([
        getProjectSegments(projectId),
        getProjectDocuments(projectId).catch(() => [] as DocumentOut[]),
      ]);
      setSegments(grouped);
      setDocuments(docs);
      // Open the first document, so the screen is not a list of closed rows.
      setOpenDocuments(
        grouped.documents.length > 0
          ? { [grouped.documents[0].document_id]: true }
          : {},
      );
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

  const metadataByDocument = useMemo(() => {
    const map: Record<string, DocumentOut> = {};
    for (const document of documents) map[document.id] = document;
    return map;
  }, [documents]);

  const needle = query.trim().toLowerCase();

  if (loading) {
    return (
      <div className="loading-state">
        <Loader size={20} className="animate-spin" />
        <span>Reading the stored source segments&hellip;</span>
      </div>
    );
  }

  return (
    <div className="sources-page">
      {error != null && (
        <ApiErrorPanel error={error} title="Source segments" onDismiss={() => setError(null)} />
      )}

      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            {segments
              ? `${segments.segment_count} source segment(s) across ${segments.document_count} document(s)`
              : 'Source segments'}
          </h2>
          <div className="flex items-center gap-2">
            <div className="sources-search">
              <Search size={14} />
              <input
                className="input"
                type="text"
                placeholder={'Filter by id or text…'}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
            </div>
            <button className="btn btn-secondary btn-sm" onClick={load}>
              <RefreshCw size={14} />
              Refresh
            </button>
          </div>
        </div>
        <div className="card-body">
          <p className="text-text-secondary text-xs">
            These are the addressable slices of the uploaded inputs, exactly as
            stored. Every generated screen, element, action, rule and test case
            cites them by <code>segment_id</code>. Reading them costs nothing and
            contacts no provider.
          </p>
          {segments && segments.segment_count === 0 && (
            <p className="text-text-muted text-xs mt-2">
              Nothing ingested for this project yet. Upload a document from the
              intake screen first.
            </p>
          )}
        </div>
      </div>

      {segments?.documents.map((document) => {
        const open = openDocuments[document.document_id] === true;
        const meta = metadataByDocument[document.document_id];
        const matching = needle
          ? document.segments.filter(
              (segment) =>
                segment.segment_id.toLowerCase().includes(needle) ||
                segment.text.toLowerCase().includes(needle),
            )
          : document.segments;

        return (
          <div className="card" key={document.document_id}>
            <button
              className="section-toggle"
              onClick={() =>
                setOpenDocuments((prev) => ({
                  ...prev,
                  [document.document_id]: !open,
                }))
              }
            >
              {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
              <FileText size={14} />
              <span className="section-toggle-label">{document.filename}</span>
              <span className="badge badge-neutral">{document.source_type}</span>
              {meta?.adapter && (
                <span className="badge badge-info" title="The adapter that parsed this input">
                  {meta.adapter}
                </span>
              )}
              <span className="section-toggle-count">
                {needle
                  ? `${matching.length} of ${document.segment_count}`
                  : `${document.segment_count} segments`}
              </span>
            </button>

            {open && (
              <div className="section-content">
                {meta && Object.keys(meta.document_metadata).length > 0 && (
                  <div className="sources-meta">
                    {Object.entries(meta.document_metadata).map(([key, value]) => (
                      <span key={key} className="badge badge-neutral">
                        {key.replace(/_/g, ' ')}:{' '}
                        {typeof value === 'object' ? JSON.stringify(value) : String(value)}
                      </span>
                    ))}
                  </div>
                )}

                {matching.length === 0 ? (
                  <p className="text-text-muted text-xs" style={{ padding: '8px 16px' }}>
                    No segment in this document matches the filter.
                  </p>
                ) : (
                  <div className="table-wrapper">
                    <table className="data-table data-table-compact">
                      <thead>
                        <tr>
                          <th style={{ width: '12rem' }}>Segment</th>
                          <th style={{ width: '5rem' }}>Ordinal</th>
                          <th style={{ width: '8rem' }}>Location</th>
                          <th>Text, verbatim</th>
                        </tr>
                      </thead>
                      <tbody>
                        {matching.map((segment) => (
                          <tr key={segment.segment_id}>
                            <td><code className="text-xs">{segment.segment_id}</code></td>
                            <td>{segment.ordinal}</td>
                            <td className="text-text-secondary text-xs">
                              {segment.page != null && <div>Page {segment.page}</div>}
                              {segment.start_time != null && (
                                <div>
                                  {formatSeconds(segment.start_time)}
                                  {segment.end_time != null &&
                                    ` – ${formatSeconds(segment.end_time)}`}
                                </div>
                              )}
                              {segment.page == null && segment.start_time == null && '—'}
                            </td>
                            <td className="sources-text">{segment.text}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        );
      })}

      <div className="budget-actions">
        <button
          className="btn btn-secondary btn-sm"
          onClick={() => router.push(`/projects/${projectId}/processing`)}
        >
          Flow reconstruction
        </button>
        <button
          className="btn btn-secondary btn-sm"
          onClick={() => router.push(`/projects/${projectId}/flow-review`)}
        >
          Flow review
        </button>
      </div>
    </div>
  );
}
