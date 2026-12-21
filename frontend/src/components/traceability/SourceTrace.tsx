import { useState } from 'react';
import { ExternalLink, ChevronDown, ChevronUp } from 'lucide-react';
import type { ResolvedSegment, SourceRef } from '../../types';

/* ================================================================
   Source traceability panel.

   Previously this could only show segment ids: there was no API to ask what a
   segment referred to, so the detail view said "Segment data not loaded (M4
   feature)". It now receives resolved segments and shows the real evidence.

   Three things it is careful about:

   - It renders only the locators the segment actually has. `location.available`
     names them, so a PDF paragraph shows a page and a transcript turn shows a
     timestamp, and neither shows a fabricated zero.
   - A verified character span is highlighted inside the excerpt. A span that no
     longer fits the stored text is reported as stale and *not* applied, because
     highlighting the wrong words is worse than highlighting none.
   - A reference that cannot be resolved gets a reason, not a blank panel.
   ================================================================ */

interface SourceTraceProps {
  sourceRefs: SourceRef[];
  segments: Record<string, ResolvedSegment>;
  /** Why a reference could not be resolved, keyed by segment id. */
  unresolved?: Record<string, string>;
  compact?: boolean;
}

/** Seconds as m:ss, so a timestamp reads as a position rather than a number. */
function formatSeconds(value: number): string {
  const minutes = Math.floor(value / 60);
  const seconds = Math.floor(value % 60);
  return `${minutes}:${String(seconds).padStart(2, '0')}`;
}

/**
 * The excerpt with the verified span highlighted.
 *
 * Offsets are code-point indices into the stored text, which is what Python
 * slicing produces on the backend. JavaScript string indices are UTF-16 code
 * units, so they differ for characters outside the BMP (emoji, some scripts).
 * `Array.from` splits into code points, which makes the two conventions agree —
 * translating at this boundary rather than changing the stored coordinate.
 */
function Highlighted({ text, start, end }: { text: string; start: number; end: number }) {
  const points = Array.from(text);
  if (start < 0 || end > points.length || end <= start) {
    return <>{text}</>;
  }
  return (
    <>
      {points.slice(0, start).join('')}
      <mark className="source-trace-highlight">{points.slice(start, end).join('')}</mark>
      {points.slice(end).join('')}
    </>
  );
}

function LocationMeta({ segment }: { segment: ResolvedSegment }) {
  const { location } = segment;
  const has = (name: string) => location.available.includes(name);
  return (
    <div className="source-trace-meta">
      <span>{segment.filename}</span>
      <span>{segment.source_type}</span>
      {has('page') && <span>Page {location.page}</span>}
      {has('start_time') && (
        <span>
          {formatSeconds(location.start_time as number)}
          {has('end_time') ? ` – ${formatSeconds(location.end_time as number)}` : ''}
        </span>
      )}
      {has('observation_index') && <span>Step {location.observation_index}</span>}
      {has('screen_key') && <span>{location.screen_key}</span>}
      {has('target_role') && (
        <span>
          {has('action') ? `${location.action} ` : ''}
          {location.target_role}
          {has('target_name') ? ` "${location.target_name}"` : ''}
        </span>
      )}
      {has('from_screen_key') && <span>from {location.from_screen_key}</span>}
      {has('url') && (
        <span title="Query string removed by the backend">{location.url}</span>
      )}
    </div>
  );
}

export default function SourceTrace({
  sourceRefs,
  segments,
  unresolved = {},
  compact = false,
}: SourceTraceProps) {
  const [expanded, setExpanded] = useState<string | null>(null);

  if (sourceRefs.length === 0) {
    return <span className="text-text-muted text-xs">No source references</span>;
  }

  if (compact) {
    return (
      <div className="flex flex-wrap gap-1">
        {sourceRefs.map((ref, i) => (
          <span
            key={`${ref.segment_id}-${i}`}
            className="source-tag"
            title={segments[ref.segment_id]?.text ?? unresolved[ref.segment_id] ?? ref.segment_id}
          >
            {ref.segment_id}
            {ref.confidence === 'inferred' && (
              <span className="source-tag-inferred">inferred</span>
            )}
          </span>
        ))}
      </div>
    );
  }

  return (
    <div className="source-trace">
      <div className="source-trace-header">
        <ExternalLink size={12} />
        <span>Source Traceability</span>
        <span className="source-trace-count">{sourceRefs.length}</span>
      </div>
      <div className="source-trace-list">
        {sourceRefs.map((ref, i) => {
          const segment = segments[ref.segment_id];
          // Two refs may cite the same segment with different spans or
          // different confidence, so identity here is the position, not
          // the segment id — which previously collided as a React key and
          // collapsed both rows into one.
          const refKey = `${ref.segment_id}-${i}`;
          const isExpanded = expanded === refKey;
          const hasSpan = ref.start_char != null && ref.end_char != null;
          // A span is only applied when it still fits the text now stored.
          const spanFits =
            hasSpan && segment != null && (ref.end_char as number) <= segment.char_count;
          return (
            <div key={refKey} className="source-trace-item">
              <button
                className="source-trace-item-header"
                onClick={() => setExpanded(isExpanded ? null : refKey)}
              >
                <div className="source-trace-item-left">
                  <code className="source-trace-id">{ref.segment_id}</code>
                  <span
                    className={`badge ${ref.confidence === 'explicit' ? 'badge-success' : 'badge-warning'}`}
                  >
                    {ref.confidence}
                  </span>
                  {spanFits && <span className="badge badge-info">exact quote</span>}
                  {hasSpan && !spanFits && segment != null && (
                    <span className="badge badge-warning" title="The source changed after this reference was made">
                      stale span
                    </span>
                  )}
                </div>
                {isExpanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
              </button>

              {isExpanded && segment && (
                <div className="source-trace-detail">
                  <LocationMeta segment={segment} />
                  <blockquote className="source-trace-excerpt">
                    &ldquo;
                    {spanFits ? (
                      <Highlighted
                        text={segment.text}
                        start={ref.start_char as number}
                        end={ref.end_char as number}
                      />
                    ) : (
                      segment.text
                    )}
                    &rdquo;
                  </blockquote>
                  {hasSpan && !spanFits && (
                    <p className="source-trace-reason">
                      A precise quotation was recorded but no longer matches the stored
                      text, so the whole segment is shown instead.
                    </p>
                  )}
                  {ref.inference_reason && (
                    <p className="source-trace-reason">Inference: {ref.inference_reason}</p>
                  )}
                  {ref.asserted_by && ref.asserted_by.length > 0 && (
                    <p className="source-trace-reason">
                      Asserted by: {ref.asserted_by.join(' → ')}
                    </p>
                  )}
                </div>
              )}

              {isExpanded && !segment && (
                <div className="source-trace-detail">
                  <span className="text-text-muted text-xs">
                    {unresolved[ref.segment_id] ?? 'This evidence could not be loaded.'}
                  </span>
                  {ref.inference_reason && (
                    <p className="source-trace-reason" style={{ marginTop: '8px' }}>
                      Inference: {ref.inference_reason}
                    </p>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
