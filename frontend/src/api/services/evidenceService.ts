/* ================================================================
   Evidence service — resolves source references to their excerpts.

   Uses the real backend endpoints:
     GET  /projects/{id}/evidence/segments/{segment_id}
     POST /projects/{id}/evidence/segments
     GET  /projects/{id}/evidence/flow/versions/{version_no}

   This is what the "Segment data not loaded" placeholder in SourceTrace was
   waiting for: a segment id alone says nothing, and until now there was no way
   to ask the backend what it refers to.

   Requests are batched on purpose. A flow-review page holds a whole flow's
   references, and resolving them one at a time would be a request per citation;
   the bulk route accepts up to MAX_BULK_SEGMENTS (200) in one call, preserves
   the order asked, and reports each failure individually rather than failing
   the batch.
   ================================================================ */

import { apiGet, apiPost } from '../client';
import type {
  EvidenceResolution,
  FlowEvidenceMap,
  ResolvedSegment,
} from '../../types';

/** The backend's own bound on one bulk request. Mirrors MAX_BULK_SEGMENTS. */
export const MAX_BULK_SEGMENTS = 200;

export async function getSegment(
  projectId: string,
  segmentId: string,
): Promise<ResolvedSegment> {
  return apiGet<ResolvedSegment>(
    `/projects/${projectId}/evidence/segments/${encodeURIComponent(segmentId)}`,
  );
}

export async function resolveSegments(
  projectId: string,
  segmentIds: string[],
): Promise<EvidenceResolution> {
  if (segmentIds.length === 0) {
    return { resolved: [], unresolved: [] };
  }
  return apiPost<EvidenceResolution>(
    `/projects/${projectId}/evidence/segments`,
    { segment_ids: segmentIds },
  );
}

export async function getFlowEvidence(
  projectId: string,
  versionNo: number,
): Promise<FlowEvidenceMap> {
  return apiGet<FlowEvidenceMap>(
    `/projects/${projectId}/evidence/flow/versions/${versionNo}`,
  );
}

// The test-suite equivalent of the map above lives in `testService` as
// `getTestEvidence`, beside the rest of the suite endpoints. Kept in one
// place rather than two, so there is no second spelling to drift.

/**
 * Resolve every segment a flow cites, in pages of MAX_BULK_SEGMENTS, and return
 * them keyed by id — the shape SourceTrace already expects for its `segments`
 * prop.
 *
 * Unresolved references are returned separately rather than omitted silently:
 * the panel shows *why* a reference cannot be displayed, which is the
 * difference between a useful empty state and a broken one.
 */
export async function resolveSegmentMap(
  projectId: string,
  segmentIds: string[],
): Promise<{
  segments: Record<string, ResolvedSegment>;
  unresolved: Record<string, string>;
}> {
  const unique = Array.from(new Set(segmentIds));
  const segments: Record<string, ResolvedSegment> = {};
  const unresolved: Record<string, string> = {};

  for (let i = 0; i < unique.length; i += MAX_BULK_SEGMENTS) {
    const page = unique.slice(i, i + MAX_BULK_SEGMENTS);
    const result = await resolveSegments(projectId, page);
    for (const segment of result.resolved) {
      segments[segment.segment_id] = segment;
    }
    for (const miss of result.unresolved) {
      unresolved[miss.segment_id] = miss.detail;
    }
  }
  return { segments, unresolved };
}
