/* ================================================================
   Which segments a flow cites.

   The frontend mirror of `Flow.referenced_segment_ids()`. It walks the same
   places the backend's own claim walker does — the flow root, each screen, its
   elements and their validations, its actions and rules, and the navigation
   edges — so the evidence panel asks for exactly the references the artifact
   contains and no others.

   Kept in one function rather than inlined per view: a reference that a view
   forgets to collect shows up as "evidence could not be loaded", which looks
   like a backend fault and is not one.
   ================================================================ */

import type { Flow } from '../types';

export function collectSegmentIds(flow: Flow): string[] {
  const ids: string[] = [];
  const take = (refs?: { segment_id: string }[]) => {
    for (const ref of refs ?? []) ids.push(ref.segment_id);
  };

  take(flow.source_refs);
  take(flow.rules?.flatMap((rule) => rule.source_refs ?? []));
  for (const edge of flow.navigation ?? []) take(edge.source_refs);
  for (const screen of flow.screens ?? []) {
    take(screen.source_refs);
    for (const element of screen.elements ?? []) {
      take(element.source_refs);
      for (const validation of element.validations ?? []) take(validation.source_refs);
    }
    for (const action of screen.actions ?? []) take(action.source_refs);
    for (const rule of screen.rules ?? []) take(rule.source_refs);
  }
  return ids;
}
