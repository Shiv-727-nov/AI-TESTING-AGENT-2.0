import type { Flow } from '../types/index.ts';

/**
 * Remove one element from one screen, and unlink every action on that screen
 * that pointed at it (review item R-28).
 *
 * Removing only the element left actions naming an `element_id` that no longer
 * exists; the backend rejects that flow, so the reviewer's next save failed
 * with an error about an action they never touched. The action itself is kept
 * - what the user does is still true - and only its link to the element is
 * cleared. `detached` says how many were unlinked, so the UI can tell them.
 */
export function withoutElement(
  flow: Flow,
  screenId: string,
  elementId: string,
): { flow: Flow; detached: number } {
  let detached = 0;
  const screens = flow.screens.map((screen) => {
    if (screen.screen_id !== screenId) return screen;
    return {
      ...screen,
      elements: screen.elements.filter((el) => el.element_id !== elementId),
      actions: screen.actions.map((action) => {
        if (action.element_id !== elementId) return action;
        detached += 1;
        return { ...action, element_id: null };
      }),
    };
  });
  return { flow: { ...flow, screens }, detached };
}
