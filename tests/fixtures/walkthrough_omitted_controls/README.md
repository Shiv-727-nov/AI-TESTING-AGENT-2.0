# The reported walkthrough regression, as it actually happened

`segments.json` is the persisted source catalogue of project
`fc4cc456-753a-4c59-8f62-3fc018b6f044` ("DemoBlaze - walkthrough", recorded
2026-10-12), exported read-only from the database: 24 observations of four
recorded screen keys, which fold to three screens and twelve distinct
controls.

`rejected_stage1.json` is the stage-1 answer that run actually produced,
taken from the debug capture the service wrote
(`FLOW_DEBUG_CAPTURE_DIR`) before the transaction rolled back - three
screens, each with `"elements": []` and `"actions": []`. The run itself
left no `processing_runs` or `llm_calls` row behind, so this file and the
segments are the whole record of it.

Together they reproduce the reported failure offline, with no provider and
no browser: `tests/test_flow_walkthrough_omitted_controls.py`.

## The second failure of the same project

`rejected_stage1b_actions.json` is the stage-1b answer the *retry* of this
capture produced (run `04ea5da5`, 2026-10-12 06:34, purpose
`flow_reconstruction_stage1_actions`), and
`rejected_stage1b_problems.json` is the validator's verdict on it. The
control coverage that failed the first run is satisfied here; what failed
is confidence. The home screen was recorded under two keys, `home` and
`index.html`, which fold into one screen - so the request listed
`SCREEN [home]` above segments reading `On screen "index.html"`, and the
model marked those two interactions `inferred` with the reason "The
interaction occurs on index.html, which corresponds to the home screen in
this application." A true statement about the screen's identity, attached
to the one claim it does not describe.

This run also left no `processing_runs` or `llm_calls` row behind.

## The third failure: navigation identity and cause

`rejected_stage2_navigation.json` is the stage-2 answer of the next retry
(run `61f4483f`, 2026-10-12 06:54, purpose `flow_reconstruction_stage2`),
with `rejected_stage2_problems.json` the validator's verdict. Control
coverage and interaction confidence both pass by now; what failed is the
navigation graph.

The capture records a click on a product card's `div`
(`seg_147cb9_0004`) and a click on the link inside it (`seg_147cb9_0005`)
back to back - one gesture, recorded twice - then one movement to
`prod.html` (`seg_147cb9_0006`) whose `trigger_index` is 5. The request
showed the model no movements and no action citations, so it could not
tell which interaction caused the movement and emitted an edge for each:
two edges for one movement, the first naming the action for the wrong
interaction. Both reported diagnostics are that one guess.

This run also left no `processing_runs` or `llm_calls` row behind.
