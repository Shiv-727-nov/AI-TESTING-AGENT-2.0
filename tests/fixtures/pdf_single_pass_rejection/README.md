# The PDF reconstruction failure, as it actually happened

Project `36461c93-e034-449a-943c-28370d05a9f3`
("DemoBlaze Store — QA Walkthrough & Requirements"), 2026-10-12 17:02.

A 3-page PDF ingested cleanly: 32 ordered segments across 3 pages, headings and
table rows intact. Nothing in the PDF-specific path failed.

What failed is the **single-pass flow reconstruction** that a document project
takes. The PDF carries no observation metadata, so `SourceEvidence.from_segments`
finds no observed screens, `_uses_staged_generation` is false, and the run goes
to `_generate_valid_flow` — one provider call against the whole `Flow` contract,
prompt version 6, purpose `flow_reconstruction`.

Gemini answered HTTP 200 with `rejected_flow_response.json`: three screens
carrying **no elements and no actions**, and three navigation edges naming three
`action_id`s that therefore do not exist. `Flow._check_references` refused it,
the provider turned the `ValidationError` into
`LLMError("provider output did not match the requested schema")`, and - at
`FLOW_REPAIR_ATTEMPTS=0` - the run ended there and rolled back. That rollback is
why the project has no `processing_runs` and no `llm_calls` row, and why this
capture (written by `FLOW_DEBUG_CAPTURE_DIR`) is the only record.

`rejection.json` is the validator's verdict as stored. `segments.json` is the
project's persisted catalogue, exported read-only, which is what proves the
routing: no observation metadata, so the walkthrough path was never involved.

This is the single-pass weakness `app/flow/staged.py` documents in its own
module docstring - a model minting an `action_id` namespace and referencing it
in the same response - and the walkthrough path is immune to it because stage 2
chooses `action_id` from an enumeration of what stage 1 actually declared.
