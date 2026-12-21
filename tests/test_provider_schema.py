"""The exact Gemini-facing request, checked against what the provider accepts.

Two stage-1 outages, one root cause each, both invisible to the tests that
existed at the time:

1. `screens` was a positional tuple, so Pydantic emitted `prefixItems` — not a
   field of `google.genai.types.JSONSchema` at all.
2. `screens` then carried `minItems` equal to the number of observed screens.
   That *parses*: `JSONSchema` accepts it and so does the semantic converter.
   The provider still refused every request where the bound was large, with a
   bare `400 INVALID_ARGUMENT` and no `fieldViolations` — while the identical
   schema at `minItems: 1` or `2` had been accepted by the same model on the
   same endpoint for weeks.

The second one is why this module checks more than a keyword allowlist. A
keyword can parse and still be rejected by schema-constrained decoding, and the
only property that distinguishes the requests that worked from the ones that did
not is this: **what we send must not depend on how much source material there
is.** `test_the_sent_schema_does_not_vary_with_catalogue_size` is that
invariant, and it is the test that would have caught both outages.

Everything here is offline. **No API call is made and no key is needed**: the
request body is built with the SDK's own converters against a stub client, and
judged by the SDK's own types.

**The SDK runs in a subprocess.** `import app.llm` is promised to load no vendor
package, and `tests/test_llm_gemini.py` asserts that by checking `sys.modules`,
which is shared across the pytest session — so a single in-process `import
google.genai` anywhere would break those tests wherever they ran. Same rule as
`tests/test_llm_anthropic.py`.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.flow.completeness import SourceEvidence
from app.flow.prompt import FlowPromptContext, build_stage1_prompt
from app.flow.staged import (
    FlowDraft,
    ScreenRequirement,
    build_navigation_model,
    build_scoped_navigation_model,
    build_stage1_model,
)
from app.flow.transcript import build_evidence_model
from app.llm.gemini import gemini_response_schema
from app.schemas.flow import Action, Flow, Screen
from app.schemas.source import SourceRef
from app.testgen.schemas import GeneratedTestSuite
from tests.completeness_fixtures import long_walkthrough_segments, walkthrough_segments

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: The two-screen stage-1 model, as the small login walkthrough asks for it.
SMALL = "stage1_two_screens"
#: The fifteen-screen stage-1 model the 219-segment walkthrough asks for.
LARGE = "stage1_219_segments"

#: Keywords that must never reach the provider. `prefixItems` is not part of the
#: accepted surface at all; the length bounds parse and are then refused by
#: constrained decoding once they are large, so neither is worth sending.
FORBIDDEN_KEYWORDS = ("prefixItems", "minItems", "maxItems", "unevaluatedItems")


def requirements_for(segments: list[Any]) -> list[ScreenRequirement]:
    """The stage-1 requirements a capture's own evidence projects."""
    return [
        ScreenRequirement(*entry)
        for entry in SourceEvidence.from_segments(segments).screen_requirements()
    ]


def scoped_navigation_screens() -> list[Screen]:
    """Two screens with one action each, which is the shape that needs scoping.

    Distinct action IDs per screen: the whole point of the scoped schema is that
    `checkout-action` is legal leaving `checkout` and illegal leaving `cart`.
    """
    ref = [SourceRef(segment_id="seg_a1b2c3_0000", confidence="explicit")]
    return [
        Screen(
            screen_id="cart",
            name="Cart",
            source_refs=ref,
            actions=[
                Action(action_id="view-cart-action", description="Open the cart", source_refs=ref)
            ],
        ),
        Screen(
            screen_id="checkout",
            name="Checkout",
            source_refs=ref,
            actions=[
                Action(action_id="checkout-action", description="Place the order", source_refs=ref)
            ],
        ),
    ]


def provider_schemas() -> dict[str, dict[str, Any]]:
    """Every schema this project can put on the wire, keyed by name.

    Imported by the subprocesses below as well as the tests here, so both judge
    the same objects.
    """
    return {
        "flow": gemini_response_schema(Flow),
        "flow_draft": gemini_response_schema(FlowDraft),
        SMALL: gemini_response_schema(build_stage1_model(requirements_for(walkthrough_segments()))),
        LARGE: gemini_response_schema(
            build_stage1_model(requirements_for(long_walkthrough_segments()))
        ),
        "navigation_plan": gemini_response_schema(
            build_navigation_model(["login", "dashboard"], ["sign-in", "sign-out"])
        ),
        # The screen-scoped plan the staged path actually sends. A `oneOf` over
        # one variant per screen, which is the construct a flat `enum` could not
        # express — so it belongs here, judged by the SDK's own types, before it
        # reaches a paid call.
        "scoped_navigation_plan": gemini_response_schema(
            build_scoped_navigation_model(scoped_navigation_screens())
        ),
        # The other union this project sends. Registered here because the
        # `oneOf` -> `anyOf` rewrite in `app.llm.gemini._reduce` is shared, so
        # both unions must stay acceptable to the SDK, not just the new one.
        "evidence_model": gemini_response_schema(
            build_evidence_model(["seg_a1b2c3_0000", "seg_a1b2c3_0001"])
        ),
        # The test-generation output contract. It is the one schema that opts
        # `minLength` back in (`provider_schema_keep`), so it is also the one
        # that most needs the SDK's verdict before a paid call.
        "generated_test_suite": gemini_response_schema(GeneratedTestSuite),
    }


def stage1_config(segments: list[Any]) -> dict[str, Any]:
    """The `config` dict `GeminiProvider.generate_structured` builds for stage 1.

    Assembled here rather than imported because the provider builds it inline;
    `test_the_request_config_matches_the_provider` pins the two together, so this
    copy cannot drift without failing.
    """
    settings = Settings(_env_file=None)
    evidence = SourceEvidence.from_segments(segments)
    prompt = build_stage1_prompt(
        FlowPromptContext(
            project_name="p",
            project_description=None,
            website_name=None,
            website_base_url=None,
        ),
        segments,
        observed_screens=evidence.screen_requirements(),
    )
    return {
        "max_output_tokens": settings.llm_max_output_tokens,
        "response_mime_type": "application/json",
        "response_json_schema": gemini_response_schema(
            build_stage1_model(requirements_for(segments))
        ),
        "system_instruction": prompt.system,
        "_prompt": prompt.user,
    }


def keys_of(node: Any) -> set[str]:
    """Every mapping key anywhere in the schema, at any depth."""
    if isinstance(node, dict):
        return set(node) | {key for value in node.values() for key in keys_of(value)}
    if isinstance(node, list):
        return {key for item in node for key in keys_of(item)}
    return set()


def run_python(code: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


#: The SDK's verdict on each schema, from a clean interpreter. Every judgement
#: the SDK can make offline: field names, the semantic conversion both endpoints
#: apply, and the config object the request is built from.
_VERDICT_SCRIPT = """
import json
from google.genai import types
from tests.test_provider_schema import provider_schemas

verdict = {}
for name, schema in provider_schemas().items():
    problems = []
    try:
        parsed = types.JSONSchema.model_validate(schema)
    except Exception as exc:
        parsed = None
        problems.append("JSONSchema: " + "; ".join(
            ".".join(str(part) for part in error["loc"]) for error in exc.errors()
        ))
    if parsed is not None:
        for api_option in ("GEMINI_API", "VERTEX_AI"):
            try:
                types.Schema.from_json_schema(
                    json_schema=parsed,
                    api_option=api_option,
                    raise_error_on_unsupported_field=True,
                )
            except Exception as exc:
                problems.append(api_option + ": " + str(exc)[:200])
    try:
        types.GenerateContentConfig(
            max_output_tokens=16000,
            response_mime_type="application/json",
            response_json_schema=schema,
            system_instruction="system",
        )
    except Exception as exc:
        problems.append("GenerateContentConfig: " + str(exc)[:200])
    verdict[name] = problems or None
print(json.dumps(verdict))
"""

#: The full stage-1 request body, built by the SDK's own converters.
_REQUEST_SCRIPT = """
import json
from google.genai import models, types
from tests.completeness_fixtures import long_walkthrough_segments, walkthrough_segments
from tests.test_provider_schema import stage1_config


class Stub:
    def __init__(self, vertexai):
        self.vertexai = vertexai


bodies = {}
for label, segments in (
    ("small", walkthrough_segments()),
    ("large", long_walkthrough_segments()),
):
    config = stage1_config(segments)
    prompt = config.pop("_prompt")
    for endpoint in ("mldev", "vertex"):
        stub = Stub(endpoint == "vertex")
        params = types._GenerateContentParameters(
            model="gemini-3-flash-preview", contents=prompt, config=config
        )
        convert = getattr(models, "_GenerateContentParameters_to_" + endpoint)
        body = convert(stub, params, None, params)
        body.pop("config", None)
        bodies[label + "/" + endpoint] = body
print(json.dumps(bodies))
"""


@pytest.fixture(scope="module")
def sdk_verdict() -> dict[str, list[str] | None]:
    """`None` when the SDK accepts a schema, else the problems it reports."""
    return json.loads(run_python(_VERDICT_SCRIPT))


@pytest.fixture(scope="module")
def request_bodies() -> dict[str, dict[str, Any]]:
    """The exact stage-1 HTTP bodies, per catalogue size and endpoint."""
    return json.loads(run_python(_REQUEST_SCRIPT))


# --- 1. the invariant that would have caught both outages -------------------------


def test_the_sent_schema_does_not_vary_with_catalogue_size() -> None:
    """14 segments and 219 segments must ask the provider for the same thing.

    Both outages were a schema that grew a constraint out of the input: first a
    slot per observed screen, then a floor equal to how many there were. A
    request whose shape tracks the evidence is a request that is only ever
    tested at the size someone happened to try.
    """
    small = provider_schemas()[SMALL]
    large = provider_schemas()[LARGE]

    assert small == large, "the schema must not encode how much source there is"


def test_the_sent_request_does_not_vary_with_catalogue_size(
    request_bodies: dict[str, dict[str, Any]],
) -> None:
    """The same, one level up: only the prompt text may differ."""
    for endpoint in ("mldev", "vertex"):
        small = request_bodies[f"small/{endpoint}"]["generationConfig"]
        large = request_bodies[f"large/{endpoint}"]["generationConfig"]
        assert small == large, f"generationConfig differs on {endpoint}"


@pytest.mark.parametrize("name", list(provider_schemas()))
@pytest.mark.parametrize("keyword", FORBIDDEN_KEYWORDS)
def test_no_provider_facing_schema_contains_a_forbidden_keyword(name: str, keyword: str) -> None:
    """Asserted recursively, at every depth, for every schema we can send."""
    assert keyword not in keys_of(provider_schemas()[name])


def test_the_reduction_drops_the_forbidden_keywords() -> None:
    """Defence in depth: none of them is whitelisted for the wire."""
    from app.llm.gemini import _SUPPORTED_SCHEMA_KEYS, _reduce

    assert not set(FORBIDDEN_KEYWORDS) & _SUPPORTED_SCHEMA_KEYS
    assert _reduce(
        {"type": "array", "items": {"type": "string"}, "minItems": 15, "maxItems": 15}
    ) == {"type": "array", "items": {"type": "string"}}


def test_the_floor_is_still_enforced_after_the_response() -> None:
    """Dropping the bound from the wire must not drop it from the contract."""
    from pydantic import ValidationError

    schema = build_stage1_model(requirements_for(long_walkthrough_segments()))

    assert schema.model_json_schema()["properties"]["screens"]["minItems"] == 15
    with pytest.raises(ValidationError) as exc:
        schema.model_validate({"schema_version": 1, "name": "n", "screens": [], "source_refs": []})
    assert "too_short" in {error["type"] for error in exc.value.errors()}


# --- 2. the whole surface, against the SDK's own types ----------------------------


@pytest.mark.parametrize("name", list(provider_schemas()))
def test_the_sdk_accepts_every_schema_we_send(
    name: str, sdk_verdict: dict[str, list[str] | None]
) -> None:
    """Field names, both endpoints' semantic conversion, and the config object."""
    assert sdk_verdict[name] is None, f"{name}: {sdk_verdict[name]}"


@pytest.mark.parametrize("endpoint", ["mldev", "vertex"])
@pytest.mark.parametrize("size", ["small", "large"])
def test_the_stage1_request_body_is_well_formed(
    size: str, endpoint: str, request_bodies: dict[str, dict[str, Any]]
) -> None:
    """The exact body the SDK would POST, built by its own converter."""
    body = request_bodies[f"{size}/{endpoint}"]

    assert sorted(body["generationConfig"]) == [
        "maxOutputTokens",
        "responseJsonSchema",
        "responseMimeType",
    ]
    assert body["generationConfig"]["responseMimeType"] == "application/json"
    assert body["contents"][0]["role"] == "user"
    assert body["contents"][0]["parts"][0]["text"].strip(), "no empty prompt part"
    assert body["systemInstruction"]["parts"][0]["text"].strip()
    assert json.dumps(body), "serializable as an HTTP body"


def test_the_request_config_matches_the_provider() -> None:
    """`stage1_config` must stay the config `GeminiProvider` actually builds.

    Read off the provider rather than trusted: this module would otherwise pin a
    request nobody sends.
    """
    import inspect

    from app.llm.gemini import GeminiProvider

    source = inspect.getsource(GeminiProvider.generate_structured)
    for key in ("max_output_tokens", "response_mime_type", "response_json_schema"):
        assert f'"{key}"' in source
    assert set(stage1_config(walkthrough_segments())) == {
        "max_output_tokens",
        "response_mime_type",
        "response_json_schema",
        "system_instruction",
        "_prompt",
    }


# --- 3. the shape of the stage-1 schema -------------------------------------------


def test_stage1_screens_is_an_unbounded_homogeneous_array() -> None:
    """One item schema for every screen, and no array bound on the wire.

    The item type is `ObservedScreen` since the walkthrough regression, which
    is still one schema for every screen - the positional construct the
    provider refuses is what this guards, and it is as absent as before. What
    changed is inside the item: `elements` and `actions` are `required`
    properties, because a model answered a real capture with both lists empty.
    """
    sent = provider_schemas()[LARGE]
    screens = sent["properties"]["screens"]

    assert screens["type"] == "array"
    assert screens["items"] == {"$ref": "#/$defs/ObservedScreen"}, "one schema per screen"
    assert not {"minItems", "maxItems", "prefixItems"} & set(screens)
    assert set(sent["$defs"]["ObservedScreen"]["required"]) == {
        "screen_id",
        "name",
        "elements",
        "actions",
        # Required since a live two-batch run returned a screen carrying 64
        # cited elements and no citation of its own. `required` is a keyword
        # the provider keeps, unlike the array bounds above, so this is the
        # one place the omission can be prevented rather than detected. See
        # `app.flow.staged.ObservedScreen`.
        "source_refs",
    }


def test_the_large_capture_is_the_shape_that_failed() -> None:
    """Guards the fixture: 219 segments over 15 screens, three of them silent."""
    requirements = requirements_for(long_walkthrough_segments())

    assert len(long_walkthrough_segments()) == 219
    assert len(requirements) == 15
    assert sum(1 for r in requirements if not r.min_elements and not r.min_actions) == 3


# --- 4. the one opt-in: `minLength` for the generation schema --------------------
#
# A live run answered `qa.8.steps.0.test_data` with `""`. `VerbatimStr` refuses
# it (`string_too_short`), but the bound never reached the decoder: the
# reduction drops every length keyword, so the model was offered a bare
# `string | null` and an empty string was a legal answer to it.
#
# The reduction is right to be careful — `minItems: 15` was refused outright by
# constrained decoding — but that evidence was only ever about a *large* bound,
# and `minItems: 1` had always been accepted. So `minLength` is opted back in by
# the one schema that needs it, and the invariant that matters is that **no
# other schema changed**.


def test_the_generation_schema_sends_the_non_empty_bound_for_test_data() -> None:
    """The constraint reaches the model, not just Pydantic.

    This is the whole point of the opt-in: before it, the string branch of
    `test_data` arrived with no lower bound at all.
    """
    sent = provider_schemas()["generated_test_suite"]
    test_data = sent["$defs"]["QATestStep"]["properties"]["test_data"]

    string_branch = [b for b in test_data["anyOf"] if b.get("type") == "string"]
    assert string_branch, test_data
    assert string_branch[0]["minLength"] == 1
    # Null stays legal: a step that supplies no input of its own needs it.
    assert {"type": "null"} in test_data["anyOf"]


def test_the_generation_schema_bound_is_the_smallest_possible_one() -> None:
    """Every kept bound is 1 — the regime `minItems: 1` always worked in.

    A larger bound is what the provider refused, so this asserts the opt-in
    cannot have smuggled one in: the invariant is the *value*, not the count.
    """
    sent = provider_schemas()["generated_test_suite"]
    bounds = [
        node["minLength"] for node in _walk(sent) if isinstance(node, dict) and "minLength" in node
    ]

    assert bounds, "the opt-in kept nothing"
    assert set(bounds) == {1}, sorted(set(bounds))


def test_the_flow_schema_is_unchanged_by_the_opt_in() -> None:
    """Flow reconstruction sends exactly what it sent before.

    The opt-in is per model and the flow contract declares none, so this is the
    guarantee that a test-generation fix cannot alter a reconstruction request.
    """
    assert "minLength" not in keys_of(provider_schemas()["flow"])
    assert "minLength" not in keys_of(provider_schemas()["flow_draft"])
    assert "minLength" not in keys_of(provider_schemas()[SMALL])
    assert "minLength" not in keys_of(provider_schemas()["navigation_plan"])
    assert "minLength" not in keys_of(provider_schemas()["scoped_navigation_plan"])


def test_the_stored_contract_keeps_the_default_reduction() -> None:
    """Only `GeneratedTestSuite` opts in, not the permissive stored contract."""
    from app.schemas.testing import TestSuite

    assert "minLength" not in keys_of(gemini_response_schema(TestSuite))
    assert GeneratedTestSuite.provider_schema_keep == ("minLength",)
    assert not hasattr(TestSuite, "provider_schema_keep")


def test_the_opt_in_is_the_only_difference_from_the_default_reduction() -> None:
    """Dropping `minLength` back out reproduces the old bytes exactly.

    So the opt-in adds a bound and changes nothing else about the request —
    which is what makes it a safe thing to carry for one call.
    """
    from app.llm.gemini import _reduce

    opted_in = provider_schemas()["generated_test_suite"]
    default = _reduce(GeneratedTestSuite.model_json_schema())

    assert _without(opted_in, "minLength") == default


def _walk(node: Any) -> Any:
    """Every mapping in a schema, at any depth."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk(value)


def _without(node: Any, keyword: str) -> Any:
    """`node` with every occurrence of `keyword` removed, at any depth."""
    if isinstance(node, dict):
        return {k: _without(v, keyword) for k, v in node.items() if k != keyword}
    if isinstance(node, list):
        return [_without(v, keyword) for v in node]
    return node
