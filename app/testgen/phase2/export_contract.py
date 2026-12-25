"""The execution export: one case, one object, every field an executor needs.

**The problem this solves.** Three true things were each a different shape, and
a reader who wanted "the test case" got whichever one they happened to
download:

* the **canonical** suite (`GET /tests/approved`) is the authoring contract -
  prose actions, a `target` naming a control, a prose `expected_result`. It is
  what a reviewer approves and what the generator is held to, and it is
  deliberately *not* executable.
* the **runner payload** (`Phase2Case.to_dict`) carries only keys the runner
  reads - `id`, `name`, `url`, `steps`, `expected` - because a key the runner
  does not read is a claim nobody checks.
* the **conversion report** (`CaseOutcome.to_dict`) carries all of it, split
  across `canonical`, `runner_case`, `evidence` and `execution_readiness`.

So "does a test case have a selector?" had three answers depending on where you
looked, and the export the UI offered served the first - which answers *no* by
design. This module is the fourth shape and the one an executor consumes: the
runner payload, flattened together with the context that payload deliberately
omits, in one object per case.

**It is a serializer, not a source.** Every value here is read from a
`CaseOutcome` that already exists; nothing is computed, defaulted or invented.
A field the evidence does not support is absent or empty, and
`execution_readiness` says why - which is the difference between an export that
is honest and one that is merely complete.

Pure: no database, no browser, no provider, no network.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from app.contracts.assertions import spec_for
from app.testgen.phase2.artifact import Phase2Case, Phase2Expectation, Phase2Step
from app.testgen.phase2.capabilities import RunnerProfile
from app.testgen.phase2.report import CaseOutcome, ConversionReport

__all__ = [
    "EXPORT_SCHEMA_VERSION",
    "REQUIRED_CASE_FIELDS",
    "REQUIRED_STEP_FIELDS",
    "developer_export",
    "export_case",
    "export_suite",
    "missing_execution_fields",
]

#: Bumped when the shape below changes in a way a consumer must notice.
EXPORT_SCHEMA_VERSION = 1

#: What every exported QA case carries. Asserted by
#: `tests/test_execution_export_contract.py` against every case of every
#: project, so a field cannot quietly stop being emitted.
REQUIRED_CASE_FIELDS = (
    "id",
    "name",
    "url",
    "screen_id",
    "preconditions",
    "authentication",
    "test_data",
    "steps",
    "expected",
    "source_refs",
    "execution_readiness",
)

#: What every exported step carries. `value` and `selector` may be `null` -
#: a `goto` has no element and a `click` has no value - but the keys are
#: always present, because a consumer must not have to tell "absent" from
#: "not applicable" by the key's existence.
REQUIRED_STEP_FIELDS = (
    "action",
    "selector",
    "value",
    "screen_id",
    "modality",
    "locator_strategy",
    "source_refs",
)


def _step(step: Phase2Step) -> dict[str, Any]:
    """One step, with its locator and where the locator came from."""
    return {
        "action": step.action,
        #: The Playwright selector, or `null` where the action needs none.
        #: Never a control's plain name: a name is what the *canonical* case
        #: states, and turning it into a selector is what the conversion does.
        "selector": step.selector,
        "value": step.value,
        "screen_id": step.screen_id or None,
        #: Provenance, which a selector alone does not carry.
        "modality": step.modality.value,
        "locator_strategy": step.strategy or None,
        "source_refs": list(step.source_refs),
    }


def _expectation(expectation: Phase2Expectation) -> dict[str, Any]:
    """One assertion, as the registry declares it."""
    spec = spec_for(expectation.type)
    raw_value: str | None = expectation.value or None
    attr_name: str | None = (
        expectation.attribute.strip()
        if isinstance(expectation.attribute, str) and expectation.attribute.strip()
        else None
    )
    if (
        spec is not None
        and spec.name == "attribute_equals"
        and attr_name is None
        and isinstance(raw_value, str)
        and "=" in raw_value
    ):
        lhs, rhs = raw_value.split("=", 1)
        if lhs.strip():
            attr_name = lhs.strip()
            raw_value = rhs
    payload: dict[str, Any] = {
        "type": expectation.type,
        "value": raw_value,
        "selector": expectation.selector,
        "screen_id": expectation.screen_id or None,
        #: Read from `app.contracts.assertions` rather than restated, so an
        #: export cannot describe an assertion differently from the engine
        #: that evaluates it.
        "value_kind": spec.value.value if spec is not None else None,
        "requires_selector": spec.needs_selector if spec is not None else None,
        "modality": expectation.modality.value,
        "locator_strategy": expectation.strategy or None,
        "source_refs": list(expectation.source_refs),
    }
    if (spec is not None and spec.name == "attribute_equals") or attr_name is not None:
        payload["attribute"] = attr_name
    return payload


def _authentication(outcome: CaseOutcome) -> dict[str, Any]:
    """Whether this case needs a session, which one, and why it was decided.

    **Never a provider this project did not declare.** The profile is the one
    the project's own policy names; a project that declares no authentication
    reports `required: false` with a null profile, which is the correct answer
    for most projects and used to be reported as a Google session.
    """
    decision = outcome.authentication
    if decision is None:
        gate = outcome.gate
        auth = gate.auth.to_dict() if gate is not None else {}
        return {
            "required": bool(auth.get("required")),
            "satisfied": bool(auth.get("satisfied", True)),
            "profile": auth.get("profile"),
            "scenario": None,
            "decided_by": None,
            "evidence": [],
            "detail": auth.get("detail", ""),
        }
    requirement = decision.requirement
    return {
        "required": requirement.required,
        "satisfied": requirement.satisfied,
        "profile": requirement.profile,
        #: Which of the seven authentication shapes this case is - a case that
        #: *performs* a sign-in needs no session, and saying only "required:
        #: false" would not explain why.
        "scenario": decision.scenario.value,
        #: Which signal decided it: the project's configuration, a protected
        #: route, the case's own precondition, or nothing.
        "decided_by": decision.signal,
        "evidence": list(decision.evidence),
        "detail": requirement.detail,
    }


def _test_data(canonical: Mapping[str, Any], case: Phase2Case | None) -> dict[str, Any]:
    """The values this case supplies, at the case level and per step.

    Both, because they answer different questions: the case level is what the
    author stated, and the step level is what will actually be typed. A case
    whose steps type nothing has `values: []`, which is not the same as having
    no data requirement - `execution_readiness` is what says whether a value is
    missing, and `NEEDS_DATA` is what it says.
    """
    steps = case.steps if case is not None else ()
    return {
        "case": canonical.get("test_data"),
        "values": [
            {"step": index, "action": step.action, "value": step.value}
            for index, step in enumerate(steps, start=1)
            if step.value is not None
        ],
    }


def _metadata(canonical: Mapping[str, Any]) -> dict[str, Any]:
    """The authoring metadata worth keeping, exactly as the suite states it.

    Carried rather than dropped - a reviewer reads `priority` and `risk`, and
    an export that lost them would be a worse artifact than the canonical one.
    Carried rather than *filled*: a null `requirement_reference` means the
    source named no requirement, and inventing one would be fabrication.
    """
    return {
        key: canonical.get(key)
        for key in (
            "objective",
            "priority",
            "category",
            "test_type",
            "test_level",
            "application_area",
            "behavior_support",
            "requirement_reference",
            "risk",
            "tags",
            "evidence_required",
            "cleanup",
            "automation",
            "notes",
        )
    }


def export_case(outcome: CaseOutcome, *, runner: RunnerProfile) -> dict[str, Any]:
    """One QA case in the execution-export shape.

    Every `REQUIRED_CASE_FIELDS` key is present whatever the case's readiness:
    a consumer must be able to read a `NEEDS_LOCATOR` case and see *which*
    step has no selector, which it cannot do if unconverted cases are a
    different shape.
    """
    case = outcome.case
    canonical = outcome.canonical
    gate = outcome.gate
    screen_id = canonical.get("screen_id") or None
    return {
        "id": outcome.test_id,
        "name": canonical.get("title") or outcome.test_id,
        #: The project's own base URL joined to the screen's recorded route.
        #: `null` only when the evidence states none and the project
        #: configures none - and then `execution_readiness` is `missing_url`.
        "url": case.url if case is not None else None,
        "url_origin": case.url_origin if case is not None else None,
        "screen_id": screen_id,
        "preconditions": list(canonical.get("preconditions") or []),
        "authentication": _authentication(outcome),
        "test_data": _test_data(canonical, case),
        "steps": [_step(step) for step in (case.steps if case is not None else ())],
        "expected": [
            _expectation(expectation) for expectation in (case.expected if case is not None else ())
        ],
        "source_refs": list(canonical.get("source_refs") or []),
        "execution_readiness": (
            gate.to_dict()
            if gate is not None
            else {"status": outcome.gate_status.value, "reasons": [], "kinds": []}
        ),
        #: Whether this object is runnable as it stands. The gate decides; this
        #: states its decision in one boolean so a consumer does not have to
        #: know which of six statuses are runnable.
        "executable": not outcome.gate_status.blocks_dispatch and case is not None,
        "runner": runner.name,
        "engine": runner.engine,
        "metadata": _metadata(canonical),
        #: What is missing, named per field. Empty for a READY case.
        "missing_execution_fields": missing_execution_fields(outcome, runner=runner),
    }


#: Why a developer case is never executable here. One sentence, named, so the
#: export and any future reader of it quote the same reason.
_DEVELOPER_REASON = (
    "a developer case targets a function rather than a browser, and the UI "
    "execution engine performs no such case"
)


def developer_export(case: Any) -> dict[str, Any]:
    """One developer case, and what is not known about it.

    **Not executable, and it says so rather than looking incomplete.** A
    developer case targets a function, and a UI runner has no way to reach
    one; where the component, the function or the file cannot be established
    from the evidence, `grounding` is `discovery_required` and `executable` is
    false. Those nulls are a finding - somebody has to look at the code - and
    filling them with a plausible class name would be fabrication of exactly
    the kind this platform refuses.
    """
    grounding = getattr(case, "grounding", None)
    grounding_value = getattr(grounding, "value", grounding)
    known = [
        name
        for name in ("component", "function_under_test", "file_path_hint", "framework")
        if getattr(case, name, None)
    ]
    return {
        "id": case.test_id,
        "name": case.title,
        "audience": "developer",
        "component": getattr(case, "component", None),
        "function_under_test": getattr(case, "function_under_test", None),
        "file_path_hint": getattr(case, "file_path_hint", None),
        "framework": getattr(case, "framework", None),
        "setup": list(getattr(case, "setup", ()) or []),
        "assertions": list(getattr(case, "assertions", ()) or []),
        "mocks_needed": list(getattr(case, "mocks_needed", ()) or []),
        "source_refs": [
            getattr(ref, "segment_id", ref) for ref in getattr(case, "source_refs", ()) or []
        ],
        "grounding": grounding_value,
        #: Never true. A UI execution engine drives a browser; a unit case
        #: names a function, and reporting it executable would invite a run
        #: that cannot happen.
        "executable": False,
        "execution_readiness": {
            "status": "UNSUPPORTED",
            "reasons": [_DEVELOPER_REASON],
            "kinds": ["developer_case"],
        },
        "established_fields": known,
        "missing_execution_fields": [
            name
            for name in ("component", "function_under_test", "file_path_hint", "framework")
            if not getattr(case, name, None)
        ],
    }


def missing_execution_fields(
    outcome: CaseOutcome, *, runner: RunnerProfile | None = None
) -> list[str]:
    """Which execution-critical fields this case does not have.

    **Mandatory fields only.** A null `requirement_reference` or an empty
    `cleanup` is a source that said nothing, not a defect; a step with no
    selector where its action needs one is a case that cannot run. Only the
    second kind is listed, which is what keeps this list actionable rather
    than a census of unset optional metadata.
    """
    case = outcome.case
    missing: list[str] = []
    if case is None:
        return ["steps", "expected", "url"]
    if not case.url:
        missing.append("url")
    if not case.steps:
        missing.append("steps")
    # **What each action needs, from the profile that declares it.** Guessing
    # that every action needs a selector or a value reported a `scroll` - which
    # the runner performs on the window and which takes neither - as missing a
    # field, and so made a READY case carry one.
    needs = (
        {support.action: support for support in runner.operations.values()}
        if runner is not None
        else {}
    )
    for index, step in enumerate(case.steps, start=1):
        support = needs.get(step.action)
        if support is None:
            continue
        if support.needs_target and not step.selector:
            missing.append(f"steps[{index}].selector")
        if support.needs_value and step.value is None:
            missing.append(f"steps[{index}].value")
    if not case.expected:
        missing.append("expected")
    for index, expectation in enumerate(case.expected, start=1):
        spec = spec_for(expectation.type)
        if spec is None:
            missing.append(f"expected[{index}].type")
            continue
        if spec.needs_selector and not expectation.selector:
            missing.append(f"expected[{index}].selector")
        if spec.name == "attribute_equals":
            has_attr = bool(
                isinstance(expectation.attribute, str) and expectation.attribute.strip()
            )
            has_kv = "=" in (expectation.value or "") and bool(
                (expectation.value or "").split("=", 1)[0].strip()
            )
            if not has_attr and not has_kv:
                missing.append(f"expected[{index}].attribute")
        if spec.needs_value and not expectation.value:
            missing.append(f"expected[{index}].value")
    return missing


def export_suite(
    report: ConversionReport,
    *,
    developer_cases: Sequence[Any] = (),
    project_id: str = "",
    suite_version_no: int | None = None,
    flow_version_no: int | None = None,
) -> dict[str, Any]:
    """The whole suite in the execution-export shape, with its provenance.

    The counts are the gate's, not a second tally: an export that disagreed
    with the readiness screen about how many cases are runnable would be worse
    than no export at all.
    """
    cases = [export_case(outcome, runner=report.runner) for outcome in report.outcomes]
    statuses: dict[str, int] = {}
    for case in cases:
        status = case["execution_readiness"]["status"]
        statuses[status] = statuses.get(status, 0) + 1
    return {
        "export_schema_version": EXPORT_SCHEMA_VERSION,
        "project_id": project_id,
        "suite_version_no": suite_version_no,
        "flow_version_no": flow_version_no,
        "runner": report.runner.name,
        "engine": report.runner.engine,
        "counts": {
            "qa_total": len(cases),
            "executable": sum(1 for case in cases if case["executable"]),
            "developer_total": len(developer_cases),
            "readiness": dict(sorted(statuses.items())),
        },
        "qa": cases,
        "developer": [developer_export(case) for case in developer_cases],
    }
