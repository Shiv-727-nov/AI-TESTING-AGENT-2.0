"""Screen IDs a walkthrough reconstruction may legally declare — and only those.

**The failure this exists for.** A Toolshop walkthrough (project `c4b811b4`, run
`e115c644`, `flow_reconstruction_stage1`, prompt version 9) returned eight
screens, four of whose `screen_id` values were **URL routes**::

    product/01m5ma4df9tq943phdsdqt5qwy
    product/01m5ma4dfvhvxsx9t18sd85mbw
    product/01m5ma4djmfx8s5ag2fjrex7sp
    auth/login

`app.schemas.common.Identifier` is `^[A-Za-z0-9][A-Za-z0-9_.:\\-]*$`, which has
no `/`, so `model_validate_json` refused the whole response. The call was not
truncated — `stop_reason: STOP`, 20,080 output tokens of a 32,000 ceiling — so
the output was complete, correct in substance, and rejected on four characters.

**Why this is a walkthrough problem specifically.** A walkthrough's evidence
*is* a sequence of visited URLs, so naming a screen after its route is the most
natural answer the model can give, and the recorded `screen_key` values it is
shown are route-shaped. A document or a transcript names screens the way its
prose does (`S-01`, "Sign-in screen"), which is why those paths have never hit
this and must not be changed: `app.flow.service` applies this normalizer at
exactly one call site, the capture stage-1 schema, and nowhere else.

**What normalising is and is not.** It is a deterministic rename of an
identifier, applied *before* the pattern is checked, so the information in the
route survives in a form the contract admits — `auth/login` becomes
`auth-login`, not `screen-7`. It is **not** a relaxation: `Identifier` is
unchanged, the normalized value is still validated against it, and an ID this
module cannot rescue still fails.

**What it never touches.** Only `screen_id` and the fields that *reference* a
screen ID. URLs, routes, selectors, element and action IDs, field values,
`seg_*` citations, `source_refs`, confidences and inference reasons are left
exactly as the model wrote them — a string is rewritten because of the role it
plays, never because of the characters it contains. A URL full of slashes in a
`url` field stays a URL full of slashes.

Pure: no database, no provider, no network, no settings.
"""

import re
from collections.abc import Mapping
from typing import Any

__all__ = [
    "MAX_SCREEN_ID_LENGTH",
    "SCREEN_ID_FALLBACK",
    "is_valid_screen_id",
    "normalize_screen_id",
    "normalize_walkthrough_screen_ids",
]

#: `Identifier`'s own bound, restated here because the normalized value has to
#: fit it and a truncation that ignored it would merely move the failure.
MAX_SCREEN_ID_LENGTH = 64

#: What an identifier becomes when nothing usable survives normalisation — an
#: empty string, or one made entirely of punctuation. Deliberately generic: the
#: model gave nothing to preserve, so inventing something descriptive would be
#: inventing meaning. Uniqueness is then supplied by the collision suffix.
SCREEN_ID_FALLBACK = "screen"

#: Everything `Identifier` admits after the first character. A run of anything
#: else collapses to a single separator.
_DISALLOWED = re.compile(r"[^A-Za-z0-9_.:\-]+")

#: `Identifier` requires the first character to be alphanumeric, so any leading
#: separator - a route's own leading slash, a stray dot - has to go.
_LEADING = re.compile(r"^[^A-Za-z0-9]+")

#: Trailing separators carry no information and would otherwise survive from a
#: route written with a trailing slash.
_TRAILING = re.compile(r"[^A-Za-z0-9]+$")

#: The separator a disallowed run collapses to. A hyphen rather than an
#: underscore because every screen key this pipeline has recorded is
#: hyphen-cased, so `auth/login` -> `auth-login` reads like the IDs around it.
_SEPARATOR = "-"


#: `Identifier`'s pattern, restated so validity can be decided *before* any
#: rewriting. Kept in sync by `tests/test_flow_screen_ids.py`, which reads the
#: constraint off the contract rather than trusting this copy.
_VALID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$")


def is_valid_screen_id(value: Any) -> bool:
    """Whether `Identifier` already accepts `value` exactly as written.

    The guard that keeps normalisation from being a rewriter. It was added
    after this module renamed `dynamic_loading--id` to `dynamic_loading-id` -
    collapsing a double hyphen that `Identifier` permits - which left stage 2's
    navigation referring to a screen that no longer existed. An id the contract
    accepts must come back untouched, or normalisation breaks the references it
    exists to protect.
    """
    if not isinstance(value, str):
        return False
    return (
        value == value.strip()
        and 1 <= len(value) <= MAX_SCREEN_ID_LENGTH
        and bool(_VALID.match(value))
    )


def normalize_screen_id(value: Any) -> str:
    """One identifier, rewritten into the smallest form `Identifier` accepts.

    **An already-valid id is returned byte-identical, always.** That is checked
    first and short-circuits everything below, so the cosmetic rules - run
    collapsing, trailing-separator stripping - apply only to ids that would
    otherwise be rejected outright. Rewriting a legal id is never an
    improvement and is how this module once broke a working walkthrough.

    Deterministic and idempotent for the rest: normalising a normalized id is a
    no-op, which is what lets this run over every screen instead of only the
    failing ones.

    Not responsible for uniqueness: two routes can normalise to the same string
    (`a/b` and `a-b`), and resolving that needs the whole document. See
    `normalize_walkthrough_screen_ids`.
    """
    if is_valid_screen_id(value):
        return value  # type: ignore[no-any-return]
    text = str(value).strip() if value is not None else ""
    text = _DISALLOWED.sub(_SEPARATOR, text)
    text = _LEADING.sub("", text)
    text = _TRAILING.sub("", text)
    # Collapse runs the substitutions above can leave adjacent, so `a//b` and
    # `a/ /b` produce the same answer rather than `a-b` and `a--b`.
    text = re.sub(rf"{re.escape(_SEPARATOR)}{{2,}}", _SEPARATOR, text)
    if not text:
        return SCREEN_ID_FALLBACK
    if len(text) > MAX_SCREEN_ID_LENGTH:
        # Truncate, then re-strip: a cut can land on a separator, which would
        # leave a trailing one the contract has no reason to carry.
        text = _TRAILING.sub("", text[:MAX_SCREEN_ID_LENGTH])
    return text or SCREEN_ID_FALLBACK


def _unique(candidate: str, taken: set[str]) -> str:
    """`candidate`, suffixed until it is unused, inside the length bound.

    Collisions are real rather than theoretical: three Toolshop product routes
    differed only in an opaque id, and a document that named two screens
    `Product / A` and `Product-A` would collide outright. The suffix is
    positional and deterministic, so the same response always produces the same
    names.
    """
    if candidate not in taken:
        return candidate
    for suffix in range(2, 1000):
        tail = f"{_SEPARATOR}{suffix}"
        trimmed = candidate[: MAX_SCREEN_ID_LENGTH - len(tail)]
        trimmed = _TRAILING.sub("", trimmed) or SCREEN_ID_FALLBACK
        attempt = f"{trimmed}{tail}"
        if attempt not in taken:
            return attempt
    # Unreachable in practice - a stage-1 draft has tens of screens, not a
    # thousand - and a raise is better than a silent duplicate, which
    # `Flow._check_references` would refuse anyway with a worse message.
    raise ValueError(f"could not make {candidate!r} unique among {len(taken)} screen ids")


#: The keys that *reference* a screen id, as opposed to declaring one. Renaming
#: a screen without rewriting these would turn a valid draft into one with
#: dangling references - a worse failure than the one being fixed, and one
#: `Flow._check_references` would catch only after the call was paid for.
_REFERENCE_KEYS = ("entry_screen_id", "from_screen_id", "to_screen_id", "screen_id")


def normalize_walkthrough_screen_ids(
    payload: Any,
) -> tuple[Any, dict[str, str]]:
    """A stage-1 draft with every screen id made legal, and the renames applied.

    Two passes, which is what makes the result consistent rather than merely
    valid:

    1. **Declarations.** `screens[].screen_id` is normalized in document order,
       with collisions resolved against the ids already taken — including ids
       that were already valid, so a rescued route can never be renamed onto a
       screen that was fine.
    2. **References.** Every `entry_screen_id`, `from_screen_id`,
       `to_screen_id` and nested `screen_id` is rewritten through the mapping
       pass 1 produced. Only through that mapping: a reference naming something
       that was never declared is left alone, so a genuinely dangling reference
       is still reported by `Flow._check_references` instead of being quietly
       renamed into a different screen.

    Returns the payload and `{old: new}` for the ids that actually changed, so a
    caller can record what it did. An empty mapping means the response needed
    nothing, which is the expected case and costs one walk.

    Takes and returns a plain payload rather than a model: it runs *before*
    validation, which is the only point at which an illegal id still exists.
    The input is not mutated.
    """
    if not isinstance(payload, Mapping):
        return payload, {}

    screens = payload.get("screens")
    if not isinstance(screens, list):
        return payload, {}

    # Pass 1. Already-valid ids are reserved first so a normalized one yields to
    # them rather than the other way round - an unchanged id is the stronger
    # claim, and renaming it would break references this module cannot see.
    originals: list[Any] = [
        screen.get("screen_id") if isinstance(screen, Mapping) else None for screen in screens
    ]
    taken: set[str] = {original for original in originals if is_valid_screen_id(original)}

    renames: dict[str, str] = {}
    assigned: list[str | None] = []
    for original in originals:
        if original is None:
            assigned.append(None)
            continue
        if is_valid_screen_id(original):
            assigned.append(original)
            continue
        candidate = normalize_screen_id(original)
        unique = _unique(candidate, taken)
        taken.add(unique)
        assigned.append(unique)
        if str(original) != unique:
            renames[str(original)] = unique

    if not renames:
        return payload, {}

    # Pass 2. A fresh structure, so the caller's payload is untouched and a
    # failed normalisation leaves nothing half-rewritten.
    def rewrite(node: Any) -> Any:
        if isinstance(node, Mapping):
            return {
                key: (
                    renames.get(value, value)
                    if key in _REFERENCE_KEYS and isinstance(value, str)
                    else rewrite(value)
                )
                for key, value in node.items()
            }
        if isinstance(node, list):
            return [rewrite(item) for item in node]
        return node

    normalized = rewrite(payload)
    # The declarations themselves, positionally, because two screens can share
    # an original id and the mapping alone could not tell them apart.
    normalized["screens"] = [
        ({**screen, "screen_id": new} if isinstance(screen, Mapping) and new else screen)
        for screen, new in zip(normalized["screens"], assigned, strict=True)
    ]
    return normalized, renames
