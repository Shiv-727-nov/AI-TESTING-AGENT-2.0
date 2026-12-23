"""Source-completeness validation for a reconstructed flow (M3).

Deterministic, pure Python — the mirror image of `app.flow.traceability`, and
the answer to the one question that module structurally cannot ask.

Traceability walks the claims a model *produced* and checks each one cites real
evidence. It is therefore blind to omission: a flow with no actions at all
cites nothing invalid, so it scores a clean report and `claim_coverage` of
1.0. Observed in a real run — two screens, zero elements, zero actions, two
null-triggered navigation edges, `ok = true`.

    traceability:  claim   -> segment     "does this claim cite real evidence?"
    completeness:  segment -> claim       "is this evidence represented?"

**Only machine-recorded evidence counts.** A prose specification cannot be
mined for actionable facts without a keyword heuristic over free text, which
would be fragile and is deliberately not attempted. A walkthrough capture is
different: `app.ingestion.walkthrough.observation_metadata` records, per
segment, what kind of observation it is — a screen, a user interaction, or a
navigation — the screen it happened on, the controls that screen carried, the
control an interaction targeted, and which observation triggered a navigation.
That is structured provenance, not a guess about wording, so this module reads
metadata only and never inspects segment text. Segments carrying no
`observation_kind` produce empty evidence and every check passes, which is why
prose-sourced flows are unaffected.

**Coverage is per observation, not per screen.** Every recorded interaction
must be cited by some action, every recorded control represented by some
element, and every recorded navigation cited by some edge. A screen-level floor
("at least one action somewhere on this screen") was the earlier design and was
too permissive: it accepted a flow that represented one of nine interactions.

**Representation includes describing the evidence honestly.** An action citing a
recorded interaction must cite it as `explicit`: the segment states that a real
user did it, so `inferred` misdescribes the relationship. This is the one rule
here about *how* a claim cites rather than *whether* it does, and it exists
because traceability checks only the forward direction — that an `inferred` ref
carries a reason — and cannot know a segment is machine-recorded.

**Navigation is a one-to-one correspondence.** Every recorded movement gets
exactly one edge, that edge names the action the recorder says caused it, and no
edge is assembled out of observations that record no movement. Coverage alone was
not enough: a real run emitted three edges for two movements, two of them citing
the same observation, one naming an action that was not the trigger.

**Merging stays legitimate, because the rule is about references, not counts.**
Nothing here requires one action per observation. Two interactions may become
one semantic action, and a control observed on three screen visits may become
one element — provided the surviving claim cites the evidence it absorbed. That
is what makes "merged" distinguishable from "dropped": a merge keeps the
`source_refs`, a drop loses them.

**It never invents anything.** The checks reject, they do not repair: no `Flow`
object is ever synthesised here. A rejection is reported as `CompletenessError`
in the same `problems` shape `TraceabilityError` uses, so the service's bounded
repair loop re-asks the model and the model still decides what the flow
contains.

**M4 deliberately does not run this.** A human reviewer pruning an action they
judge irrelevant is exercising judgement, not losing evidence; `app.flow.review`
owns what an edit may not do.

It imports no database, no SQLAlchemy, no FastAPI and no vendor SDK, and
**the caller supplies the segments** — loading them is the service's job.
"""

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any, Self
from urllib.parse import urlsplit

from app.core.errors import CompletenessError
from app.evidence.modality import segment_metadata
from app.schemas.enums import SourceConfidence
from app.schemas.flow import Action, NavigationEdge, Screen
from app.schemas.source import SourceRef, SourceSegment

#: Segment-metadata keys written by `app.ingestion.walkthrough.
#: observation_metadata`. Named here rather than imported: this module must not
#: depend on an ingestion package, exactly as `app.flow.traceability` mirrors
#: rather than imports the ORM enums. A test asserts the two never drift.
OBSERVATION_KIND = "observation_kind"
OBSERVATION_INDEX = "observation_index"
#: The observation's own URL. A screen and an action record the screen they
#: happened on; a navigation records its destination. It is what
#: `canonical_screen_identity` reads the host and hash route from.
OBSERVATION_URL = "url"
SCREEN_KEY = "screen_key"
CONTROL_COUNT = "control_count"
CONTROLS = "controls"
CONTROL_ROLE = "role"
CONTROL_NAME = "name"
FROM_SCREEN_KEY = "from_screen_key"
TARGET_ROLE = "target_role"
TARGET_NAME = "target_name"
#: The verb an interaction observation records. Part of an interaction's
#: identity: checking a box and clearing it are two facts about one control.
ACTION_VERB = "action"
TRIGGER_INDEX = "trigger_index"

#: The three observation kinds a capture can carry.
SCREEN_KIND = "screen"

#: Final path components that address a directory's default document, so
#: `/index.html` and `/` are one screen and `/docs/index.php` and `/docs` are
#: one screen. Extensionless `index` is included because a rewrite may serve it
#: that way.
#:
#: **Why this is here and not only in the recorder.** `screen_key_for` already
#: folds the variants it can see in a URL - a query string (`?tab=2` is the same
#: screen), a record identifier (`/users/123/edit` and `/users/456/edit` are one
#: screen), a trailing slash and case. The default document is the remaining
#: variant, and it is the one that produced a real failure: a site served at
#: both `/` and `/index.html` recorded the *same* page twice, under the keys
#: `home` and `index.html`, so every control on it became two
#: `ControlIdentity` values while the reconstructed flow - correctly -
#: represented the page once. The second copy then had no element of its own
#: and could not have had one, because a flow that declared the page twice
#: would be describing an application that does not exist.
#:
#: Folding on *read* rather than only at ingestion is deliberate: evidence is
#: rebuilt from segment metadata on every run, so a capture already in the
#: database is corrected too, and the raw `screen_key` stays in the segment
#: exactly as recorded. Nothing is discarded - the two observations' segment
#: IDs are unioned, so both remain citable evidence for the one control.
_DEFAULT_DOCUMENTS = frozenset(
    {
        "index",
        "index.html",
        "index.htm",
        "index.php",
        "index.jsp",
        "index.asp",
        "index.aspx",
        "default.html",
        "default.htm",
        "default.asp",
        "default.aspx",
    }
)


def canonical_screen_key(screen_key: str) -> str:
    """The screen key with its default-document component folded away.

    `"index.html"` -> `"home"`, `"docs/index.html"` -> `"docs"`, and anything
    else unchanged. Pure string work on the key the recorder already
    normalised, so it needs no URL and stays deterministic.

    Conservative on purpose: only a *final* component is folded, and only one
    that names a default document. A path whose last component merely contains
    "index" (`/search-index`) is untouched.
    """
    components = [part for part in screen_key.split("/") if part]
    if components and components[-1].lower() in _DEFAULT_DOCUMENTS:
        components.pop()
    return "/".join(components) or "home"


#: Schemes whose port is implied, so `:443` is not part of a host's identity.
_DEFAULT_PORTS = {"http": "80", "https": "443", "": ""}

#: Record-identifier masking, mirrored from `app.ingestion.walkthrough` rather
#: than imported — this module must not depend on an ingestion package, the same
#: rule the metadata keys above follow, and a test pins the two together. A hash
#: route is a path, so it gets the path's treatment: `#/orders/1041/edit` and
#: `#/orders/2298/edit` are one screen.
_UUID_COMPONENT = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE
)
_HEX_COMPONENT = re.compile(r"^[0-9a-f]{12,}$", re.IGNORECASE)
_DIGIT_COMPONENT = re.compile(r"^\d+$")
_ID_PLACEHOLDER = "{id}"


def _is_identifier_component(component: str) -> bool:
    """Whether a route component names a record rather than a route."""
    return bool(
        _DIGIT_COMPONENT.match(component)
        or _UUID_COMPONENT.match(component)
        or _HEX_COMPONENT.match(component)
    )


#: A fragment that begins like this addresses a *route*, not a position on the
#: screen you are already on. `#!/orders` is the hashbang form of `#/orders`.
_ROUTE_FRAGMENT_PREFIXES = ("/", "!/")


def _host_identity(url: str) -> str:
    """The URL's host, lowercased, with an implied port dropped.

    `""` when the URL carries no host, which is how a relative or unparseable
    value answers rather than raising: identity is an observation about the
    source, and material this module cannot read must make no demand.
    """
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower()
    if not host:
        return ""
    port = parts.port
    if port is None or str(port) == _DEFAULT_PORTS.get(parts.scheme.lower(), ""):
        return host
    return f"{host}:{port}"


def _route_fragment(url: str) -> str:
    """The fragment's route, or `""` when it only addresses a position.

    `#/settings/profile` -> `settings/profile`, `#!/orders/1041` ->
    `orders/{id}`, and `#top` -> `""`. Record identifiers are masked by the same
    rule the path gets, for the same reason: two visits to one logical screen
    must share a key.
    """
    fragment = urlsplit(url.strip()).fragment.strip()
    if not fragment.startswith(_ROUTE_FRAGMENT_PREFIXES):
        return ""
    fragment = fragment.removeprefix("!")
    components = [
        _ID_PLACEHOLDER if _is_identifier_component(part) else part.lower()
        for part in fragment.split("/")
        if part
    ]
    return "/".join(components)


def canonical_screen_identity(
    screen_key: str, *, url: str | None = None, primary_host: str | None = None
) -> str:
    """The screen a recorded observation is actually about.

    `canonical_screen_key` folds the variants visible in a *key*. Two variants
    are not: the key is built from the URL path alone, so a different host and a
    different hash route both collapse into it. `screen_key_for` could not fold
    them itself without changing what every recorder writes, and the stored key
    must not move — so, exactly like the default-document fold, this happens on
    read, from the `url` that `observation_metadata` records beside the key.

    * **host** — added only when it differs from `primary_host`, the host the
      walkthrough started on. Almost every capture visits one host, and
      qualifying those keys would rename every screen in every existing project
      to no purpose. A sign-in hosted on another origin is the case that needs
      it: `id.example.net/login` is not the application's own `login`. The rule
      is about origins, and knows nothing about any particular provider.
    * **hash route** — appended whenever the fragment is a route rather than an
      in-page anchor, so an SPA's `#/settings/profile` and `#/settings/billing`
      are two screens while `#top` is not a screen at all.
    * **query string** — still ignored. `?tab=2` is the same screen; that is a
      documented decision and this does not disturb it.

    Idempotent: the result contains no URL, so re-applying it is the key-only
    fold over an already-folded key.
    """
    key = canonical_screen_key(screen_key)
    if not url:
        return key

    host = _host_identity(url)
    if host and host != (primary_host or "").lower():
        key = f"{host}/{key}" if key != "home" else host
    route = _route_fragment(url)
    return f"{key}#/{route}" if route else key


def _resolve_origin(
    raw_origin: str, *, position: int, timeline: Sequence[tuple[int, str, str]]
) -> str:
    """The canonical screen a navigation moved *away* from.

    A navigation observation records its destination's URL but never its
    origin's, so the origin's host cannot be read off the segment the way the
    destination's can. It is recovered by chronology instead: the origin is the
    most recent screen or interaction observed *before* this navigation whose
    recorded key is the one the navigation names.

    Chronology is what makes this exact rather than approximate, and an SSO
    round trip is why it has to be. There, one raw key (`login`) belongs to two
    canonical screens — the application's and the identity provider's — so
    matching on the key alone is ambiguous in the commonest case there is.
    Observation indexes are contiguous and ordered by contract, so "the last one
    before this" is well defined.

    Falls back to the key-only fold when nothing precedes the navigation, which
    is what an origin observed in a chunk this caller does not hold looks like.
    """
    if not raw_origin:
        return ""
    for index, raw_key, canonical in reversed(timeline):
        if index < position and raw_key == raw_origin:
            return canonical
    return canonical_screen_key(raw_origin)


def primary_host_of(segments: Iterable[SourceSegment]) -> str | None:
    """The host the walkthrough started on, read off its first observation.

    The reference point `canonical_screen_identity` qualifies against. Taken
    from the lowest `observation_index` that carries a URL rather than from
    document metadata, because this module is given segments and nothing else.

    `None` when no segment records a URL, which leaves every key unqualified —
    the behaviour a capture ingested before URLs were recorded already has.
    """
    best: tuple[int, str] | None = None
    for segment in segments:
        metadata = segment_metadata(segment)
        if not metadata:
            continue
        index = metadata.get(OBSERVATION_INDEX)
        url = metadata.get(OBSERVATION_URL)
        if not isinstance(index, int) or isinstance(index, bool) or not isinstance(url, str):
            continue
        host = _host_identity(url)
        if host and (best is None or index < best[0]):
            best = (index, host)
    return best[1] if best else None


ACTION_KIND = "action"
NAVIGATION_KIND = "navigation"


class CompletenessKind(StrEnum):
    """The ways a flow can leave recorded evidence unrepresented."""

    #: A recorded interaction that no generated action cites.
    UNREPRESENTED_ACTION = "unrepresented_action"
    #: A recorded control that no generated element cites.
    UNREPRESENTED_CONTROL = "unrepresented_control"
    #: A screen observed with controls whose evidence names none of them
    #: individually (pre-`controls` metadata), represented by too few elements.
    UNDERREPRESENTED_SCREEN = "underrepresented_screen"
    #: A recorded navigation that no generated edge cites.
    UNREPRESENTED_NAVIGATION = "unrepresented_navigation"
    #: A navigation whose recorded trigger is not the action the edge names.
    UNTRIGGERED_NAVIGATION = "untriggered_navigation"
    #: One recorded movement represented by more than one edge.
    DUPLICATED_NAVIGATION = "duplicated_navigation"
    #: An edge built out of observations that record no movement.
    UNGROUNDED_NAVIGATION = "ungrounded_navigation"
    #: An action citing a recorded interaction as `inferred` rather than
    #: `explicit`. The observation states the interaction outright.
    DOWNGRADED_INTERACTION = "downgraded_interaction"
    #: An action citing an interaction recorded on a *different* screen. The
    #: observation is cited, so coverage is satisfied and the reference is still
    #: wrong: it does not support the action it hangs on.
    #:
    #: **Only checkable since `app.flow.screen_binding` existed.** This module's
    #: own `action_citations` is flat across screens and says why - "the model
    #: mints `screen_id`s freely and the recorder's `screen_key`s are its own,
    #: so the two namespaces cannot be matched without guessing". They can now
    #: be matched, from the observation each screen cites, so the question
    #: "is this citation about this screen" has an answer that is not a guess.
    MISATTRIBUTED_INTERACTION = "misattributed_interaction"
    #: A control an earlier attempt represented that this one no longer does.
    #: Not a missing observation but a *lost* representation, which is the one
    #: thing a repair must never do: it was asked to add what was absent.
    REGRESSED_CONTROL = "regressed_control"
    #: An interaction or a movement an earlier attempt represented and this one
    #: does not. The same rule as `REGRESSED_CONTROL`, for the other two
    #: observation kinds, so a repair cannot trade any of them away.
    REGRESSED_REPRESENTATION = "regressed_representation"
    #: The recorder attributes a movement to an interaction that *no* action
    #: cites, so which action caused it cannot be read off the flow. Distinct
    #: from `UNTRIGGERED_NAVIGATION`, where an action does cite it and the edge
    #: names a different one: that is a wrong answer, this is a missing one, and
    #: they are repaired differently.
    UNRESOLVED_CAUSALITY = "unresolved_causality"


@dataclass(frozen=True)
class ControlIdentity:
    """One control, as the recorder identifies it.

    Role and name together, scoped to the screen: the accessible name alone is
    not unique across a capture, and the pair is what both a screen's control
    list and an interaction's target report.
    """

    screen_key: str
    role: str
    name: str

    def describe(self) -> str:
        return f"{self.name!r} ({self.role}) on screen {self.screen_key!r}"

    def label(self) -> str:
        """`role "name"`, the form a checklist entry and a demand share."""
        return f'{self.role} "{self.name}"'


@dataclass(frozen=True)
class InteractionGroup:
    """Recorded interactions that are the same fact, as one requirement.

    **One fact, not one act.** A walkthrough that clicks one button twelve times
    recorded twelve real acts — they may have added twelve rows — and nothing
    here decides they were redundant. What is grouped is the *citation
    requirement*: a flow proves it represented "the user clicks this button on
    this screen" by citing any one of the twelve, instead of all twelve. The
    twelve segment IDs, their order and their count all survive, so the acts
    remain addressable, countable and in sequence.

    `aggregated` is False for a group of one, and for one this module refused to
    form because the identity was incomplete or ambiguous. Such a group holds
    exactly one segment, so it demands a citation of its own — the behaviour
    before F1, kept wherever identity cannot be trusted.
    """

    screen_key: str
    #: `""` when the observation recorded no verb, role or name.
    verb: str
    target_role: str
    target_name: str
    #: Every segment that evidences this fact, in observation order.
    segment_ids: tuple[str, ...]
    #: Contiguous stretches of this fact's own occurrences. Two runs means the
    #: walkthrough came back and did it again, which is how a loop reads.
    runs: tuple[tuple[str, ...], ...]

    @property
    def occurrences(self) -> int:
        """How many times the source recorded this fact. Never collapsed."""
        return len(self.segment_ids)

    @property
    def aggregated(self) -> bool:
        """Whether this group stands for more than one observation."""
        return len(self.segment_ids) > 1

    def identity(self) -> tuple[str, str, str, str]:
        return (self.screen_key, self.verb, self.target_role, self.target_name)

    def label_without_count(self) -> str:
        """The fact itself, in the recording's own words. No count."""
        target = f'{self.target_role} "{self.target_name}"' if self.target_role else "a target"
        verb = self.verb or "interacts with"
        return f"{verb} {target}"

    def label(self) -> str:
        """How a problem names this fact, with its multiplicity."""
        suffix = f" ({self.occurrences} times)" if self.aggregated else ""
        return f"{self.label_without_count()}{suffix}"


@dataclass(frozen=True)
class ObservedControl:
    """One recorded control and the segments that evidence it.

    The checklist entry and the validator's demand in a single value, because
    they were two and that is what failed. `check_control_coverage` identifies
    a control *only* by citation - deliberately, since the model writes labels
    in the source's own words and in any language - so a prompt that names the
    control without naming the segments that evidence it has asked for an
    element whose citation it left to chance. On a real capture the chance went
    the other way for all twelve of a project's controls.
    """

    identity: ControlIdentity
    #: Every segment that evidences this control: the screen observation(s)
    #: that listed it, plus any interaction that targeted it. Citing *any one*
    #: of them represents the control, which is why they are all offered.
    segment_ids: tuple[str, ...]

    def label(self) -> str:
        return self.identity.label()


@dataclass(frozen=True)
class CompletenessProblem:
    """One piece of evidence the flow failed to represent.

    Carries IDs, paths and counts only — never segment text. These details are
    written to `processing_runs.error_details` and passed to a repair prompt,
    and the same rule applies as in `app.flow.traceability`: raw document text
    never goes into an error.
    """

    path: str
    kind: CompletenessKind
    detail: str
    #: The evidence segments that went unrepresented, sorted for determinism.
    segment_ids: tuple[str, ...] = ()
    #: The capture's own key for the screen involved. Not a `screen_id`: the
    #: model mints those, this comes from the recorder.
    screen_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """The shape `FlowReconstructionService._problem_lines` already formats."""
        payload: dict[str, Any] = {
            "path": self.path,
            "kind": self.kind.value,
            "detail": self.detail,
        }
        if self.segment_ids:
            payload["segment_ids"] = list(self.segment_ids)
        if self.screen_key is not None:
            payload["screen_key"] = self.screen_key
        return payload


@dataclass(frozen=True)
class SourceEvidence:
    """What the source material records, as the units that must be represented.

    Built from segment *metadata* only. `is_empty` is the gate every check
    honours: material with no recorded observations makes no demands, so a flow
    reconstructed from prose is never rejected by this module.
    """

    #: Interaction segment ID -> the screen key it happened on. Every key must
    #: be cited by some action.
    interactions: Mapping[str, str] = field(default_factory=dict)
    #: Control -> every segment that evidences it: the screen observations that
    #: listed it and the interactions that targeted it. One citation of any of
    #: them represents the control, so a control seen on three visits may be
    #: one element.
    controls: Mapping[ControlIdentity, frozenset[str]] = field(default_factory=dict)
    #: Screen key -> (controls observed, evidencing segments), for screens whose
    #: metadata counted controls without naming them. The pre-`controls`
    #: fallback: a count is all that can be checked.
    control_counts: Mapping[str, tuple[int, frozenset[str]]] = field(default_factory=dict)
    #: Navigation segment ID -> the segment of the interaction that triggered
    #: it, or None when the recorder attributed it to nothing.
    navigations: Mapping[str, str | None] = field(default_factory=dict)
    #: Screen key -> its screen-observation segments, for EVERY observed screen
    #: including one that carried no controls. In observation order, which is
    #: what `screen_requirements` uses to place schema slots.
    screens: Mapping[str, frozenset[str]] = field(default_factory=dict)
    #: Every segment carrying a recognised observation kind. Used to tell a claim
    #: grounded in recorded material from one grounded in prose, which a mixed
    #: project has both of.
    observed: frozenset[str] = frozenset()
    #: Navigation segment ID -> `(from screen key, to screen key)`, both
    #: canonical. The recorder writes both beside the observation; keeping them
    #: is what lets the request name the movement's endpoints instead of
    #: leaving the model to read them out of the segment text.
    movement_screens: Mapping[str, tuple[str, str]] = field(default_factory=dict)
    #: The screens this evidence is responsible for *reconstructing*, when it
    #: speaks for part of a capture rather than all of it. `None` means all of
    #: `screens`, which is what a whole capture and the single-pass path mean.
    #:
    #: **Identity and responsibility are different questions.** `screens` is
    #: every screen the capture establishes and is merged from the whole capture
    #: into every batch, so a batch can name a screen it does not describe - a
    #: navigation out of a batch has to be expressible. This says which of them
    #: the batch must *answer for*. Conflating the two is what made two batches
    #: each return a screen they shared and produced duplicate `screen_id`s.
    owned_screens: frozenset[str] | None = None
    #: Recorded interactions as citation requirements, grouped where they are
    #: the same fact. Every interaction segment belongs to exactly one group, so
    #: this partitions `interactions` and loses nothing. See `InteractionGroup`.
    interaction_groups: tuple[InteractionGroup, ...] = ()
    #: Canonical screen key -> every key the recorder actually wrote for it,
    #: sorted. Usually one. Two when a page was served at both `/` and
    #: `/index.html`, which `canonical_screen_key` folds into one screen.
    #:
    #: Kept because the fold is invisible from inside a segment: the segment
    #: text names the key it was recorded with, so a prompt labelling the screen
    #: `home` can list segments that read `On screen "index.html"`. A live run
    #: reconciled that by marking the interactions `inferred` - which is a
    #: statement about screen identity attached to the wrong claim. The prompt
    #: now says which keys are one screen; see
    #: `app.flow.prompt.build_screen_actions_prompt`.
    recorded_keys: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_segments(
        cls,
        segments: Iterable[SourceSegment],
        *,
        primary_host: str | None = None,
        known_screens: Mapping[str, Iterable[str]] | None = None,
        owned_screens: Iterable[str] | None = None,
    ) -> Self:
        """Read the canonical observation metadata off a project's segments.

        Anything unexpected is ignored rather than raising: evidence is an
        observation about the source, so material this module does not
        recognise must simply make no demand of the model.

        `known_screens` and `owned_screens` are what a caller holding **part**
        of a capture passes, and they answer two different questions.
        `known_screens` is the whole capture's screen identity map, merged in so
        this slice can *name* a screen another slice describes - a navigation
        out of a batch has to be expressible without resending the evidence the
        other call is answering about, which is the same reason `primary_host`
        is threaded. `owned_screens` is the subset this slice must *reconstruct*,
        and only those become `screen_requirements`. A whole capture passes
        neither and is unchanged.

        `primary_host` is the host screen keys are *not* qualified against — see
        `canonical_screen_identity`. Derived from the first observation when it
        is not given, which is right for a whole capture; a caller holding only
        part of one must pass the whole capture's host, or two chunks of one
        walkthrough will disagree about what a screen is called.
        """
        observed = [
            (segment, segment_metadata(segment))
            for segment in segments
            if segment_metadata(segment)
        ]
        if primary_host is None:
            primary_host = primary_host_of(segment for segment, _ in observed)
        # The authority on what counts as a control, resolved once up front.
        declared = _screen_listed(observed, primary_host=primary_host)

        # A navigation names its trigger by observation index, so the index ->
        # segment map has to be built before triggers can be resolved.
        by_index: dict[int, str] = {}
        for segment, metadata in observed:
            index = metadata.get(OBSERVATION_INDEX)
            if isinstance(index, int) and not isinstance(index, bool):
                by_index[index] = segment.segment_id

        interactions: dict[str, str] = {}
        controls: dict[ControlIdentity, set[str]] = {}
        counted: dict[str, tuple[int, set[str]]] = {}
        navigations: dict[str, str | None] = {}
        screens: dict[str, set[str]] = {}
        observed_ids: set[str] = set()
        recorded: dict[str, set[str]] = {}
        endpoints: dict[str, tuple[str, str]] = {}
        #: Navigation segment -> `(raw from_screen_key, its observation index)`,
        #: resolved to a canonical origin once every screen has been read.
        pending_origins: dict[str, tuple[str, int]] = {}
        #: `(index, segment id, screen key, verb, role, name)` per interaction,
        #: for grouping once every screen's control list has been read.
        interaction_facts: list[tuple[int, str, str, str, str, str]] = []
        #: Screen key -> the interaction segments recorded on it, for a screen
        #: the capture **acted on without ever describing**. See the assembly
        #: below: such a screen is still a screen, and leaving it out of
        #: `screens` is what made its interactions demanded and never asked
        #: about.
        acted_on: dict[str, set[str]] = {}
        #: Navigation segment -> the observation index it was recorded at, so a
        #: screen established only by a movement takes its place in observation
        #: order rather than being appended after the described ones.
        nav_positions: dict[str, int] = {}
        #: Screen key -> the observation index it was first seen at, over both
        #: kinds that establish a screen. `screens` is ordered by this, so
        #: "observation order" stays true once a screen can be established by
        #: an interaction that precedes any description of it.
        first_seen: dict[str, int] = {}
        #: `(observation index, raw key, canonical key)` for every screen and
        #: interaction, which is what lets a navigation's origin be resolved by
        #: chronology rather than by guessing between colliding keys.
        timeline: list[tuple[int, str, str]] = []

        for segment, metadata in observed:
            kind = metadata.get(OBSERVATION_KIND)
            screen_key = metadata.get(SCREEN_KEY)
            if not isinstance(screen_key, str) or not screen_key:
                continue
            # One fold, here, so interactions, controls, control counts,
            # navigations and the screen list are all keyed consistently. A
            # structure keyed on the raw value while another is keyed on the
            # folded one is how an observation goes missing.
            raw_key = screen_key
            url = metadata.get(OBSERVATION_URL)
            screen_key = canonical_screen_identity(
                screen_key,
                url=url if isinstance(url, str) else None,
                primary_host=primary_host,
            )
            if kind in (ACTION_KIND, SCREEN_KIND, NAVIGATION_KIND):
                recorded.setdefault(screen_key, set()).add(raw_key)

            if kind in (ACTION_KIND, SCREEN_KIND, NAVIGATION_KIND):
                observed_ids.add(segment.segment_id)
            if kind in (ACTION_KIND, SCREEN_KIND):
                position = metadata.get(OBSERVATION_INDEX)
                if isinstance(position, int) and not isinstance(position, bool):
                    timeline.append((position, raw_key, screen_key))
                # Both kinds establish that this screen exists; the first of
                # either is where it belongs in observation order.
                at = (
                    position
                    if isinstance(position, int) and not isinstance(position, bool)
                    else len(first_seen)
                )
                first_seen.setdefault(screen_key, at)

            if kind == ACTION_KIND:
                interactions[segment.segment_id] = screen_key
                acted_on.setdefault(screen_key, set()).add(segment.segment_id)
                position = metadata.get(OBSERVATION_INDEX)
                interaction_facts.append(
                    (
                        position
                        if isinstance(position, int) and not isinstance(position, bool)
                        else len(interaction_facts),
                        segment.segment_id,
                        screen_key,
                        _text_or_blank(metadata.get(ACTION_VERB)),
                        _text_or_blank(metadata.get(TARGET_ROLE)),
                        _text_or_blank(metadata.get(TARGET_NAME)),
                    )
                )
                target = _identity(screen_key, metadata.get(TARGET_ROLE), metadata.get(TARGET_NAME))
                if target is not None:
                    # Widens an existing control's evidence; it never declares a
                    # new control, because an interaction may target something
                    # the screen's control list does not hold (a form).
                    controls.setdefault(target, set()).add(segment.segment_id)
            elif kind == SCREEN_KIND:
                screens.setdefault(screen_key, set()).add(segment.segment_id)
                entries = metadata.get(CONTROLS)
                if isinstance(entries, list):
                    for entry in entries:
                        if not isinstance(entry, dict):
                            continue
                        identity = _identity(
                            screen_key, entry.get(CONTROL_ROLE), entry.get(CONTROL_NAME)
                        )
                        if identity is not None:
                            controls.setdefault(identity, set()).add(segment.segment_id)
                else:
                    count = metadata.get(CONTROL_COUNT)
                    if isinstance(count, int) and not isinstance(count, bool) and count > 0:
                        previous, segment_ids = counted.get(screen_key, (0, set()))
                        segment_ids.add(segment.segment_id)
                        counted[screen_key] = (max(previous, count), segment_ids)
            elif kind == NAVIGATION_KIND:
                at = metadata.get(OBSERVATION_INDEX)
                nav_positions[segment.segment_id] = (
                    at if isinstance(at, int) and not isinstance(at, bool) else len(nav_positions)
                )
                origin = metadata.get(FROM_SCREEN_KEY)
                # Resolved after the loop, not here. A navigation records its
                # destination's URL but never its origin's, so the origin's
                # canonical key has to be looked up from the screens — and the
                # index of those is only complete once every segment is read.
                position = metadata.get(OBSERVATION_INDEX)
                pending_origins[segment.segment_id] = (
                    origin if isinstance(origin, str) and origin else "",
                    position
                    if isinstance(position, int) and not isinstance(position, bool)
                    else -1,
                )
                endpoints[segment.segment_id] = ("", screen_key)
                trigger = metadata.get(TRIGGER_INDEX)
                resolved = (
                    by_index.get(trigger)
                    if isinstance(trigger, int) and not isinstance(trigger, bool)
                    else None
                )
                navigations[segment.segment_id] = resolved

        # Now that every screen is known, each navigation's origin can be
        # named. A raw key that resolves to exactly one canonical screen takes
        # it; one that resolves to several is a genuine cross-host path
        # collision with nothing to disambiguate it, so it keeps the key-only
        # fold rather than guessing which host was meant.
        timeline.sort()
        for segment_id, (raw_origin, position) in pending_origins.items():
            _, destination = endpoints[segment_id]
            endpoints[segment_id] = (
                _resolve_origin(raw_origin, position=position, timeline=timeline),
                destination,
            )

        # A control only named as an interaction target is not a declared
        # control, so it makes no demand: drop identities no screen listed.
        listed_controls = {
            identity: frozenset(ids) for identity, ids in controls.items() if identity in declared
        }
        groups = _group_interactions(interaction_facts, ambiguous=_ambiguous_identities(observed))

        # **A screen the capture acted on is a screen the capture observed.**
        #
        # This mapping decides which screens the pipeline asks about - it is
        # what `screen_requirements` iterates, so it sets stage 1's slots,
        # stage 1b's calls and the key universe `app.flow.screen_binding` can
        # bind. It used to be built from `screen`-kind observations alone,
        # while `interaction_groups` above is built from `action`-kind ones, and
        # the two disagreed whenever a screen was used without being described.
        #
        # A real recorder produces exactly that. A walkthrough of
        # `www.ja-assure.com` opened with `action` index 0 - the operator
        # clicked a link on the landing screen before the first poll described
        # it - and the capture held no `screen` observation for that screen at
        # all. Its interaction was therefore demanded by
        # `check_interaction_coverage` and asked of nobody, and the run was
        # refused with one problem naming a segment that had nowhere to be
        # represented. 35 interactions, 1 unrepresentable.
        #
        # The asymmetry was already visible in this very function:
        # `recorded_keys` counts an `action` as establishing a screen and this
        # did not. Nothing is invented by closing it - the segment says `On
        # screen "home" the user clicks ...`, so the screen is recorded
        # evidence; what was missing was a slot for it.
        #
        # **Its evidence is its interactions only when it has no description.**
        # A screen with observations keeps exactly the ones it had, so
        # `app.flow.screen_refs` still grounds every existing screen in a
        # record of the screen itself rather than in an interaction on it.
        for key, segment_ids in acted_on.items():
            if key not in screens:
                screens[key] = set(segment_ids)

        # **And a screen a movement names.** The same asymmetry, for the other
        # structure that makes a per-screen demand. `check_navigation_coverage`
        # requires an edge per recorded movement and `Flow` requires an edge's
        # endpoints to be declared screens, so a screen the walkthrough passed
        # *through* - never described, never acted on, because the capture ended
        # or moved on before the next poll - had no identity at all:
        # `navigation_requirements` resolved it to `to_screen_id=None` and stage
        # 2 was asked for an edge to a screen the flow did not contain.
        #
        # **Identity is not a description.** Such a screen requires nothing
        # inside it - `screen_requirements` yields `(key, 0, 0)` for a screen
        # with neither controls nor interactions - and it cites the movement
        # that names it, which is real recorded evidence. Nothing about its
        # contents is invented.
        #
        # Including these per *batch* is what duplicated screens before: a
        # screen described in one batch is an endpoint in another, and both were
        # then required to return it. `owned_screens` is the half that fixes
        # that; this is the half that gives the screen an identity at all.
        for segment_id, (origin, destination) in endpoints.items():
            position = nav_positions.get(segment_id, len(first_seen))
            for key in (origin, destination):
                if key and key not in screens:
                    screens[key] = {segment_id}
                    first_seen.setdefault(key, position)

        # The whole capture's screens, for a slice that holds only part of it.
        # Merged rather than overriding: a screen this slice established keeps
        # the evidence it established it with, and a screen only the capture
        # knows about arrives with the capture's.
        context = {key: set(ids) for key, ids in (known_screens or {}).items()}
        order = list(context)
        for key, ids in screens.items():
            context.setdefault(key, set()).update(ids)
        # Known screens first, in the capture's own order, then anything this
        # slice establishes that the capture's map did not carry.
        for key in sorted(screens, key=lambda k: (first_seen.get(k, len(first_seen)), k)):
            if key not in order:
                order.append(key)
        ordered = {key: context[key] for key in order if key in context}

        return cls(
            interactions=interactions,
            interaction_groups=groups,
            controls=listed_controls,
            control_counts={key: (count, frozenset(ids)) for key, (count, ids) in counted.items()},
            navigations=navigations,
            screens={key: frozenset(ids) for key, ids in ordered.items()},
            owned_screens=(frozenset(owned_screens) if owned_screens is not None else None),
            observed=frozenset(observed_ids),
            movement_screens=dict(endpoints),
            recorded_keys={key: tuple(sorted(keys)) for key, keys in recorded.items()},
        )

    def restricted_to(self, segment_ids: Iterable[str]) -> Self:
        """This evidence narrowed to `segment_ids`, consistently.

        A per-screen stage checks one screen's slice of the evidence, and
        narrowing `interactions` alone would leave `interaction_groups` holding
        every other screen's facts — so the slice would demand citations the
        call was never asked for. The two have to move together, which is what
        this exists to guarantee rather than leave to each caller.

        A group is kept when any of its members survives, carrying only the
        members that did, so a requirement never grows by being sliced.
        """
        keep = frozenset(segment_ids)
        groups = []
        for group in self.interaction_groups:
            members = tuple(s for s in group.segment_ids if s in keep)
            if not members:
                continue
            groups.append(
                replace(
                    group,
                    segment_ids=members,
                    runs=tuple(
                        kept
                        for kept in (tuple(s for s in run if s in keep) for run in group.runs)
                        if kept
                    ),
                )
            )
        return replace(
            self,
            interactions={
                segment_id: key
                for segment_id, key in self.interactions.items()
                if segment_id in keep
            },
            interaction_groups=tuple(groups),
        )

    @property
    def is_empty(self) -> bool:
        """Whether the source records nothing this module can check.

        Deliberately unchanged by the addition of `screens`: this is the gate
        every *validation* rule honours, and a screen observation on its own
        implies no claim that could be missing. `screens` exists to shape the
        request (see `screen_requirements`), not to widen what is rejected.
        """
        return not (self.interactions or self.controls or self.control_counts or self.navigations)

    def screen_requirements(self) -> list[tuple[str, int, int]]:
        """`(screen_key, minimum elements, minimum actions)` per observed screen.

        The projection stage 1's schema is built from, in observation order.

        * **elements** — one per recorded control, matching the rule that each
          control needs an element of its own. Falls back to the counted total
          for segments ingested before control identities were recorded.
        * **actions** — at most 1, never the interaction count, because merging
          several interactions into one semantic action is legitimate. The floor
          says "this screen was used", not "declare nine actions".

        A screen observed with neither controls nor interactions yields
        `(key, 0, 0)`: it still gets a slot, so it is asked for, but nothing is
        required inside it. That is what keeps a genuinely actionless screen
        valid.

        **Only the screens this evidence answers for.** For a whole capture that
        is all of them. For one batch of a divided capture it is the batch's
        own, so a screen another batch describes is nameable here without being
        asked for twice — see `owned_screens`.

        **This is a floor, not a description of the evidence.** A prompt that
        tells the model "at least one interaction recorded on this screen" when
        thirty-six were recorded has understated the source by a factor of
        thirty-six, which is exactly what one real run did. Use
        `interactions_by_screen` to say what was actually recorded.
        """
        requirements: list[tuple[str, int, int]] = []
        for screen_key in self.owned():
            controls = sum(1 for identity in self.controls if identity.screen_key == screen_key)
            if not controls:
                counted = self.control_counts.get(screen_key)
                controls = counted[0] if counted else 0
            interactions = any(key == screen_key for key in self.interactions.values())
            requirements.append((screen_key, controls, 1 if interactions else 0))
        return requirements

    def owned(self) -> list[str]:
        """The screens this evidence must reconstruct, in observation order.

        `screens` is identity and context; this is responsibility. One accessor
        so no caller has to remember which of the two it wanted, which is how
        the distinction would rot back into a single set.
        """
        if self.owned_screens is None:
            return list(self.screens)
        return [key for key in self.screens if key in self.owned_screens]

    def controls_by_screen(self) -> dict[str, list[ObservedControl]]:
        """Screen key -> each distinct control recorded on it, with its evidence.

        The projection the stage-1 prompt turns into a checklist. Deduplicated
        by `ControlIdentity`, so a modal close button the recorder listed eight
        times is named once, and sorted by role then name so the same capture
        always renders the same list.

        **Why the names and not just the count.** `screen_requirements` gives a
        count, and a count asks the model to enumerate the controls itself from
        the observation text without losing one. On a 17-control screen it lost
        one - a `textbox` labelled `Year:` - and the whole run was refused for
        it. `render_observed_screens`' own docstring records that naming the
        *interaction* segment IDs rather than counting them is what turned
        "find them among 219 segments" into something the model got right; this
        is that fix for controls, and it is the same evidence either way:
        `check_control_coverage` scores the answer against exactly this set.

        **Why the segment IDs travel with the name.** Naming the control was
        not enough on its own, and the reason is in `check_control_coverage`:
        an element represents a control when it *cites one of the control's
        evidencing segments*, and nothing else establishes the link. A screen
        can carry two screen observations - a capture recorded `prod.html`
        twice, once with its modal controls and once without - so "cite the
        segment you read this control from" has more than one answer and only
        one of them counts. Each entry therefore offers the segments that do.
        """
        by_screen: dict[str, list[ObservedControl]] = {}
        for identity in sorted(self.controls, key=lambda c: (c.screen_key, c.role, c.name)):
            by_screen.setdefault(identity.screen_key, []).append(
                ObservedControl(
                    identity=identity,
                    segment_ids=tuple(sorted(self.controls[identity])),
                )
            )
        return by_screen

    def interactions_by_screen(self) -> dict[str, list[str]]:
        """Screen key -> the interaction segments recorded on it, in catalogue order.

        The evidence index the stage-1 prompt lists, and the counterpart of
        `screen_requirements`: the same observations without the floor's cap of
        one, because a prompt can name what a schema cannot require.

        Exactly what `check_interaction_coverage` checks, so the model is shown
        the set it will be judged against rather than a count it has to go and
        find. That closes the question the same way the segment catalogue closes
        `source_refs` and stage 1's declared IDs close stage 2.

        Every observed screen appears, including one with no interactions, so a
        caller can render "nothing was recorded here" rather than infer it.
        """
        by_screen: dict[str, list[str]] = {key: [] for key in self.screens}
        # Canonical IDs are zero-padded, so sorting them is catalogue order.
        for segment_id, screen_key in sorted(self.interactions.items()):
            by_screen.setdefault(screen_key, []).append(segment_id)
        return by_screen

    def interaction_groups_by_screen(self) -> dict[str, tuple[InteractionGroup, ...]]:
        """Screen key -> its grouped interaction requirements, in record order.

        The grouped counterpart of `interactions_by_screen`, and what the
        prompt layer renders. Every observed screen appears, including one with
        no interactions, so a caller can say "nothing was recorded here" rather
        than infer it from a missing key.
        """
        by_screen: dict[str, list[InteractionGroup]] = {key: [] for key in self.screens}
        for group in self.interaction_groups:
            by_screen.setdefault(group.screen_key, []).append(group)
        return {key: tuple(groups) for key, groups in by_screen.items()}

    def triggered_navigations(self) -> dict[str, str]:
        """Navigation segment -> trigger segment, for the ones that have a trigger."""
        return {
            segment_id: trigger
            for segment_id, trigger in self.navigations.items()
            if trigger is not None
        }


def _text_or_blank(value: Any) -> str:
    """A metadata string, or `""` when it is absent or not a string."""
    return value if isinstance(value, str) and value else ""


def _ambiguous_identities(
    observed: Sequence[tuple[SourceSegment, dict[str, Any]]],
) -> set[tuple[str, str, str]]:
    """`(screen key, role, name)` triples a screen listed more than once.

    Two controls that a page labels identically are indistinguishable in the
    metadata: an interaction naming one of them could belong to either. Grouping
    those interactions would let a flow represent one control by citing the
    other, so identity is treated as untrustworthy there and nothing is grouped
    — each interaction keeps its own requirement, which is the behaviour before
    F1 and the safe direction.

    Detected per screen, from the screen's own control list, which is the only
    place a collision is visible. Nothing is inferred from names themselves: no
    similarity, no normalisation, no heuristic.
    """
    seen: dict[tuple[str, str, str], int] = {}
    for _, metadata in observed:
        if metadata.get(OBSERVATION_KIND) != SCREEN_KIND:
            continue
        screen_key = metadata.get(SCREEN_KEY)
        entries = metadata.get(CONTROLS)
        if not isinstance(screen_key, str) or not screen_key or not isinstance(entries, list):
            continue
        # One screen *visit* lists each of its controls once; two visits list
        # them again. Collisions are therefore counted within a single
        # observation, never across them.
        within: Counter[tuple[str, str, str]] = Counter()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            role = _text_or_blank(entry.get(CONTROL_ROLE))
            name = _text_or_blank(entry.get(CONTROL_NAME))
            if role and name:
                within[(screen_key, role, name)] += 1
        for triple, count in within.items():
            seen[triple] = max(seen.get(triple, 0), count)
    return {triple for triple, count in seen.items() if count > 1}


def _group_interactions(
    facts: Sequence[tuple[int, str, str, str, str, str]],
    *,
    ambiguous: set[tuple[str, str, str]],
) -> tuple[InteractionGroup, ...]:
    """Partition recorded interactions into citation requirements.

    Identity is `(screen key, verb, target role, target name)` — all four, by
    exact equality. Any part missing, or a `(screen, role, name)` the screen
    itself listed twice, makes the identity untrustworthy and the interaction
    becomes a group of one.

    Deterministic: groups come back in the order their first occurrence was
    recorded, and members in observation order, so the same capture always
    yields the same requirements.
    """
    ordered = sorted(facts)
    grouped: dict[tuple[str, str, str, str], list[tuple[int, str]]] = {}
    singletons: list[tuple[int, str, str, str, str]] = []
    first_seen: dict[tuple[str, str, str, str], int] = {}

    for index, segment_id, screen_key, verb, role, name in ordered:
        trustworthy = bool(verb and role and name) and ((screen_key, role, name) not in ambiguous)
        if not trustworthy:
            singletons.append((index, segment_id, screen_key, verb, role, name))
            continue
        key = (screen_key, verb, role, name)
        grouped.setdefault(key, []).append((index, segment_id))
        first_seen.setdefault(key, index)

    groups: list[tuple[int, InteractionGroup]] = []
    for key, members in grouped.items():
        screen_key, verb, role, name = key
        members.sort()
        groups.append(
            (
                first_seen[key],
                InteractionGroup(
                    screen_key=screen_key,
                    verb=verb,
                    target_role=role,
                    target_name=name,
                    segment_ids=tuple(segment_id for _, segment_id in members),
                    runs=_runs(members),
                ),
            )
        )
    for index, segment_id, screen_key, verb, role, name in singletons:
        groups.append(
            (
                index,
                InteractionGroup(
                    screen_key=screen_key,
                    verb=verb,
                    target_role=role,
                    target_name=name,
                    segment_ids=(segment_id,),
                    runs=((segment_id,),),
                ),
            )
        )
    groups.sort(key=lambda entry: (entry[0], entry[1].segment_ids))
    return tuple(group for _, group in groups)


def _runs(members: Sequence[tuple[int, str]]) -> tuple[tuple[str, ...], ...]:
    """Contiguous stretches of one fact's own occurrences.

    Contiguity is measured against this fact's occurrences only, not against the
    global observation index: an interaction on another screen in between does
    not end a run, but doing something else *here* does. Two runs is how a loop
    entered twice reads, and keeping them is what stops aggregation from hiding
    that structure.
    """
    runs: list[list[str]] = []
    previous: int | None = None
    for index, segment_id in members:
        if previous is not None and index == previous + 1:
            runs[-1].append(segment_id)
        else:
            runs.append([segment_id])
        previous = index
    return tuple(tuple(run) for run in runs)


def _identity(screen_key: str, role: Any, name: Any) -> ControlIdentity | None:
    """A control identity, or None when either half is missing."""
    if isinstance(role, str) and role and isinstance(name, str) and name:
        return ControlIdentity(screen_key=screen_key, role=role, name=name)
    return None


def _screen_listed(
    observed: Sequence[tuple[SourceSegment, dict[str, Any]]],
    *,
    primary_host: str | None = None,
) -> set[ControlIdentity]:
    """Every control a screen observation actually listed.

    The authority on what counts as a control: an interaction's target may be a
    form or some other thing the screen never listed, and requiring an element
    for that would be inventing a control the source does not declare.
    """
    listed: set[ControlIdentity] = set()
    for _, metadata in observed:
        if metadata.get(OBSERVATION_KIND) != SCREEN_KIND:
            continue
        screen_key = metadata.get(SCREEN_KEY)
        entries = metadata.get(CONTROLS)
        if not isinstance(screen_key, str) or not screen_key or not isinstance(entries, list):
            continue
        # The same folding `from_segments` applies, so `declared` and the
        # identities it filters are keyed alike. Their diverging is how a
        # legitimate control would be dropped from the demand entirely — which
        # is why `primary_host` has to reach here too, and not only the key.
        url = metadata.get(OBSERVATION_URL)
        screen_key = canonical_screen_identity(
            screen_key,
            url=url if isinstance(url, str) else None,
            primary_host=primary_host,
        )
        for entry in entries:
            if isinstance(entry, dict):
                identity = _identity(screen_key, entry.get(CONTROL_ROLE), entry.get(CONTROL_NAME))
                if identity is not None:
                    listed.add(identity)
    return listed


@dataclass(frozen=True)
class CompletenessReport:
    """The verdict, in the shape `TraceabilityReport` established."""

    ok: bool
    problems: list[CompletenessProblem] = field(default_factory=list)
    #: What the source recorded, for diagnostics.
    interaction_count: int = 0
    control_count: int = 0
    navigation_count: int = 0
    triggered_navigation_count: int = 0

    def problem_kinds(self) -> dict[str, int]:
        """Problem counts by kind, for logging and metrics."""
        counts: dict[str, int] = {}
        for problem in self.problems:
            counts[problem.kind.value] = counts.get(problem.kind.value, 0) + 1
        return counts

    def problem_lines(self) -> list[str]:
        """Every problem as one prompt-ready line, in the shape the repair uses.

        Unbounded on purpose — see `CompletenessError.problems`. The count is
        bounded by the segment catalogue, which `flow_max_segments` caps.

        The segment IDs are part of the line, not just of the stored details.
        A repair round is told what is missing so it can add it, and for every
        kind here what must be added is a claim *citing a particular segment* —
        a line that names the control but not the segments that evidence it
        leaves the model to guess the one thing the validator actually checks.
        """
        lines = []
        for problem in self.problems:
            line = f"{problem.path}: {problem.kind.value} — {problem.detail}"
            if problem.segment_ids:
                line += f" [evidence: {', '.join(problem.segment_ids)}]"
            lines.append(line)
        return lines

    def to_details(self, *, limit: int = 50) -> dict[str, Any]:
        """Error details for `processing_runs.error_details`, sampled at `limit`."""
        return {
            "problem_count": len(self.problems),
            "problem_kinds": self.problem_kinds(),
            "problems": [problem.to_dict() for problem in self.problems[:limit]],
            "interaction_count": self.interaction_count,
            "observed_control_count": self.control_count,
            "navigation_count": self.navigation_count,
            "triggered_navigation_count": self.triggered_navigation_count,
        }


def _cited(refs: Iterable[Any]) -> set[str]:
    return {ref.segment_id for ref in refs}


def action_citations(screens: Sequence[Screen]) -> set[str]:
    """Every segment ID cited by an action, anywhere in the flow.

    Flat across screens on purpose. The model mints `screen_id`s freely and the
    recorder's `screen_key`s are its own, so the two namespaces cannot be
    matched without guessing — and an interaction is represented wherever the
    model chose to put it, which traceability and `Flow` already constrain.
    """
    return {
        segment_id
        for screen in screens
        for action in screen.actions
        for segment_id in _cited(action.source_refs)
    }


def element_citation_sets(screens: Sequence[Screen]) -> list[set[str]]:
    """One citation set per element, including its validations' references."""
    sets: list[set[str]] = []
    for screen in screens:
        for element in screen.elements:
            citations = _cited(element.source_refs)
            for validation in element.validations:
                citations |= _cited(validation.source_refs)
            sets.append(citations)
    return sets


def actions_by_id(screens: Sequence[Screen]) -> dict[tuple[str, str], Action]:
    """(screen_id, action_id) -> the action, for resolving an edge's trigger."""
    return {
        (screen.screen_id, action.action_id): action
        for screen in screens
        for action in screen.actions
    }


def check_interaction_attribution(
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    screen_keys: Sequence[str] | None = None,
) -> list[CompletenessProblem]:
    """An action may only cite interactions recorded on its own screen.

    **Coverage and attribution are different questions.** A flow whose two
    screens swap their actions' citations satisfies `check_interaction_coverage`
    completely - every recorded interaction is cited by some action - and every
    one of those references is about the wrong screen. The flow then reads as
    though the user clicked the second screen's button on the first, which is
    not what was recorded and is not repairable by anyone who cannot see it.

    `screen_keys` is the recorder's key per screen, resolved by
    `app.flow.screen_binding` rather than taken from a prompt's ordering. Given
    it, this is answerable; omitted, it returns nothing, because without knowing
    which recorded screen an action's screen is, every citation is equally
    plausible and reporting one would be the guess `action_citations` refuses to
    make.

    A citation of a segment this capture does not record as an interaction is
    not this check's business - it may evidence the screen or a control, and
    `app.flow.traceability` already bounds what may be cited at all.
    """
    if screen_keys is None:
        return []

    owner = dict(evidence.interactions)
    problems: list[CompletenessProblem] = []
    for index, screen in enumerate(screens):
        key = screen_keys[index] if index < len(screen_keys) else ""
        if not key:
            # No established identity, so there is nothing to compare against.
            # An unplaced screen is reported by the caller that needed it
            # placed, not here.
            continue
        for action in screen.actions:
            for segment_id in sorted(_cited(action.source_refs)):
                recorded_on = owner.get(segment_id)
                if recorded_on is None or recorded_on == key:
                    continue
                problems.append(
                    CompletenessProblem(
                        path=f"screens[{index}].actions",
                        kind=CompletenessKind.MISATTRIBUTED_INTERACTION,
                        screen_key=key,
                        segment_ids=(segment_id,),
                        detail=(
                            f"the action {action.action_id!r} on screen "
                            f"{screen.screen_id!r} (observed as {key!r}) cites "
                            f"{segment_id}, which records an interaction on screen "
                            f"{recorded_on!r}. Cite the interactions recorded on "
                            "this screen, and let the action on "
                            f"{recorded_on!r} cite that one."
                        ),
                    )
                )
    return problems


def check_interaction_coverage(
    screens: Sequence[Screen], evidence: SourceEvidence
) -> list[CompletenessProblem]:
    """Every recorded interaction must be represented by some action.

    Checked per *fact* rather than per observation — see `InteractionGroup`. A
    walkthrough that clicked one button twelve times recorded one fact twelve
    times, and a flow represents it by citing any one of those twelve. Nothing
    is weakened by that: a group whose members are all uncited fails exactly as
    a lone observation does, and the problem names every member, so the model
    may satisfy it with whichever it finds clearest.

    Where identity could not be trusted — a missing verb, role or name, or two
    controls on one screen sharing a role and a name — the group holds a single
    segment and this is per-observation again, which is the behaviour before
    aggregation existed.

    Merging in the other direction is unaffected: one action citing six
    interaction segments still covers all six, across groups.
    """
    cited = action_citations(screens)
    problems: list[CompletenessProblem] = []
    for group in evidence.interaction_groups:
        missing = [segment_id for segment_id in group.segment_ids if segment_id not in cited]
        if not missing:
            continue
        for segment_id in missing:
            problems.append(
                CompletenessProblem(
                    path="screens[].actions",
                    kind=CompletenessKind.UNREPRESENTED_ACTION,
                    screen_key=group.screen_key,
                    segment_ids=(segment_id,),
                    detail=_uncited_detail(group, segment_id, missing),
                )
            )
    return problems


def _uncited_detail(group: InteractionGroup, segment_id: str, missing: Sequence[str]) -> str:
    """What to tell the model about one uncited interaction.

    Per segment, because the guard is the citations and each one is required.
    What aggregation adds is the *context*: when a segment belongs to a fact the
    source recorded many times, saying so — and naming the whole set — turns a
    scattered demand into one instruction the model can satisfy in a single
    action. A real run cited 0 of 140 interactions when they were demanded
    one by one with no indication that 45 facts was all they amounted to.
    """
    if not group.aggregated:
        return (
            f"the interaction recorded in {segment_id} on screen "
            f"{group.screen_key!r} is cited by no action. Declare an action for it, "
            "or add its segment to the `source_refs` of the action that already "
            "covers it."
        )
    return (
        f"the interaction recorded in {segment_id} on screen {group.screen_key!r} is "
        f"cited by no action. It is one of {group.occurrences} recordings of the same "
        f"fact — the user {group.label()} — so one action can represent all of them "
        f"by citing every one of: {', '.join(group.segment_ids)}. "
        f"{len(missing)} of them are still uncited."
    )


def _maximum_matching(candidates: Sequence[frozenset[int]]) -> dict[int, int]:
    """Match each control to a distinct element that could represent it.

    Kuhn's augmenting-path algorithm. `candidates[c]` is the set of element
    indices whose citations reach control `c`'s evidence; the result maps
    control index -> element index for as many controls as can be matched at
    once. Controls left out are the ones nothing is available to represent.

    Deterministic: candidates are walked in sorted order, so the same input
    always yields the same matching and therefore the same problem list.
    """
    holder: dict[int, int] = {}  # element index -> control index

    def assign(control: int, seen: set[int]) -> bool:
        for element in sorted(candidates[control]):
            if element in seen:
                continue
            seen.add(element)
            current = holder.get(element)
            if current is None or assign(current, seen):
                holder[element] = control
                return True
        return False

    for control in range(len(candidates)):
        assign(control, set())
    return {control: element for element, control in holder.items()}


def _element_candidates(
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    screen_keys: Sequence[str] | None,
) -> tuple[list[ControlIdentity], list[frozenset[int]], list[int]]:
    """The controls, the elements that could represent each, and the matching.

    One place, because `check_control_coverage` and `represented_controls` must
    agree about what "represented" means: a report that a control is missing
    and a guard that it was not lost cannot be reading two different rules.

    `screen_keys` is the recorder's key for each screen *by position*, which is
    the contract stage 1 is asked against ("Return exactly one screen per entry
    in OBSERVED SCREENS, in that order") and the same alignment
    `_reconstruct_actions` already uses. Given it, an element may only represent
    a control observed on its own screen; a control is then "represented on the
    correct screen" rather than merely represented somewhere. Omitted - by any
    caller that does not know the alignment, such as the single-pass path - the
    behaviour is exactly what it was: citations alone decide.
    """
    citation_sets: list[set[str]] = []
    element_keys: list[str | None] = []
    for index, screen in enumerate(screens):
        key = screen_keys[index] if screen_keys is not None and index < len(screen_keys) else None
        for element in screen.elements:
            citations = _cited(element.source_refs)
            for validation in element.validations:
                citations |= _cited(validation.source_refs)
            citation_sets.append(citations)
            element_keys.append(key)

    ordered = sorted(evidence.controls, key=lambda c: (c.screen_key, c.role, c.name))
    candidates = [
        frozenset(
            index
            for index, citations in enumerate(citation_sets)
            if citations & evidence.controls[identity]
            and (screen_keys is None or element_keys[index] == identity.screen_key)
        )
        for identity in ordered
    ]
    reachable = [
        sum(
            1
            for index, citations in enumerate(citation_sets)
            if citations & evidence.controls[identity]
        )
        for identity in ordered
    ]
    return ordered, candidates, reachable


def represented_controls(
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    *,
    screen_keys: Sequence[str] | None = None,
) -> set[ControlIdentity]:
    """The controls this flow does represent, by the rule above.

    The complement of what `check_control_coverage` reports, exposed because a
    repair has to be judged against the attempt it replaces.
    """
    ordered, candidates, _ = _element_candidates(screens, evidence, screen_keys)
    matched = _maximum_matching(candidates)
    return {identity for position, identity in enumerate(ordered) if position in matched}


def check_control_regression(
    previous: Sequence[Screen],
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    *,
    screen_keys: Sequence[str] | None = None,
) -> list[CompletenessProblem]:
    """Controls an earlier attempt represented that this one has dropped.

    A repair is asked to *add* what was missing, and the prompt says so in as
    many words. A second answer that represents a different subset of the same
    size has not corrected anything, and accepting it would let a bounded
    repair loop trade one omission for another indefinitely while every
    individual answer looked like progress.

    Reported as its own kind so the distinction survives into the diagnostics:
    these controls are not evidence the model never saw, they are evidence it
    had already represented.
    """
    before = represented_controls(previous, evidence, screen_keys=screen_keys)
    after = represented_controls(screens, evidence, screen_keys=screen_keys)
    return [
        CompletenessProblem(
            path="screens[].elements",
            kind=CompletenessKind.REGRESSED_CONTROL,
            screen_key=identity.screen_key,
            segment_ids=tuple(sorted(evidence.controls[identity])),
            detail=(
                f"the control {identity.describe()} was represented by the previous "
                "attempt and is no longer. Keep every element the earlier answer got "
                "right and add the missing ones beside them."
            ),
        )
        for identity in sorted(before - after, key=lambda c: (c.screen_key, c.role, c.name))
    ]


def check_control_coverage(
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    *,
    screen_keys: Sequence[str] | None = None,
) -> list[CompletenessProblem]:
    """Every recorded control must be represented by its own element.

    A control observed several times — on repeat visits, or as an interaction
    target — is one control, so an element citing any one of its evidencing
    segments can represent it. That is what lets several observations map to a
    single element.

    But two controls may not share one element. A screen observation evidences
    every control it listed, so intersection alone would let one element stand
    in for all of them; a maximum matching is what distinguishes "three controls
    represented by three elements" from "three controls and two elements".
    Nothing here compares an element's label to a control's name: the model
    writes labels in the source's own words, and the prompt allows other
    languages, so identity is established through citations only.
    """
    problems: list[CompletenessProblem] = []
    citation_sets = element_citation_sets(screens)

    ordered, candidates, reachable = _element_candidates(screens, evidence, screen_keys)
    if ordered:
        matched = _maximum_matching(candidates)
        for position, identity in enumerate(ordered):
            if position in matched:
                continue
            available = len(candidates[position])
            segment_ids = tuple(sorted(evidence.controls[identity]))
            if available:
                why = (
                    f"{available} element(s) cite its evidence and they are needed "
                    "for the other controls observed alongside it"
                )
            elif reachable[position] and screen_keys is not None:
                why = (
                    f"{reachable[position]} element(s) cite its evidence but none of "
                    f"them is on the screen observed as {identity.screen_key!r}, which "
                    "is the screen it was recorded on"
                )
            else:
                why = "no element cites any of the segments that evidence it"
            problems.append(
                CompletenessProblem(
                    path="screens[].elements",
                    kind=CompletenessKind.UNREPRESENTED_CONTROL,
                    screen_key=identity.screen_key,
                    segment_ids=segment_ids,
                    detail=(
                        f"the control {identity.describe()} has no element of its own; "
                        f"{why}. Declare an element for this control on that screen, "
                        f"citing one of: {', '.join(segment_ids)}."
                    ),
                )
            )

    # Segments ingested before control identities were recorded: a count is all
    # the evidence carries, so a count is all that can be checked.
    for screen_key in sorted(evidence.control_counts):
        observed, segment_ids = evidence.control_counts[screen_key]
        representing = sum(1 for citations in citation_sets if citations & segment_ids)
        if representing >= observed:
            continue
        problems.append(
            CompletenessProblem(
                path="screens[].elements",
                kind=CompletenessKind.UNDERREPRESENTED_SCREEN,
                screen_key=screen_key,
                segment_ids=tuple(sorted(segment_ids)),
                detail=(
                    f"screen {screen_key!r} was observed carrying {observed} control(s) "
                    f"but only {representing} element(s) cite its segments. Declare an "
                    "element for each control the source names."
                ),
            )
        )
    return problems


def check_interaction_confidence(
    screens: Sequence[Screen], evidence: SourceEvidence
) -> list[CompletenessProblem]:
    """An action citing a recorded interaction must cite it as `explicit`.

    A recorded interaction is not something a model deduced: the segment states
    that a real user did it. `inferred` therefore misdescribes the relationship,
    and because `SourceRef` only permits an `inference_reason` on an inferred
    ref, the downgrade also attaches an explanation to a fact that needs none.

    Only an action's own citations are checked. A screen claim may legitimately
    be `inferred` — reconciling a recorded `screen_key` with a human-readable
    name is a real inference — and so may an element derived from an
    interaction. What must not happen is that inference leaking into the
    confidence of the interaction itself, which is what a real run did.
    """
    problems: list[CompletenessProblem] = []
    if not evidence.interactions:
        return problems

    for screen_index, screen in enumerate(screens):
        for action_index, action in enumerate(screen.actions):
            for ref_index, reference in enumerate(action.source_refs):
                screen_key = evidence.interactions.get(reference.segment_id)
                if screen_key is None:
                    continue
                if reference.confidence is SourceConfidence.EXPLICIT:
                    continue
                problems.append(
                    CompletenessProblem(
                        path=(
                            f"screens[{screen_index}].actions[{action_index}]"
                            f".source_refs[{ref_index}]"
                        ),
                        kind=CompletenessKind.DOWNGRADED_INTERACTION,
                        screen_key=screen_key,
                        segment_ids=(reference.segment_id,),
                        detail=(
                            f"{reference.segment_id} records this interaction outright, so "
                            f"the action {action.action_id!r} must cite it with confidence "
                            '"explicit" and no `inference_reason`. Confidence describes '
                            "this claim's relationship to this segment only — normalising "
                            "a screen's name is not a reason to downgrade the interaction."
                        ),
                    )
                )
    return problems


@dataclass(frozen=True)
class ConfidenceAdjustment:
    """One reference whose confidence was settled from the evidence.

    Reported rather than applied quietly: the value changed is a claim about
    provenance, so a run says which reference it changed, on which action, and
    what explanation it dropped. Nothing here is lost - the dropped text is
    carried in this record and into the run summary.
    """

    action_id: str
    segment_id: str
    #: The `inference_reason` the model gave, if it gave one. Kept because it is
    #: usually a true observation about something else - a screen's identity -
    #: and the only wrong thing about it was the claim it was attached to.
    dropped_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "action_id": self.action_id,
            "segment_id": self.segment_id,
        }
        if self.dropped_reason is not None:
            payload["dropped_inference_reason"] = self.dropped_reason
        return payload


def ground_interaction_confidence(
    actions: Sequence[Action], evidence: SourceEvidence
) -> tuple[list[Action], list[ConfidenceAdjustment]]:
    """Cite a recorded interaction as `explicit`, because the record says so.

    `check_interaction_confidence` states the rule: a segment that records an
    interaction states it outright, so an action citing that segment has an
    explicit relationship to it and `inferred` misdescribes the relationship.
    Whether a segment records an interaction is a fact of the capture's own
    metadata - `observation_kind == "action"` - and not something a model
    decides, so this reference's confidence is determined by the evidence in
    the same way `step_number` is determined by position.

    **What this does not do.** It does not mark actions explicit. It touches
    exactly the references whose segment is a recorded interaction, and only on
    actions:

    * a reference to a screen observation, a navigation, or a prose segment is
      left alone, whatever its confidence - an action may legitimately infer
      something from a screen listing;
    * an action citing no recorded interaction is returned untouched, so a
      genuinely derived action keeps `inferred` and its reason;
    * an action that merges several segments keeps its own confidence per
      reference, so one recorded interaction beside one inferred observation
      stays exactly that;
    * nothing outside `actions` is read or written. A screen whose name was
      normalised may still cite its evidence as `inferred` with that as the
      reason, which is where an inference about screen identity belongs.

    Segment IDs are never changed, added or removed.

    Returns the actions - the same objects where nothing changed - and one
    `ConfidenceAdjustment` per reference settled, for the caller to report.
    """
    adjusted: list[Action] = []
    adjustments: list[ConfidenceAdjustment] = []

    for action in actions:
        changed = False
        refs: list[SourceRef] = []
        for reference in action.source_refs:
            records_interaction = reference.segment_id in evidence.interactions
            if not records_interaction or reference.confidence is SourceConfidence.EXPLICIT:
                refs.append(reference)
                continue
            adjustments.append(
                ConfidenceAdjustment(
                    action_id=action.action_id,
                    segment_id=reference.segment_id,
                    dropped_reason=reference.inference_reason,
                )
            )
            refs.append(
                reference.model_copy(
                    update={
                        "confidence": SourceConfidence.EXPLICIT,
                        "inference_reason": None,
                    }
                )
            )
            changed = True
        adjusted.append(action.model_copy(update={"source_refs": refs}) if changed else action)

    return adjusted, adjustments


def check_navigation_coverage(
    screens: Sequence[Screen], navigation: Sequence[NavigationEdge], evidence: SourceEvidence
) -> list[CompletenessProblem]:
    """Recorded movements and generated edges must correspond one to one.

    Four rules. The first two are about coverage, the second two about identity,
    and together they make the correspondence exact:

    1. every recorded movement is cited by an edge (`unrepresented_navigation`);
    2. no movement is cited by more than one edge (`duplicated_navigation`);
    3. every edge citing a movement the recorder attributed to an interaction
       names an action that cites that same interaction
       (`untriggered_navigation`);
    4. every edge grounded in recorded material cites a movement, rather than
       being assembled out of ordinary interactions (`ungrounded_navigation`).

    Rule 3 is checked **per edge**, not across the edges citing a movement. A
    real run produced three edges for two movements: two of them cited the same
    observation, and asking whether *some* citing edge named the trigger let the
    correct edge excuse the wrong one.

    Identity is the evidence, never the shape. Two genuinely separate
    observations between the same pair of screens are two movements and may have
    two edges, even with identical `from`, `to` and `action_id`; what is refused
    is two edges for *one* observation. And a movement with no recorded trigger —
    an automatic redirect — is still legitimately `action_id = null`.
    """
    problems: list[CompletenessProblem] = []
    recorded = set(evidence.navigations)
    lookup = actions_by_id(screens)

    #: Recorded movement -> the indices of the edges claiming to represent it.
    claimed: dict[str, list[int]] = {}
    for index, edge in enumerate(navigation):
        for segment_id in _cited(edge.source_refs) & recorded:
            claimed.setdefault(segment_id, []).append(index)

    for segment_id in sorted(recorded):
        indices = claimed.get(segment_id, [])
        trigger = evidence.navigations[segment_id]

        if not indices:
            problems.append(
                CompletenessProblem(
                    path="navigation",
                    kind=CompletenessKind.UNREPRESENTED_NAVIGATION,
                    segment_ids=(segment_id,),
                    detail=(
                        f"the movement recorded in {segment_id} is cited by no navigation "
                        "edge. Declare the edge the source records, citing that segment."
                    ),
                )
            )
            continue

        if len(indices) > 1:
            problems.append(
                CompletenessProblem(
                    path=f"navigation[{indices[0]}]",
                    kind=CompletenessKind.DUPLICATED_NAVIGATION,
                    segment_ids=(segment_id,),
                    detail=(
                        f"the movement recorded in {segment_id} is represented by "
                        f"{len(indices)} edges ({indices}). One recorded movement is one "
                        "edge: merge them, or cite the movement each edge actually "
                        "represents."
                    ),
                )
            )

        if trigger is None:
            continue

        for index in indices:
            edge = navigation[index]
            if _names_the_trigger(edge, trigger, lookup):
                continue
            candidates = actions_citing(screens, trigger, screen_id=edge.from_screen_id)
            named = (
                f"it names {edge.action_id!r} instead"
                if edge.action_id is not None
                else "its `action_id` is null"
            )
            if not candidates:
                # Nothing on that screen represents the interaction, so the
                # flow cannot name a cause at all. A different repair from
                # picking the right action: there is no right action yet.
                problems.append(
                    CompletenessProblem(
                        path=f"navigation[{index}]",
                        kind=CompletenessKind.UNRESOLVED_CAUSALITY,
                        segment_ids=tuple(sorted({segment_id, trigger})),
                        detail=(
                            f"the movement recorded in {segment_id} was caused by the "
                            f"interaction recorded in {trigger}, and no action on screen "
                            f"{edge.from_screen_id!r} cites that segment, so the cause "
                            f"cannot be named ({named}). Declare an action on that screen "
                            "citing the interaction, then name it here."
                        ),
                    )
                )
                continue
            problems.append(
                CompletenessProblem(
                    path=f"navigation[{index}]",
                    kind=CompletenessKind.UNTRIGGERED_NAVIGATION,
                    segment_ids=tuple(sorted({segment_id, trigger})),
                    detail=(
                        f"the movement recorded in {segment_id} was caused by the "
                        f"interaction recorded in {trigger}, so this edge must name an "
                        f"action citing that segment; {named}, which does not cite it. "
                        f"The action(s) on {edge.from_screen_id!r} that do cite it: "
                        + ", ".join(repr(candidate) for candidate in candidates)
                        + "."
                    ),
                )
            )

    for index, edge in enumerate(navigation):
        cited = _cited(edge.source_refs)
        if cited & recorded:
            continue
        # An edge sourced entirely from material this module does not recognise —
        # a written specification in a mixed project — is not its business. One
        # sourced from recorded observations that are *not* movements is: the
        # source shows what the user did, not a transition nobody observed.
        if not (cited & evidence.observed):
            continue
        problems.append(
            CompletenessProblem(
                path=f"navigation[{index}]",
                kind=CompletenessKind.UNGROUNDED_NAVIGATION,
                segment_ids=tuple(sorted(cited & evidence.observed)),
                detail=(
                    "this edge cites recorded observations but none of them records a "
                    "movement between screens, so nothing in the source says this "
                    "transition happened. Cite the navigation the source recorded, or "
                    "remove the edge."
                ),
            )
        )

    return problems


def actions_citing(
    screens: Sequence[Screen], segment_id: str, *, screen_id: str | None = None
) -> list[str]:
    """The actions whose `source_refs` include `segment_id`, by `action_id`.

    Scoped to one screen when `screen_id` is given, which is where `Flow`
    requires an edge's action to live. Sorted, so a caller that resolves an
    ambiguity by refusing to guess reports the same candidates every run.

    The one place that answers "which action represents this interaction",
    shared by the check that enforces causality, the resolution that settles it
    and the prompt that states it - so none of the three can mean something
    different by it.
    """
    found = {
        action.action_id
        for screen in screens
        if screen_id is None or screen.screen_id == screen_id
        for action in screen.actions
        if segment_id in _cited(action.source_refs)
    }
    return sorted(found)


def _names_the_trigger(
    edge: NavigationEdge, trigger: str, lookup: Mapping[tuple[str, str], Action]
) -> bool:
    """Whether this edge's action is one that cites the triggering interaction.

    The action is resolved on the edge's own from-screen, which is where `Flow`
    already guarantees it lives. A semantically merged action qualifies, since
    what is checked is that the trigger segment is among its `source_refs` —
    not that the action was created for that observation alone.
    """
    if edge.action_id is None:
        return False
    action = lookup.get((edge.from_screen_id, edge.action_id))
    return action is not None and trigger in _cited(action.source_refs)


@dataclass(frozen=True)
class MovementRequirement:
    """One recorded movement, as stage 2 must be asked for it.

    The projection the request is built from, and the same facts
    `check_navigation_coverage` scores the answer against - so a model that
    follows the checklist cannot be refused by it, which is the drift that
    produced two edges for one movement.

    `from_screen_id` and `to_screen_id` are the *model's* screen IDs, resolved
    from the recorder's keys through the positional contract stage 1 answers.
    `actions` is every action on the from-screen citing the trigger: one
    normally, none or several when the evidence does not settle it, and the
    renderer says which of those three it is rather than inventing an answer.
    """

    movement: str
    from_screen_id: str | None
    to_screen_id: str | None
    from_screen_key: str
    to_screen_key: str
    trigger: str | None = None
    actions: tuple[str, ...] = ()


def navigation_requirements(
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    *,
    screen_keys: Sequence[str] | None = None,
) -> list[MovementRequirement]:
    """Every recorded movement, with its endpoints and its cause's action.

    Screen keys are mapped to the flow's own screen IDs by position - the
    contract the stage-1 request states and `_reconstruct_actions` already
    relies on - because the recorder's keys and the model's IDs are different
    namespaces and guessing between them is what this avoids. Without
    `screen_keys` the endpoints are reported as recorded and the IDs left
    unresolved, which a caller that cannot know the alignment should do.

    In recorded order, so the request and the diagnostics list movements the
    way the capture does.
    """
    by_key: dict[str, str] = {}
    if screen_keys is not None:
        for index, key in enumerate(screen_keys):
            if index < len(screens):
                by_key[key] = screens[index].screen_id

    requirements: list[MovementRequirement] = []
    for movement in sorted(evidence.navigations):
        trigger = evidence.navigations[movement]
        from_key, to_key = evidence.movement_screens.get(movement, ("", ""))
        from_screen_id = by_key.get(from_key)
        requirements.append(
            MovementRequirement(
                movement=movement,
                from_screen_id=from_screen_id,
                to_screen_id=by_key.get(to_key),
                from_screen_key=from_key,
                to_screen_key=to_key,
                trigger=trigger,
                actions=tuple(
                    actions_citing(screens, trigger, screen_id=from_screen_id)
                    if trigger is not None
                    else ()
                ),
            )
        )
    return requirements


@dataclass(frozen=True)
class NavigationAdjustment:
    """One edge list change made from the record, for the caller to report.

    Like `ConfidenceAdjustment`: the value settled here is a claim about
    provenance, so a run says what it settled and why rather than quietly
    rewriting the model's answer.
    """

    #: `"cause_named"` or `"edges_merged"`.
    kind: str
    #: The recorded movement this is about.
    movement: str
    detail: str
    #: Every segment involved, so a reader can follow it back to the capture.
    segment_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "movement": self.movement,
            "detail": self.detail,
            "segment_ids": list(self.segment_ids),
        }


def _merge_refs(edges: Sequence[NavigationEdge]) -> list[SourceRef]:
    """Every reference these edges carry, in order, without duplicates.

    A union, never a choice: merging two representations of one movement must
    not drop a citation either of them made. Identity is the whole reference -
    segment, confidence and reason - so an explicit and an inferred citation of
    the same segment both survive, because they say different things.
    """
    seen: dict[tuple[str, str, str | None], SourceRef] = {}
    for edge in edges:
        for reference in edge.source_refs:
            key = (
                reference.segment_id,
                reference.confidence.value,
                reference.inference_reason,
            )
            seen.setdefault(key, reference)
    return list(seen.values())


def resolve_navigation(
    navigation: Sequence[NavigationEdge],
    screens: Sequence[Screen],
    evidence: SourceEvidence,
) -> tuple[list[NavigationEdge], list[NavigationAdjustment]]:
    """Name each movement's recorded cause, and merge edges that duplicate one.

    Two questions the capture answers and the model was left to guess.

    **Which action caused the movement.** The recorder writes `trigger_index`
    beside a navigation observation, so `evidence.navigations` maps a movement
    to the interaction that caused it - a matter of record, which
    `check_navigation_coverage` has always enforced. An edge whose action does
    not cite that interaction is therefore wrong in a way the evidence can
    correct, and the correction is applied only when it is unambiguous: the
    edge cites exactly one recorded movement, that movement has a recorded
    trigger, and exactly one action **on the edge's own from-screen** cites it.
    Zero candidates or several, or an edge citing two movements, are left
    untouched for the checks to report - picking one would be the guess this
    whole module exists to avoid.

    **Whether two edges are one movement.** Edges are grouped by the movement
    they cite and merged only where they are *semantically equivalent*: same
    from-screen, same to-screen and, after the cause is named, same action.
    Equivalent edges differ in nothing that carries meaning, so one of them
    plus the union of both their citations loses nothing. Edges that disagree
    about destination or cause are **not** merged - they are different claims,
    and `duplicated_navigation` reports them so a human decides.

    Deliberately not done here: inventing an edge, an action, a destination or
    a citation; touching an edge that cites no recorded movement; changing any
    reference's confidence, since an edge may legitimately infer its
    relationship to an interaction; and reordering the edges that survive.

    Returns the edges and one adjustment per change, which the service records
    in the run summary.
    """
    recorded = set(evidence.navigations)
    lookup = actions_by_id(screens)
    adjustments: list[NavigationAdjustment] = []

    #: Edge index -> the single recorded movement it cites, where there is one.
    movement_of: dict[int, str] = {}
    for index, edge in enumerate(navigation):
        cited = _cited(edge.source_refs) & recorded
        if len(cited) == 1:
            movement_of[index] = next(iter(cited))

    # 1. the cause, where the record identifies exactly one action for it
    resolved = list(navigation)
    for index, movement in movement_of.items():
        edge = resolved[index]
        trigger = evidence.navigations[movement]
        if trigger is None or _names_the_trigger(edge, trigger, lookup):
            continue
        candidates = actions_citing(screens, trigger, screen_id=edge.from_screen_id)
        if len(candidates) != 1:
            continue
        resolved[index] = edge.model_copy(update={"action_id": candidates[0]})
        adjustments.append(
            NavigationAdjustment(
                kind="cause_named",
                movement=movement,
                segment_ids=tuple(sorted({movement, trigger})),
                detail=(
                    f"the recorder attributes the movement in {movement} to the "
                    f"interaction in {trigger}; the edge named "
                    f"{edge.action_id!r} and the only action on "
                    f"{edge.from_screen_id!r} citing that interaction is "
                    f"{candidates[0]!r}"
                ),
            )
        )

    # 2. edges that represent one movement and say the same thing about it
    groups: dict[str, list[int]] = {}
    for index, movement in movement_of.items():
        groups.setdefault(movement, []).append(index)

    dropped: set[int] = set()
    for movement, indices in groups.items():
        if len(indices) < 2:
            continue
        classes: dict[tuple[str, str, str | None], list[int]] = {}
        for index in indices:
            edge = resolved[index]
            classes.setdefault((edge.from_screen_id, edge.to_screen_id, edge.action_id), []).append(
                index
            )
        for members in classes.values():
            if len(members) < 2:
                continue
            keep, *rest = members
            merged = [resolved[index] for index in members]
            resolved[keep] = resolved[keep].model_copy(update={"source_refs": _merge_refs(merged)})
            dropped.update(rest)
            adjustments.append(
                NavigationAdjustment(
                    kind="edges_merged",
                    movement=movement,
                    segment_ids=tuple(
                        sorted({ref.segment_id for edge in merged for ref in edge.source_refs})
                    ),
                    detail=(
                        f"{len(members)} edges represented the movement in {movement} "
                        f"identically - {resolved[keep].from_screen_id!r} to "
                        f"{resolved[keep].to_screen_id!r} by "
                        f"{resolved[keep].action_id!r} - and were merged into one "
                        "carrying every citation they made between them"
                    ),
                )
            )

    return [edge for index, edge in enumerate(resolved) if index not in dropped], adjustments


def represented_observations(
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    *,
    navigation: Sequence[NavigationEdge] = (),
    screen_keys: Sequence[str] | None = None,
) -> dict[str, frozenset[str]]:
    """What this flow represents, by observation kind, as evidence identities.

    `{"controls": ..., "interactions": ..., "movements": ...}` - the three
    kinds that carry a traceability requirement, each as the set of recorded
    things the flow actually represents. Deliberately three sets and not one:
    a control needs an element of its own, an interaction may be merged into a
    shared action, and a movement needs exactly one edge, so each is counted by
    its own rule rather than by a single notion of "covered".
    """
    return {
        "controls": frozenset(
            identity.describe()
            for identity in represented_controls(screens, evidence, screen_keys=screen_keys)
        ),
        "interactions": frozenset(action_citations(screens) & set(evidence.interactions)),
        "movements": frozenset(
            segment_id
            for edge in navigation
            for segment_id in _cited(edge.source_refs) & set(evidence.navigations)
        ),
    }


def check_representation_regression(
    previous: Sequence[Screen],
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    *,
    previous_navigation: Sequence[NavigationEdge] = (),
    navigation: Sequence[NavigationEdge] = (),
    screen_keys: Sequence[str] | None = None,
) -> list[CompletenessProblem]:
    """Observations an earlier attempt represented that this one has dropped.

    `check_control_regression` for all three kinds, so a repair cannot trade a
    represented interaction or movement away either. A repair is asked to add
    what is missing; an answer that loses something the last one had is not a
    correction, and accepting it would let a bounded loop swap one omission for
    another while every individual answer looked like progress.
    """
    before = represented_observations(
        previous, evidence, navigation=previous_navigation, screen_keys=screen_keys
    )
    after = represented_observations(
        screens, evidence, navigation=navigation, screen_keys=screen_keys
    )

    problems: list[CompletenessProblem] = []
    for kind, (path, noun) in {
        "controls": ("screens[].elements", "control"),
        "interactions": ("screens[].actions", "interaction"),
        "movements": ("navigation", "movement"),
    }.items():
        for lost in sorted(before[kind] - after[kind]):
            problems.append(
                CompletenessProblem(
                    path=path,
                    kind=CompletenessKind.REGRESSED_REPRESENTATION,
                    segment_ids=(lost,) if kind != "controls" else (),
                    detail=(
                        f"the {noun} {lost} was represented by the previous attempt and "
                        "is no longer. Keep everything the earlier answer got right and "
                        "add the missing pieces beside it."
                    ),
                )
            )
    return problems


def check_completeness(
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    *,
    navigation: Sequence[NavigationEdge] = (),
    include_navigation: bool = True,
    screen_keys: Sequence[str] | None = None,
) -> CompletenessReport:
    """Never raises; always returns a report.

    `include_navigation` is False for a stage-1 draft, which has no navigation
    by construction and must not be judged on edges it cannot carry.

    `screen_keys` is the recorder's key for each screen, resolved from the
    evidence by `app.flow.screen_binding` rather than taken from a prompt's
    ordering - see `app.flow.service._aligned_keys` for what a positional list
    cost. Given it, a control must be represented on the screen it was observed
    on and an action may only cite its own screen's interactions. Callers that
    do not know the alignment omit it and get the behaviour unchanged.
    """
    problems: list[CompletenessProblem] = []
    if not evidence.is_empty:
        problems += check_interaction_coverage(screens, evidence)
        problems += check_interaction_confidence(screens, evidence)
        # Coverage says every interaction is cited *somewhere*; attribution says
        # each citation is on the screen the interaction was recorded on. A flow
        # whose two screens swapped their citations passes the first completely.
        problems += check_interaction_attribution(screens, evidence, screen_keys)
        problems += check_control_coverage(screens, evidence, screen_keys=screen_keys)
        if include_navigation:
            problems += check_navigation_coverage(screens, navigation, evidence)

    return CompletenessReport(
        ok=not problems,
        problems=problems,
        interaction_count=len(evidence.interactions),
        control_count=len(evidence.controls),
        navigation_count=len(evidence.navigations),
        triggered_navigation_count=len(evidence.triggered_navigations()),
    )


def validate_completeness(
    screens: Sequence[Screen],
    evidence: SourceEvidence,
    *,
    navigation: Sequence[NavigationEdge] = (),
    include_navigation: bool = True,
    stage: str | None = None,
    screen_keys: Sequence[str] | None = None,
) -> CompletenessReport:
    """Raise `CompletenessError` unless every recorded observation is represented.

    The shape the persistence path wants, mirroring
    `app.flow.traceability.validate_traceability`. `stage` labels the error for
    the audit log; it never changes what is accepted. `screen_keys` is passed
    through to `check_completeness`.
    """
    report = check_completeness(
        screens,
        evidence,
        navigation=navigation,
        include_navigation=include_navigation,
        screen_keys=screen_keys,
    )
    if report.ok:
        return report

    details = report.to_details()
    if stage is not None:
        details["stage"] = stage
    raise CompletenessError(
        "the reconstructed flow leaves recorded source observations unrepresented",
        details=details,
        # Every problem, not the 50 `to_details` keeps for storage: the repair
        # round can only fix what it is told about.
        problems=report.problem_lines(),
    )
