"""Which application a project's tests are aimed at, resolved in one place.

A converted case needs an absolute URL before it is a runner case at all: the
runner starts from a cold browser and the first thing it does is navigate. Up
to now the only answer to "which URL" came from the *evidence* - a URL a
walkthrough recorded, or one written in the text of a cited segment. That is
the right first answer and it stays first, because a recorded URL is the most
specific thing anyone knows about where a case runs.

But it is not the only answer, and a project whose evidence is a document has
none of it. A specification describes an application without stating where it
is deployed, so every case of a PDF-sourced suite resolved no URL, was never
built, and was reported `missing_url` - 110 of 110 for the suite this module
was written in response to. The configured base URL could not rescue them:
`apply_base_url` re-origins a case that *already* has a URL, so it runs after
the decision that there was none.

So this module names the project-level answers, in the order the data contract
trusts them:

1. **the project's saved execution configuration** - `base_url_override`, which
   an operator typed into Execution Setup and which is already validated as an
   origin when it is saved;
2. **the project's own website record** - `projects.website_id ->
   websites.base_url`, the target the project was created against.

Both are read for *one* project by its ID. Nothing here searches other
projects, other runs, other suites or the environment for a URL that would
otherwise be missing.

**What is deliberately not a source.** `Settings.execution_base_url` is where
the Phase 2 *runner service* listens - the thing this backend POSTs cases to.
It is not the application under test, and using it as a target would aim every
case at our own API. `tests/test_execution_target.py` asserts that it is never
returned here.

A stored URL that is not an http(s) URL with a host is **rejected and
reported**, not repaired: a case aimed at `file:///etc/passwd` or at a bare
hostname is not a case anyone asked for. A rejection is carried back beside the
resolution so readiness can show it, because "the URL you saved is unusable" is
a different and more actionable answer than "no URL".

Read-only. No provider, no browser, no HTTP.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from sqlalchemy.orm import Session

from app.execution.configuration import ALLOWED_SCHEMES, load_settings
from app.models.project import Project
from app.testgen.phase2 import FallbackTarget

__all__ = [
    "RejectedTarget",
    "ResolvedTarget",
    "TargetResolution",
    "TargetSource",
    "resolve_target",
]


class TargetSource(StrEnum):
    """Where a resolved target URL came from. Reported, never inferred."""

    #: `execution_configs.base_url_override` for this project.
    EXECUTION_CONFIG = "execution_config"
    #: `websites.base_url`, through this project's `website_id`.
    PROJECT_WEBSITE = "project_website"


#: How each source reads in a diagnostic, so a reader of a readiness payload or
#: a conversion problem is told where the URL came from in the vocabulary of
#: the screen that sets it.
_SOURCE_DETAIL: dict[TargetSource, str] = {
    TargetSource.EXECUTION_CONFIG: "the base URL saved for this project in Execution Setup",
    TargetSource.PROJECT_WEBSITE: "the website URL this project was created against",
}


@dataclass(frozen=True)
class ResolvedTarget:
    """The project-level URL a case may start on, and where it came from."""

    url: str
    source: TargetSource

    @property
    def detail(self) -> str:
        return _SOURCE_DETAIL[self.source]

    @property
    def fallback(self) -> FallbackTarget:
        """This target in the form the conversion accepts.

        The conversion takes a value rather than a session, so it stays pure:
        the lookup happens here and the policy stays there.
        """
        return FallbackTarget(url=self.url, detail=self.detail)

    def to_dict(self) -> dict[str, Any]:
        return {"url": self.url, "source": self.source.value, "detail": self.detail}


@dataclass(frozen=True)
class RejectedTarget:
    """A stored URL that cannot be a target, and why not."""

    source: TargetSource
    value: str
    reason: str

    @property
    def detail(self) -> str:
        return _SOURCE_DETAIL[self.source]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source.value,
            "value": self.value,
            "reason": self.reason,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class TargetResolution:
    """What this project's target is, and what was refused on the way there.

    Both halves matter. A project with a usable configuration and a malformed
    website record resolves fine and still has something a human should fix;
    a project with only a malformed value resolves nothing, and the reason it
    resolved nothing is the rejection rather than an absence.
    """

    target: ResolvedTarget | None = None
    rejected: tuple[RejectedTarget, ...] = ()

    @property
    def fallback(self) -> FallbackTarget | None:
        """What to pass to `convert_suite`. `None` when nothing resolved."""
        return self.target.fallback if self.target is not None else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target.to_dict() if self.target is not None else None,
            "rejected": [entry.to_dict() for entry in self.rejected],
        }


def resolve_target(session: Session, *, project_id: uuid.UUID) -> TargetResolution:
    """This project's target URL, from the strongest source that has one.

    The target is the first source in contract order that yields a usable URL.
    Every source is still *examined*, because a stored value that cannot be a
    target is worth reporting even when a stronger source saves the run - the
    project field is still wrong, and the screen that could fix it is the one
    reading this. A project with no usable source resolves `None`, which is an
    answer - "configure one" - and never a guess.
    """
    target: ResolvedTarget | None = None
    rejected: list[RejectedTarget] = []
    for source, stored in _candidates(session, project_id=project_id):
        if stored is None or not stored.strip():
            continue
        url, reason = _validated(stored)
        if url is None:
            rejected.append(
                RejectedTarget(source=source, value=stored.strip(), reason=reason or "")
            )
        elif target is None:
            target = ResolvedTarget(url=url, source=source)
    return TargetResolution(target=target, rejected=tuple(rejected))


def _candidates(
    session: Session, *, project_id: uuid.UUID
) -> list[tuple[TargetSource, str | None]]:
    """Every stored value that may be this project's target, strongest first.

    Scoped to the one project both times: the saved row is keyed by its ID, and
    the website is reached through that project's own `website_id`. A project
    that does not exist contributes nothing rather than raising, because the
    callers already answer "no such project" with their own 404.
    """
    saved = load_settings(session, project_id=project_id)
    project = session.get(Project, project_id)
    website = project.website if project is not None else None
    return [
        (TargetSource.EXECUTION_CONFIG, saved.base_url_override if saved else None),
        (TargetSource.PROJECT_WEBSITE, website.base_url if website is not None else None),
    ]


def _validated(value: str) -> tuple[str | None, str | None]:
    """`(url, None)` for a usable target, `(None, reason)` for anything else.

    Normalises the scheme and host to lower case and keeps the path, query and
    fragment: unlike `base_url_override`, a website record may legitimately
    carry a path, and that path is part of where the application lives.
    """
    text = value.strip()
    try:
        parts = urlsplit(text)
    except ValueError:  # pragma: no cover - defensive; urlsplit is lenient
        return None, "it cannot be parsed as a URL"

    scheme = parts.scheme.lower()
    if not scheme:
        return None, (
            "it names no scheme, so it is a bare host rather than a URL; write it "
            "in full, e.g. https://staging.example.com"
        )
    if scheme not in ALLOWED_SCHEMES:
        return None, (
            f"{scheme!r} is not a scheme a case may be executed against; only http and https are"
        )
    if not parts.netloc:
        return None, "it names no host"
    return (
        urlunsplit((scheme, parts.netloc.lower(), parts.path, parts.query, parts.fragment)),
        None,
    )
