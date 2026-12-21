"""Walkthrough capture adapter.

Turns a `*.walkthrough.json` capture — written by the browser recorder, which
lives outside ingestion — into the same `TextBlock`s every other adapter
produces. No Playwright, no browser, no network: this reads a saved file, so
the whole path from capture to `SourceSegment` is testable without one.

**One atomic block per observation.** An observation is one claim — a screen,
an action, or a navigation — so segmentation must keep it whole rather than
splitting it into sentences. That is the same treatment headings, fenced code,
DOCX table rows and Markdown list items already get, and it is what lets a
`source_ref` point at "the user clicks Log in" rather than half of it.

**`source_type` is `html`,** with `input_format: "walkthrough"` in metadata.
The enum is a native PostgreSQL type, so a new value would mean a migration;
`html` already exists, no other adapter produces it, and a walkthrough is
observation of rendered HTML. This follows the decision already recorded for
JSON in `docs/ARCHITECTURE.md` -> Ingestion: name an existing source type and
record the real format in metadata.

Ordering, text and metadata are all deterministic functions of the capture —
see `app.ingestion.walkthrough`, which also documents why a capture cannot
carry a password, token or cookie.
"""

import json

from pydantic import ValidationError

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.normalize import decode_text
from app.ingestion.walkthrough import (
    WALKTHROUGH_SUFFIX,
    WalkthroughCapture,
    observation_metadata,
    render_observation,
)
from app.schemas.enums import SourceType

#: How much of the content `can_handle` sniffs when the filename is ordinary.
_SNIFF_BYTES = 2048
#: Both must appear for a JSON document to be a capture rather than any other
#: envelope, so a plain `.json` export still routes to the JSON adapter.
_MARKERS = ('"capture_version"', '"observations"')


class WalkthroughAdapter:
    """One block per recorded browser observation."""

    name = "walkthrough"
    source_type = SourceType.HTML

    def can_handle(self, raw: RawInput) -> bool:
        """Filename convention first, then a cheap content sniff.

        Registered ahead of the JSON adapter, which would otherwise claim
        every `.json` file. The sniff is deliberately narrow — both markers,
        in the head of the document — so an ordinary JSON export is left
        alone.
        """
        if raw.name.lower().endswith(WALKTHROUGH_SUFFIX):
            return True
        head = self._head(raw)
        return head is not None and all(marker in head for marker in _MARKERS)

    @staticmethod
    def _head(raw: RawInput) -> str | None:
        """The first bytes as text, or None when that is not possible.

        Never raises: `can_handle` is a question, not an assertion, and a
        binary file reaching here must simply answer "no".
        """
        content = raw.content
        if isinstance(content, str):
            return content[:_SNIFF_BYTES]
        try:
            return content[:_SNIFF_BYTES].decode("utf-8", errors="ignore")
        except (AttributeError, UnicodeError):  # pragma: no cover - defensive
            return None

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        text, encoding = decode_text(raw.content)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AdapterError(
                "walkthrough capture is not valid JSON",
                details={"filename": raw.name, "line": exc.lineno, "column": exc.colno},
            ) from exc

        try:
            capture = WalkthroughCapture.model_validate(payload)
        except ValidationError as exc:
            raise AdapterError(
                "walkthrough capture does not match the expected shape",
                details={
                    "filename": raw.name,
                    "adapter": self.name,
                    # Locations and reasons only — never the offending value,
                    # which could be whatever a recorder wrongly captured.
                    "problems": [
                        {
                            "path": ".".join(str(part) for part in error["loc"]),
                            "type": error["type"],
                        }
                        for error in exc.errors()[:20]
                    ],
                },
            ) from exc

        blocks = [
            TextBlock(
                text=render_observation(observation),
                # One observation is one claim: never split, never merged.
                atomic=True,
                metadata=observation_metadata(observation),
            )
            for observation in capture.observations
        ]

        counts = capture.counts()
        return NormalizedDocument(
            source_type=self.source_type,
            filename=raw.name,
            blocks=blocks,
            metadata={
                "adapter": self.name,
                "input_format": "walkthrough",
                "encoding": encoding,
                "capture_version": capture.capture_version,
                "start_url": capture.start_url,
                "observation_count": len(capture.observations),
                "screen_count": counts["screen"],
                "action_count": counts["action"],
                "navigation_count": counts["navigation"],
                **capture.metadata,
                **raw.metadata,
            },
        )
