"""Live browser walkthrough recording.

The only place Playwright is used. Importing this package pulls in no browser
automation — `Recorder` is exported lazily, and Playwright itself is imported
inside the recorder's `start`.

    python -m playwright install chromium        # one-off
    python -m app.walkthrough.record --url https://example.com/login \
        --out login.walkthrough.json

The recorder writes a capture file; `app.ingestion.adapters.walkthrough` turns
that file into `SourceSegment`s. Nothing here touches the database, and nothing
in ingestion imports Playwright — the capture file is the seam, which is why
every test downstream of recording runs without a browser.

Test *execution* against approved cases is a separate, future capability. This
package only observes a human walking through an application.
"""

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.walkthrough.recorder import Recorder, RecorderError

_LAZY = frozenset({"Recorder", "RecorderError"})

__all__ = ["Recorder", "RecorderError"]


def __getattr__(name: str) -> Any:
    """Load the recorder on first use (PEP 562), keeping Playwright optional."""
    if name in _LAZY:
        from app.walkthrough import recorder

        return getattr(recorder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
