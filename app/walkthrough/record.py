"""`python -m app.walkthrough.record` — record a live browser walkthrough.

    python -m playwright install chromium      # one-off, installs the browser
    python -m app.walkthrough.record \
        --url https://example.com/login \
        --out login.walkthrough.json

A headed Chromium opens at `--url`. Walk through the application as a user
would; every click, field entry, submission and page transition is observed.
Press Enter in the terminal to stop, and the capture is written to `--out`.

Upload that file to `POST /demo/ingest/file` to turn it into `SourceSegment`s.

Argument parsing and the exit codes are kept separate from the browser so they
can be tested without Playwright installed.
"""

import argparse
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlsplit

from app.core.errors import AppError
from app.ingestion.walkthrough import WALKTHROUGH_SUFFIX
from app.walkthrough.recorder import DEFAULT_PUMP_MS

#: Only these can be walked through, and a typo'd scheme should fail before a
#: browser is launched rather than after.
ALLOWED_SCHEMES = ("http", "https")

#: A longer final pump than the loop's, so a click made just before Enter
#: still has time to arrive.
FINAL_PUMP_MS = 500

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_FAILED = 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.walkthrough.record",
        description=(
            "Record a live browser walkthrough of an application as a capture "
            "file, for ingestion as SourceSegments."
        ),
        epilog=(
            "Requires a browser: python -m playwright install chromium. "
            "No test execution happens here - this only observes."
        ),
    )
    parser.add_argument(
        "--url",
        required=True,
        help="Where to start the walkthrough, e.g. https://example.com/login",
    )
    parser.add_argument(
        "--out",
        required=True,
        help=f"Where to write the capture. Use the {WALKTHROUGH_SUFFIX} suffix.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without a visible window. Only useful for smoke-testing the recorder.",
    )
    return parser


def validate_url(url: str) -> str:
    """The URL to open, or `ValueError` explaining why it cannot be used."""
    candidate = url.strip()
    if not candidate:
        raise ValueError("--url must not be empty")
    parts = urlsplit(candidate)
    if parts.scheme not in ALLOWED_SCHEMES:
        raise ValueError(
            f"--url must start with {' or '.join(s + '://' for s in ALLOWED_SCHEMES)}, got {url!r}"
        )
    if not parts.netloc:
        raise ValueError(f"--url has no host: {url!r}")
    return candidate


def validate_out(out: str) -> Path:
    """The output path, or `ValueError`.

    The suffix is a convention rather than a rule — the adapter also recognises
    a capture by content — so a different name is a warning, not a failure.
    """
    candidate = out.strip()
    if not candidate:
        raise ValueError("--out must not be empty")
    path = Path(candidate)
    if path.is_dir():
        raise ValueError(f"--out is a directory: {out!r}")
    return path


def stop_on_enter() -> threading.Event:
    """An event that becomes set when the operator presses Enter.

    Waiting happens on a daemon thread so the main thread is free to keep
    pumping Playwright. Blocking on `input()` in the main thread is what broke
    recording before: the sync API only delivers exposed-binding calls and
    navigation events while the caller is inside a Playwright call, so a
    blocking read starved the dispatcher and every observation was lost.
    """
    stop = threading.Event()

    def waiter() -> None:
        try:
            input()
        except (EOFError, OSError):
            # No terminal attached; stop immediately rather than hang.
            pass
        finally:
            stop.set()

    threading.Thread(target=waiter, name="walkthrough-stop", daemon=True).start()
    return stop


def main(
    argv: Sequence[str] | None = None,
    *,
    stop: threading.Event | None = None,
) -> int:
    """Run the recorder. Returns the process exit code.

    `stop` is the signal to finish recording; it is injected so the loop can be
    tested without a terminal.
    """
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        url = validate_url(args.url)
        out = validate_out(args.out)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if out.name and not out.name.endswith(WALKTHROUGH_SUFFIX):
        print(
            f"note: {out.name} does not end with {WALKTHROUGH_SUFFIX}; "
            "the upload will still recognise it by content.",
            file=sys.stderr,
        )

    # Imported here so `--help` and argument errors need no Playwright.
    from app.walkthrough.recorder import Recorder, RecorderError

    recorder = Recorder(start_url=url, headless=args.headless)

    try:
        recorder.start()
        print(f"Recording {url}. Walk through the application, then press Enter to stop.")
        # Started only once the browser is up, so Enter cannot end a recording
        # that never began.
        finished = stop if stop is not None else stop_on_enter()

        while not finished.is_set():
            # Poll first so a navigation is recorded before the actions that
            # follow it, then pump to let the page deliver what it has queued.
            recorder.poll()
            recorder.pump(DEFAULT_PUMP_MS)

        # A last pump to collect anything reported just before Enter, then a
        # last poll to notice a transition it caused.
        recorder.pump(FINAL_PUMP_MS)
        recorder.poll()
        written = recorder.write(out, metadata={"start_url": url})
    except RecorderError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return EXIT_FAILED
    except AppError as exc:
        print(f"error: {exc.message}", file=sys.stderr)
        return EXIT_FAILED
    except KeyboardInterrupt:
        print("\ninterrupted before the capture was written", file=sys.stderr)
        return EXIT_FAILED
    finally:
        recorder.close()

    counts = _counts(recorder)
    print(
        f"Wrote {written} — {counts['screen']} screens, {counts['action']} actions, "
        f"{counts['navigation']} navigations."
    )
    print(f"Upload it to POST /demo/ingest/file to create SourceSegments from {written.name}.")
    return EXIT_OK


def _counts(recorder: object) -> dict[str, int]:
    counts = {"screen": 0, "action": 0, "navigation": 0}
    for observation in getattr(recorder, "observations", []):
        kind = getattr(observation, "kind", None)
        if kind in counts:
            counts[kind] += 1
    return counts


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(main())
