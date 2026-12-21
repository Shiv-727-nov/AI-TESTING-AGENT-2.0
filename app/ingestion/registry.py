"""Adapter registry and selection.

Selection is first-match against an ordered list, so the most specific
adapters come first and the pasted-text adapter is the final fallback.
"""

from collections.abc import Iterable, Sequence

from app.core.errors import AdapterError
from app.ingestion.base import InputAdapter, NormalizedDocument, RawInput


class AdapterRegistry:
    """Ordered collection of adapters."""

    def __init__(self, adapters: Iterable[InputAdapter] = ()) -> None:
        self._adapters: list[InputAdapter] = list(adapters)

    @property
    def adapters(self) -> Sequence[InputAdapter]:
        return tuple(self._adapters)

    def register(self, adapter: InputAdapter, *, first: bool = False) -> None:
        """Add an adapter, optionally ahead of the existing ones."""
        if first:
            self._adapters.insert(0, adapter)
        else:
            self._adapters.append(adapter)

    def select(self, raw: RawInput) -> InputAdapter:
        """Return the first adapter that can handle `raw`.

        Raises `AdapterError` when nothing matches.
        """
        for adapter in self._adapters:
            if adapter.can_handle(raw):
                return adapter
        raise AdapterError(
            "no input adapter can handle this input",
            details={
                "filename": raw.name,
                "suffix": raw.suffix,
                "media_type": raw.media_type,
                "declared_type": raw.declared_type.value if raw.declared_type else None,
                "known_adapters": [a.name for a in self._adapters],
            },
        )

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        """Select an adapter and run it."""
        return self.select(raw).normalize(raw)


def default_registry() -> AdapterRegistry:
    """The adapters supported in M2, most specific first."""
    # Imported here so `app.ingestion.registry` stays importable in isolation.
    from app.ingestion.adapters import (
        CSVAdapter,
        DocxAdapter,
        HTMLAdapter,
        JSONAdapter,
        MarkdownAdapter,
        PasteAdapter,
        PDFAdapter,
        TranscriptAdapter,
        TxtAdapter,
        WalkthroughAdapter,
        XLSXAdapter,
    )

    return AdapterRegistry(
        [
            PDFAdapter(),
            DocxAdapter(),
            XLSXAdapter(),
            # Before the JSON adapter: a capture is a `.json` file too, and
            # the more specific match must win.
            WalkthroughAdapter(),
            JSONAdapter(),
            # Before the text adapters, and in this order. All three read text,
            # so the one with the narrowest signal has to be asked first: a
            # `.csv` and a `.html` would both be taken by `TxtAdapter`'s
            # media-type match and by `PasteAdapter` unconditionally.
            CSVAdapter(),
            HTMLAdapter(),
            MarkdownAdapter(),
            TranscriptAdapter(),
            TxtAdapter(),
            PasteAdapter(),  # fallback for text with no stronger signal
        ]
    )
