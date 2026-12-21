"""JSON adapter for structured source data.

Accepts an envelope whose records are already separated — exported segments,
a structured transcript, a list of requirements::

    {"source_type": "transcript",
     "metadata": {"meeting": "kickoff"},
     "segments": [
        {"text": "...", "start_time": 12.5, "speaker": "Alice"},
        {"text": "...", "page": 2}
     ]}

`segments`, `blocks` and `items` are all accepted as the record key, as is a
bare list of records, and a record may be a plain string.

Note: `source_type` has no `json` value, because JSON is a container rather
than a kind of source material. The envelope (or each record) therefore names
an existing source type, defaulting to `text`, and `input_format: "json"` is
recorded in metadata.
"""

import json
from typing import Any

from app.core.errors import AdapterError
from app.ingestion.base import NormalizedDocument, RawInput, TextBlock
from app.ingestion.normalize import collapse_lines, decode_text, normalize_text
from app.schemas.enums import SourceType

RECORD_KEYS = ("segments", "blocks", "items")
#: Record keys handled explicitly; anything else is preserved as metadata.
_KNOWN_FIELDS = frozenset(
    {"text", "content", "page", "start_time", "end_time", "source_type", "metadata", "atomic"}
)


class JSONAdapter:
    name = "json"
    source_type = SourceType.TEXT

    def can_handle(self, raw: RawInput) -> bool:
        return raw.suffix == ".json" or raw.media_type == "application/json"

    def normalize(self, raw: RawInput) -> NormalizedDocument:
        text, encoding = decode_text(raw.content)
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise AdapterError(
                "input is not valid JSON",
                details={"filename": raw.name, "line": exc.lineno, "column": exc.colno},
            ) from exc

        records, envelope = self._records(payload, filename=raw.name)
        document_type = self._source_type(
            envelope.get("source_type"), filename=raw.name, where="envelope"
        )

        blocks: list[TextBlock] = []
        for index, record in enumerate(records):
            block = self._block(record, index=index, filename=raw.name)
            if block is not None:
                blocks.append(block)

        if not blocks:
            raise AdapterError(
                "the JSON input contains no usable text",
                details={"filename": raw.name, "record_count": len(records)},
            )

        envelope_metadata = envelope.get("metadata") or {}
        if not isinstance(envelope_metadata, dict):
            raise AdapterError(
                "envelope 'metadata' must be an object",
                details={"filename": raw.name, "got": type(envelope_metadata).__name__},
            )

        return NormalizedDocument(
            # Precedence, most specific first: a record says what it is, the
            # envelope says what the file is, and the caller's `declared_type`
            # says what they are uploading. The caller's declaration used to be
            # dropped entirely — a `.json` file of conversation turns marked
            # `transcript` at the upload came out as `text`, because only the
            # envelope was read. Every other adapter honours the declaration,
            # and `app.flow.service` routes a conversation on exactly this
            # value, so dropping it silently changed which pipeline the
            # material reached.
            #
            # Last, not first: the envelope travels with the data and a record
            # is more specific still, so neither is overridden by a caller who
            # described the upload in more general terms.
            source_type=document_type or raw.declared_type or self.source_type,
            filename=raw.name,
            blocks=blocks,
            metadata={
                "adapter": self.name,
                "input_format": "json",
                "encoding": encoding,
                "record_count": len(records),
                **envelope_metadata,
                **raw.metadata,
            },
        )

    def _records(self, payload: Any, *, filename: str) -> tuple[list[Any], dict[str, Any]]:
        if isinstance(payload, list):
            return payload, {}
        if isinstance(payload, dict):
            for key in RECORD_KEYS:
                if key in payload:
                    records = payload[key]
                    if not isinstance(records, list):
                        raise AdapterError(
                            f"'{key}' must be a list of records",
                            details={"filename": filename, "got": type(records).__name__},
                        )
                    return records, payload
            raise AdapterError(
                "JSON object must contain one of: " + ", ".join(RECORD_KEYS),
                details={"filename": filename, "keys": sorted(payload)[:10]},
            )
        raise AdapterError(
            "JSON input must be an object or a list",
            details={"filename": filename, "got": type(payload).__name__},
        )

    def _block(self, record: Any, *, index: int, filename: str) -> TextBlock | None:
        if isinstance(record, str):
            text = normalize_text(record)
            return (
                TextBlock(text=collapse_lines(text), metadata={"record_index": index})
                if text
                else None
            )
        if not isinstance(record, dict):
            raise AdapterError(
                "each JSON record must be an object or a string",
                details={"filename": filename, "record_index": index, "got": type(record).__name__},
            )

        value = record.get("text", record.get("content"))
        if value is None:
            raise AdapterError(
                "JSON record has no 'text'",
                details={"filename": filename, "record_index": index},
            )
        if not isinstance(value, str):
            raise AdapterError(
                "JSON record 'text' must be a string",
                details={"filename": filename, "record_index": index, "got": type(value).__name__},
            )

        text = normalize_text(value)
        if not text:
            return None

        record_metadata = record.get("metadata") or {}
        if not isinstance(record_metadata, dict):
            raise AdapterError(
                "record 'metadata' must be an object",
                details={"filename": filename, "record_index": index},
            )
        extras = {k: v for k, v in record.items() if k not in _KNOWN_FIELDS}

        return TextBlock(
            text=collapse_lines(text),
            page=self._int(record.get("page"), field="page", index=index, filename=filename),
            start_time=self._float(
                record.get("start_time"), field="start_time", index=index, filename=filename
            ),
            end_time=self._float(
                record.get("end_time"), field="end_time", index=index, filename=filename
            ),
            source_type=self._source_type(
                record.get("source_type"), filename=filename, where=f"record {index}"
            ),
            atomic=bool(record.get("atomic", False)),
            metadata={"record_index": index, **extras, **record_metadata},
        )

    @staticmethod
    def _source_type(value: Any, *, filename: str, where: str) -> SourceType | None:
        if value is None:
            return None
        try:
            return SourceType(value)
        except ValueError as exc:
            raise AdapterError(
                f"unknown source_type in {where}",
                details={
                    "filename": filename,
                    "value": value,
                    "allowed": [t.value for t in SourceType],
                },
            ) from exc

    @staticmethod
    def _int(value: Any, *, field: str, index: int, filename: str) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise AdapterError(
                f"'{field}' must be an integer",
                details={"filename": filename, "record_index": index, "got": type(value).__name__},
            )
        return value

    @staticmethod
    def _float(value: Any, *, field: str, index: int, filename: str) -> float | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AdapterError(
                f"'{field}' must be a number",
                details={"filename": filename, "record_index": index, "got": type(value).__name__},
            )
        return float(value)
