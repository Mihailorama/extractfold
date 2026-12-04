"""Shared helpers for extraction engine adapters."""

from __future__ import annotations

import inspect
import re
import time
from pathlib import Path
from typing import Any

from extractfold.engines.base import ExtractionResult, JsonSchema, validate_data
from extractfold.parsing import normalize_data_payload
from extractfold.parsing import parse_json_object as _parse_json_object


async def maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


_TEXT_EXTENSIONS = {"", "txt", "md", "markdown", "html", "htm", "json", "csv", "xml"}
_DOCFOLD_HINT = 'pip install "extractfold[docfold_llm]" "docfold[pymupdf]"'


def _is_text_file(path: Path) -> bool:
    return path.suffix.lower().lstrip(".") in _TEXT_EXTENSIONS


def read_document_text(file_path: str) -> str:
    """Read a text document. Binary formats (PDF, images, DOCX) raise ValueError:
    decoding their bytes as text silently corrupts them (GitHub #46)."""
    path = Path(file_path)
    if not _is_text_file(path):
        raise ValueError(
            f"{path.name} is not a text file. Parse it to text first, e.g. with "
            f"DocfoldLLMEngine or docfold, then call extract_text(). ({_DOCFOLD_HINT})"
        )
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_bytes().decode("utf-8", errors="ignore")


async def read_document(file_path: str) -> str:
    """Text for a document: text files are read as is, binary formats (PDF, images,
    DOCX) are parsed locally with docfold, so the file itself never leaves the machine."""
    path = Path(file_path)
    if _is_text_file(path):
        return read_document_text(file_path)
    return await docfold_text(file_path)


async def docfold_text(file_path: str, engine_hint: str | None = None) -> str:
    """Parse a document to Markdown locally with every docfold engine installed."""
    try:
        from docfold.cli import _build_router  # registers the installed engines
        from docfold.engines.base import OutputFormat
    except ImportError as exc:
        raise ImportError(
            f"{Path(file_path).name} needs docfold to be parsed locally: {_DOCFOLD_HINT}"
        ) from exc
    result = await _build_router().process(
        file_path, output_format=OutputFormat.MARKDOWN, engine_hint=engine_hint
    )
    return str(result.content)


def elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def extract_data_payload(payload: Any) -> dict[str, Any]:
    if isinstance(payload, ExtractionResult):
        return payload.data
    if hasattr(payload, "model_dump"):
        dumped = payload.model_dump()
        if isinstance(dumped, dict):
            payload = dumped
    return normalize_data_payload(payload)


def parse_json_object(text: str) -> dict[str, Any]:
    """Backward-compatible object parser for engine adapters."""
    return _parse_json_object(text)


def coerce_data_to_schema(data: dict[str, Any], schema: JsonSchema) -> dict[str, Any]:
    properties = schema.get("properties", {})
    if not isinstance(properties, dict):
        return data
    coerced = dict(data)
    for key, field_schema in properties.items():
        if key not in coerced or not isinstance(field_schema, dict):
            continue
        expected = field_schema.get("type")
        if expected in {"number", "integer"} and isinstance(coerced[key], str):
            coerced[key] = _coerce_number(coerced[key], integer=expected == "integer")
        elif expected == "boolean" and isinstance(coerced[key], str):
            lowered = coerced[key].strip().lower()
            if lowered in {"true", "yes", "1"}:
                coerced[key] = True
            elif lowered in {"false", "no", "0"}:
                coerced[key] = False
    return coerced


def _coerce_number(value: str, *, integer: bool) -> float | int | str:
    cleaned = re.sub(r"[^0-9.\-]", "", value)
    if cleaned in {"", "-", "."}:
        return value
    try:
        number = float(cleaned)
    except ValueError:
        return value
    return int(number) if integer else number


def confidence_from_fields(payload: Any) -> dict[str, float]:
    if not isinstance(payload, dict):
        return {}
    if isinstance(payload.get("field_confidence"), dict):
        return {
            str(key): float(value)
            for key, value in payload["field_confidence"].items()
            if isinstance(value, (int, float))
        }
    fields = payload.get("fields")
    if isinstance(fields, dict):
        out: dict[str, float] = {}
        for name, item in fields.items():
            if isinstance(item, dict) and isinstance(item.get("confidence"), (int, float)):
                out[str(name)] = float(item["confidence"])
        return out
    return {}


def provenance_from_fields(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    if isinstance(payload.get("provenance"), dict):
        return payload["provenance"]
    fields = payload.get("fields")
    if isinstance(fields, dict):
        out: dict[str, Any] = {}
        for name, item in fields.items():
            if isinstance(item, dict):
                out[str(name)] = {
                    key: value
                    for key, value in item.items()
                    if key not in {"value", "confidence"}
                }
        return {key: value for key, value in out.items() if value}
    return {}


def build_result(
    *,
    data: dict[str, Any],
    engine_name: str,
    schema: JsonSchema,
    start: float,
    raw: Any,
    field_confidence: dict[str, float] | None = None,
    provenance: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    pages: int | None = None,
) -> ExtractionResult:
    data = coerce_data_to_schema(data, schema)
    validation = validate_data(data, schema)
    return ExtractionResult(
        data=data,
        engine_name=engine_name,
        schema=schema,
        field_confidence=field_confidence or {},
        provenance=provenance or {},
        valid=validation.valid,
        raw=raw,
        metadata=metadata or {},
        pages=pages,
        processing_time_ms=elapsed_ms(start),
    )
