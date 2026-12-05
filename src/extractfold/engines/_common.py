"""Shared helpers for extraction engine adapters."""

from __future__ import annotations

import inspect
import re
import time
from collections.abc import Callable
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

# Default parsers for binary inputs: local only, fixed per format. A remote parser
# (Mistral OCR, LlamaParse, cloud Document AI...) is never picked implicitly, because
# it would receive the original file. Opt in by naming it: DocfoldLLMEngine(docfold_engine=...).
def _pymupdf() -> Any:
    from docfold.engines.pymupdf_engine import PyMuPDFEngine

    return PyMuPDFEngine()


def _markitdown() -> Any:
    from docfold.engines.markitdown_engine import MarkItDownEngine

    return MarkItDownEngine()


def _tesseract() -> Any:
    from docfold.engines.tesseract_engine import TesseractEngine

    return TesseractEngine()


# extension -> (parser factory, parser name, docfold extra)
_LOCAL_PARSERS: dict[str, tuple[Callable[[], Any], str, str]] = {
    "pdf": (_pymupdf, "PyMuPDFEngine", "pymupdf"),
    "docx": (_markitdown, "MarkItDownEngine", "markitdown"),
    **{
        ext: (_tesseract, "TesseractEngine", "tesseract")
        for ext in ("png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp")
    },
}


def _ext(path: Path) -> str:
    return path.suffix.lower().lstrip(".")


def read_document_text(file_path: str) -> str:
    """Read a text document. Binary formats (PDF, images, DOCX) raise ValueError:
    decoding their bytes as text silently corrupts them (GitHub #46)."""
    path = Path(file_path)
    if _ext(path) not in _TEXT_EXTENSIONS:
        raise ValueError(
            f"{path.name} is not a text file. Use extract() for PDF, image or DOCX "
            "(parsed locally with docfold), or parse it yourself and call extract_text()."
        )
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_bytes().decode("utf-8", errors="ignore")


async def read_document(file_path: str) -> str:
    """Text for a document: text files are read as is; PDF, images and DOCX are parsed
    on this machine by a fixed local docfold parser, so the file never leaves it."""
    if _ext(Path(file_path)) in _TEXT_EXTENSIONS:
        return read_document_text(file_path)
    return await docfold_text(file_path)


async def docfold_text(file_path: str, engine_hint: str | None = None) -> str:
    """Parse a document to Markdown with docfold.

    Without *engine_hint* only the fixed local parser for the format is used. Naming an
    engine is the explicit opt-in for any installed docfold engine, remote ones included.
    """
    path = Path(file_path)
    try:
        from docfold.engines.base import OutputFormat
    except ImportError as exc:
        raise ImportError(
            f"{path.name} needs docfold to be parsed locally: "
            'pip install "extractfold[docfold_llm]"'
        ) from exc
    if engine_hint:
        from docfold.cli import _build_router  # every installed engine, remote included

        result = await _build_router().process(
            file_path, output_format=OutputFormat.MARKDOWN, engine_hint=engine_hint
        )
        return str(result.content)

    ext = _ext(path)
    if ext not in _LOCAL_PARSERS:
        supported = ", ".join(sorted(_LOCAL_PARSERS))
        raise ValueError(
            f"No local parser for .{ext} files (local: {supported}). Parse it yourself and "
            "call extract_text(), or name a docfold engine explicitly."
        )
    factory, cls, extra = _LOCAL_PARSERS[ext]
    hint = f'pip install "docfold[{extra}]"'
    try:
        engine = factory()
    except ImportError as exc:
        raise ImportError(f"{path.name} needs the local parser {cls}: {hint}") from exc
    if not engine.is_available():
        raise ImportError(f"{path.name} needs the local parser {cls}: {hint}")
    result = await engine.process(file_path, output_format=OutputFormat.MARKDOWN)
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
