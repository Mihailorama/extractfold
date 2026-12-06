"""Several tables from one reading of a document."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import Any

from extractfold.chunking import TextChunk, chunk_document, chunk_text
from extractfold.engines.base import ExtractionEngine, ExtractionResult, JsonSchema
from extractfold.text import _halve, _load_or_convert_row_schema, extract_text


def tables_schema(tables: Mapping[str, Any]) -> JsonSchema:
    """``{"<table>": [rows]}`` schema from ``{table: row schema or template}``."""
    if not tables:
        raise ValueError("extract_tables needs at least one table")
    properties = {
        str(name): {"type": "array", "items": _load_or_convert_row_schema(schema).schema}
        for name, schema in tables.items()
    }
    return {"type": "object", "required": list(properties), "properties": properties}


async def extract_tables(
    text: str,
    tables: Mapping[str, Any],
    *,
    engine: ExtractionEngine,
    chunks: Sequence[TextChunk] | None = None,
    max_chars: int | None = None,
    input_format: str | None = None,
    concurrency: int = 1,
    split_truncated: int = 2,
    **kwargs: Any,
) -> ExtractionResult:
    """Rows of several *tables* (``{name: row schema or template}``) from *text*, every
    table from the same model answer: one call per chunk returns ``{"<table>": [rows]}``.

    Reading the document once gives every table the same values for the fields they
    share (document number, dates, parties) and costs one call instead of one per table.

    ``data`` is ``{"tables": {name: [rows]}}``; a table the answer leaves out is empty.
    Chunks come from *chunks*, else *max_chars* (by *input_format* when given), else the
    whole text is one chunk. A chunk whose answer is cut at the token limit is halved at a
    line break and read again, up to *split_truncated* levels; a chunk still cut, or whose
    call failed, makes the result not ``valid`` and is listed in
    ``metadata["chunking"]["failed_chunk_indexes"]`` / ``["truncated_chunk_indexes"]``; each
    failure's engine error (``stage``, ``model``, ``message``) is in ``["errors"]``.
    Other keyword arguments reach the engine (e.g. ``context=``).
    """
    start = time.perf_counter()
    schema = tables_schema(tables)
    names = list(schema["properties"])
    if chunks is None:
        if max_chars is None:
            chunks = [TextChunk(text=text, index=0, start=0, end=len(text), strategy="whole")]
        elif input_format is not None:
            chunks = chunk_document(text, input_format=input_format, max_chars=max_chars)
        else:
            chunks = chunk_text(text, max_chars=max_chars)
    planned = list(chunks)
    limit = asyncio.Semaphore(max(concurrency, 1))

    async def read(chunk: TextChunk, depth: int) -> list[tuple[TextChunk, ExtractionResult]]:
        async with limit:
            result = await extract_text(chunk.text, schema, engine=engine,
                                        chunk=chunk.to_dict(), **kwargs)
        if depth > 0 and result.metadata.get("truncated") and not result.metadata.get("error"):
            halves = _halve(chunk)
            if halves:
                # ponytail: a one-row-per-document table can get a partial row from each half;
                # callers merge by key.
                parts = await asyncio.gather(*(read(h, depth - 1) for h in halves))
                return [piece for part in parts for piece in part]
        return [(chunk, result)]

    outcomes = await asyncio.gather(*(read(c, split_truncated) for c in planned),
                                    return_exceptions=True)
    out: dict[str, list[Any]] = {name: [] for name in names}
    failed: list[int] = []
    truncated: list[int] = []
    raw: list[Any] = []
    errors: list[dict[str, Any]] = []
    pieces = 0
    for chunk, outcome in zip(planned, outcomes):
        if isinstance(outcome, BaseException):
            failed.append(chunk.index)
            errors.append({"index": chunk.index, "message": str(outcome)[:300]})
            raw.append(None)
            continue
        for _piece, result in outcome:
            pieces += 1
            raw.append(result.raw)
            error = result.metadata.get("error")
            if isinstance(error, dict) or not isinstance(result.data, dict):
                failed.append(chunk.index)
                errors.append({"index": chunk.index, **(error if isinstance(error, dict) else
                                                        {"message": "answer is not an object"})})
                continue
            if result.metadata.get("truncated"):
                truncated.append(chunk.index)
            for name in names:
                rows = result.data.get(name)
                if isinstance(rows, list):
                    out[name].extend(row for row in rows if isinstance(row, dict))
    failed = sorted(set(failed))
    truncated = sorted(set(truncated))
    return ExtractionResult(
        data={"tables": out},
        engine_name=engine.name,
        schema=schema,
        valid=not failed and not truncated,
        raw=raw,
        metadata={
            "chunking": {
                "total_chunks": len(planned),
                "pieces": pieces,
                "failed_chunk_indexes": failed,
                "truncated_chunk_indexes": truncated,
                "errors": errors,
            },
            "row_counts": {name: len(rows) for name, rows in out.items()},
        },
        processing_time_ms=int((time.perf_counter() - start) * 1000),
    )
