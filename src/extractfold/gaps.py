"""Re-read rows whose cells the model left empty although the column is filled elsewhere.

Extraction models drop roughly one cell in a thousand on long tables while the source
text clearly holds the value. After rows are extracted, a column is *dense* when the
table has at least ``MIN_ROWS`` rows and the column is filled in at least ``DENSE_SHARE``
of them; an empty cell of a dense column is a suspicious gap. All gap rows go to the
model in ONE extra call together with the source text; a returned value is kept only
when it occurs in the text (after normalisation) and only fills an empty cell.

Generic by design: no field names, document types or provider here. The caller injects
``llm(messages) -> str`` (sync or async; ``messages`` is a list of ``{"role", "content"}``
dicts). Any failure leaves the rows as they were.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Sequence
from typing import Any

from extractfold.engines._common import maybe_await
from extractfold.parsing import parse_llm_json

logger = logging.getLogger(__name__)

MIN_ROWS = 5
DENSE_SHARE = 0.9
MAX_GAP_ROWS = 30
# ponytail: one call with the whole text; longer texts are skipped, chunk by row position if needed.
MAX_TEXT_CHARS = 300_000
MAX_ANSWER_TOKENS = 4_000

SYSTEM_PROMPT = (
    "You fix gaps in rows extracted from a document. For every row given, find the values "
    "of the listed empty fields in the document. Copy each value exactly as written in the "
    "document. Use null when the document really has no value for that field in that row. "
    'Return only JSON: {"<row_index>": {"<field>": <value or null>}}.'
)

LLMCall = Callable[[list[dict[str, str]]], Any]


def is_empty(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip() == "")


def is_technical(field: str) -> bool:
    name = str(field)
    return (
        name.startswith("_")
        or name == "FileName"
        or name == "provenance"
        or name.startswith("source_")
    )


def find_gaps(
    rows: Sequence[dict[str, Any]], fields: Sequence[str] | None = None
) -> dict[int, list[str]]:
    """{row index: [empty fields of dense columns]} for *rows*."""
    if len(rows) < MIN_ROWS:
        return {}
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    dense = [
        f
        for f in fields
        if not is_technical(f)
        and sum(not is_empty(row.get(f)) for row in rows) >= DENSE_SHARE * len(rows)
    ]
    gaps: dict[int, list[str]] = {}
    for i, row in enumerate(rows):
        empty = [f for f in dense if is_empty(row.get(f))]
        if empty:
            gaps[i] = empty
    return gaps


def normalize(value: Any) -> str:
    """Lowercase, no whitespace (nbsp included), ',' -> '.'; whole floats lose '.0'."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return re.sub(r"\s+", "", str(value).replace("\xa0", " ")).lower().replace(",", ".")


def value_in_text(value: Any, normalized_text: str) -> bool:
    """*value* occurs in the text (*normalized_text* = ``normalize(text)``)."""
    if is_empty(value) or isinstance(value, (bool, dict, list)):
        return False
    needle = normalize(value)
    return bool(needle) and needle in normalized_text


def _as_column_type(value: Any, column: Sequence[Any]) -> Any:
    """A string answer becomes a number when the column holds numbers."""
    filled = [v for v in column if not is_empty(v)]
    if (
        isinstance(value, str)
        and filled
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in filled)
    ):
        try:
            number = float(normalize(value))
        except ValueError:
            return value
        if number.is_integer() and all(isinstance(v, int) for v in filled):
            return int(number)
        return number
    return value


def merge_answer(
    rows: list[dict[str, Any]], gaps: dict[int, list[str]], answer: Any, text: str
) -> int:
    """Fill gap cells of *rows* in place from *answer*; returns how many were filled."""
    if not isinstance(answer, dict):
        return 0
    normalized_text = normalize(text)
    filled = 0
    for key, values in answer.items():
        try:
            index = int(key)
        except (TypeError, ValueError):
            continue
        if index not in gaps or not isinstance(values, dict):
            continue
        for field, value in values.items():
            if field not in gaps[index] or not is_empty(rows[index].get(field)) or value is None:
                continue
            if not value_in_text(value, normalized_text):
                logger.warning(
                    "gap re-read: row %s field %r: value not found in text, dropped", index, field
                )
                continue
            rows[index][field] = _as_column_type(value, [r.get(field) for r in rows])
            filled += 1
    return filled


def build_prompt(
    rows: Sequence[dict[str, Any]],
    gaps: dict[int, list[str]],
    text: str,
    descriptions: dict[str, str],
) -> str:
    items = [
        {
            "row_index": i,
            "row": rows[i],
            "empty_fields": {f: descriptions.get(f, "") for f in fields},
        }
        for i, fields in gaps.items()
    ]
    return (
        f"Rows with empty fields:\n{json.dumps(items, ensure_ascii=False, default=str)}\n\n"
        f"Document:\n{text}"
    )


async def reread_gaps(
    rows: list[dict[str, Any]],
    text: str,
    llm: LLMCall,
    fields: Sequence[str] | None = None,
    descriptions: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """*rows* with suspicious gaps re-read from *text*; the input rows on any failure.

    Makes at most one ``llm(messages)`` call; the input rows are never modified.
    """
    try:
        if not rows or not all(isinstance(r, dict) for r in rows) or not text or not text.strip():
            return rows
        gaps = find_gaps(rows, fields)
        if not gaps:
            return rows
        if len(text) > MAX_TEXT_CHARS:
            logger.info(
                "gap re-read: %d gap row(s), text of %d chars too long, skipped",
                len(gaps),
                len(text),
            )
            return rows
        if len(gaps) > MAX_GAP_ROWS:
            logger.warning(
                "gap re-read: %d gap rows, re-reading the first %d", len(gaps), MAX_GAP_ROWS
            )
            gaps = dict(list(gaps.items())[:MAX_GAP_ROWS])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(rows, gaps, text, descriptions or {})},
        ]
        answer, _ = parse_llm_json(str(await maybe_await(llm(messages))))
        result = [dict(r) for r in rows]
        filled = merge_answer(result, gaps, answer, text)
        logger.info(
            "gap re-read: %d gap cell(s) in %d row(s), %d filled",
            sum(map(len, gaps.values())),
            len(gaps),
            filled,
        )
        return result
    except Exception as exc:
        logger.warning("gap re-read failed, rows kept as extracted: %s", exc)
        return rows
