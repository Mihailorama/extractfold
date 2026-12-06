"""Several tables from one reading vs one reading per table, on invented Russian
construction documents (КС-2 acts and a КС-3 certificate).

Run: ANTHROPIC_API_KEY=... python benchmarks/ks_tables_bench.py --model claude-haiku-5-5 [--runs 3]

Every document is read for three tables (acts, act lines, КС-3 certificates), as a
document-processing service does when it does not know the type of a file in advance:
a КС-2 act gives one act and its lines and no certificate, the КС-3 the other way round.

- ``tables``: ``extract_tables`` with all three tables, one call per document;
- ``per-table``: ``extract_tables`` with one table, three calls per document.

Each answer is compared with ``data/ks/truth.json`` (the values the documents were
generated from): rows per table, and cells that match after normalising numbers and
spaces. The documents and companies are invented (INN 77000000xx).
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import os
import re
import ssl
import time
from pathlib import Path
from typing import Any

from extractfold import extract_tables
from extractfold.engines.provider_router_engine import ProviderRouterEngine

DATA = Path(__file__).parent / "data" / "ks"

TABLES: dict[str, Any] = {
    "acts": {"type": "object", "description": "КС-2 acts: one row per act", "properties": {
        "number": {"type": "string"}, "date": {"type": "string", "description": "DD.MM.YYYY"},
        "contract": {"type": "string", "description": "contract number"},
        "object": {"type": "string", "description": "the «Объект» line, not «Стройка»"},
        "total": {"type": "number", "description": "«Итого» without VAT"},
        "total_with_vat": {"type": "number"}}},
    "lines": {"type": "object", "description": "КС-2 act lines: one row per work line",
              "properties": {
        "act_number": {"type": "string"}, "position": {"type": "string",
                                                       "description": "position in the estimate"},
        "name": {"type": "string"}, "rate_code": {"type": "string"}, "unit": {"type": "string"},
        "quantity": {"type": "number"}, "price": {"type": "number"}, "cost": {"type": "number"}}},
    "certificates": {"type": "object", "description": "КС-3 certificates: one row per certificate",
                     "properties": {
        "number": {"type": "string"}, "date": {"type": "string", "description": "DD.MM.YYYY"},
        "contract": {"type": "string"}, "object": {"type": "string"},
        "period_total": {"type": "number", "description": "for the reporting period, without VAT"},
        "total_with_vat": {"type": "number"}}},
}
KEYS = {"acts": ("number",), "lines": ("act_number", "position"), "certificates": ("number",)}


class Anthropic:
    """Messages API over http.client, counting calls and tokens."""

    def __init__(self, key: str) -> None:
        self.key, self.calls, self.tokens_in, self.tokens_out = key, 0, 0, 0

    def __call__(self, *, model: str, prompt: str, **_: Any) -> dict[str, Any]:
        body = json.dumps({"model": model, "max_tokens": 8000, "messages": [
            {"role": "user", "content": prompt}],
            "system": "You extract data from documents. Answer with JSON only."}).encode()
        # Certificates are verified: the default context is passed explicitly.
        connection = http.client.HTTPSConnection(  # nosemgrep: httpsconnection-detected
            "api.anthropic.com", timeout=300, context=ssl.create_default_context())
        connection.request("POST", "/v1/messages", body, {
            "x-api-key": self.key, "anthropic-version": "2023-06-01",
            "content-type": "application/json"})
        answer = json.load(connection.getresponse())
        connection.close()
        self.calls += 1
        self.tokens_in += answer["usage"]["input_tokens"]
        self.tokens_out += answer["usage"]["output_tokens"]
        stop = {"max_tokens": "length"}.get(answer.get("stop_reason"), "stop")
        text = next(block["text"] for block in answer["content"] if block["type"] == "text")
        return {"content": text, "finish_reason": stop}


def norm(value: Any) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.2f}"
    text = re.sub(r"\s+", " ", str(value or "")).strip().strip(".").lower()
    number = text.replace(" ", "").replace(",", ".")
    return f"{float(number):.2f}" if re.fullmatch(r"-?\d+(\.\d+)?", number) else text


def score(rows: dict[str, list[dict[str, Any]]], truth: dict[str, list[dict[str, Any]]]) -> dict:
    out = {}
    for table, expected in truth.items():
        got = {tuple(norm(r.get(k)) for k in KEYS[table]): r for r in rows.get(table, [])}
        cells = right = 0
        for want in expected:
            row = got.get(tuple(norm(want[k]) for k in KEYS[table]), {})
            for field, value in want.items():
                cells += 1
                right += norm(row.get(field)) == norm(value)
        out[table] = {"rows": len(rows.get(table, [])), "expected": len(expected),
                      "cells": round(right / cells, 3) if cells else 1.0}
    return out


async def run(mode: str, model: str, client: Anthropic, docs: dict[str, str]) -> dict:
    engine = ProviderRouterEngine(provider_call=client, models=[model], repair_json=True)
    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in TABLES}
    groups = [TABLES] if mode == "tables" else [{name: schema} for name, schema in TABLES.items()]

    async def read(text: str, tables: dict[str, Any]) -> None:
        result = await extract_tables(text, tables, engine=engine)
        for name, found in result.data["tables"].items():
            rows[name].extend(found)

    start = time.perf_counter()
    await asyncio.gather(*(read(text, tables) for text in docs.values() for tables in groups))
    return {"rows": rows, "seconds": round(time.perf_counter() - start, 1)}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    docs = {p.stem: p.read_text() for p in sorted(DATA.glob("*.txt"))}
    truth = json.loads((DATA / "truth.json").read_text())
    print(f"model {args.model}, {len(docs)} documents, {args.runs} runs per mode")
    print("mode       run  acts  lines  certs  cells a/l/c         calls  tok in  tok out  s")
    for mode in ("tables", "per-table"):
        for n in range(1, args.runs + 1):
            client = Anthropic(os.environ["ANTHROPIC_API_KEY"])
            result = await run(mode, args.model, client, docs)
            s = score(result["rows"], truth)
            print(f"{mode:<10} {n:>3}  {s['acts']['rows']}/{s['acts']['expected']}   "
                  f"{s['lines']['rows']}/{s['lines']['expected']}    "
                  f"{s['certificates']['rows']}/{s['certificates']['expected']}    "
                  f"{s['acts']['cells']:.2f}/{s['lines']['cells']:.2f}/"
                  f"{s['certificates']['cells']:.2f}     {client.calls:>3}  "
                  f"{client.tokens_in:>6}  {client.tokens_out:>7}  {result['seconds']}")


if __name__ == "__main__":
    asyncio.run(main())
