from __future__ import annotations

import json
from typing import Any

import pytest

from extractfold import extract_tables
from extractfold.chunking import TextChunk
from extractfold.engines.provider_router_engine import ProviderRouterEngine

TABLES = {
    "acts": {"type": "object", "properties": {"number": {"type": "string"}}},
    "lines": {"name": "", "amount": 0},  # a template works too
}


@pytest.mark.asyncio
async def test_one_call_fills_every_table() -> None:
    calls: list[dict[str, Any]] = []

    def provider_call(**kwargs: Any) -> str:
        calls.append(kwargs)
        return json.dumps({"acts": [{"number": "14"}],
                           "lines": [{"name": "a", "amount": 1}, {"name": "b", "amount": 2}]})

    result = await extract_tables("act 14: a 1, b 2", TABLES,
                                  engine=ProviderRouterEngine(provider_call=provider_call))

    assert len(calls) == 1
    assert set(calls[0]["schema"]["properties"]) == {"acts", "lines"}
    assert result.data["tables"] == {
        "acts": [{"number": "14"}],
        "lines": [{"name": "a", "amount": 1}, {"name": "b", "amount": 2}],
    }
    assert result.valid and result.metadata["row_counts"] == {"acts": 1, "lines": 2}


@pytest.mark.asyncio
async def test_chunks_add_up_and_a_missing_table_is_empty() -> None:
    def provider_call(**kwargs: Any) -> str:
        return json.dumps({"lines": [{"name": kwargs["text"], "amount": 1}]})

    chunks = [TextChunk(text=t, index=i, start=i, end=i + 1, strategy="manual")
              for i, t in enumerate(["x", "y"])]
    result = await extract_tables("xy", TABLES, chunks=chunks, concurrency=2,
                                  engine=ProviderRouterEngine(provider_call=provider_call))

    assert [r["name"] for r in result.data["tables"]["lines"]] == ["x", "y"]
    assert result.data["tables"]["acts"] == []


@pytest.mark.asyncio
async def test_a_cut_answer_is_read_again_in_halves() -> None:
    def provider_call(**kwargs: Any) -> dict[str, Any]:
        names = [n for n in kwargs["text"].splitlines() if n.strip()]
        if len(names) > 2:
            return {"content": '{"lines": [{"name": "a"', "finish_reason": "length"}
        return {"content": json.dumps({"lines": [{"name": n} for n in names]}),
                "finish_reason": "stop"}

    result = await extract_tables("a\nb\nc\nd\n", TABLES,
                                  engine=ProviderRouterEngine(provider_call=provider_call,
                                                              repair_json=True))

    assert [r["name"] for r in result.data["tables"]["lines"]] == ["a", "b", "c", "d"]
    assert result.valid and result.metadata["chunking"]["pieces"] == 2


@pytest.mark.asyncio
async def test_a_failed_call_makes_the_result_invalid() -> None:
    def provider_call(**kwargs: Any) -> str:
        raise RuntimeError("quota exceeded")

    engine = ProviderRouterEngine(models=["m1"], provider_call=provider_call, raise_on_error=False)
    result = await extract_tables("text", TABLES, engine=engine)

    assert result.valid is False
    assert result.metadata["chunking"]["failed_chunk_indexes"] == [0]
    error = result.metadata["chunking"]["errors"][0]
    assert (error["index"], error["stage"], error["model"]) == (0, "llm", "m1")
    assert result.data["tables"] == {"acts": [], "lines": []}
