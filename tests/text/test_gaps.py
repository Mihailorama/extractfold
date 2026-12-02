from __future__ import annotations

import json
from typing import Any

from extractfold import gaps as gr
from extractfold import reread_gaps

TEXT = "1 Item alpha 1 215,77\n2 Item beta 300,00\n3 Item gamma 12,5\n4 Item delta 7"
NAMES = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]


def _rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = [
        {"N": str(i + 1), "Name": f"Item {n}", "Sum": float(i), "Note": "", "FileName": "a.pdf"}
        for i, n in enumerate(NAMES)
    ]
    rows[0]["Sum"] = 1215.77
    rows[1].update(Name="", Sum=300.0, FileName="")
    rows[2]["Sum"] = None
    rows[3]["Note"] = "x"
    return rows


def test_gaps_only_in_dense_non_technical_columns() -> None:
    assert gr.find_gaps(_rows()) == {1: ["Name"], 2: ["Sum"]}
    assert gr.find_gaps(_rows()[:4]) == {}  # too few rows to call anything suspicious
    assert gr.find_gaps(_rows(), fields=["Sum"]) == {2: ["Sum"]}


def test_value_in_text_normalizes_spaces_commas_and_case() -> None:
    text = gr.normalize(TEXT)
    assert gr.value_in_text(1215.77, text)
    assert gr.value_in_text("1215,77", text)
    assert gr.value_in_text("ITEM  beta", text)
    assert gr.value_in_text(300.0, text)
    assert not gr.value_in_text("Item omega", text)
    assert not gr.value_in_text("", text)


def test_merge_fills_only_gaps_with_values_found_in_text() -> None:
    rows = _rows()
    gaps = {1: ["Name"], 2: ["Sum"]}
    answer = {
        "1": {"Name": "Item beta", "N": "99"},
        "2": {"Sum": "12,5"},
        "4": {"Name": "Item beta"},
    }
    assert gr.merge_answer(rows, gaps, answer, TEXT) == 2
    assert rows[1]["Name"] == "Item beta" and rows[1]["N"] == "2"
    assert rows[2]["Sum"] == 12.5
    rows = _rows()
    assert gr.merge_answer(rows, gaps, {"1": {"Name": "Invented"}, "2": {"Sum": None}}, TEXT) == 0
    assert rows[1]["Name"] == "" and rows[2]["Sum"] is None


async def test_reread_makes_one_call_and_keeps_rows_on_failure() -> None:
    calls = []

    async def llm(messages: list[dict[str, str]]) -> str:
        calls.append(messages)
        return json.dumps({"1": {"Name": "Item beta"}, "2": {"Sum": 12.5}})

    rows = _rows()
    fixed = await reread_gaps(rows, TEXT, llm, descriptions={"Name": "work name"})
    assert len(calls) == 1 and "work name" in calls[0][1]["content"]
    assert fixed[1]["Name"] == "Item beta" and fixed[2]["Sum"] == 12.5
    assert rows[1]["Name"] == ""  # input untouched

    async def broken(messages: list[dict[str, str]]) -> str:
        raise RuntimeError("provider down")

    assert await reread_gaps(rows, TEXT, broken) is rows
    assert await reread_gaps(rows, TEXT, lambda m: "not json at all") == rows  # sync llm too
