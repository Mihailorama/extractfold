import json

import pytest

from benchmarks import confidence_calibration as bench


def word(text, row, x, y):
    return {
        "text": text,
        "row_id": row,
        "is_key": 1,
        "quad": {
            "x1": x,
            "x2": x + 4,
            "x3": x + 5,
            "x4": x,
            "y1": y,
            "y2": y,
            "y3": y + 2,
            "y4": y + 3,
        },
    }


def receipt():
    return {
        "meta": {"image_id": 7},
        "valid_line": [
            {"category": "secret", "words": [word("12", 1, 21, 20)]},
            {"category": "secret", "words": [word("Tea", 9, 0, 5), word("Total", 1, 0, 19)]},
        ],
        "gt_parse": {
            "menu": {"nm": "Tea", "cnt": "1", "unitprice": "12", "price": "12"},
            "total": {"total_price": "12", "cashprice": ["hidden"], "menuqty_cnt": "1"},
            "sub_total": {"tax_price": "2"},
        },
    }


def test_blocks_only_expose_printed_words_and_geometry():
    doc = receipt()
    assert bench.receipt_blocks(doc) == [
        {"text": "Tea", "bbox": [0, 5, 5, 8], "page": 1},
        {"text": "Total 12", "bbox": [0, 19, 26, 23], "page": 1},
    ]
    assert bench.gold_rows(doc, "menu") == [
        {"name": "Tea", "count": "1", "unit_price": "12", "price": "12"}
    ]
    (totals,) = bench.gold_rows(doc, "totals")
    assert totals["cash_price"] == ["hidden"]
    assert totals["item_quantity_total"] == "1"
    assert totals["tax_price"] == "2" and totals["service_price"] == ""


def test_comparison_preserves_sign_and_text():
    assert bench.matches("price", "Rp 60.000", "60,000")
    assert bench.matches("discount_price", "−1.500", "-1,500")
    assert not bench.matches("price", "-60.000", "60,000")
    assert not bench.matches("price", "oops", "")
    assert bench.matches("name", " Iced   TEA ", "iced tea")
    assert not bench.matches("name", "Tea 2", "Coffee 2")


def test_wilson_and_weighted_pav():
    assert bench.wilson(5, 10) == pytest.approx((0.23659, 0.76341), abs=1e-5)
    assert bench.wilson(0, 1)[0] == 0
    assert bench.wilson(1, 1)[1] == 1
    fit = bench.isotonic([(0.9, 1), (0.4, 1), (0.6, 0), (0.4, 0), (0.2, 0)])
    assert fit == {0.2: 0, 0.4: 1 / 3, 0.6: 1 / 3, 0.9: 1}


def test_threshold_includes_equal_scores_in_unreviewed():
    rows = bench.thresholds([(0.3, False), (0.9, False), (0.95, True), (1, False)])
    assert rows[0]["threshold"] == 0.5 and rows[-1]["threshold"] == 0.99
    at90 = next(r for r in rows if r["threshold"] == 0.9)
    assert at90["review_share"] == 0.25
    assert at90["wrong_unreviewed"] == 2


def test_resume_through_router(tmp_path, monkeypatch):
    (tmp_path / "test.jsonl").write_text(json.dumps(receipt()) + "\n")
    output = tmp_path / "out.jsonl"
    calls = []

    async def fake_call(*, prompt, model, **kwargs):
        assert model == "test-model"
        assert "Total 12" in prompt and "Source Catalog:" in prompt
        assert all(key not in prompt for key in ("secret", "is_key", "hidden"))
        table = "totals" if "total_price" in prompt else "menu"
        calls.append(table)
        if table == "menu":
            if calls.count(table) == 1:
                raise RuntimeError("try again")
            return {
                "rows": [{"name": "Tea"}, {"name": "Coffee"}],
                "provenance": [{"name": {"source_refs": ["unknown"], "confidence": 0.1}}, {}],
            }
        return {
            "rows": [{"total_price": "12"}],
            "provenance": [{"total_price": {"source_refs": ["p1-b1"], "confidence": 0.3}}],
        }

    monkeypatch.setattr(bench, "provider_call", fake_call)
    args = [
        "predict",
        "--data",
        str(tmp_path),
        "--out",
        str(output),
        "--split",
        "test",
        "--model",
        "test-model",
        "--concurrency",
        "1",
    ]
    for _ in range(3):
        bench.main(args)
    assert calls == ["totals", "menu", "menu"]
    totals, error, menu = map(json.loads, output.read_text().splitlines())
    assert all(r["model"] == "test-model" for r in (totals, error, menu))
    assert "try again" in error["error"]
    assert totals["rows"][0]["total_price"] == {
        "value": "12",
        "gold": "12",
        "confidence": 0.8,
        "model_confidence": 0.3,
        "cited": True,
    }
    assert not menu["rows"][0]["name"]["cited"]
    assert menu["rows"][0]["name"]["confidence"] == 0.2
    assert menu["rows"][1]["name"]["gold"] == ""


def test_report_uses_held_out_receipts(tmp_path):
    def record(split, receipt_id, value, gold):
        field = {"value": value, "gold": gold, "confidence": 0.8, "model_confidence": 0.5}
        return {
            "split": split,
            "receipt": receipt_id,
            "model": "test-model",
            "table": "menu",
            "rows": [
                {
                    "name": field,
                    "price": dict(field, gold=["ambiguous"]),
                    "count": dict(field, value="", gold="1"),
                }
            ],
        }

    fit, test, out = (tmp_path / f for f in ("fit", "test", "report"))
    fit.write_text(json.dumps(record("validation", 1, "Tea", "Tea")))
    right = record("test", 1, "Tea", "Tea")
    wrong = record("test", 2, "Tea", "Milk")
    # Both tables and every field on a receipt have the same outcome.
    totals = [
        dict(
            r,
            table="totals",
            rows=[{name: r["rows"][0]["name"] for name in bench.FIELDS["totals"]}],
        )
        for r in (right, wrong)
    ]
    test.write_text("\n".join(map(json.dumps, [right, wrong, wrong, *totals])))
    bench.main(["report", "--fit", str(fit), "--eval", str(test), "--json", str(out)])
    data = json.loads(out.read_text())
    assert data["omitted"] == data["skipped"] == data["receipts"] == 2
    assert data["n"] == 20
    assert data["raw"]["ece"] == pytest.approx(0.3)
    assert data["model"]["ece"] == 0
    assert data["calibrated"]["ece"] == 0.5
    assert data["calibrated"]["ece_ci"] == [0, 1]
    with pytest.raises(SystemExit):
        bench.main(["report", "--fit", str(fit), "--eval", str(fit)])
    with pytest.raises(SystemExit):
        bench.main(["report", "--fit", str(fit), "--eval", str(test), "--json", str(test)])
    # A later success with the same image ID cannot hide a validation record.
    test.write_text(fit.read_text() + "\n" + test.read_text())
    with pytest.raises(SystemExit):
        bench.main(["report", "--fit", str(fit), "--eval", str(test)])


def test_clear_labels_drop_shifted_menus_and_unlabelled_quantity():
    def field(value, gold):
        return {"value": value, "gold": gold, "confidence": 0.9, "model_confidence": 0.9}

    records = [
        {
            "receipt": 1,
            "table": "totals",
            "rows": [{"total_price": field("5", "5"), "item_quantity_total": field("1", "")}],
        },
        {
            "receipt": 1,
            "table": "menu",
            "predicted_rows": 2,
            "gold_rows": 1,
            "rows": [{"name": field("tea", "milk")}],
        },
    ]
    assert bench.observations(records)[1]["n"] == 3
    receipts, counts = bench.observations(records, clear_only=True)
    assert counts["n"] == 1 and receipts[1] == [(0.9, 0.9, True)]
