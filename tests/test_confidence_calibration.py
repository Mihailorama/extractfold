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
    assert not bench.matches("count", "1.0", "10")
    assert not bench.matches("price", "12.34", "1234")
    assert bench.matches("price", "1,234.50", "1.234,5")
    assert bench.matches("count", "2.00", "x2")
    assert bench.matches("price", "Rp.5.000", "5,000")
    assert not bench.matches("price", ".50", "50")
    assert not bench.matches("count", "1/2", "12")
    assert not bench.matches("price", "1 + .50", "1.50")
    assert not bench.matches("price", "1.00 2.00", "1002.00")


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
    # Resuming on changed receipts must not mix old and new answers.
    changed = receipt()
    changed["valid_line"][1]["words"][0]["text"] = "Milk"
    (tmp_path / "test.jsonl").write_text(json.dumps(changed) + "\n")
    with pytest.raises(SystemExit):
        bench.main(args)


def field(value, gold, score=0.8, own=0.5):
    return {"value": value, "gold": gold, "confidence": score, "model_confidence": own}


def write_data(path, split, texts):
    docs = [
        {"meta": {"image_id": i}, "valid_line": [{"words": [word(text, 1, 0, 0)]}]}
        for i, text in texts.items()
    ]
    (path / f"{split}.jsonl").write_text("\n".join(map(json.dumps, docs)))
    return {doc["meta"]["image_id"]: bench.fingerprint(doc) for doc in docs}


def test_report_uses_held_out_receipts(tmp_path, capsys):
    def record(split, receipt_id, table, right):
        rows = [{name: field("Tea", "Tea" if right else "Milk") for name in bench.FIELDS[table]}]
        if table == "menu":
            rows[0]["price"]["gold"] = ["ambiguous"]
            rows[0]["count"] = field("", "1")
        source = sources[split].get(receipt_id, "")
        return dict(
            split=split,
            receipt=receipt_id,
            model="test-model",
            table=table,
            source=source,
            rows=rows,
        )

    sources = {
        "validation": write_data(tmp_path, "validation", {1: "a", 2: "same print"}),
        "test": write_data(tmp_path, "test", {1: "b", 2: "same print"}),
    }
    fit, test, out = (tmp_path / f for f in ("fit", "eval", "report"))
    # Receipt 2 is also a test receipt. Used for fitting, it would halve the fitted score.
    fitting = [record("validation", i, t, i == 1) for i in (1, 2) for t in bench.FIELDS]
    fit.write_text("\n".join(map(json.dumps, fitting)))
    held_out = [record("test", i, t, i == 1) for i in (1, 2) for t in bench.FIELDS]
    test.write_text("\n".join(map(json.dumps, held_out)))
    args = ["report", "--data", str(tmp_path), "--fit", str(fit), "--json", str(out), "--eval"]
    bench.main([*args, str(test)])
    data = json.loads(out.read_text())
    assert data["fit_counts"]["duplicates"] == 1
    assert data["omitted"] == data["skipped"] == data["receipts"] == 2
    assert data["n"] == 22 and data["missing"] == 0
    assert data["raw"]["ece"] == pytest.approx(0.3)
    assert data["model"]["ece"] == 0
    assert data["calibrated"]["ece"] == 0.5
    # An interrupted run must not look complete.
    test.write_text("\n".join(map(json.dumps, held_out[:3])))
    bench.main([*args, str(test)])
    assert json.loads(out.read_text())["missing"] == 1
    assert "1 missing" in capsys.readouterr().out
    # Predictions that do not belong to the data would escape the duplicate check.
    for stray in (
        record("test", 9, "menu", True),
        dict(held_out[0], table="wrong"),
        dict(held_out[0], source="changed"),
    ):
        test.write_text("\n".join(map(json.dumps, [*held_out, stray])))
        with pytest.raises(SystemExit):
            bench.main([*args, str(test)])
    test.write_text("")
    with pytest.raises(SystemExit):
        bench.main([*args, str(test)])
    assert "4 missing" in capsys.readouterr().err
    # A failed table counts even when its receipt is left out of fitting.
    failed = {k: v for k, v in fitting[2].items() if k != "rows"} | {"error": "timeout"}
    test.write_text("\n".join(map(json.dumps, held_out)))
    fit.write_text("\n".join(map(json.dumps, [*fitting[:2], failed, fitting[3]])))
    bench.main([*args, str(test)])
    assert json.loads(out.read_text())["fit_counts"]["errors"] == 1
    fit.write_text("\n".join(map(json.dumps, fitting)))
    test.write_text("\n".join(map(json.dumps, held_out)))
    source = tmp_path / "test.jsonl"
    before = source.read_text()
    with pytest.raises(SystemExit):
        bench.main([*args[:-2], str(source), "--eval", str(test)])
    assert source.read_text() == before
    for bad in (fit, out):
        with pytest.raises(SystemExit):
            bench.main([*args, str(bad)])
    with pytest.raises(SystemExit):
        bench.main([*args[:-2], str(test), "--eval", str(test)])
    # A later success with the same image ID cannot hide a validation record.
    test.write_text(fit.read_text() + "\n" + test.read_text())
    with pytest.raises(SystemExit):
        bench.main([*args, str(test)])


def test_bootstrap_keeps_both_tables_of_a_receipt_together(tmp_path):
    # Totals are all right and menus all wrong on every receipt, so each whole-receipt draw
    # has the same error. Drawing tables or fields separately would widen both intervals.
    files = {}
    for split in ("validation", "test"):
        sources = write_data(tmp_path, split, {i: f"{split} {i}" for i in range(10)})
        records = [
            dict(
                split=split,
                receipt=i,
                model="test-model",
                table=table,
                source=sources[i],
                rows=[{n: field("Tea", "Tea" if table == "totals" else "Milk") for n in names}],
            )
            for i in range(10)
            for table, names in bench.FIELDS.items()
        ]
        files[split] = tmp_path / f"{split}.predictions"
        files[split].write_text("\n".join(map(json.dumps, records)))
    data = bench.report(tmp_path, files["validation"], files["test"])
    assert data["raw"]["ece_ci"] == pytest.approx([data["raw"]["ece"]] * 2)
    assert data["model"]["delta_ci"] == pytest.approx([data["model"]["delta_vs_raw"]] * 2)


def test_bootstrap_pairs_methods_on_the_same_receipts():
    # Identical scores on receipts that differ: the paired difference is always zero, and
    # breaking the pairing spreads it.
    raw = [[(0.9, i % 2 == 0)] for i in range(20)]
    results = {"raw": {"ece": 0.4}, "same": {"ece": 0.4}}
    bench.bootstrap({"raw": raw, "same": list(raw)}, results)
    assert results["same"]["delta_ci"] == (0, 0)
    bench.bootstrap({"raw": raw, "same": raw[::2] + raw[1::2]}, results)
    assert results["same"]["delta_ci"] != (0, 0)


def test_report_keeps_methods_in_receipt_order(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(bench, "bootstrap", lambda methods, results: seen.update(methods))
    files = {}
    for split in ("validation", "test"):
        sources = write_data(tmp_path, split, {i: f"{split} {i}" for i in range(4)})
        records = [
            dict(
                split=split,
                receipt=i,
                model="m",
                table="menu",
                source=sources[i],
                rows=[{"name": field("Tea", "Tea", 0.5 + i / 10, i / 10)}],
            )
            for i in (2, 0, 3, 1)
        ]
        files[split] = tmp_path / f"{split}.predictions"
        files[split].write_text("\n".join(map(json.dumps, records)))
    bench.report(tmp_path, files["validation"], files["test"])
    assert [r[0][0] for r in seen["raw"]] == [0.5, 0.6, 0.7, 0.8]
    assert [r[0][0] for r in seen["model"]] == [0, 0.1, 0.2, 0.3]


def test_menu_rows_align_by_content():
    def menu(predicted, gold):
        size = max(len(predicted), len(gold))
        predicted += [""] * (size - len(predicted))
        gold += [""] * (size - len(gold))
        rows = [{"name": field(v, g)} for v, g in zip(predicted, gold)]
        return rows

    rows = menu(["tea", "pie"], ["tea", "milk", "pie"])
    record = dict(receipt=1, table="menu", rows=rows, predicted_rows=2, gold_rows=3)
    receipts, counts = bench.observations([record])
    assert [ok for _, _, ok in receipts[1]] == [True, True]
    assert counts["omitted"] == 1 and counts["menu_mismatches"] == 1

    rows = menu(["extra", "tea"], ["tea"])
    record = dict(receipt=1, table="menu", rows=rows, predicted_rows=2, gold_rows=1)
    receipts, counts = bench.observations([record])
    assert [ok for _, _, ok in receipts[1]] == [False, True] and counts["omitted"] == 0

    # A misread row is one wrong value, not a wrong value plus an omission.
    rows = menu(["tea", "mlik", "pie"], ["tea", "milk", "pie"])
    record = dict(receipt=1, table="menu", rows=rows, predicted_rows=3, gold_rows=3)
    receipts, counts = bench.observations([record])
    assert [ok for _, _, ok in receipts[1]] == [True, False, True] and counts["omitted"] == 0


def test_numeric_zero_takes_part_in_alignment():
    rows = [
        {"name": field("X", "A"), "price": field(0, "0")},
        {"name": field("", "B"), "price": field("", "5")},
    ]
    record = dict(receipt=1, table="menu", rows=rows, predicted_rows=1, gold_rows=2)
    receipts, _ = bench.observations([record])
    assert [ok for _, _, ok in receipts[1]] == [False, True]


def test_quantity_can_be_left_out():
    rows = [{"total_price": field("5", "5"), "item_quantity_total": field("1", "")}]
    records = [{"receipt": 1, "table": "totals", "rows": rows}]
    assert bench.observations(records)[1]["n"] == 2
    assert bench.observations(records, skip_quantity=True)[1]["n"] == 1
