"""Measure per-field confidence on CORD v2 (CC BY 4.0, https://github.com/clovaai/cord).

From https://huggingface.co/datasets/naver-clova-ix/cord-v2 take only the ground_truth
column of the default validation and test parquet files. Write each JSON string as
one line (without quoting it again) to DIR/validation.jsonl and DIR/test.jsonl.
Keep DIR and prediction files outside git. Use an explicit model ID and a separate
output per split. See docs/tasks/confidence-calibration.md for commands and scoring.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import re
import sys
import tempfile
from bisect import bisect_right
from collections import defaultdict
from itertools import groupby, islice, zip_longest
from pathlib import Path

from extractfold.engines.provider_router_engine import ProviderRouterEngine
from extractfold.parsing import parse_json_payload
from extractfold.provenance import build_source_catalog

FIELDS = {
    "totals": {
        "total_price": "total_price",
        "cash_price": "cashprice",
        "change_price": "changeprice",
        "creditcard_price": "creditcardprice",
        "subtotal_price": "subtotal_price",
        "tax_price": "tax_price",
        "service_price": "service_price",
        "discount_price": "discount_price",
        "item_quantity_total": "menuqty_cnt",
    },
    "menu": {"name": "nm", "count": "cnt", "unit_price": "unitprice", "price": "price"},
}


def receipt_blocks(doc):
    rows = defaultdict(list)
    for line in doc["valid_line"]:
        for word in line["words"]:
            quad = word["quad"]
            xs = [quad[f"x{i}"] for i in range(1, 5)]
            ys = [quad[f"y{i}"] for i in range(1, 5)]
            rows[word["row_id"]].append((min(xs), min(ys), max(xs), max(ys), word["text"]))
    blocks = []
    for words in rows.values():
        left, top, right, bottom, texts = zip(*sorted(words))
        blocks.append(
            {
                "text": " ".join(texts),
                "page": 1,
                "bbox": [min(left), min(top), max(right), max(bottom)],
            }
        )
    return sorted(blocks, key=lambda b: (b["bbox"][1], b["bbox"][0]))


def gold_rows(doc, table):
    gold = doc["gt_parse"]
    if table == "menu":
        rows = gold.get("menu", [])
        if isinstance(rows, dict):
            rows = [rows]
    else:
        rows = [{**gold.get("total", {}), **gold.get("sub_total", {})}]
    return [{field: row.get(key, "") for field, key in FIELDS[table].items()} for row in rows]


async def provider_call(*, prompt, model, **kwargs):
    pipe = asyncio.subprocess.PIPE
    with tempfile.TemporaryDirectory() as cwd:
        proc = await asyncio.create_subprocess_exec(
            "claude",
            "-p",
            "--model",
            model,
            "--output-format",
            "json",
            "--safe-mode",
            "--strict-mcp-config",
            "--tools",
            "",
            "--no-session-persistence",
            cwd=cwd,
            stdin=pipe,
            stdout=pipe,
            stderr=pipe,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(prompt.encode()), 180)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
    if proc.returncode:
        detail = (stderr or stdout)[:300].decode(errors="replace")
        raise RuntimeError(f"claude exited {proc.returncode}: {detail}")
    response = json.loads(stdout)
    if response.get("is_error"):
        raise RuntimeError(response.get("result", "claude failed"))
    payload = parse_json_payload(response["result"])
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValueError("Expected an object with a rows array")
    payload["metadata"] = {"reported_models": list(response.get("modelUsage", {}))}
    return payload


async def extract_table(engine, doc, table):
    blocks = receipt_blocks(doc)
    text = "\n".join(b["text"] for b in blocks)
    if not text.strip():
        raise ValueError("No receipt text")
    properties = {name: {"type": "string"} for name in FIELDS[table]}
    item = {"type": "object", "properties": properties, "required": list(properties)}
    schema = {"type": "object", "properties": {"rows": {"type": "array", "items": item}}}
    context = (
        "Return exactly one row for receipt totals. item_quantity_total is total units."
        if table == "totals"
        else "Return one row per top-level menu item in printed order. price is the line total."
    )
    result = await engine.extract_text(
        text,
        schema,
        source_catalog=build_source_catalog(text, blocks=blocks),
        context=context + ' Copy values exactly as printed. Use "" when absent. Never calculate.',
    )
    predicted = result.data["rows"]
    if table == "totals" and len(predicted) > 1:
        raise ValueError("Multiple totals rows")
    gold = gold_rows(doc, table)
    original = result.raw.get("provenance") or []
    aligned = result.provenance["rows"]
    rows = []
    for i, (row, truth) in enumerate(zip_longest(predicted, gold, fillvalue={})):
        raw = original[i] if i < len(original) else {}
        final = aligned[i] if i < len(aligned) else {}
        fields = {}
        for name in properties:
            info = final.get(name, {})
            score = float(raw.get(name, {}).get("confidence") or 0)
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid confidence for {name}")
            fields[name] = {
                "value": row.get(name, ""),
                "gold": truth.get(name, ""),
                "confidence": info.get("confidence", 0),
                "model_confidence": score,
                "cited": bool(info.get("source_refs")),
            }
        rows.append(fields)
    return {
        "rows": rows,
        "predicted_rows": len(predicted),
        "gold_rows": len(gold),
        "reported_models": result.metadata.get("reported_models", []),
    }


def read_records(path, split, model=None):
    records = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            if model is None:
                model = record["model"]
            if record["split"] != split or record["model"] != model:
                raise ValueError(f"{path} must contain only {split} records for {model}")
            key = (record["receipt"], record["table"])
            if key not in records or "error" not in record:
                records[key] = record
    return records


async def predict(args):
    previous = read_records(args.out, args.split, args.model) if args.out.exists() else {}
    engine = ProviderRouterEngine(model=args.model, provider_call=provider_call)
    semaphore = asyncio.Semaphore(args.concurrency)

    async def run(doc, receipt, table):
        record = {"receipt": receipt, "table": table, "split": args.split, "model": args.model}
        async with semaphore:
            try:
                record.update(await extract_table(engine, doc, table))
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"[:400]
                print(receipt, table, record["error"], file=sys.stderr)
            print(json.dumps(record, ensure_ascii=False), file=output, flush=True)

    with (args.data / f"{args.split}.jsonl").open(encoding="utf-8") as file:
        docs = [json.loads(line) for line in islice(file, args.limit)]
    jobs = []
    for index, doc in enumerate(docs):
        meta = doc.get("meta", {})
        split = meta.get("split", args.split)
        if ("validation" if split == "valid" else split) != args.split:
            raise ValueError("Receipt metadata disagrees with --split")
        receipt = meta.get("image_id", index)
        for table in FIELDS:
            key = (receipt, table)
            if key not in previous or "error" in previous[key]:
                jobs.append((doc, receipt, table))
    with args.out.open("a", encoding="utf-8") as output:
        await asyncio.gather(*(run(*job) for job in jobs))


def matches(name, value, gold):
    def amount(text):
        return bool(re.search("[-−]", text)), re.sub(r"\D", "", text)

    if name != "name" and re.search(r"\d", value):
        return amount(value) == amount(gold)
    return value.casefold().split() == gold.casefold().split()


def observations(records, clear_only=False):
    receipts = defaultdict(list)
    counts = dict(omitted=0, skipped=0, errors=0, menu_mismatches=0)
    for record in records:
        if "error" in record:
            counts["errors"] += 1
            continue
        if record["table"] == "menu" and record.get("predicted_rows") != record.get("gold_rows"):
            counts["menu_mismatches"] += 1
            if clear_only:  # one missed row shifts every later row
                continue
        fields = receipts[record["receipt"]]
        for row in record["rows"]:
            for name, f in row.items():
                if clear_only and name == "item_quantity_total":  # CORD often leaves it unlabelled
                    continue
                if isinstance(f["gold"], (list, dict)):
                    counts["skipped"] += 1
                    continue
                value = "" if f["value"] is None else str(f["value"]).strip()
                gold = "" if f["gold"] is None else str(f["gold"]).strip()
                if not value:
                    counts["omitted"] += bool(gold)
                    continue
                fields.append((f["confidence"], f["model_confidence"], matches(name, value, gold)))
    counts["n"] = sum(map(len, receipts.values()))
    if not counts["n"]:
        raise ValueError("No non-empty predictions with scalar gold")
    return receipts, counts


def wilson(right, n):
    z = 1.959963984540054
    p = right / n
    center = right + z * z / 2
    radius = z * math.sqrt(n * p * (1 - p) + z * z / 4)
    return max(0, (center - radius) / (n + z * z)), min(1, (center + radius) / (n + z * z))


def isotonic(points):
    """Pool adjacent decreasing means after grouping all observations at each score."""
    scores, pools = [], []
    for score, group in groupby(sorted(points), key=lambda point: point[0]):
        outcomes = [right for _, right in group]
        scores.append(score)
        pools.append((sum(outcomes), len(outcomes), 1))
        while len(pools) > 1:
            a, n, width = pools[-2]
            b, m, size = pools[-1]
            if a * m <= b * n:
                break
            pools[-2:] = [(a + b, n + m, width + size)]
    probabilities = [right / n for right, n, width in pools for _ in range(width)]
    return dict(zip(scores, probabilities))


def thresholds(points):
    rows = []
    for percent in range(50, 100):
        cutoff = percent / 100
        rows.append(
            {
                "threshold": cutoff,
                "review_share": sum(s < cutoff for s, _ in points) / len(points),
                "wrong_unreviewed": sum(s >= cutoff and not right for s, right in points),
            }
        )
    return rows


def bucket(score):
    return min(int(score * 20), 19)


def metrics(points):
    bins = defaultdict(list)
    for score, right in points:
        bins[bucket(score)].append((score, right))
    reliability = []
    error = 0
    for i, group in sorted(bins.items()):
        n = len(group)
        right = sum(y for _, y in group)
        mean = sum(s for s, _ in group) / n
        reliability.append(
            {
                "bucket": f"[{i / 20:.2f},{(i + 1) / 20:.2f}{']' if i == 19 else ')'}",
                "n": n,
                "mean_score": mean,
                "accuracy": right / n,
                "wilson": wilson(right, n),
            }
        )
        error += abs(mean * n - right)
    return {
        "reliability": reliability,
        "ece": error / len(points),
        "thresholds": thresholds(points),
    }


def bootstrap(methods, results):
    """Paired receipt draws. Each bin only needs the sum of score minus outcome."""
    residuals = []
    for receipt in zip(*methods.values()):
        bins = defaultdict(float)
        for method, fields in enumerate(receipt):
            for score, right in fields:
                bins[method, bucket(score)] += score - right
        residuals.append((len(receipt[0]), bins))
    rng = random.Random(27)
    draws = []
    for _ in range(2000):
        n = 0
        totals = defaultdict(float)
        for count, bins in rng.choices(residuals, k=len(residuals)):
            n += count
            for key, value in bins.items():
                totals[key] += value
        if n:
            errors = [0.0] * len(methods)
            for (method, _), value in totals.items():
                errors[method] += abs(value) / n
            draws.append(errors)

    def interval(values):
        values = sorted(values)
        return values[int(0.025 * len(values))], values[int(0.975 * len(values))]

    for i, name in enumerate(methods):
        results[name]["ece_ci"] = interval(row[i] for row in draws)
        results[name]["delta_vs_raw"] = results[name]["ece"] - results["raw"]["ece"]
        results[name]["delta_ci"] = interval(row[i] - row[0] for row in draws)


def report(fit_path, eval_path, clear_only=False):
    fit = read_records(fit_path, "validation").values()
    training, fit_counts = observations(fit, clear_only)
    model = next(iter(fit))["model"]
    test = read_records(eval_path, "test", model).values()
    mapping = isotonic((s, y) for fields in training.values() for s, _, y in fields)
    scores = list(mapping)
    held_out, counts = observations(test, clear_only)
    methods = {"raw": [], "model": [], "calibrated": []}
    # Subprocesses finish in arbitrary order. Keep the seeded bootstrap reproducible.
    for receipt in sorted(held_out):
        fields = held_out[receipt]
        methods["raw"].append([(s, y) for s, _, y in fields])
        methods["model"].append([(m, y) for _, m, y in fields])
        methods["calibrated"].append(
            [(mapping[scores[max(0, bisect_right(scores, s) - 1)]], y) for s, _, y in fields]
        )
    results = {name: metrics([p for row in rows for p in row]) for name, rows in methods.items()}
    bootstrap(methods, results)
    return {
        **counts,
        "receipts": len(held_out),
        "fit_counts": fit_counts,
        "mapping": mapping,
        "model_id": model,
        **results,
    }


def print_report(data):
    print(
        f"Test | {data['model_id']} | {data['receipts']} receipts | {data['n']} scored | "
        f"{data['omitted']} omitted | {data['skipped']} structured gold skipped | "
        f"{data['errors']} failed tables (validation failures: {data['fit_counts']['errors']})"
    )
    print(
        f"Menu aligned by position ({data['menu_mismatches']} count mismatches). "
        "Extra filled fields are wrong. Unpredicted scalar gold values count as omissions."
    )
    print(
        "95% ECE and paired difference intervals bootstrap whole test receipts. "
        "Wilson intervals describe field counts only."
    )
    methods = ("raw", "model", "calibrated")
    for name in methods:
        result = data[name]
        lo, hi = result["ece_ci"]
        print(f"\n{name} ECE {result['ece']:.4f} [{lo:.4f}, {hi:.4f}]", end="")
        if name != "raw":
            lo, hi = result["delta_ci"]
            print(f"  change vs raw {result['delta_vs_raw']:+.4f} [{lo:+.4f}, {hi:+.4f}]", end="")
        print("\nscore bucket     n    mean   accuracy   Wilson 95%")
        for b in result["reliability"]:
            lo, hi = b["wilson"]
            print(
                f"{b['bucket']} {b['n']:6d}  {b['mean_score']:.3f}    "
                f"{b['accuracy']:.3f}    [{lo:.3f}, {hi:.3f}]"
            )
    print("\nReview below cutoff. Each column gives review share / wrong fields unreviewed.")
    print("cutoff" + "".join(f"{name:>19}" for name in methods))
    for rows in zip(*(data[name]["thresholds"] for name in methods)):
        print(
            f"{rows[0]['threshold']:6.2f}"
            + "".join(f"{r['review_share']:11.2%} / {r['wrong_unreviewed']:5d}" for r in rows)
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pred = commands.add_parser("predict")
    pred.add_argument("--data", type=Path, required=True)
    pred.add_argument("--split", choices=("validation", "test"), required=True)
    pred.add_argument("--model", required=True)
    pred.add_argument("--out", type=Path, required=True)
    pred.add_argument("--limit", type=int)
    pred.add_argument("--concurrency", type=int, default=4)
    rep = commands.add_parser("report")
    rep.add_argument("--fit", type=Path, required=True)
    rep.add_argument("--eval", type=Path, required=True)
    rep.add_argument("--json", type=Path)
    rep.add_argument(
        "--clear-only",
        action="store_true",
        help="drop menus with a different row count and the often unlabelled item_quantity_total",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            if not args.model.strip() or args.concurrency < 1:
                parser.error("Provide a model ID and positive concurrency")
            asyncio.run(predict(args))
        else:
            if (
                args.json
                and args.json.exists()
                and any(args.json.samefile(p) for p in (args.fit, args.eval))
            ):
                parser.error("--json would overwrite predictions")
            data = report(args.fit, args.eval, args.clear_only)
            print_report(data)
            if args.json:
                args.json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
