---
purpose: "Measure per-field confidence on CORD v2 receipts"
status: "DONE"
priority: "P1"
created: "2027-01-01"
---

# Feature: per-field confidence calibration

[EXTRACTFOL-27 · Measure and calibrate per-field confidence](https://tasks.aiagentlbs.com/sg/browse/EXTRACTFOL-27/)

## Problem

The provenance rules can raise a model score when a value matches a cited line.
A copied value can still belong to the wrong field. We need to measure how many
mistakes would pass a review threshold and how much review it would require.

## Proposed Solution

Make two independent extraction calls per receipt, one for totals and one for menu
items. Only row text and the source catalog enter the prompts. Keep the model score,
the final per-row provenance score, citation status and gold together in local JSONL.
Use one output file per model and split. Resume skips successes and retries errors.
The report excludes unresolved errors and prints their count for each split.

Fit a monotone step function on validation using pool adjacent violators, weighting
tied scores by field count. Use the preceding fitted score between observations and
clip at the ends. Compare raw, model and calibrated scores on test only.

Group scores into bins five percentage points wide. Expected calibration error
(ECE) is the field-weighted mean of the absolute gaps between mean confidence
and accuracy in each bin. Wilson intervals describe field counts within bins.
For 95% intervals on ECE and its change from raw ECE, draw 2,000 bootstrap
samples of whole test receipts with replacement. Keep both tables together,
use the same draws across methods and hold the validation fit fixed.
At each threshold review scores strictly below it. Count errors at or above it.
`report --skip-quantity` repeats the count without `item_quantity_total`, which CORD often
leaves unlabelled. Validation receipts that print the same text as a test receipt are left
out of fitting. Tables absent from a prediction file are counted as missing.
Each prediction stores a fingerprint of its receipt. Resume and report refuse a file made
from different data.

## Affected Files

- `benchmarks/confidence_calibration.py` runs extraction and offline reporting.
- `tests/test_confidence_calibration.py` uses invented receipts and a fake provider.
- [Provenance and confidence](provenance-confidence.md) links to this benchmark.

## Test Plan

### Unit / Functional Tests

- [x] Check reading order, bounding boxes, label isolation and gold mapping.
- [x] Check pre- and post-alignment confidence, errors and resume.
- [x] Check comparison, omissions, skips, Wilson bounds, pooling and thresholds.
- [x] Check held-out evaluation and receipt-level resampling.

### Integration / E2E Tests

- [x] Run the offline report on invented JSONL and check the JSON output.
- [x] Run both CORD splits with one model: [results](../../benchmarks/confidence_calibration_results.md).

### Test Commands

```bash
export PYTHONPATH=src
nice -n 10 python -m pytest -q tests/test_confidence_calibration.py \
  tests/text/test_provenance.py tests/engines/test_provider_router_engine.py
nice -n 10 ruff check benchmarks/confidence_calibration.py tests/test_confidence_calibration.py
# Set DATA to a directory outside git containing validation.jsonl and test.jsonl.
for split in validation test; do
  nice -n 10 python benchmarks/confidence_calibration.py predict --data "$DATA" \
    --split "$split" --model "$MODEL" --out "$DATA/$split.pred.jsonl"
done
nice -n 10 python benchmarks/confidence_calibration.py report --data "$DATA" \
  --fit "$DATA/validation.pred.jsonl" --eval "$DATA/test.pred.jsonl" --json "$DATA/report.json"
```

## Edge Cases

Compare amounts and quantities by sign and number: one or two digits after the last
separator are decimals, other separators group thousands. Compare names after case folding
and whitespace normalization. Pair menu rows in order by dynamic programming, maximizing
equal fields first and pairs second. Count each filled field on an extra row as wrong.
Unpaired gold rows contribute omissions for each nonempty scalar value.
Skip list and object gold fields and count them separately. Missing confidence
defaults to zero. Missing values never enter the threshold denominator.

## Out of Scope

Changing the public API, provenance scores or production review thresholds.
