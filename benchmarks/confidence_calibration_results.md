# Per-field confidence on CORD v2 receipts

Measured 2027-01-01 with `claude-haiku-5-5` and `benchmarks/confidence_calibration.py`
(EXTRACTFOL-27). Data: CORD v2, CC BY 4.0, https://github.com/clovaai/cord, 100 validation
receipts to fit and 100 test receipts to measure. 400 extraction calls, none failed after one retry.

## Wrong fields that pass a 0.90 threshold (test split)

| Count | Filled fields | Sent to review | Pass unreviewed | Wrong among those that pass |
| --- | --- | --- | --- | --- |
| Every field | 1,233 | 9.3% | 1,118 | 105 (9.4%) |
| Clear labels only (`--clear-only`) | 1,066 | 7.4% | 987 | 31 (3.1%) |

"Clear labels only" drops two things that say little about confidence: menus where the model
found a different number of rows (rows are matched by position, so one missed row makes every
later row look wrong), and `item_quantity_total`, which CORD often leaves unlabelled. This
second count was added after looking at the errors, including those of the test split. The true
rate for these receipts lies between the two rows: a missed or split row is a real error, but
only once.

A 0.91 threshold sends 23% of the clear fields to review and lets 23 wrong ones pass.

## Calibration error (ECE, 95% interval over receipts)

| Score | Every field | Clear labels only |
| --- | --- | --- |
| Rule score in `provenance.py` | 0.060 [0.020, 0.115] | 0.016 [0.009, 0.033] |
| The model's own number | 0.063 [0.024, 0.117] | 0.025 [0.014, 0.042] |
| Fitted mapping | 0.022 [0.013, 0.068] | 0.017 [0.004, 0.035] |

- The fitted mapping is not shown to be better than the rule score: the interval of the change
  includes zero in both counts ([-0.056, +0.019] and [-0.027, +0.019]). No mapping is shipped.
- The rule score is not shown to be better than the model's own number either. Its value is the
  resolved source location.

## What confidence does not catch

- Values the model left empty: 28 on every field, 17 on clear labels.
- Missed rows. 8 of 100 test menus had a different row count. Use the row count checks for that.

## Limits

- One model, receipts only. Other models and document types need their own run.
- The text is CORD's transcription, so OCR errors are not included.
- CORD labels have errors and gaps of their own, some "wrong" fields are right.
