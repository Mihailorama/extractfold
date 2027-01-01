# Per-field confidence on CORD v2 receipts

Measured 2027-01-01 with `claude-haiku-5-5` and `benchmarks/confidence_calibration.py`
(EXTRACTFOL-27). Data: CORD v2, CC BY 4.0, https://github.com/clovaai/cord. 100 validation
receipts to fit, 100 test receipts to measure. Two validation receipts print the same text as
test receipts and are left out of fitting. Two other validation receipts print the same text
as each other and both count. 402 extraction attempts: 2 failed and succeeded on
retry, so all 400 tables are present.

## Wrong fields that pass a review threshold (test split, rule score)

| Count | Scored filled fields | Threshold | Sent to review | Pass unreviewed | Wrong among those that pass |
| --- | --- | --- | --- | --- | --- |
| Every field | 1,233 | 0.90 | 9.3% | 1,118 | 77 (6.9%) |
| Every field | 1,233 | 0.95 | 26.0% | 912 | 52 (5.7%) |
| Every field | 1,233 | 0.96 | 64.9% | 433 | 2 (0.5%) |
| Without `item_quantity_total` | 1,176 | 0.90 | 7.8% | 1,084 | 68 (6.3%) |

"Wrong" means different from the CORD label. The second count is a sensitivity check added
after looking at the errors, test split included: CORD often leaves `item_quantity_total`
unlabelled.

Of the 77 wrong fields, 19 differ from a labelled value and 58 have no matching top-level
label. 37 of those 58 are values CORD labels inside a parent item (`menu.sub`): the model
copied them correctly and returned them as rows of their own. 2 are correct line totals that
CORD labels as `menu.itemsubtotal`, which this benchmark does not read: counted as right, they
would give 75 wrong fields at 0.90. The other 19 were not sorted by cause and can be extraction
errors, gaps in the labels or gaps in this benchmark. Nobody checked them against the images.

Menu rows are paired in order so that as many fields as possible agree, which favours the
model. Pairing them by position instead gives 105 wrong fields at 0.90 and 15 at 0.96.

## Calibration error (ECE, 95% interval over receipts)

| Score | Every field | Without `item_quantity_total` |
| --- | --- | --- |
| Rule score in `provenance.py` | 0.034 [0.012, 0.072] | 0.023 [0.010, 0.060] |
| The model's own number | 0.036 [0.017, 0.075] | 0.028 [0.016, 0.067] |
| Fitted mapping | 0.029 [0.017, 0.057] | 0.024 [0.016, 0.057] |

- The fitted mapping is not shown to be better than the rule score: the interval of the change
  includes zero in both counts ([-0.036, +0.035] and [-0.015, +0.024]). No mapping is shipped.
- The rule score is not shown to be better calibrated than the model's own number either
  (model minus rule [-0.005, +0.013] and [-0.005, +0.014]).

## What confidence does not catch

- 23 labelled values with no returned value: left empty, or in a row that was not returned.
- Different row counts: 8 of 100 test menus. Confidence is per field, so check row counts separately.

## Limits

- One model, one run, receipts only. Other models and document types need their own run.
- The text is CORD's transcription, so OCR errors are not included.
