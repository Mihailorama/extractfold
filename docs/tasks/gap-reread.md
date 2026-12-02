---
purpose: "Fill cells the model dropped in otherwise dense columns"
status: "DONE"
priority: "P1"
created: "2026-12-02"
---

# Feature: gap re-read

## Problem
On long tables extraction models drop about one cell in a thousand although the source
text holds the value.

## Proposed Solution
`extractfold.gaps.reread_gaps(rows, text, llm)`: find empty cells of dense columns
(>=90% filled, >=5 rows), ask the injected `llm(messages)` once for all gap rows, keep a
value only when it occurs in the normalised text and the cell is empty. Any failure
returns the input rows.

## Affected Files
- `src/extractfold/gaps.py` - new module
- `src/extractfold/__init__.py` - export `reread_gaps`

## Test Plan
- [x] dense/technical column detection, minimum row count
- [x] normalised value matching (spaces, comma decimals, case)
- [x] merge fills only gaps with values present in the text
- [x] one call; provider failure and unparseable answer keep the rows

```bash
pytest tests/text/test_gaps.py -v
```

## Edge Cases
- Text over `MAX_TEXT_CHARS` is skipped; more than `MAX_GAP_ROWS` gap rows are capped.

## Out of Scope
- Wiring into `extract_rows_chunked` (it takes an engine, not an LLM callable).
