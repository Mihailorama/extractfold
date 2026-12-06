# `extract_tables` on the КС-2 / КС-3 set

`python benchmarks/ks_tables_bench.py --model claude-haiku-5-5 --runs 3`, 2026-12-06, extractfold 97360f2.
Every document is read for all three tables (acts, act lines, КС-3 certificates).

| mode | run | acts | lines | certificates | cells right a/l/c | calls | tokens in | tokens out | s |
|---|---|---|---|---|---|---|---|---|---|
| tables | 1 | 3/3 | 5/5 | 1/1 | 1.00/1.00/1.00 | 4 | 5 207 | 2 210 | 10.0 |
| tables | 2 | 3/3 | 5/5 | 1/1 | 1.00/1.00/1.00 | 4 | 5 207 | 2 244 | 10.2 |
| tables | 3 | 3/3 | 5/5 | 1/1 | 1.00/1.00/1.00 | 4 | 5 207 | 1 997 | 9.6 |
| per-table | 1 | 4/3 | 5/5 | 1/1 | 0.89/1.00/1.00 | 12 | 11 469 | 4 146 | 25.4 |
| per-table | 2 | 3/3 | 5/5 | 1/1 | 1.00/1.00/1.00 | 12 | 11 469 | 3 808 | 23.4 |
| per-table | 3 | 4/3 | 5/5 | 3/1 | 0.89/1.00/1.00 | 12 | 11 469 | 4 580 | 30.3 |

Asked for one table only, the model fills it from a document of another type: the КС-3
certificate becomes a fourth act (runs 1 and 3), the acts become certificates (run 3).
Read once for every table, each document lands in its own table in all runs, with a third
of the calls, less than half the input tokens and less than half the time.
