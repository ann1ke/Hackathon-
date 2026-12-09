# Redraw rounds: what the fallback costs

Fast engine, DUO's data, 50,000 rows, seed 2834727. Violations and S_pMSE from DUO's rulecheck (`rulecheck.evaluate`). Written by `benchmarks/rounds_sweep.py`. The engine's default is 100.

| Max redraw rounds | Invalid at first draw | Fixed by redraws | Fixed by fallback | Infeasible | Rounds used | Violating rows | S_pMSE mean | S_pMSE median | S_pMSE max | Seconds |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 991 | 0 | 991 | 0 | 0 | 0 | 24.22 | 26.07 | 60.77 | 8.4 |
| 1 | 980 | 720 | 260 | 0 | 1 | 0 | 24.35 | 26.40 | 60.77 | 8.0 |
| 10 | 950 | 858 | 92 | 0 | 10 | 0 | 24.35 | 26.92 | 60.92 | 8.2 |
| 50 | 950 | 863 | 87 | 0 | 50 | 0 | 24.35 | 26.92 | 60.92 | 8.3 |
| 100 | 950 | 863 | 87 | 0 | 100 | 0 | 24.35 | 26.92 | 60.92 | 9.3 |
| 500 | 950 | 863 | 87 | 0 | 500 | 0 | 24.36 | 26.92 | 60.92 | 13.1 |

Counts are added up over the columns where a rule is enforced; a row can be counted at more than one column. Times include fitting and are from one run on one machine.
