# Historical baseline — separate early run

This note preserves an earlier baseline measurement (formerly `Table Values`). It is not the final matched benchmark. Compare modes using [official_evaluate.md](modes/official_evaluate.md).

Synthesis: 50000 rows, seed 2834727, 18.9 s
Versions: python 3.14.6, synthpop-py 1.0.0, pandas 3.1.2, scikit-learn 1.9.1, numpy 2.5.5

| Rule | Description | baseline |
|---|---|---:|
| 1 | Birth city lies in birth country | 312 (0.62%) |
| 2 | Age difference matches both ages | 35,529 (71.06%) |
| 3.1 | Previous crime not after current crime | 290 (0.58%) |
| 3.2 | Release not before current crime | 382 (0.76%) |
| 4 | Max 10 years; empty if unsolved | 0 (0.00%) |
| 5 | Minors max 5 years, with exception | 111 (0.22%) |
| 6.1 | No evidence if unsolved | 0 (0.00%) |
| 6.2 | Bullets/ballistics only with firearm | 0 (0.00%) |
| 6.3 | No confession if mentally disturbed | 15 (0.03%) |
| 6.4 | Confession only if record complete | 197 (0.39%) |
| | **Rows with at least 1 violation** | 35,918 (71.84%) |
| | Number of rows | 50,000 |
| | S_pMSE mean (lower is better) | 22.35 |
| | S_pMSE median (lower is better) | 24.31 |
| | S_pMSE maximum (lower is better) | 59.30 |


