## Result at the official settings (50,000 rows, seed 2834727)

The baseline, `fast` and `max_fidelity` columns come from the same benchmark run, on the same machine, with the same
input, seed and number of rows. The `hybrid` column was measured later on another machine with the same seed and rows
([results/modes/hybrid_runs.json](results/modes/hybrid_runs.json)); its counts are all 0 because DUO's rulecheck passes. Written by `benchmarks/benchmark_modes.py`, scored by DUO's own
`scripts/evaluate.py` on the exported CSV files ([results/modes/official_evaluate.md](results/modes/official_evaluate.md)).
`python -m rulecheck <file> --strict` exits with 0 for every mode.

@@official.table@@

| Provenance | |
|---|---|
| Code | commit `@@prov.commit@@` of this repository; challenge repository at `@@prov.challenge@@` |
| Input | `data/Synthetic_Homicide.csv`, SHA-256 `@@prov.sha256@@` |
| Environment | Python @@prov.python@@; @@prov.packages@@ |
| Platform | @@prov.platform@@ |
| Command | `@@prov.command@@` |

**About the baseline.** The baseline column is DUO's own baseline: 35,935 violating rows and S_pMSE mean 22.41,
exactly the numbers in DUO's [docs/baseline.md](https://github.com/govtechnl/onegov3-synthpop-py/blob/main/docs/baseline.md),
in the environment DUO documents (Python 3.13, synthpop-py 1.0.0, pandas 3.1.1, scikit-learn 1.9.1, numpy 2.5.5).
With other package versions the numbers shift slightly (on a macOS machine with pandas 3.1.2 and Python 3.14 the
baseline was 21.92), so always compare each mode with the baseline of the same run, as this table does.

## Modes: quality against cost

`synthesise(data, rules, mode="fast" | "hybrid" | "max_fidelity", n=None, seed=None)` returns
`(synthetic_df, report_dict)`. It is the one entry point in `synthpop_constraints.api`; the modes are registered
there with `register_mode`, so the app lists them. **No mode returns an exact copy of a real record**: such rows are
replaced by newly generated ones. Near-copies (one column differs from a real record) are replaced too when they are
rare, as on DUO's data. The report and the app show the privacy results (copies removed, near-copies, distance to
the closest real record).

`fast` is the core constraint-aware engine. The other modes let it generate a larger pool of rule-valid rows and keep the
rows that make the one- and two-way tables follow the original data, with a brake on overfitting and a guard that
keeps the distance to real records where the engine has it. `max_fidelity` builds half of its pool with smoother
trees, which makes it both more accurate and further from the real records. `hybrid` builds a quarter of the same
pool with calibrated trees: the lowest S_pMSE against the original data, at about @@pair.slow@@ times the time, and
about @@pair.hold_worse@@% worse than `max_fidelity` on unseen data.

| 50,000 rows, 5 seeds | S_pMSE mean | violating rows | exact copies | near-copies per 50,000 | closest-record distance (5th pct) | S_pMSE on unseen data (holdout) | seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (synthpop-py defaults) | @@baseline.mean0@@ | @@baseline.viol@@ | @@baseline.exact@@ | @@baseline.near@@ | @@baseline.p05@@ | @@baseline.hold0@@ | @@baseline.sec@@ |
| `fast` | @@fast.mean0@@ | **0** | **0** | @@fast.near@@ | @@fast.p05@@ | @@fast.hold0@@ | @@fast.sec@@ |
| `hybrid` | **@@hybrid.mean0@@** | **0** | **0** | @@hybrid.near@@ | @@hybrid.p05@@ | @@hybrid.hold0@@ | ≈ @@hybrid.sec_est@@ |
| `max_fidelity` | @@max_fidelity.mean0@@ | **0** | **0** | @@max_fidelity.near@@ | @@max_fidelity.p05@@ | **@@max_fidelity.hold0@@** | @@max_fidelity.sec@@ |

The `hybrid` row was measured in a separate run on another machine (`results/modes/hybrid_runs.json`); the paired
comparison with `max_fidelity` on one runner is in [results/hybrid_pool.csv](results/hybrid_pool.csv)
(S_pMSE @@pair.hybrid.full@@ against @@pair.mf.full@@, holdout @@pair.hybrid.hold@@ against @@pair.mf.hold@@).

Read this table with three things in mind:

- **The selection step uses the one- and two-way tables of the original data,** the same kind of table S_pMSE
  scores. The holdout result (fit on half of the rows, score on the other half) is the check against overfitting:
  `max_fidelity` is the best there, and `hybrid` buys part of its lower official score with a worse holdout score.
- **Near-copies** are removed only where copies and near-copies are rare (at most 1% of the rows); on data with few
  or coarse columns they are counted and reported instead.
- **These are signals, not a privacy guarantee.**

A configuration with a lower official score (@@calibrated_cart.mean0@@) exists and stays **rejected**: it makes
@@calibrated_cart.exact@@ exact copies per 50,000 rows and is @@cc_hold_worse@@% worse than `fast` on unseen data. What each
mode does, the evidence, what worked and what did not, and the limitations are in [docs/modes.md](docs/modes.md);
all runs are in [results/modes/benchmark.md](results/modes/benchmark.md) (`python benchmarks/benchmark_modes.py`).

