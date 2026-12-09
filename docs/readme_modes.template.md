## Modes: quality against cost

`synthesise(data, rules, mode="fast" | "balanced" | "high_fidelity", n=None, seed=None)` returns
`(synthetic_df, report_dict)`. It is the one entry point in `synthpop_constraints.api`; `balanced` and
`high_fidelity` are registered there with `register_mode`, so the app lists them next to `fast`.
`fast` is the engine described below. The other two generate a larger pool of rule-valid rows with the same engine
and keep the rows that make the one- and two-way tables follow the original data, with a brake on overfitting and a
guard that keeps the distance to real records where the plain engine has it.

| 50,000 rows, 5 seeds | S_pMSE mean | violating rows | S_pMSE on unseen data (holdout) | exact copies per 50,000 | seconds |
|---|---:|---:|---:|---:|---:|
| baseline (synthpop-py defaults) | @@baseline.mean0@@ | @@baseline.viol@@ | @@baseline.hold0@@ | @@baseline.exact@@ | @@baseline.sec@@ |
| `fast` | @@fast.mean0@@ | **0** | @@fast.hold0@@ | @@fast.exact@@ | @@fast.sec@@ |
| `balanced` | @@balanced.mean0@@ | **0** | @@balanced.hold0@@ | @@balanced.exact@@ | @@balanced.sec@@ |
| `high_fidelity` | **@@high_fidelity.mean0@@** | **0** | @@high_fidelity.hold0@@ | @@high_fidelity.exact@@ | @@high_fidelity.sec@@ |

Read this table with two things in mind:

- **Exact copies:** @@high_fidelity.exact@@ against @@baseline.exact@@ per 50,000 rows is within run-to-run noise (0 to 5 per run for every method).
  We do not claim fewer copies than synthpop-py's defaults.
- **The selection step uses the one- and two-way tables of the original data,** the same kind of table S_pMSE
  scores. The holdout result (fit on half of the rows, score on the other half) is the check against overfitting.

A configuration with a lower official score (@@calibrated_cart.mean0@@) exists on this branch and was **rejected**: measured on a
holdout it copies training records (@@calibrated_cart.exact@@ exact copies per 50,000 rows, against @@baseline.exact@@ for synthpop-py's defaults)
and is @@cc_hold_worse@@% worse on unseen data. What each mode does, the evidence, everything we tried and rejected, and the
limitations are in [docs/modes.md](docs/modes.md); all runs are in
[results/modes/benchmark.md](results/modes/benchmark.md) (`python benchmarks/benchmark_modes.py`).

