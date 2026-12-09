## Modes: quality against cost

`synthesise(data, rules, mode="fast" | "balanced" | "high_fidelity" | "max_fidelity", n=None, seed=None)` returns
`(synthetic_df, report_dict)`. It is the one entry point in `synthpop_constraints.api`; the modes are registered
there with `register_mode`, so the app lists them. **No mode returns an exact copy of a real record**: such rows are
replaced by newly generated ones. Near-copies (one column differs from a real record) are replaced too when they are
rare, as on DUO's data. The report and the app show the privacy results (copies removed, near-copies, distance to
the closest real record).

`fast` is the engine described below. The other modes let it generate a larger pool of rule-valid rows and keep the
rows that make the one- and two-way tables follow the original data, with a brake on overfitting and a guard that
keeps the distance to real records where the engine has it. `max_fidelity` builds half of its pool with smoother
trees, which makes it both more accurate and further from the real records.

| 50,000 rows, 5 seeds | S_pMSE mean | violating rows | exact copies | near-copies per 50,000 | closest-record distance (5th pct) | S_pMSE on unseen data (holdout) | seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (synthpop-py defaults) | @@baseline.mean0@@ | @@baseline.viol@@ | @@baseline.exact@@ | @@baseline.near@@ | @@baseline.p05@@ | @@baseline.hold0@@ | @@baseline.sec@@ |
| `fast` | @@fast.mean0@@ | **0** | **0** | @@fast.near@@ | @@fast.p05@@ | @@fast.hold0@@ | @@fast.sec@@ |
| `balanced` | @@balanced.mean0@@ | **0** | **0** | @@balanced.near@@ | @@balanced.p05@@ | @@balanced.hold0@@ | @@balanced.sec@@ |
| `high_fidelity` | @@high_fidelity.mean0@@ | **0** | **0** | @@high_fidelity.near@@ | @@high_fidelity.p05@@ | @@high_fidelity.hold0@@ | @@high_fidelity.sec@@ |
| `max_fidelity` | **@@max_fidelity.mean0@@** | **0** | **0** | @@max_fidelity.near@@ | @@max_fidelity.p05@@ | @@max_fidelity.hold0@@ | @@max_fidelity.sec@@ |

Read this table with three things in mind:

- **The selection step uses the one- and two-way tables of the original data,** the same kind of table S_pMSE
  scores. The holdout result (fit on half of the rows, score on the other half) is the check against overfitting.
- **Near-copies** are removed only where copies and near-copies are rare (at most 1% of the rows); on data with few
  or coarse columns they are counted and reported instead.
- **These are signals, not a privacy guarantee.**

A configuration with a lower official score (@@calibrated_cart.mean0@@) exists and stays **rejected**: it makes
@@calibrated_cart.exact@@ exact copies per 50,000 rows and is @@cc_hold_worse@@% worse than `fast` on unseen data. What each
mode does, the evidence, what worked and what did not, and the limitations are in [docs/modes.md](docs/modes.md);
all runs are in [results/modes/benchmark.md](results/modes/benchmark.md) (`python benchmarks/benchmark_modes.py`).

