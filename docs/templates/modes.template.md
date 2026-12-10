# Synthesis modes: fast, hybrid, max_fidelity

One function, three trade-offs between quality and cost. Every mode returns rows that satisfy every rule, and no
mode returns an exact copy of a real record (nor, on data like DUO's, a near-copy).

```python
import pandas as pd
from synthpop_constraints import synthesise

data = pd.read_csv("data/Synthetic_Homicide.csv")
synthetic, report = synthesise(data, "examples/homicide/rules.toml", mode="max_fidelity", n=50_000, seed=2834727)
report["rows_with_violation"]        # 0
report["privacy"]                    # exact copies (0), copies removed, near-copies, distance to closest record
```

There is one entry point, `synthpop_constraints.api.synthesise`, the same one the Streamlit app uses. `fast` is
registered there; `hybrid` and `max_fidelity` are registered through its `register_mode` in
[modes.py](../src/synthpop_constraints/modes.py), so the app lists all three.

Every number in this document is filled in from generated result files
(`results/modes/runs.json`, `hybrid_runs.json`, `experiments.json`, `students.json`, `results/hybrid_pool.csv`) by `benchmarks/render_modes_doc.py`.

## Result in short

50,000 synthetic rows, DUO's rulecheck and pairwise S_pMSE, 5 seeds on all 1,291 rows and 5 holdout splits.
Full tables with every run: [results/modes/benchmark.md](../results/modes/benchmark.md). Output of DUO's own
`scripts/evaluate.py` for seed 2834727: [results/modes/official_evaluate.md](../results/modes/official_evaluate.md).

| | S_pMSE mean, seed 2834727 | S_pMSE mean, 5 seeds | violating rows | `rulecheck --strict` | exact copies per 50,000 | near-copies per 50,000 | closest-record distance, 5th pct | S_pMSE on holdout | seconds | peak memory |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| baseline (synthpop-py defaults, no rules) | @@baseline.first@@ | @@baseline.mean@@ | @@baseline.viol@@ per run | fails | @@baseline.exact@@ | @@baseline.near@@ | @@baseline.p05@@ | @@baseline.hold@@ | @@baseline.sec@@ | @@baseline.mem@@ MB |
| `fast` | @@fast.first@@ | @@fast.mean@@ | 0 | passes | @@fast.exact@@ | @@fast.near@@ | @@fast.p05@@ | @@fast.hold@@ | @@fast.sec@@ | @@fast.mem@@ MB |
| `hybrid` | @@hybrid.first@@ | @@hybrid.mean@@ | 0 | passes | @@hybrid.exact@@ | @@hybrid.near@@ | @@hybrid.p05@@ | @@hybrid.hold@@ | ≈ @@hybrid.sec_est@@ | ≈ @@hybrid.mem@@ MB |
| **`max_fidelity`** | **@@max_fidelity.first@@** | **@@max_fidelity.mean@@** | **0** | passes | **@@max_fidelity.exact@@** | @@max_fidelity.near@@ | @@max_fidelity.p05@@ | @@max_fidelity.hold@@ | @@max_fidelity.sec@@ | @@max_fidelity.mem@@ MB |
| rejected: CART proposal calibration (the "8.38" run) | @@calibrated_cart.first@@ | @@calibrated_cart.mean@@ | 0 | passes | @@calibrated_cart.exact@@ | @@calibrated_cart.near@@ | @@calibrated_cart.p05@@ | @@calibrated_cart.hold@@ | @@calibrated_cart.sec@@ | @@calibrated_cart.mem@@ MB |

Exact copies: synthetic rows equal to a real row in all columns. Near-copies: rows that differ from a real row in
exactly one column. Closest-record distance: Gower distance, higher = further from the real records. Holdout: fit on
half of the rows, score against the other half (lower is better; only compare holdout scores with each other).

The `hybrid` row was measured later than the other rows and on another machine (macOS, Python 3.14, pandas 3.1.2;
`results/modes/hybrid_runs.json`, same seeds, splits and scripts), so small differences with the other rows are
environment. Its time is `max_fidelity`'s time × @@pair.slow@@, the ratio measured in the paired run below. The paired
comparison with `max_fidelity` on one runner is [results/hybrid_pool.csv](../results/hybrid_pool.csv): S_pMSE
@@pair.hybrid.full@@ against @@pair.mf.full@@ (5 seeds), holdout @@pair.hybrid.hold@@ against @@pair.mf.hold@@ (5 splits).

- **No exact copies, and here no near-copies.** `synthesise()` replaces every row that equals a real record, in
  every mode, and also every row that differs from a real record in only one column when such rows are rare
  (see [No exact copies](#no-exact-copies)). The baseline and the rejected configuration are shown as they come.
- **`hybrid` has the lowest S_pMSE against the original data:** @@hybrid.mean0@@ against @@max_fidelity.mean0@@ for `max_fidelity`, @@fast.mean0@@ for `fast` and @@baseline.mean0@@ for the baseline, with 0 violations and 0 copies.
- **`max_fidelity` is the best on unseen data:** mean holdout S_pMSE @@max_fidelity.hold0@@ against @@baseline.hold0@@ for the baseline. `hybrid` is about @@pair.hold_worse@@% worse than `max_fidelity` there (in @@pair.hold_worse_splits@@ of @@pair.splits@@ paired splits) and closer to the real records: part of its gain is fitting this sample. See [Evidence](#evidence) and the limitations.
- **Still rejected:** the configuration behind the earlier 8.38. It has the lowest official score in the table and
  the worst holdout score, the most copies and the smallest distance to real records.

## How to read S_pMSE here

The official setting compares 50,000 synthetic rows with 1,291 original rows. In that setting the metric measures how
closely the synthetic data follows *this particular sample*, including its random noise. Resampling the original rows
themselves (pure copying) scores about @@copy.train@@ in our holdout control, the best possible value, and
@@copy.hold0@@ against rows it has not seen. Most two-way tables are sparse (25 × 25 bins for two numeric columns is 625
cells for 1,291 rows), and whether a cell holds one or three original rows is largely chance.

So a lower official S_pMSE only counts as better when the same generator, fitted on half of the data, is not worse
against the other half, and is not closer to the records it saw. Every candidate was measured that way.

## What each mode does

**`fast`**: the engine: synthpop-py's sequential CART with the rules enforced inside each column's synthesis method
(redraw from the same leaf, derived columns computed, rule features).

**`max_fidelity`, `hybrid`** add *calibration by selection*
([calibration.py](../src/synthpop_constraints/calibration.py)) after the engine:

1. The engine generates a pool of rule-valid rows: 8 × n.
2. Every column is binned with bins learned from the original data. For every column and every pair of columns the
   original rows per cell are counted: the selection step uses these one- and two-way tables, nothing else.
3. Each pool row gets a weight; the weights are adjusted table by table until the weighted pool has the original
   share per cell (raking).
4. **Sparse cells are not fitted one by one.** Two-way cells with fewer original rows than a threshold (10 in both
   modes), including cells that are empty in the original, share one target: their total.
5. **Privacy guard.** One more table is raked: the distance of each pool row to its closest original record, in bins,
   with the *pool's own* shares as target. The selected rows are then as far from real records as the rows of the
   engine itself. A pool row equal to a real record gets weight 0, and so does a near-copy when near-copies are rare.
6. n rows are drawn without replacement, stratified by the guard bins.

| | pool | engines for the pool | sparse-cell threshold | raking passes |
|---|---|---|---:|---:|
| `max_fidelity` | 8 × n | half CART leaf size 5, half CART leaf size 20 | 10 | 16 |
| `hybrid` | 8 × n | 37.5% CART leaf size 5, 37.5% CART leaf size 20, 25% `CalibratedCart` | 10 | 16 |

**Why `max_fidelity` works.** Trees with larger leaves average over more original rows: their rows are further from
any single real record and generalise better, but follow the original tables less closely. Used alone they do not
improve the official score (see the experiments). Mixed into the pool they do two things. The pool becomes more
varied, so the selection finds rows for more cells of the original tables. And the pool as a whole is further from the
real records, which is the level the privacy guard holds the selection to. That headroom is what allows the lower
threshold of 10: with the usual trees alone, threshold 10 fits better but is worse on holdout (rejected below);
with the mixed pool it is better on both.

**What `hybrid` adds.** A quarter of the pool comes from `CalibratedCart`
([calibrated.py](../src/synthpop_constraints/calibrated.py)): per row it draws 8 CART proposals and keeps the one
that moves the two-way tables with the earlier columns towards the original data. The pool size stays 8 × n, and
the same selection step with the same privacy guard follows. Those rows already follow the original tables closely,
so the selection has more rows to choose from in the cells that count. Used alone this engine copies real records
and overfits ([rejected below](#why-the-838-configuration-stays-rejected)); in the pool its copies and near-copies
get weight 0 like any other. What remains is measurable: `hybrid` fits the sample more closely than `max_fidelity`,
is somewhat worse on holdout and somewhat closer to the real records (about where `fast` is).

What the construction guarantees, whatever the data:

- **Rules:** the selection keeps or drops whole rows the engine generated; row-level rules hold for any subset.
  Nothing is edited. `synthesise` still checks the returned rows, and the benchmark runs `rulecheck --strict`.
- **No real rows, no new values:** every returned row was generated by the engine and differs from every real record.
- **Bounded:** a pool row is kept at most once.
- **Option B:** synthpop-py is not modified; leaf sizes are set with its own `tune_cart`.
- **Generic:** no column name, value or rule of a dataset appears in the code (see [Second dataset](#second-dataset)).

## No exact copies

Sequential CART draws observed values, so now and then a synthetic row equals a real record in every column.
`synthesise()` now removes those rows in every mode and replaces them with newly generated rows of the same mode
(`remove_exact_copies` in [api.py](../src/synthpop_constraints/api.py)); a mode that can only produce copies is refused
with an error. In the selection modes a pool row that equals a real record already has weight 0.
The report says how many rows were replaced (`report["privacy"]["exact_copies_removed"]`), and the app shows the
privacy results next to those of plain synthpop-py.

In the benchmark (5 seeds, 50,000 rows): copies removed per run: `fast` @@fast.removed@@, `hybrid` @@hybrid.removed@@,
`max_fidelity` @@max_fidelity.removed@@. Exact copies left: 0 in every run of
every mode (@@mode_copies_total@@ in total over all @@mode_runs@@ mode runs). Plain synthpop-py: @@baseline.exact@@ per run;
the rejected configuration: @@calibrated_cart.exact@@.

**Near-copies.** A near-copy differs from a real record in exactly one column
(`privacy.closest_record_distance(..., mismatches=True)`). We found that our own engine produced about twice as many
near-copies as plain synthpop-py in the benchmark run made just before this change
(`fast`: @@prev.fast.near@@ in @@prev.fast.rows@@ measured rows; plain synthpop-py: @@prev.baseline.near@@ in @@prev.baseline.rows@@;
kept as `results/modes/runs_before_near_copy_exclusion.json`). A likely reason, which we did not verify: the
age difference is derived from the two ages, so a row that matches a real record on the ages matches it on the
difference as well, where plain synthpop-py usually gets the difference wrong. That was true for every mode, including `fast` as merged earlier. So near-copies are now treated like exact copies:
they are replaced, in every mode, **when copies and near-copies together are at most 1% of the generated rows**
(`privacy.disclosive_rows`). Above that share, resembling a real row is a normal property of the data (few or coarse
columns) and near-copies are only counted and reported.

In the benchmark: near-copies removed per run: `fast` @@fast.near_removed@@, `hybrid` @@hybrid.near_removed@@,
`max_fidelity` @@max_fidelity.near_removed@@ (for the selection modes this
is 0 because such pool rows already have weight 0). Near-copies left, counted on 20,000 rows of each of the
@@mode_runs@@ mode runs: @@mode_near_total@@. Plain synthpop-py: @@baseline_near_total@@ in its @@baseline_runs@@ runs.

## Evidence

### Holdout: fit on half of the original rows

645 training rows, 50,000 synthetic rows, scored against the half the generator saw and the half it did not. Mean over
5 random splits:

| | S_pMSE vs train half | S_pMSE vs holdout half |
|---|---:|---:|
| baseline (synthpop-py defaults) | @@baseline.train@@ | @@baseline.hold@@ |
| `fast` | @@fast.train@@ | @@fast.hold@@ |
| `hybrid` | @@hybrid.train@@ | @@hybrid.hold@@ |
| `max_fidelity` | @@max_fidelity.train@@ | @@max_fidelity.hold@@ |
| rejected: CART proposal calibration | @@calibrated_cart.train@@ | @@calibrated_cart.hold@@ |
| control: resampled training rows (pure copying) | @@copy.train@@ | @@copy.hold@@ |

`max_fidelity` is below the baseline on holdout in
@@mf_hold_wins_base@@ of 5. The settings of `max_fidelity` were chosen on five development splits (1901, 7, 11, 22, 33),
two of which are in this benchmark. On the three splits that were never used for any choice (99, 2024, 555):
`max_fidelity` @@max_fidelity.hold_u@@, `hybrid` @@hybrid.hold_u@@,
`fast` @@fast.hold_u@@, baseline @@baseline.hold_u@@, CART proposal calibration @@calibrated_cart.hold_u@@.

`hybrid` against `max_fidelity`, paired on one runner (GitHub Actions, the same seed, split and pool size per pair;
@@pair.runs@@ runs in [results/hybrid_pool.csv](../results/hybrid_pool.csv), written by `benchmarks/hybrid_pool.py`):

| calibrated share of the pool | S_pMSE, all rows (5 seeds) | S_pMSE vs train half (5 splits) | S_pMSE vs holdout half | seconds |
|---|---:|---:|---:|---:|
| 0% (`max_fidelity`) | @@pair.mf.full@@ | @@pair.mf.train@@ | @@pair.mf.hold@@ | @@pair.mf.sec@@ |
| 10% | @@pair.p10.full@@ | @@pair.p10.train@@ | @@pair.p10.hold@@ | @@pair.p10.sec@@ |
| 25% (`hybrid`) | @@pair.hybrid.full@@ | @@pair.hybrid.train@@ | @@pair.hybrid.hold@@ | @@pair.hybrid.sec@@ |

The more calibrated rows, the better the score against the data the generator saw and the worse against the data
it did not: `hybrid` is worse than `max_fidelity` on holdout in @@pair.hold_worse_splits@@ of @@pair.splits@@ splits
(@@pair.hold_worse@@% on average). By the yardstick of this document that part of its gain is overfitting. It is still
offered, because its holdout score is about that of the baseline and better than `fast`, and its output has no
copies, no near-copies and no violations (@@pair.bad@@ over all @@pair.runs@@ runs). Shares above 25% were not measured.

### Privacy signals on the same holdout runs

Per 50,000 rows, mean over 5 splits; "train" = records the generator saw, "holdout" = records it did not.
"Closer to train": share of synthetic rows closer to a training record than to any holdout record; a generator that
leaks nothing gives 50%.

| | exact copies, train / holdout | near-copies, train / holdout | closest-record distance 5th pct, train / holdout | median, train / holdout | closer to train |
|---|---:|---:|---:|---:|---:|
| baseline (synthpop-py defaults) | @@baseline.exact_th@@ | @@baseline.near_th@@ | @@baseline.p05_th@@ | @@baseline.med_th@@ | @@baseline.closer@@ |
| `fast` | @@fast.exact_th@@ | @@fast.near_th@@ | @@fast.p05_th@@ | @@fast.med_th@@ | @@fast.closer@@ |
| `hybrid` | @@hybrid.exact_th@@ | @@hybrid.near_th@@ | @@hybrid.p05_th@@ | @@hybrid.med_th@@ | @@hybrid.closer@@ |
| `max_fidelity` | @@max_fidelity.exact_th@@ | @@max_fidelity.near_th@@ | @@max_fidelity.p05_th@@ | @@max_fidelity.med_th@@ | @@max_fidelity.closer@@ |
| rejected: CART proposal calibration | @@calibrated_cart.exact_th@@ | @@calibrated_cart.near_th@@ | @@calibrated_cart.p05_th@@ | @@calibrated_cart.med_th@@ | @@calibrated_cart.closer@@ |
| control: pure copying | @@copy.exact_th@@ | @@copy.near_th@@ | @@copy.p05_th@@ | @@copy.med_th@@ | @@copy.closer@@ |

Near-copies are measured on 20,000 sampled rows per run and scaled to 50,000. The modes remove them (see above);
the baseline and the rejected configuration are shown as they come.

### Cost

Seed 2834727, all rows, each run alone in its own process (a 10-core Mac with 24 GB, one BLAS thread):
`fast` @@fast.sec@@ s / @@fast.mem@@ MB,
`max_fidelity` @@max_fidelity.sec@@ s /
@@max_fidelity.mem@@ MB (baseline @@baseline.sec@@ s / @@baseline.mem@@ MB). `max_fidelity` takes about @@mf_slow@@ times as
long as `fast`; `hybrid` takes about @@pair.slow@@ times as long as `max_fidelity` (paired run). Time and memory grow
linearly with n × pool size.

### Second dataset

`python benchmarks/second_dataset.py` runs every mode on the artificial pupils data of `examples/students`
(@@stu._settings.original_rows@@ rows, @@stu._settings.columns@@ columns; @@stu._settings.rows@@ synthetic rows, one run per mode, so a
check and not a benchmark):

| | S_pMSE mean | violating rows | exact copies | copies removed | near-copies (% of measured rows) | near-copies removed |
|---|---:|---:|---:|---:|---:|---|
| baseline (synthpop-py defaults) | @@stu.baseline.spmse_mean@@ | @@stu.baseline.rows_with_violation@@ | @@stu.baseline.exact_copies@@ | not removed | @@stu.baseline.near_copy_percentage@@ | not removed |
| `fast` | @@stu.fast.spmse_mean@@ | @@stu.fast.rows_with_violation@@ | @@stu.fast.exact_copies@@ | @@stu.fast.exact_copies_removed@@ | @@stu.fast.near_copy_percentage@@ | @@stu.fast.near_copies_excluded@@ |
| `hybrid` | @@stu.hybrid.spmse_mean@@ | @@stu.hybrid.rows_with_violation@@ | @@stu.hybrid.exact_copies@@ | @@stu.hybrid.exact_copies_removed@@ | @@stu.hybrid.near_copy_percentage@@ | @@stu.hybrid.near_copies_excluded@@ |
| `max_fidelity` | @@stu.max_fidelity.spmse_mean@@ | @@stu.max_fidelity.rows_with_violation@@ | @@stu.max_fidelity.exact_copies@@ | @@stu.max_fidelity.exact_copies_removed@@ | @@stu.max_fidelity.near_copy_percentage@@ | @@stu.max_fidelity.near_copies_excluded@@ |

This dataset has few, coarse columns, so many legitimate combinations coincide with a real row and plain synthpop-py
reproduces real rows often. Read the table as it is: it shows what "no exact copies" costs or changes on such data,
and that near-copies are too common here to be excluded ("near-copies removed": False). Two things do not look
good here and we say so: removing the copies costs `fast` a large part of its S_pMSE, and the share of near-copies of
the modes is not below that of plain synthpop-py (compare the last-but-one column; replaced copies tend to become
near-copies). On data like this the copy rules are the wrong tool. See the limitations.

## Why the 8.38 configuration stays rejected

Rejected as a mode of its own; `hybrid` uses it for a quarter of a pool that then passes the selection step.

`CalibratedCart` (8 CART proposals per row, 7 calibration passes; `results/quality/`) scores
@@calibrated_cart.first@@ at seed 2834727 and @@calibrated_cart.mean@@ over 5 seeds with 0 violations. Measured like
every other candidate:

- **Exact copies:** @@calibrated_cart.exact0@@ per 50,000 rows on the full data (plain synthpop-py: @@baseline.exact0@@).
  Fitted on half of the data it reproduces @@calibrated_cart.exact_train0@@ training rows per 50,000 and
  @@calibrated_cart.exact_hold0@@ holdout rows.
- **Distance to the closest record:** 5th percentile @@calibrated_cart.p05_train0@@ for training records against
  @@baseline.p05_train0@@ for plain synthpop-py; @@calibrated_cart.closer@@ of its rows are closer to a training record
  than to any holdout record (plain synthpop-py: @@baseline.closer@@).
- **Holdout:** @@calibrated_cart.hold0@@ against @@fast.hold0@@ for `fast` (@@cc_hold_worse@@% worse).

It calibrates every cell of every two-way table, including cells with one or two original rows, so it learns the
sample's noise. On its own it is not registered as a mode and does not appear in the app; `modes.run_profile` with
`Profile(proposals=8)` reproduces it.

## What we tried: what worked and what did not

All development experiments are in [results/modes/experiments.md](../results/modes/experiments.md) (generated by
`benchmarks/experiments.py`; 50,000 rows, seed 2834727, official score on all rows and holdout as the mean over the
development splits). The 4x development reference on the same splits: official @@exp.pool4_reference.official@@, holdout @@exp.pool4_reference.holdout@@,
closest-record distance (5th pct, train half) @@exp.pool4_reference.dcr@@.

| Tried | Official S_pMSE | Holdout | Closest-record distance | Verdict |
|---|---:|---:|---:|---|
| Lower sparse-cell threshold, usual trees: 10 | @@exp.m10.official@@ | @@exp.m10.holdout@@ | @@exp.m10.dcr@@ | Rejected: fits better, worse on holdout. |
| Threshold 5 | @@exp.m5.official@@ | @@exp.m5.holdout@@ | @@exp.m5.dcr@@ | Rejected: overfits. |
| Threshold 10 with a pool of 8 × n | @@exp.o8_L5_m10.official@@ | @@exp.o8_L5_m10.holdout@@ | @@exp.o8_L5_m10.dcr@@ | Rejected: a good official score, bought on holdout. |
| Sparse cells in tiers (0-2, 3-9, 10-29 rows), each with its own target | @@exp.t3_10.official@@ | @@exp.t3_10.holdout@@ | @@exp.t3_10.dcr@@ | Did not work: worse on both. |
| Four tiers (0, 1-2, 3-9, 10-29) | @@exp.t1_3_10.official@@ | @@exp.t1_3_10.holdout@@ | @@exp.t1_3_10.dcr@@ | Broken: a zero target for unseen cells empties most of the pool; the scores are not comparable. |
| Engine with smaller leaves (3) | @@exp.leaf3.official@@ | @@exp.leaf3.holdout@@ | @@exp.leaf3.dcr@@ | Rejected: closer to the real records, worse on holdout. |
| Engine with larger leaves (10), threshold 30 | @@exp.leaf10.official@@ | @@exp.leaf10.holdout@@ | @@exp.leaf10.dcr@@ | Safer and better on holdout, but a worse official score. |
| Larger leaves (20), threshold 20 | @@exp.L20_m20.official@@ | @@exp.L20_m20.holdout@@ | @@exp.L20_m20.dcr@@ | Same: the safest pool, no gain on the official score. |
| Larger leaves (10), threshold 10, pool 8 × n | @@exp.o8_L10_m10.official@@ | @@exp.o8_L10_m10.holdout@@ | @@exp.o8_L10_m10.dcr@@ | Works, but the mixed pool is better on both scores. |
| Mixed pool, leaves 5 + 20, threshold 10, pool 4 × n | @@exp.mix5_20_m10.official@@ | @@exp.mix5_20_m10.holdout@@ | @@exp.mix5_20_m10.dcr@@ | Works: beats the 4x development reference on all three at the same pool size. |
| **Mixed pool, leaves 5 + 20, threshold 10, pool 8 × n (`max_fidelity`)** | **@@exp.mix5_20_o8_m10.official@@** | @@exp.mix5_20_o8_m10.holdout@@ | @@exp.mix5_20_o8_m10.dcr@@ | Chosen: the best official score among the settings that pass every check on all five splits. |
| Mixed pool, threshold 5, pool 8 × n | @@exp.mix5_20_o8_m5.official@@ | @@exp.mix5_20_o8_m5.holdout@@ | @@exp.mix5_20_o8_m5.dcr@@ | Rejected: no better official score and worse on holdout (@@exp.mix5_20_o8_m5.splits@@ of 5 splits finished). |
| Mixed pool, leaves 3 + 20 | @@exp.mix3_20_o6_m10.official@@ | @@exp.mix3_20_o6_m10.holdout@@ | @@exp.mix3_20_o6_m10.dcr@@ | Rejected: closer to the real records than the 4x development reference (@@exp.mix3_20_o6_m10.splits@@ of 5 splits finished). |
| Mixed pool, leaves 5 + 10 + 20, pool 6 × n | @@exp.mix5_10_20_o6_m10.official@@ | @@exp.mix5_10_20_o6_m10.holdout@@ | @@exp.mix5_10_20_o6_m10.dcr@@ | Works; a cheaper alternative, slightly behind the chosen setting. |
| CART proposal calibration (the 8.38 run) | @@calibrated_cart.mean0@@ | @@calibrated_cart.hold0@@ (benchmark splits) | @@calibrated_cart.p05_train0@@ | Rejected: copies and overfits. |

Not done: the last experiment round was stopped early to leave time for the final benchmark, so some mixed-pool
variants have results on fewer than five development splits (the column "dev splits" in experiments.md). None of
them was chosen. Mixed pools with other leaf sizes and more than two plain engines at 8 × n were not explored.

## Limitations

- **The selection step uses one- and two-way tables of the original data, the same kind of table the official metric
  scores.** A better official score is expected and proves little by itself; the holdout result is the check.
- **`max_fidelity` was chosen by looking at holdout results.** Its settings were picked among about 35 candidates on
  five development splits, which is a mild form of fitting to those splits. The three untouched splits are the
  independent check; they are three splits of one dataset of 1,291 rows, so the margin there is indicative, not proof.
- **`hybrid` does not pass the holdout check against `max_fidelity`.** It scores lower against the original data
  and higher (worse) against unseen data, and its rows are closer to the records it saw (closest-record distance,
  share closer to train; see the tables). Choose it when the official score is what counts, `max_fidelity` when
  generalisation and distance to the real records count. The share of 25% is the largest of the two that were
  measured (10% and 25%), not a tuned value.
- **"No exact copies" always holds; "no near-copies" only where they are rare.** The 1% limit is a choice, not a
  derived value. On data with few or coarse columns (the students example) plausible rows often coincide with a real
  row: near-copies are then kept and reported, a copy-free output says little about privacy, and removing copies
  changes the distribution. On such data, also consider whether a row-level copy is a meaningful risk at all.
- **A near-copy is defined by one differing column.** A row that differs from a real record in two columns, or in
  one column by a tiny amount and another by a tiny amount, is not caught by this rule; the distance to the closest
  record is the signal for those.
- **The development experiments were run before near-copies were excluded** (and the threshold experiments with the
  usual trees before exact copies were excluded). That changes a few rows in 50,000; the final benchmark is run with
  the released code.
- **Removing copies changes the distribution a little:** combinations that occur in the real data are slightly
  under-represented. On the homicide data this concerns a handful of rows in 50,000.
- **Privacy is measured, not proven.** Exact copies, near-copies and distance to the closest record are signals; there
  is no formal guarantee such as differential privacy for any mode or for synthpop-py itself. More than half of the
  rows of every generator here are closer to a training record than to a holdout record: sequential CART carries
  information about its sample. Other attacks, such as attribute inference from rare combinations, are not measured.
- **The official score of `max_fidelity` is not the lowest achievable**: `hybrid` and the rejected configuration score lower, and
  copying scores about 1. We stop where the holdout and privacy measurements stop supporting further gains.
- **Cost:** `max_fidelity` generates 8 × n rows from two fitted engines and computes distances from every pool row to
  every original row. For large originals that step would need an index or a sample.
- **Only one- and two-way tables are calibrated.** Higher-order structure is whatever CART produced.
- **Selection is a step after `generate`,** not inside synthpop-py's column loop; the output is no longer exactly
  "CART restricted to valid values".
- **One dataset, one machine, settings chosen on this dataset.** The method ran unchanged on the students example,
  but leaf sizes 5 + 20 and threshold 10 were only validated here. On other data repeat the holdout check:
  `python benchmarks/benchmark_modes.py --one max_fidelity --split 1`.
- **Environment:** baseline numbers differ slightly between environments (this machine: @@baseline.first@@).

## Reproduce

```bash
export ONEGOV3_REPO=/path/to/onegov3-synthpop-py
python benchmarks/benchmark_modes.py --challenge "$ONEGOV3_REPO" --workers 6   # 5 seeds + 5 holdout splits per method
python benchmarks/second_dataset.py                                            # the students check
python benchmarks/hybrid_pool.py 2834727 full                                  # hybrid against max_fidelity, paired (see the script)
python benchmarks/experiments.py --challenge "$ONEGOV3_REPO"                   # optional: all development experiments
python benchmarks/render_modes_doc.py                                          # fill this document and the README block
pytest                                                                         # includes the app's mode list and privacy panel
```
