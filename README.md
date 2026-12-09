# Hackathon- With Annike, Rayane, Bastian and Lukasz

# synthpop-constraints

User-defined business rules for [synthpop-py](https://github.com/duonl/synthpop-py), enforced **during synthesis**.
Built for OneGov hackathon #3 (challenge 3, DUO). Licence: EUPL-1.2.

Rules go in as configuration (TOML/JSON) or through a small Python API. Out comes a regular synthpop-py
`Synthesiser`. synthpop-py itself is not changed: the engine only uses its extension points
`column_order`, `special_syn_method` and `BaseSynthMethod`.

```python
import pandas as pd
from synthpop_constraints import RuleSet, constrained_synthesiser, enforcement_report

orig = pd.read_csv("data/Synthetic_Homicide.csv")
rules = RuleSet.from_file("examples/homicide/rules.toml")

synth = constrained_synthesiser(rules, orig, random_seed=2834727)   # a synthpop.Synthesiser
syn = synth.fit(orig).generate(50_000)

rules.check(syn)              # violations per rule (works on any dataset, also without synthesis)
enforcement_report(synth)     # what was done per column: resampled, fallback, infeasible
```

## Result at the official settings (50,000 rows, seed 2834727)

Measured with DUO's `scripts/evaluate.py` (rulecheck + pairwise S_pMSE). The full table is in
[results/official_comparison.md](results/official_comparison.md).

| Rule | baseline (synthpop-py defaults) | **rules during synthesis (ours)** | discard violating rows |
|---|---:|---:|---:|
| 1 Birth city lies in birth country | 297 | **0** | 0 |
| 2 Age difference matches both ages | 35,499 | **0** | 0 |
| 3.1 Previous crime not after current crime | 302 | **0** | 0 |
| 3.2 Release not before current crime | 348 | **0** | 0 |
| 4 Max 10 years; empty if unsolved | 0 | **0** | 0 |
| 5 Minors max 5 years, with exception | 124 | **0** | 0 |
| 6.1 No evidence if unsolved | 0 | **0** | 0 |
| 6.2 Bullets/ballistics only with firearm | 0 | **0** | 0 |
| 6.3 No confession if mentally disturbed | 15 | **0** | 0 |
| 6.4 Confession only if record complete | 210 | **0** | 0 |
| **Rows with at least 1 violation** | 35,862 (71.7%) | **0** | 0 |
| S_pMSE mean / median / max (lower is better) | 21.92 / 23.55 / 54.86 | **24.32 / 26.75 / 58.43** | 114.89 / 51.51 / 1775.63 |

`python -m rulecheck results/enforce_n50000_seed2834727.csv --strict` exits with 0. Our baseline file is
byte-identical to the one `scripts/baseline.py` writes. The run takes 4.4 s, against 4.1 s for the baseline; 100,000 rows take 7.4 s.

Environment: Python 3.12.16, synthpop-py 1.0.0, pandas 3.1.2, scikit-learn 1.9.1, numpy 2.5.5.
The baseline numbers differ slightly from DUO's [docs/baseline.md](https://github.com/govtechnl/onegov3-synthpop-py/blob/main/docs/baseline.md)
(for example 35,862 against 35,935 violating rows). DUO's docs say to expect this with other package versions.

A visual comparison is in [results/chart.html](results/chart.html).

## Modes: quality against cost

`synthesise(data, rules, mode="fast" | "balanced" | "high_fidelity", n=None, seed=None)` returns
`(synthetic_df, report_dict)`. `fast` is the engine described below. The other two generate a larger pool of
rule-valid rows with the same engine and keep the rows that make the one- and two-way tables follow the original
data, with a brake on overfitting and a guard that keeps the distance to real records where the plain engine has it.

| 50,000 rows, 5 seeds | S_pMSE mean | violating rows | S_pMSE on unseen data (holdout) | exact copies per 50,000 | seconds |
|---|---:|---:|---:|---:|---:|
| baseline (synthpop-py defaults) | 22.08 | 36,092 | 187.7 | 0.6 | 3.6 |
| `fast` | 24.23 | **0** | 200.4 | 1.6 | 4.0 |
| `balanced` | 16.75 | **0** | 189.5 | 1.2 | 12.1 |
| `high_fidelity` | **15.78** | **0** | 184.8 | 1.4 | 24.7 |

A configuration with a lower official score (8.3) exists on this branch and was **rejected**: measured on a holdout
it copies training records (56 exact copies per 50,000 rows, against 0.6 for synthpop-py's defaults) and is 56% worse on
unseen data. What each mode does, the evidence, everything we tried and rejected, and the limitations are in
[docs/modes.md](docs/modes.md); all runs are in [results/modes/benchmark.md](results/modes/benchmark.md)
(`python benchmarks/benchmark_modes.py`).

## How it works

```
rules.toml ──► RuleSet ──► plan_column_order ──► Synthesiser(column_order=…, special_syn_method={…})
                                                     │
                     derived column ──────────────► DerivedMethod      (passive synthesis)
                     column where a rule acts ────► ConstrainedMethod  (wraps CartMethod or any method)
```

1. **Rules are data.** A constraint is `if <condition> then <requirement>` on one row. A derivation says that a
   column *is* an expression of other columns. Expressions use a small, safe language: Python's `ast` with a
   whitelist, so a rule file can never execute code. It supports lookup tables and aliases.
2. **Order.** A rule can only steer a column if its other columns are already synthesised. Each rule names a
   `target`, the column it steers. `plan_column_order` does a stable topological sort, so it moves only the
   columns a rule requires and keeps the rest of your preferred order. For DUO's rules, only two columns move:
   'Main evidence type' goes after the columns that rule 6.4 needs, and 'Birthcity' goes after 'Birthcountry'.
   Impossible (cyclic) requirements raise an `OrderingError` that names the columns involved.
3. **Enforcement inside the synthesis method** (`ConstrainedMethod`), per row:
   1. draw from the base method, by default CART: a value from the leaf the row falls in;
   2. if the row breaks a rule, **draw again from the same conditional distribution**, only for the rows that
      break it (up to `max_attempts`). This is rejection sampling: the accepted value follows CART's
      distribution restricted to valid values, P(y | x, rules hold). Values are not overwritten or invented;
   3. if that fails, a **fallback** picks a valid value among the column's observed values, weighted by
      frequency. It keeps the base method's decision on missing versus present where possible;
   4. if no observed value is valid, the row is **infeasible**. It is reported, never hidden: the method warns
      (default) or raises (`on_infeasible="raise"`).

   Every step is counted in `enforcement_report(synth)`. In the official run, 945 rows broke a rule at the
   first draw: 853 were fixed by redrawing, 92 sentences (0.18% of rows) by the fallback; 0 rows were infeasible.
4. **Rule features.** Rejection alone makes values that are allowed in only a few rows rarer than they should
   be. A confession needs a complete record, and CART's leaves mix complete and incomplete records, so the
   confession draws for incomplete rows get rejected and nothing makes up for them. `ConstrainedMethod`
   therefore gives the base method one extra 0/1 predictor per value of the column: "is this value allowed for
   this row?". CART can then learn how often a value occurs *where it is allowed*. This feature is generic
   and on by default for columns with at most 20 distinct values. It is the largest single quality gain (see
   below).
5. **Derivation** (`DerivedMethod`): a column that allows exactly one value is computed, not synthesised
   (like passive synthesis in R synthpop). `missing="propagate"` (empty when an input is empty) or
   `missing="model"` (CART learns *when* it is empty, the expression gives the value).

Randomness goes through synthpop-py's `RandomStateManager`, so the same seed gives the same data.

## How to add a rule

No code changes are needed. Add a block to your rule file:

```toml
[[rules]]
id = "7"
description = "A (step)child victim always has a known context"   # a candidate found by suggest_rules.py
if = "relationship == '(Step)Child'"         # optional; without it the requirement always applies
then = "notna(context)"                      # must hold whenever 'if' holds
target = "relationship"                      # the column that is steered; the rule's other columns come first
```

Then check that your rules hold in the original data and see where they will act:

```python
rules = RuleSet.from_file("my_rules.toml")
rules.check(original)                        # should be 0 everywhere; a warning is also raised during fit
synthesis_plan(rules, original.columns)      # column order, moved columns, rules per column
```

Other building blocks:

```toml
[aliases]                                    # short names for long column names
age_victim = "Age of victim"

[tables.cities_in_country]                   # lookup table: key -> allowed values (or a single value)
"Netherlands" = ["Amsterdam", "Rotterdam"]

[[rules]]
id = "1"
if = "notna(birthcity_perp)"
then = "birthcity_perp in cities_in_country[birthcountry_perp]"
target = "birthcity_perp"

[[derive]]                                   # a column that follows from others
column = "age_diff"
expression = "abs(age_perp - age_victim)"
missing = "propagate"                        # or "model"
```

The same in Python:

```python
from synthpop_constraints import Constraint
rule = Constraint("7", when=rules.expression("relationship == '(Step)Child'"),
                  then=rules.expression("notna(context)"), target="Victim-perpetrator relationship")
rules = rules.replace(constraints=[*rules.constraints, rule])
```

### Expression language

| | |
|---|---|
| columns | `` `Column with spaces` ``, a bare name, or an alias |
| literals | numbers, `'text'`, `True`/`False`, lists `['a', 'b']` |
| operators | `+ - * / // %`, `== != < <= > >=` (chains allowed), `in`, `not in`, `and`, `or`, `not`, `a if c else b` |
| functions | `isna(x)`, `notna(x)`, `all_notna(a, b, …)`, `any_na(a, b, …)`, `abs`, `round(x, d)`, `minimum`, `maximum` |
| lookup tables | `x in TABLE[key]` (membership), `TABLE[key]` (value) |

**Missing values follow pandas**, so a rule gives the same answer as the equivalent pandas code. A comparison
with a missing value is false, except `!=`, which is true. `x in [...]` is false when `x` is missing, and
arithmetic with a missing value is missing. State explicitly what a missing value means, with
`isna`/`notna`: for example `if = "notna(end)"`, `then = "end >= start"`.

### Second dataset (S1)

[examples/students](examples/students) applies the same engine to an artificial pupils dataset ("no year 5 of
vmbo"), with only a different `rules.toml`. The data is generated by a seeded script; no real data is involved.
`python examples/students/run_example.py`: synthpop-py defaults break the registration-date rule in 680 of
20,000 rows; with the rules there are 0, at similar quality (mean S_pMSE 4.36 vs 4.68, max 13.77 vs 12.12).

## Comparing approaches (C1) and the trade-off (S4)

`python examples/homicide/run_experiments.py` (all at 50,000 rows, seed 2834727; full output in
[results/comparison.md](results/comparison.md)):

| Approach | Violating rows | S_pMSE mean | max |
|---|---:|---:|---:|
| baseline: synthpop-py defaults | 35,862 | 21.92 | 54.86 |
| discard: generate 4×, drop every row that breaks a rule (72% discarded) | 0 | 114.89 | 1775.63 |
| order only: our column order, no rules | 35,797 | 22.36 | 50.47 |
| **ours** | **0** | **24.32** | **58.43** |
| ours in the default CSV order, rule 6.4 split over columns 15-19 | 0 | 25.61 | 103.03 |
| ours, age difference constrained instead of derived | 0 | 25.13 | 88.47 |
| ours without rule features | 0 | 31.52 | 361.45 |

One seed can mislead, so `python examples/homicide/benchmark_seeds.py --seeds 5` repeats the main variants
over 5 seeds ([results/seeds.md](results/seeds.md)). The differences are paired with the baseline, seed by seed:

| Approach | mean S_pMSE (5 seeds) | Δ vs baseline |
|---|---:|---:|
| baseline | 22.02 | – |
| order only | 22.22 | +0.20 ± 0.20 |
| **ours** | **24.33** | **+2.31 ± 0.36** |
| ours, rule 1 steering the country instead of the city | 24.92 | +2.90 ± 0.28 |
| ours without rule features | 31.85 | +9.83 ± 1.07 |

**What it costs, and why it is worth it.**

- *Discarding* violating rows is the worst option. Rule 2 fails in 71% of rows, and which rows survive depends
  on the ages, so the age distributions collapse (S_pMSE of the age difference rises from 18 to 1,776). This is
  the hidden cost of "repair afterwards".
- *Enforcing during synthesis* costs +2.3 S_pMSE on average (about 10%), consistently over seeds. The order
  change accounts for +0.2 of that. In exchange, no row breaks a rule (the baseline breaks one in 72% of rows).
- *Where the cost sits* (the per-column distances are in results/comparison.md):
  - **Age difference** (total variation distance from the original 0.038 → 0.060). The baseline's age
    difference only *looked* closer to the original because it was copied from other records: in 71% of
    rows it contradicted the two ages. Derived from the synthetic ages, it inherits how well CART models
    the *pair* of ages. That is an honest cost, not a new error.
  - **Main evidence type**: confession share is 0.47% (original 0.93%, baseline 0.73%; 0.13% without rule
    features). A confession requires 18 filled-in columns, and CART does not fully learn that pattern.
- Choices we measured and **rejected**:
  - *A separate model per "which values are allowed" pattern (stratification).* Small groups trigger
    synthpop-py's rare-category disclosure warning: more copying of original values, so a privacy risk. They
    also crash its encoders on categories unseen in the group. Rejected for privacy reasons.
  - *A Bayes correction of the leaf distribution* (P(y | leaf) × P(pattern | y)). It restores the confession
    share (0.91%), but it double-counts what the leaf already knows: bullets/ballistics rise from 5.0% to
    8.0%, and the mean S_pMSE is worse (27.3).
  - *Steering the country for rule 1* instead of the city: worse over 5 seeds (+2.90 vs +2.31). Given the
    country, CART draws a valid city at the first attempt.

## Suggested missing rules (C3)

`python examples/homicide/suggest_rules.py` searches the original data for missingness, order and implication
patterns that hold without exception. It keeps only those that are unlikely to hold by chance (p < 0.001
under independence) and labels the ones that a known rule already covers
([results/candidate_rules.md](results/candidate_rules.md)). They are questions for the data owner, never
applied automatically. Examples of new candidates:

- *Release date empty ⇔ sentence empty* (381 rows, p ≈ 1e-202).
- *Solved ⇒ main evidence filled in* (1,123 rows). Rule 6.1 only says unsolved ⇒ empty.
- *'(Step)Child' ⇒ context filled in* (74 rows, p ≈ 3e-5). Synthetic data breaks this 28 times, with or
  without our rules, because it is not in the rule set.

## Assumptions and limitations

- **Row-level rules only.** Rules that compare rows (sequences, uniqueness) are out of scope, as in issue #332.
- **A rule acts at one column**, its `target`, once its other columns are known. Rules that span columns before
  and after their target need a different order (what we do for 6.4) or a split into parts; both are supported
  and measured above. The engine does not look ahead: an earlier choice can leave no valid value later. Such
  rows are counted as *infeasible* and reported (0 for DUO's rules), never silently kept or dropped.
- **The fallback** draws from observed values of the column, not from new ones. With DUO's rules it is
  used for 92 of 50,000 sentence values (minors in CART leaves that only hold adult sentences). This loses some
  of the conditional structure for those rows; the count is always in the report.
- **Exact equality** is used as written (`==`). Derived floats are computed exactly as the checker computes them.
- **The original data should follow the rules.** If it does not, fitting warns with the counts per rule
  (`RuleWarning`); the synthetic data will still follow them.
- **Rule features** are added for columns with at most `max_rule_features=20` distinct values. They are
  deterministic functions of earlier columns, so they add no information about individuals.
- Quality is measured with pairwise S_pMSE (as DUO's evaluate script does) and per-column total variation
  distance. Other utility measures, such as downstream model performance, were not evaluated.

## Repository layout

```
src/synthpop_constraints/
  expressions.py   safe expression language (ast whitelist, pandas missing-value semantics)
  rules.py         Constraint, Derivation, RuleSet (TOML/JSON/Python), check()
  ordering.py      dependencies, plan_column_order, where each rule acts
  methods.py       ConstrainedMethod, DerivedMethod (BaseSynthMethod subclasses)
  synthesis.py     constrained_synthesiser, synthesis_plan, enforcement_report
  diagnostics.py   per-column distances, category shares
  suggest.py       candidate rules from data (C3)
examples/homicide/ DUO's rules as config, experiments, seed benchmark, chart, rule suggestions
examples/students/ second, artificial dataset (S1)
tests/             unit tests + exact parity with rulecheck + end-to-end
results/           outputs of the scripts above
```

## Reproduce

```bash
# next to a checkout of onegov3-synthpop-py, with its environment (pip install -e ".[dev]")
pip install -e ".[dev]"
pytest                                               # 60 tests, incl. row-by-row parity with rulecheck
python examples/homicide/run_experiments.py          # all approaches, 50,000 rows, seed 2834727
python examples/homicide/benchmark_seeds.py --seeds 5
python examples/homicide/suggest_rules.py
python examples/homicide/make_chart.py
cd ../onegov3-synthpop-py && python scripts/evaluate.py output/baseline_n50000_seed2834727.csv \
   ../synthpop-constraints/results/enforce_n50000_seed2834727.csv --labels baseline ours
```

The dataset is about homicides. Even though it is synthetic, handle it with care.
