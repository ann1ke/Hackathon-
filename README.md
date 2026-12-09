# synthpop-constraints

User-defined business rules for [synthpop-py](https://github.com/duonl/synthpop-py), enforced **during synthesis**.
Built for OneGov hackathon #3 (challenge 3, DUO) by Annike, Rayane, Bastian and Lukasz. Licence: EUPL-1.2.

**In short:** at the official settings (50,000 rows, seed 2834727) synthpop-py's defaults break a business rule in
35,862 rows. With this package no row breaks a rule, in every mode, and the best mode also improves quality
(S_pMSE mean 12.37 against 21.92). The numbers and their provenance are [below](#result-at-the-official-settings-50000-rows-seed-2834727).

Contents: [Install](#install) · [Run the app](#run-the-app) · [Results](#result-at-the-official-settings-50000-rows-seed-2834727) ·
[Modes](#modes-quality-against-cost) · [How it works](#how-it-works) · [How to add a rule](#how-to-add-a-rule) ·
[Empty values](#empty-values-say-what-they-mean) · [Comparing approaches](#comparing-approaches-c1-and-the-trade-off-s4) ·
[Suggested rules](#suggested-missing-rules-c3) · [AI rule assistant](#ai-rule-assistant-optional-greenpt) ·
[Limitations](#assumptions-and-limitations) · [Repository layout](#repository-layout) · [Reproduce](#reproduce)

## Install

```bash
git clone https://github.com/ann1ke/Hackathon-.git && cd Hackathon-
python -m venv .venv && source .venv/bin/activate        # Python 3.11 or newer
pip install -e ".[app]"                                  # engine + web app; use ".[dev]" to also run the tests
# DUO's dataset and rule checker live in the challenge repository. Clone it next to this one, or point to it:
git clone https://github.com/govtechnl/onegov3-synthpop-py ../onegov3-synthpop-py
export ONEGOV3_REPO=/path/to/onegov3-synthpop-py         # only needed if it is somewhere else
```

Without the challenge repository the engine, the app (with your own CSV or the students example) and most tests
still work; the tests that compare with DUO's rulecheck are skipped.

## Use it from Python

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

## Run the app

A web interface that connects everything: pick data, write rules (by hand or with the AI assistant), approve
them, generate synthetic data and download the results.

```bash
# Python 3.11+. The DUO example in the app reads DUO's dataset from the challenge repository:
git clone https://github.com/govtechnl/onegov3-synthpop-py ../onegov3-synthpop-py   # or set ONEGOV3_REPO to a checkout
pip install -e ".[app]"              # installs synthpop-py 1.0.0 and Streamlit (tested from 1.63 to 1.68)
streamlit run app.py                 # opens http://localhost:8501 (served on this machine only)
```

Without that checkout the app still works with your own CSV and with the artificial students example.

The app greets you by your first name (kept only in the browser session: never saved, logged, exported or sent
to the AI; approvals are recorded as "data owner") and then guides you through five steps, shown at the top:

1. **Data**: upload a CSV, or use an example: DUO's homicide dataset (found in `../onegov3-synthpop-py`, or set
   `ONEGOV3_REPO=/path/to/onegov3-synthpop-py`) or the artificial students dataset.
2. **Rules**: choose how to write them.
   - **Build them myself** (no AI): a form with dropdowns (column, condition, value or another column, and an
     optional "only when") writes each rule as TOML for you. The TOML can also be edited directly; it starts
     from a short commented template, or from the example's rule file.
   - **Describe them in plain English**: the AI rule assistant drafts rules, checks them with the deterministic
     validator, asks a question when the text is ambiguous, and always asks how empty values count for columns
     that can be empty. Choosing an option applies it without a model call. Model: GreenPT (EU, default
     `glm-5.3`, the benchmarked model) or any local OpenAI-compatible server (e.g. Ollama:
     `http://localhost:11434/v1`), set under "Assistant settings".
3. **Check and approve**: one list with every rule, its status and the reason (holds in the original data, how
   often it fires on scrambled test data, warnings). **Accept all valid rules** accepts only rules that passed
   every check without errors, warnings or open questions; the others stay in the list for an individual
   decision: accept (warnings must be acknowledged), edit (creates a new version) or reject with a reason.
   A rule with an error cannot be accepted. One such error protects the quality of the result: a rule that
   counts an empty value of the column it steers as a violation (see
   [Empty values](#empty-values-say-what-they-mean)). **Nothing is used without approval.**
4. **Generate**: choose the mode, number of rows and seed. Every mode registered in
   `synthpop_constraints.api` appears here automatically. "Also generate without rules" runs synthpop-py's
   defaults as the "before" picture.
5. **Results**: violations per rule before vs after, S_pMSE (lower is better), a chart, and downloads: the
   synthetic CSV, the approved rules (TOML, with approvals) and a report (JSON with the full hash-chained audit
   log, and Markdown). "Before" and "after" are both counted with **the rules you approved**, so a count can
   differ from DUO's rulecheck if an approved rule says something else than DUO's. If not every rule was
   approved, the result is labelled as an approved subset and the file names say so (`_subset11of12`). To
   reproduce or investigate a run, keep the approved rules (TOML) or the JSON report: they hold the exact rules.

The look is one fixed light theme with a single orange accent, set in `.streamlit/config.toml`.

**Privacy and keys.** The AI only receives column names and types (with the share of empty values), your own
rule texts and lookup tables, and counts from the checks (below 10 hidden). **Never data rows.** Category labels
that occur in at least 10 rows are shared only if you tick that box; an expander shows exactly what the AI can
see. The API key comes from `GREENPT_API_KEY` or the password field. It is kept in memory for the browser
session only, never written to disk, logs or downloads.

The app is a thin layer over one entry point, which scripts can use directly:

```python
from synthpop_constraints.api import synthesise, available_modes

synthetic, report = synthesise(data, "examples/students/rules.toml", mode="fast", n=5_000, seed=7)
report["rows_with_violation"], report["quality"]["mean"]       # violations and S_pMSE, the same for every mode
```

`rules` can be a `RuleSet`, a dict, a `.toml`/`.json` path, TOML text or `None`. Invalid input (a missing column,
an invalid rule, an unknown mode) raises `SynthesisInputError` with a message for people. New modes are added with
`register_mode(name, run, label=..., description=...)`; the app lists them without changes.

<!-- modes:start (numbers filled by benchmarks/render_modes_doc.py) -->
## Result at the official settings (50,000 rows, seed 2834727)

One matched comparison: every column below comes from the same benchmark run, on the same machine, with the same
input, seed and number of rows. Written by `benchmarks/benchmark_modes.py`, scored by DUO's own
`scripts/evaluate.py` on the exported CSV files ([results/modes/official_evaluate.md](results/modes/official_evaluate.md)).
`python -m rulecheck <file> --strict` exits with 0 for every mode.

| Rule (DUO's rulecheck) | baseline (synthpop-py defaults) | `fast` | `balanced` | `high_fidelity` | `max_fidelity` |
|---|---:|---:|---:|---:|---:|
| 1 Birth city lies in birth country | 297 | 0 | 0 | 0 | 0 |
| 2 Age difference matches both ages | 35,499 | 0 | 0 | 0 | 0 |
| 3.1 Previous crime not after current crime | 302 | 0 | 0 | 0 | 0 |
| 3.2 Release not before current crime | 348 | 0 | 0 | 0 | 0 |
| 4 Max 10 years; empty if unsolved | 0 | 0 | 0 | 0 | 0 |
| 5 Minors max 5 years, with exception | 124 | 0 | 0 | 0 | 0 |
| 6.1 No evidence if unsolved | 0 | 0 | 0 | 0 | 0 |
| 6.2 Bullets/ballistics only with firearm | 0 | 0 | 0 | 0 | 0 |
| 6.3 No confession if mentally disturbed | 15 | 0 | 0 | 0 | 0 |
| 6.4 Confession only if record complete | 210 | 0 | 0 | 0 | 0 |
| **Rows with at least 1 violation** | **35,862** | **0** | **0** | **0** | **0** |
| S_pMSE mean (lower is better) | 21.92 | 24.30 | 16.80 | 15.79 | 12.37 |

| Provenance | |
|---|---|
| Code | commit `267080b0fc` of this repository; challenge repository at `574fea69ba` |
| Input | `data/Synthetic_Homicide.csv`, SHA-256 `92263a43500fbddedeb5683fc2ced40f9728e11728b0ba36cba5bab36723f19b` |
| Environment | Python 3.14.6; synthpop-py 1.0.0, pandas 3.1.2, scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1 |
| Platform | macOS-26.6.2-arm64-arm-64bit-Mach-O |
| Command | `python benchmarks/benchmark_modes.py --challenge <onegov3-synthpop-py> --workers 6` |

**About the baseline.** DUO's [docs/baseline.md](https://github.com/govtechnl/onegov3-synthpop-py/blob/main/docs/baseline.md)
reports 35,935 violating rows and S_pMSE 22.41 for the same seed. On our machine DUO's unmodified
`scripts/baseline.py`, in a fresh environment with synthpop-py 1.0.0 from PyPI, gives the baseline shown above. We
have not established which difference in platform or packages causes this; DUO's docs say to expect small
differences between environments. Compare each mode with the baseline of the same run, as this table does, and not
with a baseline from another machine.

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
| baseline (synthpop-py defaults) | 22.08 | 36,092 | 0.6 | 4.5 | 0.1177 | 187.7 | 4.0 |
| `fast` | 24.22 | **0** | **0** | 0.0 | 0.1181 | 200.4 | 5.4 |
| `balanced` | 16.69 | **0** | **0** | 0.0 | 0.1181 | 189.3 | 14.0 |
| `high_fidelity` | 15.77 | **0** | **0** | 0.0 | 0.1176 | 185.1 | 30.6 |
| `max_fidelity` | **12.57** | **0** | **0** | 0.0 | 0.1273 | 177.3 | 71.7 |

Read this table with three things in mind:

- **The selection step uses the one- and two-way tables of the original data,** the same kind of table S_pMSE
  scores. The holdout result (fit on half of the rows, score on the other half) is the check against overfitting.
- **Near-copies** are removed only where copies and near-copies are rare (at most 1% of the rows); on data with few
  or coarse columns they are counted and reported instead.
- **These are signals, not a privacy guarantee.**

A configuration with a lower official score (8.30) exists and stays **rejected**: it makes
55.6 exact copies per 50,000 rows and is 56% worse than `fast` on unseen data. What each
mode does, the evidence, what worked and what did not, and the limitations are in [docs/modes.md](docs/modes.md);
all runs are in [results/modes/benchmark.md](results/modes/benchmark.md) (`python benchmarks/benchmark_modes.py`).

<!-- modes:end -->

## Earlier run of the first engine (historical)

This is the first engine (now the `fast` mode) as measured on 8 December, before exact copies were removed and
before the other modes existed. It is kept because it also shows the 'discard violating rows' alternative. For
current numbers use the table above.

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
      (default) or raises (`on_infeasible="raise"`). `synthesise()` raises in every mode, `fast` included: it
      returns no data rather than rows that break a rule.

   A **derived column is never adjusted**: its value is computed. A rule that mentions a derived column (say
   `margin >= 0` with `margin = x - y`) is enforced on the last of the columns it is computed from, with the
   derived value computed there to judge the rule. The final check in `synthesise()` also verifies every derived
   column against its formula (`report["derivations"]`); a wrong derived value counts as a row with a violation.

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

### Empty values: say what they mean

How a rule treats an empty value decides more than it seems. `then = "previous <= current"` is false when
`previous` is empty, so without a guard every row with an empty previous date breaks the rule. The engine would
then do what it was told and fill in every empty value of that column.

We measured this on DUO's data (`max_fidelity`, 50,000 rows, seed 2834727, scored with DUO's `scripts/evaluate.py`).
The only difference between the two runs is the condition of rule 3.1:

| Rule 3.1 | Baseline rows it flags | Empty previous-crime dates in the result | S_pMSE mean |
|---|---:|---:|---:|
| `if notna(date_previous) and notna(date_crime)` (DUO's rule) | 302 | 43.6% (original: 43.1%) | 12.37 |
| `if notna(date_crime)` (an empty previous date is a violation) | 21,918 | 0% | 670.94 |

Both results have 0 rule violations, so the violation count does not show the problem; only the quality does.
The 22 column pairs that involve the previous-crime date carry the whole loss; the other pairs barely change.

The validator therefore refuses such a rule (error `fills_empty_values`): if every original row that breaks a rule
has an empty value in the column the rule steers, the rule cannot be approved, in the app, in the agent and in
`RuleSession.approve`. The message names the column and the fix: add `notna(<column>)` to the condition. The
check needs the original data, so it lives in the validator (app, agent, session). A rule file passed straight to
`synthesise()` or `constrained_synthesiser()` is not validated this way: there, fitting warns that the original
data breaks the rule (`RuleWarning`, with the count). Check your file first with `rules.check(original)`.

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

## AI rule assistant (optional; GreenPT)

An optional agent helps a data scientist go from rules **in plain language** to approved rules in this
engine's format. It drafts rules, checks them with deterministic tools, asks the data owner where the text
is ambiguous, revises rejected drafts, and reviews candidate rules (C3). A person approves every rule; the
engine above enforces them. Architecture, privacy measures, HTTP interface and limitations:
[docs/agent.md](docs/agent.md).

**Where GreenPT is used, and why** (as GreenPT's integration guide asks): only to turn requirement text into
draft rules, clarification questions and explanations, through GreenPT's OpenAI-compatible EU endpoint
(model `glm-5.3`, temperature 0, fixed seed). The model **never** sees a data row, never decides whether a
record is valid and never produces a data value: it gets a privacy-filtered description of the columns, and
counts below 10 are suppressed. Every prompt and response is in a hash-chained audit log and recorded in
cassettes, so the runs below can be replayed offline. The model is replaceable: any OpenAI-compatible server
(also a local one) via `RULE_AGENT_BASE_URL` / `RULE_AGENT_MODEL`; without a model, rules are written, validated,
approved and exported by hand.

### What it adds, measured

`python examples/agent/benchmark.py` gives the agent DUO's rules **as worded in the challenge brief**
([examples/agent/homicide_requirements.toml](examples/agent/homicide_requirements.toml)) and compares the
result with DUO's `rulecheck`. A requirement counts as correct only if the drafted rule flags **exactly** the
same rows as rulecheck on the original data, DUO's 50,000-row baseline synthetic data and held-out scrambled
data (each column permuted independently). A simulated data owner answers questions with DUO's documented
clarifications (docs/business-rules.md), and only the questions the agent asks.

**Scope of these numbers: one model (GreenPT `glm-5.3`), one repeat.** Runs with more repeats and with other
models were stopped before they finished and are not reported. Read them as one worked example, not as a
statistical result. Full output: [results/agent/benchmark.md](results/agent/benchmark.md).

The agent **always asks how empty values count**: `submit_rules` refuses a submission unless every requirement
whose rules use a column that can be empty has a question tagged `empty_values` (or had one answered). This is
enforced in code, not left to the prompt.

| Condition (glm-5.3, 1 repeat) | Correct (of 11) | Model calls | What happened |
|---|---:|---:|---|
| One structured call from the brief, no tools | 7 | 1 | Silently picks interpretations for 1, 2, 6.2, 6.4 |
| Agent: tools + validation + review round, no answers yet | 7 | 7 | 20 tool calls; 1 submission refused by validation; 10 questions, one per requirement (all but 6.5) |
| … + data owner answers its questions | **11** | +3 | 1, 2, 6.2 and 6.4 fixed; one follow-up question (6.3) left open |
| … + owner reviews the drafts at approval | 11 | +0 | Nothing to reject |
| Ablation: agent without the review round, + answers | 11 | 4 + 3 | Same result with half the input tokens (76k vs 150k) |
| One structured call given all of DUO's clarifications up front | 11 | 1 | Upper bound on information |

For comparison, the previous run (commit `f105cbb`, same model, before the agent always asked about empty values)
asked 3 questions and reached 8/11 after the answers; it reached 11/11 only after the owner rejected 1, 2 and 6.2
at approval.

Synthesis with the agent's rules (50,000 rows, seed 2834727):

- **Benchmark (simulated approval):** **0 rows that break a DUO rule**, S_pMSE mean / median / max **24.32 / 26.75 /
  58.43**, the same as our hand-written rules.toml. The simulated approval closes the open follow-up question on 6.3
  without an answer.
- **Demo (`examples/agent/demo.py`, same recording, the real approval gate):** the data owner answers the 6.3
  follow-up by choosing an option (no model call). The demo picks the option that is DUO's rule, i.e. the only one
  that flags the same rows as rulecheck ("empty context with a confession is allowed by 6.3"; 6.4 covers
  completeness). Then 6.3 is approved and the result is **0 rows that break a DUO rule**, S_pMSE **24.32 / 26.75 /
  58.43**, the same as the benchmark.
- **The approval gate at work (unanswered question → rule not approved):** before the demo answered that follow-up,
  the gate refused to approve 6.3 while its question was open, so 6.3 was not enforced: 20 rows (0.04%) broke 6.3,
  S_pMSE mean 24.24. A rule does not slip through with an open question.

What we conclude from this run, and what we do not:

- **Writing the expression is not the hard part.** Given complete information, one call drafts all 11 rules
  correctly. The brief alone is ambiguous (empty values, scope); a one-shot model fills the gaps silently,
  and its rules still pass the original data, so nothing looks wrong.
- **Asking about empty values every time closed the gap here.** The four rules the one-shot call got wrong were
  all fixed by the owner's answers. The price is the owner's time: 10 questions instead of 3.
- **The review round added nothing in this run** once the agent always asks (11/11 either way, at twice the input
  tokens). One run is not enough to drop it.
- **Unanswered questions block approval.** The approval gate kept rule 6.3 out until its follow-up was answered
  (20 rows broke it meanwhile); one option click by the owner closed it.
- **Guardrails are deterministic.** Validation refused one submission in this run. In earlier, unrecorded
  development runs it caught model drafts with a signed age difference that the original data contradicts
  (Mistral-small) and an unsteered rule 6.4 whose enforcement column could not repair violations (GLM-5.3;
  the engine reported 383 infeasible rows before we added that check). Wrong label case, unknown columns and
  type errors are covered by the offline tests.

### Suggested rules with the agent (C3)

`python examples/agent/suggest_with_agent.py` (one GreenPT call;
[results/agent/suggestions.md](results/agent/suggestions.md)): the 14 candidates of the deterministic search,
each with its evidence, a plain-language question for the data owner and the model's assessment (e.g.
*release date and sentence missing together*: likely a data artefact; *solved ⇒ main evidence recorded*:
likely a business rule). The model also proposed 5 rules from domain knowledge; **all 5 were contradicted
by the data and dropped** by the evidence check. Nothing is applied without a person adopting and approving it.

### Try it

```bash
pip install -e ".[dev]"                                # agent + api extras included in dev
python examples/agent/demo.py --yes                    # offline: replays the recorded GreenPT session, then synthesises
GREENPT_API_KEY=... python examples/agent/demo.py --live   # live: you answer the questions and approve
python examples/agent/benchmark.py --replay            # offline: recomputes the benchmark from the cassettes
python -m synthpop_constraints.agent.api --dataset homicide=../onegov3-synthpop-py/data/Synthetic_Homicide.csv \
    --tables examples/homicide/rules.toml               # HTTP API for a frontend (see docs/agent.md)
```

## Assumptions and limitations

- **Row-level rules only.** Rules that compare rows (sequences, uniqueness) are out of scope, as in issue #332.
- **A rule acts at one column**, its `target`, once its other columns are known. Rules that span columns before
  and after their target need a different order (what we do for 6.4) or a split into parts; both are supported
  and measured above. The engine does not look ahead: an earlier choice can leave no valid value later. Such
  rows are counted as *infeasible* and reported (0 for DUO's rules), never silently kept or dropped; `synthesise()`
  then stops with an error instead of returning data.
- **The fallback** draws from observed values of the column, not from new ones. With DUO's rules it is
  used for 92 of 50,000 sentence values (minors in CART leaves that only hold adult sentences). This loses some
  of the conditional structure for those rows; the count is always in the report.
- **Exact equality** is used as written (`==`). Derived floats are computed exactly as the checker computes them.
- **The original data should follow the rules.** If it does not, fitting warns with the counts per rule
  (`RuleWarning`); the synthetic data will still follow them. A rule that the original data breaks in many rows
  changes the data a lot; the case where those rows are exactly the empty values of the steered column is refused
  at approval (see [Empty values](#empty-values-say-what-they-mean)). Other cases are a warning that a person must
  accept.
- **Scores in the app follow the approved rules.** The app counts violations with the rules of the session. Use
  DUO's `scripts/evaluate.py` on the exported CSV for the official count.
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
  api.py           synthesise(data, rules, mode, n, seed): one entry point with a registry of modes
  diagnostics.py   per-column distances, category shares
  suggest.py       candidate rules from data (C3)
  agent/           optional AI rule assistant: privacy boundary, validator, agent loop, session/approval,
                   audit log, LLM clients (GreenPT/local/replay), FastAPI app (see docs/agent.md)
  modes.py         balanced, high_fidelity and max_fidelity: a pool of rule-valid rows and a selection step
  calibration.py   the selection step (one- and two-way tables); calibrated.py: an experimental CART variant
  privacy.py       exact copies, near-copies, distance to the closest real record
app.py             Streamlit app (data -> rules -> approval -> synthesis -> results); helpers in app_helpers.py
examples/homicide/ DUO's rules as config, experiments, seed benchmark, chart, rule suggestions
examples/students/ second, artificial dataset (S1)
examples/agent/    rule texts from the brief, agent benchmark, demo, agent-reviewed suggestions
benchmarks/        the mode benchmark (benchmark_modes.py) and the script that renders its numbers into the docs
docs/modes.md      what each mode does, evidence, rejected alternatives, limitations
docs/agent.md      agent architecture, privacy, integration interface, limitations
tests/             unit tests + exact parity with rulecheck + end-to-end + agent workflow + app (offline)
results/           outputs of the scripts above; results/modes: the mode benchmark with provenance;
                   results/agent/cassettes: recorded GreenPT sessions
.github/workflows/ CI: lint and tests on Python 3.12, with the lowest supported and the latest Streamlit
```

## Reproduce

```bash
# with onegov3-synthpop-py cloned next to this repository (or ONEGOV3_REPO set), see Install
pip install -e ".[dev]"
pytest                                               # all tests, incl. row-by-row parity with rulecheck; offline
ruff check src tests app.py app_helpers.py           # the lint step of CI
streamlit run app.py                                 # the app

# the current modes (the result table above), about 10 minutes; then render the numbers into the docs
python benchmarks/benchmark_modes.py --challenge ../onegov3-synthpop-py --workers 6
python benchmarks/render_modes_doc.py

# the first engine and its alternatives (the historical tables)
python examples/homicide/run_experiments.py          # all approaches, 50,000 rows, seed 2834727
python examples/homicide/benchmark_seeds.py --seeds 5
python examples/homicide/suggest_rules.py
python examples/homicide/make_chart.py
python examples/students/run_example.py              # the second dataset
python examples/agent/demo.py --yes                  # the AI assistant, replayed offline from a recording

# score any exported CSV with DUO's own evaluator (first file = reference)
cd ../onegov3-synthpop-py && python scripts/evaluate.py output/baseline_n50000_seed2834727.csv \
   /path/to/your_synthetic.csv --labels baseline ours
```

One app run with the bundled DUO rules, `max_fidelity`, 50,000 rows and seed 2834727 gives S_pMSE mean 12.371 and 0
violations, the same as the benchmark; it takes about 80 seconds on the machine of the provenance table.

The dataset is about homicides. Even though it is synthetic, handle it with care.
