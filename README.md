# Orda

**Orda generates logically valid synthetic data with DUO’s synthpop-py — and measures the statistical cost of enforcing business rules.**

Orda is the app and engine in this repository; the Python package is called `synthpop-constraints`.

OneGov AI Hackathon Series, Edition #3 · Challenge 3: Synthetic data rules! · Team Leiden Larpers · 9–10 December 2026

[![Tests](https://github.com/ann1ke/Hackathon-/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ann1ke/Hackathon-/actions/workflows/ci.yml) ![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue) ![EUPL-1.2](https://img.shields.io/badge/License-EUPL--1.2-blue) [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://synthpop.streamlit.app/)

[Live demo](https://synthpop.streamlit.app/) · [Quick start](#quick-start) · [Workflow](#application-walkthrough) · [Results](#results-at-a-glance) · [Add a rule](#add-a-business-rule) · [Jury evidence](#jury-evidence) · [Technical guide](docs/project-guide.md)

## Try the tool

| | Hosted demo | Local version |
|---|---|---|
| Purpose | Explore the interface without installation | Run the actual tool with your own data |
| Data | Bundled synthetic DUO and artificial student examples; no uploads | Your own CSV or the bundled examples |
| AI | Optional GreenPT, using your own key | Optional GreenPT or compatible model endpoint; manual rules work offline |
| Hosting | Shared Streamlit Community Cloud (US); row caps | Your own computer or organisation-controlled infrastructure |

**[Open the hosted demo](https://synthpop.streamlit.app/)** — explore the interface in your browser. See the [public demo privacy notice](PRIVACY.md). Do not enter personal data into the hosted demo.

**Local version:** follow the [quick start](#quick-start) below. This is the intended route for working with your own datasets.

## Application walkthrough

The current Streamlit UI is a guided, five-step workflow after the welcome screen. The first name is used only for on-screen greetings.

| Step | What you do |
|---|---|
| 01 — Data | Select a bundled synthetic example or upload a CSV locally (at least 10 rows). Inspect the preview, dimensions, missing cells and **Data check**. Format warnings flag dates/numbers stored as text, ID-like or free-text columns, inconsistent yes/no labels and constant or nearly empty columns. They do not modify data or block progress. |
| 02 — Rules | Choose **Write my own rules** (no AI or key) or **Use the AI assistant**. Manual rules use a form or editable TOML; remove unwanted rules with ×. For AI, the key field appears immediately and requirements are written one per line. Changing the requirement text and drafting again starts a fresh review. |
| 03 — Check and approve | Inspect validation, resolve questions, accept or reject each requirement. Accept all valid rules only covers warning-free drafts; warnings require acknowledgement. Reject directly, revise with the assistant or reconsider a decision. Duplicate/no-restriction claims are labelled separately. Continue is blocked until every requirement has a decision. |
| 04 — Generate | Choose Fast, Hybrid or Max fidelity, row count and seed. Compare with plain synthpop-py using the same approved rule set (optional, enabled by default). Estimated durations are benchmark-based, not promises. |
| 05 — Results | Inspect violations, pairwise S_pMSE, privacy indicators, data preview and enforcement details. Download CSV, approved TOML, JSON report with audit log, and Markdown report. If generated rows violate approved rules, CSV download is withheld; diagnostic reports remain available. |

The app distinguishes approved subsets from full rule coverage; rejected requirements are not enforced or evaluated. With no approved rules, the output is plain synthpop-py and the UI explicitly says no rules were evaluated. Data-check warnings are recorded in the audit log and reports. The audit hash chain is an integrity indicator, not a guarantee of tamper-proof storage.

The public demo permits 50,000 rows in Fast and 10,000 in Hybrid or Max fidelity, with one slow-mode job at a time. The local UI permits up to 200,000 rows (practical capacity depends on hardware). The UI uses a light theme, orange selection indicators and a step progress bar. See the [technical guide](docs/project-guide.md#application) for details.

## Results at a glance

DUO’s challenge asks how to enforce user-defined business rules during synthesis without sacrificing statistical utility. Our extension uses the existing synthpop-py API, not a modified upstream package. Rules are reusable configuration, and the optional AI assistant helps draft them; deterministic code enforces them.

Official settings (50,000 rows, seed `2834727`), scored with DUO's own `scripts/evaluate.py`. The baseline is exactly DUO's published baseline ([docs/baseline.md](https://github.com/govtechnl/onegov3-synthpop-py/blob/main/docs/baseline.md)):

| Metric | Default synthpop-py | Fast | Max fidelity | Hybrid¹ |
|---|---:|---:|---:|---:|
| Rows with a violation | 35,935 (71.87%) | **0 (0%)** | **0 (0%)** | **0 (0%)** |
| Checkable rules passing | 3/10 | **10/10** | **10/10** | **10/10** |
| Mean S_pMSE (lower is better) | 22.41 | 24.34 | 12.35 | **8.12** |
| Median / max S_pMSE | 23.38 / 58.56 | 26.91 / 60.82 | 9.23 / 36.50 | **5.45 / 28.45** |

¹ Hybrid was added later and measured in a separate run on another machine, same seed and row count ([results/modes/hybrid_runs.json](results/modes/hybrid_runs.json), [official Hybrid evaluation](results/modes/official_evaluate_hybrid.json)); DUO's `rulecheck --strict` passes on its output. The other columns come from one matched run.

Mean S_pMSE fell by 45% with Max fidelity. The Hybrid mode goes lower still: 8.12 at this seed on our own machine and 7.99 in a paired run on GitHub Actions, where Max fidelity scored 12.46 ([results/hybrid_pool.csv](results/hybrid_pool.csv)), also with zero violations and no copies of real records. It pays for that with a holdout score about 7% worse than Max fidelity, so part of the gain is fit to this sample ([docs/modes.md](docs/modes.md)). All three supported modes had zero violations; the fast mode costs +1.9 mean S_pMSE against the baseline. These are recorded experimental results, not guarantees on arbitrary data. The separate lower-scoring calibrated CART experiment was rejected because of copying and poor holdout performance. Per rule, before and after: [table below](#result-at-the-official-settings-50000-rows-seed-2834727).

[Per-rule official results](results/modes/official_evaluate.md) · [Five-seed and holdout comparison](results/modes/benchmark.md) · [Provenance](results/modes/provenance.json) · [Results index](results/README.md)

## Quick start

### Run locally (recommended)

Install Python 3.11 or newer (3.12 is used in CI) and Git. For a first checkout:

```sh
git clone https://github.com/ann1ke/Hackathon-.git
cd Hackathon-
```

Already cloned? Update your checkout and open a terminal in the folder containing `app.py` and the launchers.

| Platform | First launch and subsequent launches |
|---|---|
| macOS / Linux | `sh run.sh` |
| Windows PowerShell / Command Prompt | `.\run.bat` |

The first launch needs internet access to install the dependencies in a local `.venv`. Later launches reuse that environment and repeat setup when installation settings change. Open the **Local URL** printed in the terminal. Keep the terminal open while using the app; press **Ctrl+C** to stop it.

If you see `No module named 'synthpop_constraints'`, stop the server and use the launcher. It installs and starts Streamlit with the same project Python, even if another Streamlit is installed globally or in Anaconda. If setup fails, resolve the first error shown and rerun the launcher.

Both synthetic examples are available in this repository; no separate challenge checkout is needed to run the app. For independent official evaluation, clone the challenge repository as described in [Reproduce and test](#reproduce-and-test).

### Manual installation (alternative)

```bash
python -m venv .venv
```

Activate the environment: `source .venv/bin/activate` (macOS/Linux) or `.venv\Scripts\Activate.ps1` (Windows PowerShell).

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[app]" "synthpop-py==1.0.0"
python -m streamlit run app.py
```

Open the Local URL printed in the terminal (normally [localhost:8501](http://localhost:8501)). Select the DUO or students example, or upload a CSV locally. Define rules, approve them, choose Fast, Hybrid or Max Fidelity, and generate. Inspect the results and download the synthetic data, rules and report. No API key is needed for manual rules and core synthesis.

## Add a business rule

Rules are configuration, not code. Adding a rule for any dataset takes five steps, without changing the engine:

1. **Open the rule file** of the dataset (DUO: [examples/homicide/rules.toml](examples/homicide/rules.toml)), or start a new one. In the app, choose Write my own rules in step 02, then expand Edit the rules directly (TOML).
2. **Optional: short aliases** for long column names under `[aliases]`, e.g. `age_perp = "Age of main perpetrator"`.
3. **Add a `[[rules]]` block:** `id`, `description`, optional `if` (when the rule applies), `then` (what must hold) and `target` (the column the engine steers; the rule's other columns are generated first). A value that follows exactly from other columns becomes a `[[derive]]` block instead.
4. **Check it on the real data:** `RuleSet.from_file(path).check(original)` should report 0 violations for every rule. If a rule breaks only where a value is empty, add `notna(<column>)` to `if`; the validator refuses such a rule otherwise ([why](docs/project-guide.md#empty-values-say-what-they-mean)).
5. **Generate** in the app or with `synthesise(...)` below. The report lists violations per rule, before and after, and the S_pMSE.

For example, a school year cannot exceed the maximum for its school type:

```toml
[tables.max_year]
vmbo = 4
havo = 5
vwo = 6

[[rules]]
id = "year"
description = "The school year fits the school type"
if = "notna(school_type)"
then = "school_year <= max_year[school_type]"
target = "school_year"
```

Run the same engine directly from Python:

```python
import pandas as pd
from synthpop_constraints.api import synthesise

data = pd.read_csv("data/Synthetic_Homicide.csv")
synthetic, report = synthesise(
    data=data, rules="examples/homicide/rules.toml",
    mode="max_fidelity", n=50_000, seed=2834727,
)
print(report["rows_with_violation"], report["quality"]["mean"])
```

See the [rule-authoring guide](docs/project-guide.md#define-your-own-business-rules), [DUO rules](examples/homicide/rules.toml) and [students rules](examples/students/rules.toml). The students benchmark also demonstrates reuse without changing engine code.

## How it works

```mermaid
flowchart LR
    A[Dataset + user rules] --> B[Validation and column ordering]
    L[Optional AI drafts] --> H[Human approval] --> B
    B --> C[synthpop-py custom methods]
    C --> D[Rule-valid candidates]
    D --> E[Mode-specific calibration and copy checks]
    E --> F[Dataset + evaluation report]
```

Constraints are applied during sequential synthesis using `column_order`, `special_syn_method` and `BaseSynthMethod`. The engine uses targeted resampling, derived columns and dependency-aware ordering; higher-fidelity modes select from rule-valid candidates to improve distributions. Impossible configurations are surfaced rather than silently returned as valid.

The optional [AI rule assistant](docs/agent.md) uses GreenPT or an OpenAI-compatible provider to draft and clarify rules. Human approval and deterministic validation are required. Dataset rows are not sent to the model; schema, missingness summaries, rule texts, lookup tables and privacy-filtered check counts may be sent, plus frequent category labels only if explicitly enabled. Avoid entering sensitive text in requirements or lookup tables. The [recorded agent benchmark](results/agent/benchmark.md) improved from 7/11 correct one-shot interpretations to 11/11 after simulated owner clarification; one-shot with all clarifications also achieved 11/11 (one model, one recorded repeat).

## Trade-offs, measured

### How many redraw rounds?

A value that breaks a rule is redrawn from the same CART leaf, at most `max_attempts` times (default 100). What is still invalid then gets the **fallback**: an observed value of the column that is valid for that row, drawn with its original frequency. Redraws keep the model's conditional distribution; the fallback ignores the other columns. Sweep on DUO's data (`fast` engine, 50,000 rows, seed `2834727`, DUO's rulecheck and S_pMSE):

| Max redraw rounds | Fixed by redraws | Fixed by fallback | Infeasible | Violating rows | S_pMSE mean | Seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 991 | 0 | 0 | 24.22 | 8.4 |
| 1 | 720 | 260 | 0 | 0 | 24.35 | 8.0 |
| 10 | 858 | 92 | 0 | 0 | 24.35 | 8.2 |
| 50 | 863 | 87 | 0 | 0 | 24.35 | 8.3 |
| **100 (default)** | 863 | 87 | 0 | 0 | 24.35 | 9.3 |
| 500 | 863 | 87 | 0 | 0 | 24.36 | 13.1 |

- **Every setting reaches 0 violations and 0 infeasible rows;** the rounds decide *how* a value is fixed, not *whether*.
- **10 rounds fix 90% of the invalid values with the model;** after 50 nothing changes. 87 values never get a valid draw from their leaf, so they always need the fallback, and the report counts them.
- **Pairwise S_pMSE hardly reacts** (24.22 to 24.36): only about 2% of the rows are touched and the fallback keeps one-way shares. S_pMSE scores pairs of columns, so it cannot see whether a fallback value fits the rest of the row. We keep the default at 100: values stay as close to the model as possible, for about one second extra. The cost of the rules on S_pMSE (22.41 to 24.34 in `fast`) therefore does not come from the fallback; the calibrated modes recover it and more (12.35).

[Full sweep](results/rounds/sweep.md) · `python benchmarks/rounds_sweep.py --challenge ../onegov3-synthpop-py`

### Enforce during synthesis, or repair afterwards?

Three ways to reach 0 violations, from the same baseline model, at the official settings (DUO's data, 50,000 rows, seed `2834727`, DUO's rulecheck and S_pMSE):

- **Repair afterwards** ([`repair`](src/synthpop_constraints/repair.py)): plain synthpop-py, then recompute derived columns and overwrite every value that breaks a rule with an observed value that is valid for that row. Generic: it reads the same `rules.toml`.
- **Discard afterwards:** generate extra rows with plain synthpop-py and drop every row that breaks a rule.
- **Enforce during synthesis** (ours): `fast`, and `max_fidelity` (enforcement plus calibrated selection).

| 50,000 rows, seed 2834727 | Baseline | Repair afterwards | Discard afterwards | Enforce: `fast` | Enforce: `max_fidelity` |
|---|---:|---:|---:|---:|---:|
| Rows with a violation | 35,935 | **0** | **0** | **0** | **0** |
| Rows changed or dropped after generation | — | 35,935 (72%) changed | 72% of 200,000 dropped | **0** | **0** |
| S_pMSE mean ↓ | 22.41 | 25.34 | 118.12 | 24.34 | **12.35** |
| S_pMSE median ↓ | 23.38 | 26.03 | 50.95 | 26.91 | **9.23** |
| S_pMSE max ↓ (worst column pair) | 58.56 | 97.28 | 1,764.83 | 60.82 | **36.50** |
| Share of 'confession' (original 0.93%) | 0.74% | 0.32% | 0.15% | 0.47% | **0.88%** |
| Holdout S_pMSE mean ↓ (split 1901, fit on half) | 169.2 | **165.8** | 312.5 | 173.1 | 163.9 |

What this shows, honestly:

- **Discarding is not an option:** it keeps only rows where the guessed age difference happens to be right, so the age distributions collapse (worst pair 1,765).
- **Repairing afterwards is close to `fast` on average** (25.34 vs 24.34) and slightly better on this holdout split. Its weak spot is the worst pair: overwriting the evidence type without looking at the rest of the row distorts *Solved × Main evidence type* (97.3; `fast` 60.8), and 'confession' drops to a third of its original share.
- **Enforcing during synthesis wins where it matters:** no finished row is edited, every redraw comes from the same model and is counted, and the calibrated modes build on that valid pool to reach S_pMSE 12.35 with 'confession' at 0.88%.
- Our repair is not silent either: its report counts every overwritten value per column. A plain repair script without that hides the 72% of rows it changes.

[Full comparison](results/repair/comparison.md) (per-rule table, per-column distances, worst pairs) · `python examples/homicide/compare_repair.py --challenge ../onegov3-synthpop-py`

## Jury evidence

[Official judging criteria](https://github.com/govtechnl/onegov3-synthpop-py/blob/main/docs/judging-criteria.md). The following links map our implementation to the requirements, not an official jury assessment.

| ID | Evidence |
|---|---|
| M1 — working prototype | [Engine](src/synthpop_constraints/synthesis.py), [methods](src/synthpop_constraints/methods.py), [app](app.py) |
| M2 — per-rule before/after counts | [Per-rule table](#result-at-the-official-settings-50000-rows-seed-2834727), [official evaluation](results/modes/official_evaluate.md), [parity tests](tests/test_homicide.py) |
| M3 — measured statistical utility | [Benchmark](results/modes/benchmark.md), [quality diagnostics](results/quality/) |
| M4 — open source and rule authoring | [Licence](LICENSE), [how to add a rule](#add-a-business-rule) |
| S1–S4 — reuse, quality, integration, trade-offs | [Students](examples/students/), [mode analysis](docs/modes.md), [redraw-rounds sweep](#how-many-redraw-rounds), [integration](src/synthpop_constraints/synthesis.py) |
| C1–C4 — comparisons, visualization, rule discovery, tests/docs | [Enforce vs repair vs discard](#enforce-during-synthesis-or-repair-afterwards), [experiments](results/modes/experiments.md), [dashboard](results/quality/dashboard.html), [suggestions](results/candidate_rules.md), [tests](tests/) |

## Reproduce and test

From the project directory with your virtual environment active:

```bash
git clone https://github.com/govtechnl/onegov3-synthpop-py.git ../onegov3-synthpop-py
python -m pip install -e ".[dev]" "synthpop-py==1.0.0"
pytest -q
ruff check src tests app.py app_helpers.py
python benchmarks/benchmark_modes.py --challenge ../onegov3-synthpop-py --workers 2
```

The benchmark runs multiple seeds and holdout splits; it is substantially heavier than the hosted demonstration. Use the exact code, challenge revision and package versions in [provenance](results/modes/provenance.json) for historical reproduction. The separate challenge checkout supplies the official checker; set `ONEGOV3_REPO` if it is in another location. More commands, including offline agent replay, are in the [technical guide](docs/project-guide.md#reproduce-the-results).

## Repository structure

```text
app.py, app_helpers.py      Streamlit entry point and workflow helpers
src/synthpop_constraints/   Reusable Python engine and optional agent
examples/                   DUO, students and AI workflow examples
data/                       Licensed synthetic example data and data card
benchmarks/                 Experiment and report generation scripts
results/                    Measured results, provenance and replay files
docs/                       Technical guides and report templates
tests/                      Engine, app and integration tests
.streamlit/                 Hosted/local Streamlit configuration
.github/workflows/          Automated lint and tests
pyproject.toml              Package and dependencies
requirements.txt            Streamlit Cloud installation
run.sh, run.bat             One-command local launchers
launch_app.py               Shared launcher setup and startup
LICENSE, NOTICE.md          EUPL-1.2 licence and attribution
PRIVACY.md                  Privacy notice for the hosted demo
```

## Limitations and responsible use

Single-table, row-level rules only; conflicting constraints or dependencies can make a run infeasible. Calibration costs additional computation and memory. S_pMSE is not a measure of every downstream task. Copy and distance checks are indicators, not formal anonymity or differential privacy guarantees. The hosted demo has restricted data and resources; use the local version for your own data after appropriate privacy review. The extension has not been merged upstream.

## Documentation and attribution

Read the [technical guide](docs/project-guide.md), [mode analysis](docs/modes.md), [AI assistant guide](docs/agent.md), [results index](results/README.md), [data card](data/README.md) and [demo privacy notice](PRIVACY.md).

Developed by **Annike, Rayane, Bastian and Łukasz** for OneGov #3. Thanks to DUO’s Team Synthetische Data, GovTechNL and GreenPT. The code is licensed under [EUPL-1.2](LICENSE); see [NOTICE](NOTICE.md). The bundled synthetic Dutch Homicide Monitor dataset is CC BY 4.0, with fictional challenge rules added by DUO; these do not describe actual law or real cases. Source and credits: [data card](data/README.md), [DOI](https://doi.org/10.5281/zenodo.13378063).

## Benchmark results

Detailed generated tables follow for reproducibility and automated jury review. See the [full evidence index](results/README.md).

<!-- modes:start (numbers filled by benchmarks/render_modes_doc.py) -->
## Result at the official settings (50,000 rows, seed 2834727)

The baseline, `fast` and `max_fidelity` columns come from the same benchmark run, on the same machine, with the same
input, seed and number of rows. The `hybrid` column was measured later on another machine with the same seed and rows
([results/modes/hybrid_runs.json](results/modes/hybrid_runs.json)); its counts are all 0 because DUO's rulecheck passes. Written by `benchmarks/benchmark_modes.py`, scored by DUO's own
`scripts/evaluate.py` on the exported CSV files ([results/modes/official_evaluate.md](results/modes/official_evaluate.md)).
`python -m rulecheck <file> --strict` exits with 0 for every mode.

| Rule (DUO's rulecheck) | baseline (synthpop-py defaults) | `fast` | `hybrid` | `max_fidelity` |
|---|---:|---:|---:|---:|
| 1 Birth city lies in birth country | 294 | 0 | 0 | 0 |
| 2 Age difference matches both ages | 35,556 | 0 | 0 | 0 |
| 3.1 Previous crime not after current crime | 260 | 0 | 0 | 0 |
| 3.2 Release not before current crime | 349 | 0 | 0 | 0 |
| 4 Max 10 years; empty if unsolved | 0 | 0 | 0 | 0 |
| 5 Minors max 5 years, with exception | 105 | 0 | 0 | 0 |
| 6.1 No evidence if unsolved | 0 | 0 | 0 | 0 |
| 6.2 Bullets/ballistics only with firearm | 0 | 0 | 0 | 0 |
| 6.3 No confession if mentally disturbed | 16 | 0 | 0 | 0 |
| 6.4 Confession only if record complete | 203 | 0 | 0 | 0 |
| **Rows with at least 1 violation** | **35,935** | **0** | **0** | **0** |
| S_pMSE mean (lower is better) | 22.41 | 24.34 | 8.12 | 12.35 |

| Provenance | |
|---|---|
| Code | commit `69c30dca67` of this repository; challenge repository at `574fea69ba` |
| Input | `data/Synthetic_Homicide.csv`, SHA-256 `92263a43500fbddedeb5683fc2ced40f9728e11728b0ba36cba5bab36723f19b` |
| Environment | Python 3.13.18; synthpop-py 1.0.0, pandas 3.1.1, scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1 |
| Platform | Linux-6.18.44-fc-v1422-x86_64-with-glibc2.39 |
| Command | `python benchmarks/benchmark_modes.py --challenge <onegov3-synthpop-py> --workers 3` |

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
pool with calibrated trees: the lowest S_pMSE against the original data, at about 2.0 times the time, and
about 7% worse than `max_fidelity` on unseen data.

| 50,000 rows, 5 seeds | S_pMSE mean | violating rows | exact copies | near-copies per 50,000 | closest-record distance (5th pct) | S_pMSE on unseen data (holdout) | seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (synthpop-py defaults) | 22.10 | 36,147 | 0.6 | 8.0 | 0.1180 | 186.4 | 8.1 |
| `fast` | 24.32 | **0** | **0** | 0.0 | 0.1176 | 200.2 | 11.7 |
| `hybrid` | **8.01** | **0** | **0** | 0.0 | 0.1216 | 189.1 | ≈ 301 |
| `max_fidelity` | 12.49 | **0** | **0** | 0.0 | 0.1274 | **177.5** | 150.6 |

The `hybrid` row was measured in a separate run on another machine (`results/modes/hybrid_runs.json`); the paired
comparison with `max_fidelity` on one runner is in [results/hybrid_pool.csv](results/hybrid_pool.csv)
(S_pMSE 8.12 against 12.51, holdout 188.6 against 177.1).

Read this table with three things in mind:

- **The selection step uses the one- and two-way tables of the original data,** the same kind of table S_pMSE
  scores. The holdout result (fit on half of the rows, score on the other half) is the check against overfitting:
  `max_fidelity` is the best there, and `hybrid` buys part of its lower official score with a worse holdout score.
- **Near-copies** are removed only where copies and near-copies are rare (at most 1% of the rows); on data with few
  or coarse columns they are counted and reported instead.
- **These are signals, not a privacy guarantee.**

A configuration with a lower official score (8.30) exists and stays **rejected**: it makes
58.2 exact copies per 50,000 rows and is 56% worse than `fast` on unseen data. What each
mode does, the evidence, what worked and what did not, and the limitations are in [docs/modes.md](docs/modes.md);
all runs are in [results/modes/benchmark.md](results/modes/benchmark.md) (`python benchmarks/benchmark_modes.py`).

<!-- modes:end -->

## Team Leiden Larpers

| Name | GitHub |
|---|---|
| Annike | [@ann1ke](https://github.com/ann1ke) |
| Bastian | [@Bastian2310](https://github.com/Bastian2310) |
| Łukasz | [@lszalus](https://github.com/lszalus) |
| Rayane | [@Mirashinh](https://github.com/Mirashinh) |
