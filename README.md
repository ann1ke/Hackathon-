# synthpop-constraints

**Generate logically valid synthetic data with DUO’s synthpop-py — and measure the statistical cost of enforcing business rules.**

OneGov AI Hackathon Series, Edition #3 · Challenge 3: Synthetic data rules! · Team Leiden Larpers · 9–10 December 2026

[![Tests](https://github.com/ann1ke/Hackathon-/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ann1ke/Hackathon-/actions/workflows/ci.yml) ![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue) ![EUPL-1.2](https://img.shields.io/badge/License-EUPL--1.2-blue) [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://synthpop.streamlit.app/)

[Live demo](https://synthpop.streamlit.app/) · [Quick start](#quick-start) · [Results](#results-at-a-glance) · [Add a rule](#add-a-business-rule) · [Jury evidence](#jury-evidence) · [Technical guide](docs/project-guide.md)

## Try the tool

| | Hosted demo | Local version |
|---|---|---|
| Purpose | Explore the interface without installation | Run the actual tool with your own data |
| Data | Bundled synthetic DUO and artificial student examples; no uploads | Your own CSV or the bundled examples |
| AI | Optional GreenPT, using your own key | Optional GreenPT or compatible model endpoint; manual rules work offline |
| Hosting | Shared Streamlit Community Cloud (US); row caps | Your own computer or organisation-controlled infrastructure |

**[Open the hosted demo](https://synthpop.streamlit.app/)** — explore the interface in your browser. See the [public demo privacy notice](PRIVACY.md). Do not enter personal data into the hosted demo.

**Local version:** follow the [quick start](#quick-start) below. This is the intended route for working with your own datasets.

## Results at a glance

DUO’s challenge asks how to enforce user-defined business rules during synthesis without sacrificing statistical utility. Our extension uses the existing synthpop-py API, not a modified upstream package. Rules are reusable configuration, and the optional AI assistant helps draft them; deterministic code enforces them.

Matched team benchmark, 50,000 rows, seed `2834727`, evaluated with DUO's own tools:

| Metric | Default synthpop-py | Max fidelity |
|---|---:|---:|
| Rows with a violation | 35,862 (71.72%) | **0 (0%)** |
| Checkable rules passing | 3/10 | **10/10** |
| Mean S_pMSE (lower is better) | 21.92 | **12.37** |

Mean S_pMSE fell by 43.6% in this run. All three supported modes had zero violations; the fast mode had worse mean S_pMSE than baseline. These are recorded experimental results, not guarantees on arbitrary data. The separate lower-scoring calibrated CART experiment was rejected because of copying and poor holdout performance.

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

Open [localhost:8501](http://localhost:8501). Select the DUO or students example, or upload a CSV locally. Define rules, approve them, choose Fast, Balanced or Max Fidelity, and generate. Inspect the results and download the synthetic data, rules and report. No API key is needed for manual rules and core synthesis.

## Add a business rule

Rules can be defined through the interface or in TOML, JSON or Python. For example, a school year cannot exceed the maximum for its school type:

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

The optional [AI rule assistant](docs/agent.md) uses GreenPT or an OpenAI-compatible provider to draft and clarify rules. Human approval and deterministic validation are required. Dataset rows are not sent to the model; avoid entering sensitive text in requirements. The [recorded agent benchmark](results/agent/benchmark.md) improved from 7/11 correct one-shot interpretations to 11/11 after simulated owner clarification; one-shot with all clarifications also achieved 11/11 (one model, one recorded repeat).

## Jury evidence

[Official judging criteria](https://github.com/govtechnl/onegov3-synthpop-py/blob/main/docs/judging-criteria.md). The following links map our implementation to the requirements, not an official jury assessment.

| ID | Evidence |
|---|---|
| M1 — working prototype | [Engine](src/synthpop_constraints/synthesis.py), [methods](src/synthpop_constraints/methods.py), [app](app.py) |
| M2 — per-rule before/after counts | [Official evaluation](results/modes/official_evaluate.md), [parity tests](tests/test_homicide.py) |
| M3 — measured statistical utility | [Benchmark](results/modes/benchmark.md), [quality diagnostics](results/quality/) |
| M4 — open source and rule authoring | [Licence](LICENSE), [rule example](#add-a-business-rule) |
| S1–S4 — reuse, quality, integration, trade-offs | [Students](examples/students/), [mode analysis](docs/modes.md), [integration](src/synthpop_constraints/synthesis.py) |
| C1–C4 — comparisons, visualization, rule discovery, tests/docs | [Experiments](results/modes/experiments.md), [dashboard](results/quality/dashboard.html), [suggestions](results/candidate_rules.md), [tests](tests/) |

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
```

## Limitations and responsible use

Single-table, row-level rules only; conflicting constraints or dependencies can make a run infeasible. Calibration costs additional computation and memory. S_pMSE is not a measure of every downstream task. Copy and distance checks are indicators, not formal anonymity or differential privacy guarantees. The hosted demo has restricted data and resources; use the local version for your own data after appropriate privacy review. The extension has not been merged upstream.

## Documentation and attribution

Read the [technical guide](docs/project-guide.md), [mode analysis](docs/modes.md), [AI assistant guide](docs/agent.md), [results index](results/README.md), [data card](data/README.md) and [demo privacy notice](PRIVACY.md).

Developed by **Annike, Rayane, Bastian and Lukasz** for OneGov #3. Thanks to DUO’s Team Synthetische Data, GovTechNL and GreenPT. The code is licensed under [EUPL-1.2](LICENSE); see [NOTICE](NOTICE.md). The bundled synthetic Dutch Homicide Monitor dataset is CC BY 4.0, with fictional challenge rules added by DUO; these do not describe actual law or real cases. Source and credits: [data card](data/README.md), [DOI](https://doi.org/10.5281/zenodo.13378063).

## Benchmark results

Detailed generated tables follow for reproducibility and automated jury review. See the [full evidence index](results/README.md).

<!-- modes:start (numbers filled by benchmarks/render_modes_doc.py) -->
## Result at the official settings (50,000 rows, seed 2834727)

Selected supported modes from one matched historical comparison: every column below comes from the same benchmark run, on the same machine, with the same input, seed and number of rows. Written by `benchmarks/benchmark_modes.py`, scored by DUO's own `scripts/evaluate.py` on the exported CSV files ([results/modes/official_evaluate.md](results/modes/official_evaluate.md)).

`python -m rulecheck <file> --strict` exits with 0 for every mode.

| Rule (DUO's rulecheck) | baseline (synthpop-py defaults) | `fast` | `balanced` | `max_fidelity` |
|---|---:|---:|---:|---:|
| 1 Birth city lies in birth country | 297 | 0 | 0 | 0 |
| 2 Age difference matches both ages | 35,499 | 0 | 0 | 0 |
| 3.1 Previous crime not after current crime | 302 | 0 | 0 | 0 |
| 3.2 Release not before current crime | 348 | 0 | 0 | 0 |
| 4 Max 10 years; empty if unsolved | 0 | 0 | 0 | 0 |
| 5 Minors max 5 years, with exception | 124 | 0 | 0 | 0 |
| 6.1 No evidence if unsolved | 0 | 0 | 0 | 0 |
| 6.2 Bullets/ballistics only with firearm | 0 | 0 | 0 | 0 |
| 6.3 No confession if mentally disturbed | 15 | 0 | 0 | 0 |
| 6.4 Confession only if record complete | 210 | 0 | 0 | 0 |
| **Rows with at least 1 violation** | **35,862** | **0** | **0** | **0** |
| S_pMSE mean (lower is better) | 21.92 | 24.30 | 16.80 | 12.37 |

| Provenance | |
|---|---|
| Code | commit `267080b0fc` of this repository; challenge repository at `574fea69ba` |
| Input | `data/Synthetic_Homicide.csv`, SHA-256 `92263a43500fbddedeb5683fc2ced40f9728e11728b0ba36cba5bab36723f19b` |
| Environment | Python 3.14.6; synthpop-py 1.0.0, pandas 3.1.2, scikit-learn 1.9.1, numpy 2.5.5, scipy 1.18.1 |
| Platform | macOS-26.6.2-arm64-arm-64bit-Mach-O |
| Command | `python benchmarks/benchmark_modes.py --challenge <onegov3-synthpop-py> --workers 6` |

**About the baseline.** DUO's [docs/baseline.md](https://github.com/govtechnl/onegov3-synthpop-py/blob/main/docs/baseline.md) reports 35,935 violating rows and S_pMSE 22.41 for the same seed. On our machine DUO's unmodified `scripts/baseline.py`, in a fresh environment with synthpop-py 1.0.0 from PyPI, gives the baseline shown above. We have not established which difference in platform or packages causes this; DUO's docs say to expect small differences between environments. Compare each mode with the baseline of the same run, as this table does, and not with a baseline from another machine.

## Modes: quality against cost

`synthesise(data, rules, mode="fast" | "balanced" | "max_fidelity", n=None, seed=None)` returns `(synthetic_df, report_dict)`. It is the one entry point in `synthpop_constraints.api`; the modes are registered there with `register_mode`, so the app lists them.

No successfully returned dataset from this high-level API contains an exact copy of an input record. Such rows are replaced with newly generated ones. Near-copies (one column differs from an input record) are replaced too when they are rare, as on DUO's data. The report and the app show the privacy results.

`fast` is the core constraint-aware engine. The other modes generate a larger pool of rule-valid rows and select those that better reproduce the original data's one-way and two-way distributions. `max_fidelity` builds half of its pool with smoother trees.

| 50,000 rows, 5 seeds | S_pMSE mean | Violating rows | Exact copies | Near-copies per 50,000 | Closest-record distance (5th pct) | S_pMSE on unseen data (holdout) | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (synthpop-py defaults) | 22.08 | 36,092 | 0.6 | 4.5 | 0.1177 | 187.7 | 4.0 |
| `fast` | 24.22 | **0** | **0** | 0.0 | 0.1181 | 200.4 | 5.4 |
| `balanced` | 16.69 | **0** | **0** | 0.0 | 0.1181 | 189.3 | 14.0 |
| `max_fidelity` | **12.57** | **0** | **0** | 0.0 | 0.1273 | 177.3 | 71.7 |

Read this table with three things in mind:

- **The selection step uses the one- and two-way tables of the original data**, the same kind of table S_pMSE scores. The holdout result (fit on half of the rows, score on the other half) is the check against overfitting.
- **Near-copies** are removed only where copies and near-copies are rare (at most 1% of the rows); on data with few or coarse columns they are counted and reported instead.
- **These are signals, not a privacy guarantee.**

An experimental configuration with a lower S_pMSE (8.30 averaged over five seeds) remains **rejected**: it makes 55.6 exact copies per 50,000 rows on average and is 56% worse than `fast` on unseen data.

What each mode does, the evidence, what worked and what did not, and the limitations are in [docs/modes.md](docs/modes.md); all runs are in [results/modes/benchmark.md](results/modes/benchmark.md).

<!-- modes:end -->
