# synthpop-constraints

**Rule-aware synthetic data generation, without compromising on statistical quality.**

An open-source extension to DUO's [synthpop-py](https://github.com/duonl/synthpop-py), developed for the **OneGov AI Hackathon Series — Edition #3**, Challenge 3: *Synthetic data rules!*

[![Tests](https://github.com/ann1ke/Hackathon-/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ann1ke/Hackathon-/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-EUPL--1.2-blue)
![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![OneGov](https://img.shields.io/badge/OneGov-Hackathon%20%233-orange)

[Quick start](#quick-start) · [Results](#benchmark-results) · [Architecture](#architecture) · [Business rules](#define-your-own-business-rules) · [AI assistant](#ai-rule-assistant) · [Jury evidence](#challenge-requirements-and-evidence)

---

## Overview

Synthetic data should not only look statistically realistic — it should also be logically possible.

Traditional synthesis models learn relationships from data but do not inherently understand the business rules governing it. This can produce impossible combinations, such as a sixth-year HAVO student or an age difference that contradicts the underlying ages.

**synthpop-constraints** solves this by incorporating user-defined business rules directly into the sequential synthesis process of synthpop-py.

Our solution combines:

- **Constraint-aware synthesis:** enforce business rules while generating data, rather than silently repairing invalid records afterwards.
- **Statistical optimization:** improve the fidelity of synthetic datasets through calibrated selection.
- **Reusable rule definitions:** configure new datasets through TOML, JSON or Python without modifying the engine.
- **AI-assisted rule authoring:** translate natural-language requirements into validated, human-approved rules.
- **Privacy-aware processing:** detect exact copies, report disclosure indicators and restrict information shared with external language models.
- **Accessible interface:** manage the entire workflow through a local Streamlit application.

The original synthpop-py library remains unchanged. Our implementation uses its existing extension points, making the solution independently maintainable and suitable for further review by DUO.

## Results at a glance

In our matched benchmark using DUO's challenge dataset, 50,000 generated rows and seed `2834727`:

| Metric | synthpop-py baseline | Our max-fidelity mode |
|---|---:|---:|
| Generated rows | 50,000 | 50,000 |
| Rows violating business rules | 35,862 | **0** |
| Invalid rows | 71.72% | **0%** |
| Business rules passing validation | 3/10 | **10/10** |
| Mean S_pMSE ↓ | 21.92 | **12.37** |
| Relative improvement in mean S_pMSE | — | **43.6%** |

**Zero business rule violations, with improved statistical fidelity in the measured benchmark.**

All four supported synthesis modes achieved zero violations of DUO's ten checkable business rules. Results were evaluated using the official challenge tooling.

These are measured benchmark results, not universal guarantees for arbitrary datasets or rule configurations.

[Full official evaluation](results/modes/official_evaluate.md) · [Multi-seed benchmark](results/modes/benchmark.md) · [Benchmark provenance](results/modes/provenance.json)

---

## Quick start

### Run the app locally

Install Python 3.11 or newer (3.12 is the version used in CI) and Git. For a first checkout, open a terminal in the folder where you want both repositories and run:

```sh
git clone https://github.com/ann1ke/Hackathon-.git
git clone https://github.com/govtechnl/onegov3-synthpop-py.git
cd Hackathon-
```

Already cloned the project? Open a terminal in the existing folder containing `app.py` and the launchers. If your copy predates the launchers, update your checkout first.

| Platform | Run this on the first launch and every time afterwards |
| --- | --- |
| macOS or Linux | `sh run.sh` |
| Windows PowerShell or Command Prompt | `.\run.bat` |

The first launch needs internet access to install the app and its dependencies in a local `.venv`. Later launches reuse that environment and repeat setup when the project's installation settings change. Open the **Local URL** printed in the terminal. Keep the terminal open while using the app and press **Ctrl+C** there to stop it.

**If you see `No module named 'synthpop_constraints'`**, stop the running server and use the launcher above. It installs and starts Streamlit with the same project Python, even if a different Streamlit is installed globally or in Anaconda. If setup reports an installation error, resolve the first error shown and run the same launcher again.

The core app runs locally. An external AI service is optional. The official challenge repository supplies DUO's example dataset and evaluation tools. You can skip that clone for custom CSV uploads or the built-in artificial students example. If the challenge repository is elsewhere, set `ONEGOV3_REPO` to its location.

### Quick Python example

The package can also be used independently of the graphical interface.

```python
import pandas as pd
from synthpop_constraints.api import synthesise

original = pd.read_csv(
    "../onegov3-synthpop-py/data/Synthetic_Homicide.csv"
)

synthetic, report = synthesise(
    data=original,
    rules="examples/homicide/rules.toml",
    mode="max_fidelity",
    n=50_000,
    seed=2834727,
)

print("Invalid rows:", report["rows_with_violation"])
print("Mean S_pMSE:", report["quality"]["mean"])

synthetic.to_csv("synthetic_output.csv", index=False)
```

The API accepts rule configurations as TOML, JSON, dictionaries or `RuleSet` objects.

---

## Application

The Streamlit application guides data scientists through five steps, from uploading a dataset to generating and evaluating synthetic data.

| Step | Functionality |
|---|---|
| **01 — Data** | Upload a CSV or select the DUO or artificial students example. |
| **02 — Rules** | Define business rules manually, edit TOML or use the optional AI assistant. |
| **03 — Approval** | Validate rules, clarify ambiguities and approve, edit or reject individual rules. A rule with an error cannot be approved, for example one that would [fill in every empty value](#empty-values-say-what-they-mean) of a column. |
| **04 — Generation** | Select synthesis mode, sample size and random seed. |
| **05 — Results** | Compare rule violations, statistical quality and privacy indicators, then export results. |

Users can download the synthetic dataset, approved rule configuration and evaluation reports, including the audit history.

The results screen counts violations "before" and "after" with **the rules approved in that session**. A count can therefore differ from DUO's rulecheck when an approved rule says something else than DUO's rule. If not every rule was approved, the result is labelled as an approved subset and the file names say so (for example `_subset11of12`). To reproduce or investigate a run, keep the approved rules (TOML) or the JSON report: they hold the exact rules that were used.

<!-- Optional: insert actual application screenshots here after uploading them. -->

### Two ways to define rules

**Manual rule authoring**

A structured interface allows users to define conditions, constraints and target columns without writing Python. Rules can also be edited directly in TOML.

**AI-assisted rule authoring**

Users describe requirements in natural language. The assistant drafts structured rules, validates them and asks questions when requirements are ambiguous.

No AI-generated rule enters the synthesis process without human approval.

---

## Architecture

Our implementation separates business logic, synthesis, statistical evaluation and user interaction.

```mermaid
flowchart TD
    A["Original dataset"] --> E["Rule-aware synthesis"]
    B["Manual rule authoring"] --> D["Validated rule configuration"]
    C["Optional AI assistant"] --> H["Human approval"]
    H --> D
    D --> P["Dependency and column-order planner"]
    P --> E
    E --> F["DUO synthpop-py"]
    F --> G["Rule-valid synthetic candidates"]
    G --> I["Mode-specific statistical calibration"]
    I --> J["Copy and disclosure checks"]
    J --> K["Rule and statistical evaluation"]
    K --> L["Synthetic dataset and evaluation report"]
```

### Core synthesis engine

The engine integrates with synthpop-py through `column_order`, `special_syn_method` and `BaseSynthMethod`.

It introduces five complementary mechanisms:

1. **Dependency-aware ordering:** prerequisite columns are synthesized before columns whose values depend on them.
2. **Constrained synthesis:** candidate values are checked against the rules applicable to the current column.
3. **Targeted resampling:** invalid proposals are regenerated, with bounded attempts and explicitly reported fallback behavior.
4. **Rule-aware predictors:** deterministic features help the underlying CART model learn when particular values are permitted.
5. **Derived columns:** deterministic values are calculated from already synthesized columns instead of being independently generated.

For example, an age difference is derived from the two generated ages rather than independently sampled.

Impossible configurations are reported explicitly. The high-level synthesis API raises an error when the requested rules cannot be satisfied instead of silently returning infeasible records.

### Statistical calibration

The optimization layer selects from larger pools of rule-valid synthetic candidates to better reproduce the original dataset's marginal and pairwise distributions.

This separates two complementary objectives:

- **Logical validity:** records must satisfy the approved business rules.
- **Statistical utility:** the synthetic dataset should preserve meaningful distributions and relationships.

The calibration layer is evaluated against both the original data and unseen holdout data to investigate overfitting.

---

## Benchmark results

<!-- modes:start (numbers filled by benchmarks/render_modes_doc.py) -->
## Result at the official settings (50,000 rows, seed 2834727)

One matched comparison: every column below comes from the same benchmark run, on the same machine, with the same input, seed and number of rows. Written by `benchmarks/benchmark_modes.py`, scored by DUO's own `scripts/evaluate.py` on the exported CSV files ([results/modes/official_evaluate.md](results/modes/official_evaluate.md)).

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

**About the baseline.** DUO's [docs/baseline.md](https://github.com/govtechnl/onegov3-synthpop-py/blob/main/docs/baseline.md) reports 35,935 violating rows and S_pMSE 22.41 for the same seed. On our machine DUO's unmodified `scripts/baseline.py`, in a fresh environment with synthpop-py 1.0.0 from PyPI, gives the baseline shown above. We have not established which difference in platform or packages causes this; DUO's docs say to expect small differences between environments. Compare each mode with the baseline of the same run, as this table does, and not with a baseline from another machine.

## Modes: quality against cost

`synthesise(data, rules, mode="fast" | "balanced" | "high_fidelity" | "max_fidelity", n=None, seed=None)` returns `(synthetic_df, report_dict)`. It is the one entry point in `synthpop_constraints.api`; the modes are registered there with `register_mode`, so the app lists them.

No successfully returned dataset from this high-level API contains an exact copy of an input record. Such rows are replaced with newly generated ones. Near-copies (one column differs from an input record) are replaced too when they are rare, as on DUO's data. The report and the app show the privacy results.

`fast` is the core constraint-aware engine. The other modes generate a larger pool of rule-valid rows and select those that better reproduce the original data's one-way and two-way distributions. `max_fidelity` builds half of its pool with smoother trees.

| 50,000 rows, 5 seeds | S_pMSE mean | Violating rows | Exact copies | Near-copies per 50,000 | Closest-record distance (5th pct) | S_pMSE on unseen data (holdout) | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (synthpop-py defaults) | 22.08 | 36,092 | 0.6 | 4.5 | 0.1177 | 187.7 | 4.0 |
| `fast` | 24.22 | **0** | **0** | 0.0 | 0.1181 | 200.4 | 5.4 |
| `balanced` | 16.69 | **0** | **0** | 0.0 | 0.1181 | 189.3 | 14.0 |
| `high_fidelity` | 15.77 | **0** | **0** | 0.0 | 0.1176 | 185.1 | 30.6 |
| `max_fidelity` | **12.57** | **0** | **0** | 0.0 | 0.1273 | 177.3 | 71.7 |

Read this table with three things in mind:

- **The selection step uses the one- and two-way tables of the original data**, the same kind of table S_pMSE scores. The holdout result (fit on half of the rows, score on the other half) is the check against overfitting.
- **Near-copies** are removed only where copies and near-copies are rare (at most 1% of the rows); on data with few or coarse columns they are counted and reported instead.
- **These are signals, not a privacy guarantee.**

An experimental configuration with a lower S_pMSE (8.30 averaged over five seeds) remains **rejected**: it makes 55.6 exact copies per 50,000 rows on average and is 56% worse than `fast` on unseen data.

What each mode does, the evidence, what worked and what did not, and the limitations are in [docs/modes.md](docs/modes.md); all runs are in [results/modes/benchmark.md](results/modes/benchmark.md).

<!-- modes:end -->

### Why not simply discard invalid records?

We also evaluated a generate-and-discard approach during the development of the first constraint engine.

| Approach — historical experiment | Invalid rows | Mean S_pMSE ↓ |
|---|---:|---:|
| Unconstrained baseline | 35,862 | 21.92 |
| Generate and discard invalid records | 0 | 114.89 |
| Initial in-synthesis constraint engine | 0 | 24.32 |

Discarding invalid records achieved logical validity but severely distorted statistical relationships.

This demonstrates why business rules should be integrated into synthesis rather than treated solely as a post-processing step.

These earlier results predate the current statistical calibration and copy-control mechanisms.

See [historical experiment results](results/comparison.md) and [multi-seed comparisons](results/seeds.md).

---

## Define your own business rules

Business rules are kept separate from the synthesis engine. A data scientist can adapt the package to another dataset without changing the implementation.

### Example: Dutch education data

A school year must be valid for its school type.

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

The configuration defines:

| Field | Purpose |
|---|---|
| `id` | Unique rule identifier |
| `description` | Human-readable explanation |
| `if` | Optional activation condition |
| `then` | Constraint that must hold |
| `target` | Column whose synthesis is constrained |

The engine resolves dependencies and ensures that the required input columns are available before enforcing the constraint.

### Derived columns

Some values should be computed rather than independently synthesized.

```toml
[[derive]]
column = "graduation_date"
expression = "enrolment_date + days_to_graduate"
missing = "propagate"
```

### Expression language

The rule language supports:

- Numerical and logical comparisons.
- Arithmetic expressions.
- Conditional requirements.
- Membership checks and lookup tables.
- Missing-value handling with `isna()` and `notna()`.
- Column aliases and deterministic derivations.

Expressions are evaluated through a restricted expression implementation rather than unrestricted execution of arbitrary Python code.

Missing values follow the package's pandas-based semantics. Users should explicitly specify how missing values affect each rule.

See the complete [DUO rule configuration](examples/homicide/rules.toml), [students rule configuration](examples/students/rules.toml) and [expression implementation](src/synthpop_constraints/expressions.py).

### Empty values: say what they mean

How a rule treats an empty value decides more than it seems. `then = "previous <= current"` is false when `previous` is empty, so without a guard every row with an empty previous date breaks the rule. The engine would then do what it was told and fill in every empty value of that column.

We measured this on DUO's data (`max_fidelity`, 50,000 rows, seed `2834727`, scored with DUO's `scripts/evaluate.py`). The only difference between the two runs is the condition of rule 3.1:

| Rule 3.1 | Baseline rows it flags | Empty previous-crime dates in the result | Mean S_pMSE ↓ |
|---|---:|---:|---:|
| `if notna(date_previous) and notna(date_crime)` (DUO's rule) | 302 | 43.6% (original: 43.1%) | 12.37 |
| `if notna(date_crime)` (an empty previous date is a violation) | 21,918 | 0% | 670.94 |

Both results have 0 rule violations, so the violation count does not show the problem; only the quality does. The 22 column pairs that involve the previous-crime date carry the whole loss; the other pairs barely change.

The validator therefore refuses such a rule (error `fills_empty_values`). If every original row that breaks a rule has an empty value in the column the rule steers, the rule cannot be approved: not in the application, not by the AI assistant and not through `RuleSession.approve`. The message names the column and the fix: add `notna(<column>)` to the condition.

This check needs the original data, so it lives in the validator. A rule file passed straight to `synthesise()` or `constrained_synthesiser()` is not validated this way; there, fitting warns that the original data breaks the rule (`RuleWarning`, with the count). Check a hand-written file first with `rules.check(original)`: it should report 0 for every rule.

### Generalization beyond DUO's challenge dataset

To demonstrate that the solution is dataset-independent, we applied the same engine to an artificial students dataset containing school types, school years, grades and registration information.

| 20,000 synthetic student records | Baseline | Max fidelity |
|---|---:|---:|
| Rows violating business rules | 680 | **0** |
| Mean S_pMSE ↓ | 4.365 | **3.859** |

No changes to the core constraint engine were required.

Near-copies remain common in this low-dimensional dataset and are reported rather than automatically removed. This illustrates why privacy indicators must be interpreted in the context of each dataset.

[Students example](examples/students/) · [Second-dataset benchmark](results/modes/students.json)

---

## AI rule assistant

The optional AI assistant bridges the gap between domain knowledge and executable business rules.

A data scientist can describe a requirement in plain language. The assistant converts it into the structured rule format, uses deterministic validation tools, asks clarification questions and presents the result for human approval.

```mermaid
flowchart TD
    A["Natural-language requirement"] --> B["Privacy-filtered metadata"]
    B --> C["GreenPT or local language model"]
    C --> D["Structured rule draft"]
    D --> E["Deterministic validation"]
    E --> F{"Rule requires clarification?"}
    F -->|Yes| G["Ask the data owner"]
    G --> C
    F -->|No| H["Human review and approval"]
    H -->|Revise| C
    H -->|Approve| I["Approved TOML rule"]
    I --> J["Deterministic synthesis engine"]
```

### GreenPT integration

The assistant supports the GreenPT OpenAI-compatible API, using `glm-5.3` in the recorded benchmark.

GreenPT is used for:

- Translating natural-language requirements into structured rules.
- Identifying ambiguities and asking clarification questions.
- Explaining validation results.
- Reviewing candidate business rules discovered from data.

The model does not generate synthetic records, decide whether individual records satisfy rules or replace the deterministic constraint engine.

The model provider is replaceable through an OpenAI-compatible interface, including local model servers. Core synthesis and manual rule authoring work without an external AI service.

### Measured contribution

We compared a single structured LLM call with our interactive agent workflow.

| Approach | Correct interpretations |
|---|---:|
| One-shot LLM call from the challenge brief | 7/11 |
| Agent with validation and data-owner clarification | **11/11** |
| One-shot LLM call with all documented clarifications provided | 11/11 |

Correctness means the drafted rule flags exactly the same rows as DUO's reference checker on the original dataset, the baseline synthetic dataset and held-out scrambled data.

The benchmark covers one model and one recorded repeat, with a simulated data owner using DUO's documented clarifications. It demonstrates the value of resolving ambiguity but does not establish a general model-performance guarantee.

The agent's approval mechanism also prevents rules with unresolved clarification questions from being enforced.

[Agent architecture](docs/agent.md) · [Agent benchmark](results/agent/benchmark.md) · [Recorded sessions](results/agent/cassettes/)

### Discovering candidate rules

The package can identify potential missing business rules through deterministic analysis of patterns in the original dataset.

The optional AI assistant reviews these candidates and translates them into questions for the data owner.

Candidate rules are never automatically adopted. They require evidence, validation and human approval.

[Candidate rules](results/candidate_rules.md) · [AI-reviewed suggestions](results/agent/suggestions.md)

---

## Digital autonomy, privacy and governance

The project is designed around the OneGov theme of digital autonomy and sovereignty.

| Principle | Implementation |
|---|---|
| Open source | European Union Public Licence, EUPL-1.2 |
| Local execution | Core synthesis and evaluation run locally |
| No mandatory AI dependency | Manual rules and deterministic synthesis work without an LLM |
| Provider independence | Replaceable OpenAI-compatible model interface |
| Human oversight | Explicit approval of AI-generated business rules |
| Auditability | Rule versions, validation results and hash-chained audit history |
| Reproducibility | Recorded seeds, benchmark provenance and automated tests |
| Compatibility | Existing synthpop-py extension points; no upstream modification |

### Privacy controls

The synthesis API checks for exact copies of input records, reports near-copies and measures distance to the closest input record.

The AI assistant applies a separate information-sharing boundary:

- Dataset rows are not transmitted to the language model.
- The model receives permitted schema metadata, user-supplied requirements, lookup tables and filtered validation information.
- Validation counts below ten are suppressed.
- Category labels are shared only when explicitly enabled and subject to the applicable frequency threshold.
- API keys are obtained from environment variables or session-only input and are not intended to be persisted in reports or logs.

Users should avoid including sensitive personal information in manually entered requirements or lookup tables.

Synthetic data and disclosure indicators do not establish formal anonymity, GDPR compliance or differential privacy.

---

## Challenge requirements and evidence

Our implementation addresses the mandatory, distinguishing and bonus criteria of the official DUO challenge.

The authoritative requirements are available in the [OneGov challenge repository](https://github.com/govtechnl/onegov3-synthpop-py/blob/main/docs/judging-criteria.md).

| ID | Challenge criterion | Implementation and evidence |
|---|---|---|
| **M1** | Working prototype enforcing user-defined rules during synthesis | [Synthesis engine](src/synthpop_constraints/synthesis.py), [constraint methods](src/synthpop_constraints/methods.py) |
| **M2** | Before-and-after violation counts per rule | [Official evaluation](results/modes/official_evaluate.md), [rulecheck parity tests](tests/test_homicide.py) |
| **M3** | Measure the effect on statistical quality | [Mode benchmarks](results/modes/benchmark.md), [quality reports](results/quality/) |
| **M4** | Open-source implementation and rule-authoring documentation | [Licence](LICENSE), [example rules](examples/students/rules.toml) |
| **S1** | Add rules for another dataset without modifying source code | [Students example](examples/students/) |
| **S2** | Reduce violations while preserving statistical quality | [Official benchmark](results/modes/official_evaluate.md) |
| **S3** | Integrate with the synthpop-py architecture | [Native synthesis integration](src/synthpop_constraints/synthesis.py) |
| **S4** | Quantify rule-enforcement and quality trade-offs | [Modes documentation](docs/modes.md) |
| **C1** | Compare multiple approaches | [Experimental comparison](results/comparison.md), [optimization experiments](results/modes/experiments.md) |
| **C2** | Visualize violations and statistical quality | [Streamlit application](app.py), [interactive chart](results/chart.html) |
| **C3** | Suggest potentially missing business rules | [Rule discovery](src/synthpop_constraints/suggest.py), [candidate rules](results/candidate_rules.md) |
| **C4** | Provide tested and documented code for review | [Tests](tests/), [documentation](docs/), [continuous integration](.github/workflows/ci.yml) |

These links provide evidence for evaluation; they do not represent an official jury assessment.

---

## Repository structure

```text
Hackathon-/
│
├── src/synthpop_constraints/
│   ├── api.py             # Shared synthesis and evaluation API
│   ├── expressions.py     # Restricted expression language
│   ├── rules.py           # Rule definitions and configuration
│   ├── ordering.py        # Column dependencies
│   ├── methods.py         # Constraint-aware synthesis methods
│   ├── synthesis.py       # Native synthpop-py integration
│   ├── modes.py           # Configurable synthesis modes
│   ├── calibration.py     # Statistical calibration
│   ├── calibrated.py      # Experimental calibrated CART
│   ├── privacy.py         # Disclosure indicators
│   ├── diagnostics.py     # Statistical diagnostics
│   ├── suggest.py         # Candidate rule discovery
│   └── agent/             # Optional AI rule assistant
│
├── examples/
│   ├── homicide/          # Official DUO challenge
│   ├── students/          # Generalization to another dataset
│   └── agent/             # AI benchmarks and demonstrations
│
├── benchmarks/            # Statistical optimization and evaluation
├── results/               # Reproducible experimental evidence
├── docs/                  # Technical documentation
├── tests/                 # Unit and integration tests
├── .github/workflows/     # Continuous integration
├── .streamlit/            # Application configuration
├── app.py                 # Streamlit interface
├── app_helpers.py         # Application workflow logic
├── pyproject.toml         # Dependencies and packaging
└── LICENSE                # EUPL-1.2
```

## Reproduce the results

### Development environment

From the repository root, with the neighboring challenge repository available:

```bash
python -m pip install -e ".[dev]" "synthpop-py==1.0.0"
```

### Run automated tests

```bash
pytest
```

```bash
ruff check src tests app.py app_helpers.py
```

The test suite covers rule evaluation, dependency ordering, constraint enforcement, DUO rulecheck parity, statistical modes, the AI workflow and the graphical application.

GitHub Actions runs automated linting and tests on pull requests and pushes to `main`.

### Reproduce the main benchmark

```bash
python benchmarks/benchmark_modes.py --challenge ../onegov3-synthpop-py --workers 6
```

The benchmark uses DUO's evaluation tooling and records the environment, input dataset identity, code revision and random seeds.

### Additional experiments

```bash
# Compare synthesis approaches
python examples/homicide/run_experiments.py

# Repeat experiments over multiple seeds
python examples/homicide/benchmark_seeds.py --seeds 5

# Demonstrate reuse on another dataset
python examples/students/run_example.py

# Benchmark synthesis modes on the second dataset
python benchmarks/second_dataset.py

# Discover candidate business rules
python examples/homicide/suggest_rules.py
```

### Reproduce the AI workflow offline

```bash
python examples/agent/demo.py --yes
python examples/agent/benchmark.py --replay
```

These commands use recorded AI sessions, allowing the demonstrated workflow to be replayed without a live model API.

### Regenerate benchmark documentation

```bash
python benchmarks/render_modes_doc.py
```

The benchmark documentation is generated from committed experimental results. Its templates are stored in [docs/](docs/).

For exact historical reproduction, consult [benchmark provenance](results/modes/provenance.json) for the recorded code revision, dependency versions, platform and dataset checksum. Results may differ slightly across environments.

---

## Assumptions and limitations

This repository is a hackathon prototype intended for further testing, review and development.

- The engine currently focuses on row-level business rules within a single table. Cross-row uniqueness, relational constraints and multi-table synthesis are outside the current scope.
- Rules depend on a feasible synthesis order. Conflicting dependencies or impossible combinations may prevent synthesis from completing.
- Original datasets should generally satisfy their declared business rules. Existing violations are reported during fitting. A rule that the original data breaks only where the steered column is empty is refused at approval (see [Empty values](#empty-values-say-what-they-mean)); other contradictions are warnings that a person must accept.
- The application counts violations with the rules approved in the session. Use DUO's `scripts/evaluate.py` on the exported CSV for the official count.
- Fallback sampling uses observed column values and may weaken some conditional relationships. Its usage is reported.
- Statistical calibration introduces additional computation and memory usage.
- Pairwise S_pMSE measures statistical fidelity but does not capture every downstream use case.
- Exact-copy prevention and other disclosure indicators do not provide formal privacy guarantees.
- The optional AI assistant requires human validation. Its recorded evaluation covers one model and one repeat.
- The solution has not been merged into the official synthpop-py library and remains subject to upstream review.

Detailed trade-offs, rejected approaches and experimental evidence are available in the [modes documentation](docs/modes.md), [agent documentation](docs/agent.md) and [results directory](results/).

## Documentation

| Resource | Description |
|---|---|
| [Synthesis modes](docs/modes.md) | Statistical optimization, benchmarks and trade-offs |
| [AI rule assistant](docs/agent.md) | Architecture, validation, privacy and integration |
| [Official evaluation](results/modes/official_evaluate.md) | Per-rule challenge results |
| [Benchmark provenance](results/modes/provenance.json) | Reproduction information |
| [Quality reports](results/quality/) | Detailed statistical diagnostics |
| [DUO example](examples/homicide/) | Official challenge implementation |
| [Students example](examples/students/) | Dataset-independent rule enforcement |
| [Historical development documentation](https://github.com/ann1ke/Hackathon-/blob/ccd9b694f3e247780c86576baa7b65b46d443741/README.md) | Earlier implementation explanations and experiments |

## Future development

Potential next steps, subject to discussion with DUO:

- Further independent validation on public-sector datasets.
- More extensive tests for complex and conflicting business rules.
- Improved statistical and disclosure-risk evaluation.
- Expanded rule-authoring functionality.
- Review of the implementation for potential upstream adoption.

## Team

Developed by **Annike, Rayane, Bastian and Lukasz** for the OneGov AI Hackathon Series — Edition #3, 9–10 December 2026, The Hague.

**Challenge:** Synthetic data rules! Business rules in synthpop-py.

**Challenge owner:** Team Synthetische Data, DUO.

**Technology partner:** GreenPT.

## Acknowledgements

We thank DUO's Team Synthetische Data for developing synthpop-py, providing the challenge dataset and defining the business rules, and GovTechNL and the OneGov organizers for facilitating the hackathon.

- [DUO — synthpop-py](https://github.com/duonl/synthpop-py)
- [Official OneGov challenge repository](https://github.com/govtechnl/onegov3-synthpop-py)
- [DUO business rules issue #332](https://github.com/duonl/synthpop-py/issues/332)
- [synthpop-py documentation](https://synthpop-py.readthedocs.io/)
- [GreenPT](https://greenpt.nl/)

The official challenge dataset is based on the [Synthetic Dutch Homicide Monitor](https://doi.org/10.5281/zenodo.13378063), published under CC BY 4.0, with additional fictional business rules supplied by DUO.

The dataset contains synthetic records. The challenge rules are artificial constraints and do not describe actual criminal law or real cases.

## Licence

This project is distributed under the **European Union Public Licence, version 1.2 (EUPL-1.2)**, matching the licence of synthpop-py.

See [LICENSE](LICENSE) for details.

---

**Built for reusable, transparent and rule-aware synthetic data generation in the public sector.**
