# Orda — technical guide

**Rule-aware synthetic data generation with measured statistical quality trade-offs.**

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

**Orda** (Python package `synthpop-constraints`) addresses this by incorporating user-defined business rules directly into the sequential synthesis process of synthpop-py.

Our solution combines:

- **Constraint-aware synthesis:** enforce business rules while generating data, rather than silently repairing invalid records afterwards.
- **Statistical optimization:** improve the fidelity of synthetic datasets through calibrated selection.
- **Reusable rule definitions:** configure new datasets through TOML, JSON or Python without modifying the engine.
- **AI-assisted rule authoring:** translate natural-language requirements into validated, human-approved rules.
- **Privacy-aware processing:** detect exact copies, report disclosure indicators and restrict information shared with external language models.
- **Accessible interface:** manage the entire workflow through a local Streamlit application.

The original synthpop-py library remains unchanged. Our implementation uses its existing extension points, making the solution independently maintainable and suitable for further review by DUO.

## Results at a glance

At the official settings (DUO's data, 50,000 rows, seed `2834727`, DUO's `scripts/evaluate.py`; the baseline equals DUO's published baseline):

| Metric | synthpop-py baseline | Our max-fidelity mode |
|---|---:|---:|
| Generated rows | 50,000 | 50,000 |
| Rows violating business rules | 35,935 | **0** |
| Invalid rows | 71.87% | **0%** |
| Business rules passing validation | 3/10 | **10/10** |
| Mean S_pMSE ↓ | 22.41 | **12.35** |
| Relative improvement in mean S_pMSE | — | **44.9%** |

**Zero business rule violations, with improved statistical fidelity in the measured benchmark.**

All three supported synthesis modes achieved zero violations of DUO's ten checkable business rules. Results were evaluated using the official challenge tooling.

These are measured benchmark results, not universal guarantees for arbitrary datasets or rule configurations.

[Full official evaluation](../results/modes/official_evaluate.md) · [Multi-seed benchmark](../results/modes/benchmark.md) · [Benchmark provenance](../results/modes/provenance.json)

---

## Quick start

For the recommended one-command local setup, see the [README launch instructions](../README.md#run-locally-recommended). The manual setup below is useful for development and benchmark reproduction.

Explore the [hosted public demo](https://synthpop.streamlit.app/) with synthetic examples, or run the full tool locally using the instructions below.

### Installation

Requirements: Python 3.11 or newer and Git.

For the official benchmark, clone the project and the official challenge repository into the same workspace. For local app use alone, the bundled data is sufficient (see the [quick start](../README.md#quick-start)):

```bash
git clone https://github.com/ann1ke/Hackathon-.git
git clone https://github.com/govtechnl/onegov3-synthpop-py.git

cd Hackathon-

python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate
```

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the application:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[app]" "synthpop-py==1.0.0"
```

### Launch the application

```bash
python -m streamlit run app.py
```

Open the Local URL printed in your terminal (normally [localhost:8501](http://localhost:8501)).

The application runs locally and does not require an external AI service for its core functionality.

The bundled DUO dataset and artificial students example work without a separate checkout. The official challenge repository is needed for independent rulecheck and benchmark reproduction.

If the challenge repository is stored elsewhere, set the `ONEGOV3_REPO` environment variable to its location.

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

The Streamlit application guides data scientists through five steps after a welcome screen. The first name is used only for greetings; the audit records the role `data owner` instead. A light theme, orange selection indicators and a progress bar show the current step.

| Step | Functionality |
|---|---|
| **01 — Data** | Upload a CSV locally or select the DUO or artificial students example. Inspect dimensions, missing cells and preview. Data check warns about potentially problematic formats without changing or blocking data; warnings are recorded in the audit and reports. |
| **02 — Rules** | Choose manual authoring or the optional AI assistant. Use a form or TOML and remove rules with ×; AI asks for the key up front. Changed requirement text starts a fresh review when drafted again. |
| **03 — Check and approve** | Validate rules, clarify ambiguities, accept warning-free rules in bulk, acknowledge warnings individually, reject or reconsider rules, and revise drafts. Every requirement must have a decision before continuing. A rule with an error cannot be approved, for example one that would [fill in every empty value](#empty-values-say-what-they-mean) of a column. |
| **04 — Generate** | Select Fast, Hybrid or Max fidelity, row count and seed, with rough duration estimates and optional before/after comparison. Hosted caps: 50,000 Fast; 10,000 other modes. Local UI cap: 200,000. |
| **05 — Results** | Compare rule violations, statistical quality and privacy indicators, then export results. |

Users can download the synthetic dataset (CSV), approved rules (TOML), JSON report including the audit history, and Markdown report. If the final check finds violations of approved rules, CSV download is withheld; diagnostic reports remain available. No approved rules means plain synthpop-py output and no rules evaluated.

The results screen counts violations "before" and "after" with **the rules approved in that session**. A count can therefore differ from DUO's rulecheck when an approved rule says something else than DUO's rule. If not every rule was approved, the result is labelled as an approved subset and the file names say so (for example `_subset11of12`). To reproduce or investigate a run, keep the approved rules (TOML) or the JSON report: they hold the exact rules that were used.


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

See the [generated benchmark tables](../README.md#benchmark-results) and the [full official evaluation](../results/modes/official_evaluate.md).

### Why not simply discard invalid records?

We also evaluated a generate-and-discard approach during the development of the first constraint engine.

| Approach — historical experiment (another environment, baseline 21.92 there) | Invalid rows | Mean S_pMSE ↓ |
|---|---:|---:|
| Unconstrained baseline | 35,862 | 21.92 |
| Generate and discard invalid records | 0 | 114.89 |
| Initial in-synthesis constraint engine | 0 | 24.32 |

Discarding invalid records achieved logical validity but severely distorted statistical relationships.

This demonstrates why business rules should be integrated into synthesis rather than treated solely as a post-processing step.

These earlier results predate the current statistical calibration and copy-control mechanisms.

See [historical experiment results](../results/comparison.md) and [multi-seed comparisons](../results/seeds.md). The current comparison at the official settings, including **repair afterwards**, is in the README: [Enforce during synthesis, or repair afterwards?](../README.md#enforce-during-synthesis-or-repair-afterwards).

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

See the complete [DUO rule configuration](../examples/homicide/rules.toml), [students rule configuration](../examples/students/rules.toml) and [expression implementation](../src/synthpop_constraints/expressions.py).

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

[Students example](../examples/students/) · [Second-dataset benchmark](../results/modes/students.json)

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

[Agent architecture](../docs/agent.md) · [Agent benchmark](../results/agent/benchmark.md) · [Recorded sessions](../results/agent/cassettes/)

### Discovering candidate rules

The package can identify potential missing business rules through deterministic analysis of patterns in the original dataset.

The optional AI assistant reviews these candidates and translates them into questions for the data owner.

Candidate rules are never automatically adopted. They require evidence, validation and human approval.

[Candidate rules](../results/candidate_rules.md) · [AI-reviewed suggestions](../results/agent/suggestions.md)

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
| **M1** | Working prototype enforcing user-defined rules during synthesis | [Synthesis engine](../src/synthpop_constraints/synthesis.py), [constraint methods](../src/synthpop_constraints/methods.py) |
| **M2** | Before-and-after violation counts per rule | [Official evaluation](../results/modes/official_evaluate.md), [rulecheck parity tests](../tests/test_homicide.py) |
| **M3** | Measure the effect on statistical quality | [Mode benchmarks](../results/modes/benchmark.md), [quality reports](../results/quality/) |
| **M4** | Open-source implementation and rule-authoring documentation | [Licence](../LICENSE), [example rules](../examples/students/rules.toml) |
| **S1** | Add rules for another dataset without modifying source code | [Students example](../examples/students/) |
| **S2** | Reduce violations while preserving statistical quality | [Official benchmark](../results/modes/official_evaluate.md) |
| **S3** | Integrate with the synthpop-py architecture | [Native synthesis integration](../src/synthpop_constraints/synthesis.py) |
| **S4** | Quantify rule-enforcement and quality trade-offs | [Modes documentation](../docs/modes.md) |
| **C1** | Compare multiple approaches | [Experimental comparison](../results/comparison.md), [optimization experiments](../results/modes/experiments.md) |
| **C2** | Visualize violations and statistical quality | [Streamlit application](../app.py), [interactive chart](../results/chart.html) |
| **C3** | Suggest potentially missing business rules | [Rule discovery](../src/synthpop_constraints/suggest.py), [candidate rules](../results/candidate_rules.md) |
| **C4** | Provide tested and documented code for review | [Tests](../tests/), [documentation](../docs/), [continuous integration](../.github/workflows/ci.yml) |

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
│   ├── repair.py          # Repair afterwards (comparison only)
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
# Enforce during synthesis vs repair or discard afterwards
python examples/homicide/compare_repair.py --challenge ../onegov3-synthpop-py

# Sweep the number of redraw rounds (trade-off)
python benchmarks/rounds_sweep.py --challenge ../onegov3-synthpop-py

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

The benchmark documentation is generated from committed experimental results. Its templates are stored in [docs/templates/](templates/).

For exact historical reproduction, consult [benchmark provenance](../results/modes/provenance.json) for the recorded code revision, dependency versions, platform and dataset checksum. Results may differ slightly across environments.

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

Detailed trade-offs, rejected approaches and experimental evidence are available in the [modes documentation](../docs/modes.md), [agent documentation](../docs/agent.md) and [results directory](../results/).

## Documentation

| Resource | Description |
|---|---|
| [Synthesis modes](../docs/modes.md) | Statistical optimization, benchmarks and trade-offs |
| [AI rule assistant](../docs/agent.md) | Architecture, validation, privacy and integration |
| [Official evaluation](../results/modes/official_evaluate.md) | Per-rule challenge results |
| [Benchmark provenance](../results/modes/provenance.json) | Reproduction information |
| [Quality reports](../results/quality/) | Detailed statistical diagnostics |
| [DUO example](../examples/homicide/) | Official challenge implementation |
| [Students example](../examples/students/) | Dataset-independent rule enforcement |
| [Historical development documentation](https://github.com/ann1ke/Hackathon-/blob/ccd9b694f3e247780c86576baa7b65b46d443741/README.md) | Earlier implementation explanations and experiments |

## Future development

Potential next steps, subject to discussion with DUO:

- Further independent validation on public-sector datasets.
- More extensive tests for complex and conflicting business rules.
- Improved statistical and disclosure-risk evaluation.
- Expanded rule-authoring functionality.
- Review of the implementation for potential upstream adoption.

## Team

Developed by **Annike, Rayane, Bastian and Łukasz** for the OneGov AI Hackathon Series — Edition #3, 9–10 December 2026, The Hague.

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

See [LICENSE](../LICENSE) for details.

---

**Built for reusable, transparent and rule-aware synthetic data generation in the public sector.**
