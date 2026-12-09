# DUO statistical optimization

**Mean pairwise S_pMSE fell from 24.35 to 8.38 with zero violations.** This is a fitted-reference benchmark. The extra computation, increased reference matches and weaker holdout result warrant keeping the method opt-in.

[Offline dashboard](dashboard.html) · [43 runs](quality_experiments.csv) · [Configuration](best_config.json) · [All pairs](pairwise.csv) · [Top 20 and changes](worst_and_changes.csv) · [Rule counts](per_rule_violations.csv) · [Enforcement](enforcement.csv) · [Holdout](holdout.csv)

Download dashboard.html and open locally. The existing chart command and archived results remain available. The new view uses a separate, matched rerun of all seven approaches in [comparison.json](comparison.json).

## Official settings

Seed 2834727, 1,291 reference records, 22 original columns, 50,000 scored rows per method. The unchanged official implementation scores 231 distinct pairs plus 22 self-pairs. Lower is better. Timings are wall seconds for fit and generation on a shared machine, excluding validation and writing. Some experiments ran concurrently.

| Method | Invalid rows | Mean | Median | p95 | Max | Seconds | Exact matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| DUO defaults | 35,935 | 22.41 | 23.38 | 40.29 | 58.56 | 11.85 | 0 |
| Original engine | 0 | 24.35 | 26.92 | 44.01 | 60.92 | 11.51 | 1 |
| Leaf 3 globally | 0 | 24.17 | 26.86 | 40.86 | 57.03 | 11.92 | 22 |
| Leaf 3 for evidence | 0 | 23.69 | 25.05 | 42.61 | 60.77 | 12.24 | 0 |
| Four proposals, four passes, 20 bins | 0 | 13.65 | 12.86 | 31.46 | 51.73 | 52.94 | 14 |
| Eight proposals, seven passes, 25 bins | 0 | 9.68 | 6.58 | 29.03 | 55.44 | 108.10 | 43 |
| Same settings with derivation calibration | 0 | **8.38** | **5.77** | **21.21** | 60.03 | 110.41 | 64 |

The winner reduced mean error by 65.58% versus the original and 62.60% versus defaults. The slower method cost about 9.6 times as much. Four proposals offer a speed and upper-tail compromise on this seed. Only the selected profile and original received four extra full-sized runs.

The discard comparator drew 200,000 rows, rejected 71.94% and retained the first 50,000 valid rows, scoring 118.12. Order alone scored 22.78 with 35,833 invalid. The split-6.4, no-derivation and no-feature ablations scored 25.22, 25.32 and 31.10 with zero invalid. The [archived team comparison](../comparison.json) reports 21.92 and 35,862 invalid for defaults, 24.32 for production and 114.89 for discard. No percentage here uses those archived controls.

## Reproduction and provenance

The team GitHub base was 0a952b6be37fd32ae7554f5d83f1d3d88656cd62. The workspace contained source exports, so files were retrieved at that commit through GitHub. Local uncommitted changes on teammates' machines were unavailable. The screenshot itself was unavailable. The supplied table matched the repository record. The original implementation, public defaults and GreenPT work were left alone.

The supplied CSV matched the live starter Git blob 777d80ece849ed82cedd94fe9e38e3825468bff9. Its SHA-256 is 92263a43500fbddedeb5683fc2ced40f9728e11728b0ba36cba5bab36723f19b. The starter baseline script, checker rules and evaluator also matched their GitHub blobs. The CSV was read directly by pandas. Fit used Synthesiser(random_seed=2834727) and generate(50000), without reseeding. The output was reordered by column name for comparison. No values were repaired.

All four default runs produced the same CSV SHA-256, 2f8ef393c353b61cff4a7cbf818ce06f07b4acab66726ee33de939c4bab8a7fb. With Python 3.12.16 and synthpop-py 1.0.0, the tested pandas / scikit-learn / NumPy combinations were 3.0.2 / 1.8.0 / 2.3.5, 3.1.1 / 1.9.1 / 2.5.5 and 3.1.2 / 1.9.1 / 2.5.5, the last also tested with PyArrow 26.0.1. They all reproduced the published 22.41 and 35,935. The starter reports Python 3.13.18. Even the team's listed versions gave the published numbers here. The archived discrepancy remains unresolved. Compare the first differing synthetic column, platform, numerical libraries and installed wheel hashes on the team's machine before attributing it to a package.

## How it works

[CalibratedCart](../../src/synthpop_constraints/calibrated.py) subclasses DUO's CartMethod. The existing constrained_synthesiser accepts it as the default method and wraps per-column instances through special_syn_method. The original order planner, unchanged rule file, allowed-value flags for informative small domains, passive age difference, and single complete-record rule 6.4 remain active. Internal flags still enter CART but are excluded from calibration tables and exports.

During fit the method learns two-way tables between the current target and each available predictor. Numeric variables with more than 25 values use reference quantiles. Missingness has its own level. High-cardinality string predictors above 128 levels and tables exceeding 20,000 cells are skipped for calibration. The method retains CART's original leaf and warning settings of five. Each row receives eight empirical CART proposals from a single batched transform. Duplicates keep their multiplicity. Seven passes compare expected cell counts to current weighted counts. Each pass multiplies weights by a smoothed ratio with one pseudocount, clipped to [0.05, 20] and raised to 0.65, then normalizes within each row. A seeded categorical draw selects one proposal. This intentionally changes CART probabilities and couples rows within a batch. It cannot add support absent from the candidate pool.

For the final input to a passive expression, the same updates also use tables of the expression evaluated on each proposal and earlier predictors. Here this improves the age gap without reading any future field. The actual gap is still computed by DerivedMethod. The benchmark helper targets this ruleset's single propagating derivation. Multiple derivations sharing one last input would need explicit combination before using that helper elsewhere.

ConstrainedMethod independently checks each selected value, retries invalid positions up to 100 times and uses the existing frequency-weighted admissible fallback, preferring the drawn missingness state. Batches below 256 use plain CART, including small retries. This is approximate calibration with rejection, without a claim of exact global conditioning. Infeasibility raises. No row filtering or upstream rewriting occurs in the selected engine.

Initial invalid column draws fell from 950 to 451. Resampling resolved 380 and fallback resolved 71, all on sentence length, versus 863 and 87 previously. No infeasible rows occurred. Those are column events. No direct leaf-emptiness counter exists, so exhausted retries cannot be interpreted as proof of an empty leaf. The low fallback frequency and existing weighted logic did not justify adding a tree traversal or backtracking algorithm.

## Search and validation

The [harness](../../benchmarks/optimize_quality.py) screened 28 configurations at 5,000 rows. Scores depend strongly on sample size. Rankings are separate by size and seed. tune_cart sets classification, regression and missingness leaf sizes. Fractions specify retained PCA variance for classifier encoding. We tested leaves 3, 5, 8, 10, 15, 20 and fractions .80, .90, .95, .99 at leaf five with rare_categories_threshold fixed at five. The factory has a different construction path, so the exact original is a separate control. Depth and split settings are outside this helper and were left unchanged.

Per-column screens covered ages, dates, numeric targets, evidence and sentence. Preferred orders included normalized mutual information summed across variables, reversed priority, ages first, domain priority, dates first, one adjacent swap and a fixed shuffle. The planner enforced dependencies throughout. None beat standard order at the same untuned settings. No order changes or tuned leaf overrides were retained. No exhaustive interaction search was attempted. The two strongest conventional candidates and three calibration variants advanced. The validation profile was fixed before using extra seeds. Four extra seeds measure generator variability on the same reference.

| Seed | Original | Selected | Reduction | Invalid in either | Reference matches before / after |
|---|---:|---:|---:|---:|---:|
| 42 | 24.082 | 8.266 | 65.68% | 0 | 0 / 71 |
| 123 | 24.462 | 8.302 | 66.06% | 0 | 2 / 43 |
| 2026 | 24.443 | 8.333 | 65.91% | 0 | 2 / 56 |
| 3407 | 24.269 | 8.197 | 66.23% | 0 | 1 / 57 |

Mean ± sample SD across these four seeds was 24.314 ± 0.177 originally and 8.274 ± 0.058 selected. Paired improvement averaged 16.040 ± 0.153 points or 65.97 ± 0.23 percentage points. All ten checks (1, 2, 3.1, 3.2, 4, 5, 6.1–6.4) returned zero in every selected run.

## Trade-offs

The selected method improved 243 of 253 entries. Age-gap self-error fell from 60.77 to 5.65 and mean marginal TVD from 0.01479 to 0.00920. The largest deterioration was birth city versus country, from 6.65 to 15.33. Missing birth city rose from 55.04% to 58.29% against 55.46% in the reference. Evidence remains difficult. Its self-pair and solved-status pair both scored 60.03, above the default maximum. Among solved cases, confession fell from 0.54% originally to 0.45% against 1.07% in the reference. Rule 6.4 restricts eligibility, and improving completeness relationships is a priority. The age correlation was 0.083 in the reference, 0.086 originally and 0.072 after calibration.

[Marginals](marginals.csv) include TVD and missing rates. [Relationships](relationships.csv) includes one triangle of numeric and missing-indicator Pearson correlations, with undefined values blank. Conditional tables use zero-based column indices. Tables 8_14, 5_14, 6_7 and 17_16 are evidence given solved status, evidence given weapon category, relationship given context and city given country. The missing label is &lt;NA&gt;.

**Do not infer anonymity or population fidelity.** The 64 exact matches (0.128%) count generated rows matching any distinct reference row across all fields, including matched nulls. The algorithm samples individual values without copying whole records. Rare combinations can still reconstruct records. In a separate split with seed 1901, 1,033 training rows and 258 test rows, training S_pMSE improved from 3.95 to 1.49 but test S_pMSE worsened from 24.40 to 26.57 on 5,000 generated rows. Compare methods within each split only. One split is noisy, and these results suggest fitting sample-specific associations. Before wider use, evaluate weaker updates and pooling of sparse cells under repeated held-out splits and a dedicated disclosure assessment.

## Reproduce from the branch root

Use Python 3.12.16 with the official starter in a sibling checkout. The harness imports the starter directly. Run in a clean checkout, with a new output filename for export.

```bash
export ONEGOV3_REPO="$(cd ../onegov3-synthpop-py && pwd)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' synthpop-py==1.0.0 pandas==3.1.2 numpy==2.5.5 scikit-learn==1.9.1 scipy==1.17.0 plotly==6.5.2
export PYTHONPATH="$ONEGOV3_REPO/src:$PWD/src"
python -m pytest -q tests "$ONEGOV3_REPO/tests"
python benchmarks/export_quality.py calibrated.csv
python -m rulecheck calibrated.csv --strict
python examples/homicide/run_experiments.py --challenge "$ONEGOV3_REPO" --out output/controls
python "$ONEGOV3_REPO/scripts/evaluate.py" output/controls/baseline_n50000_seed2834727.csv output/controls/enforce_n50000_seed2834727.csv calibrated.csv --labels baseline original calibrated
python benchmarks/optimize_quality.py all
cp output/controls/comparison.json results/quality/comparison.json
python examples/homicide/make_chart.py --quality
```

Export alone uses the committed best configuration. The optional full search also supports screen, full, validate, holdout and report stages. Caches check parameters, data, normalized rules and package versions. Move per-run cache directories aside after code or checker changes. The validation stage repeats the predeclared derived8 profile. It does not silently select a new winner based on validation scores.

A fresh export reproduced 8.382017357 and passed strict CLI validation plus the official evaluate script. CSV SHA-256 was c984ce2d9c3f7bafd8c187cd823a00a556c2e54763c32317c8b9eea11d968681. Generated records are excluded from Git. The local test run passed 109 tests with one unrelated pytest plugin deprecation warning. The first notebook parity run failed four tests because the starter text export had converted the notebook to Python. Fetching the actual notebook resolved these failures. An early harness check rejected synthesis-order columns before canonical ordering on the original, leaf 3 and leaf 5 screens. An in-progress leaf 8 cache write also stopped during that correction. All four screens were rerun with exact name-set validation followed by reference ordering and dtype checks. The final leaderboard contains all completed configurations, including the invalid default control.

For the original behavior, omit the calibrated base method or run the existing experiment script unchanged. Neither the engine default nor the legacy chart was replaced.
