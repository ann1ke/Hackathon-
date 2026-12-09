# CalibratedCart experimental branch

**Decision — retain the original guarded model.** The opt-in mixed configuration improves several averages, but fails the strict fidelity, distance and portability requirements. See ACCEPTANCE.md. No production source, original benchmark, saved configuration or official evaluator was edited.

## Run on Windows

Use Python 3.12.16 and the official DUO starter at 574fea69ba9d4bb8278c01946b3b1b8effac9f9d. Run in PowerShell at the root of this experimental checkout. Pick a fresh output directory for each command.

~~~powershell
git clone https://github.com/govtechnl/onegov3-synthpop-py.git ../onegov3-synthpop-py
git -C ../onegov3-synthpop-py checkout 574fea69ba9d4bb8278c01946b3b1b8effac9f9d
$env:ONEGOV3_REPO = (Resolve-Path ../onegov3-synthpop-py).Path
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-advanced.txt
& $py -m pip install -e .
& $py -m pytest -q
& $py run_my_optimized_model.py --model guarded --out output/known-good
& $py run_my_optimized_model.py --model candidate --preset mixed --n 50000 --seed 2834727 --sample 20000 --out output/experiment
~~~ 

In PyCharm choose that interpreter, set the project root as working directory and ONEGOV3_REPO as above. Run run_my_optimized_model.py. With no arguments it uses the supplied original guard and writes to output/guarded-run. Each successful method directory contains synthetic.csv, report.json, pairs.csv and marginals.csv. Add --data and --rules to select another compatible CSV and TOML or JSON file. The starter is needed for imports even for non-DUO data. For other schemas the program uses the configured rules and synthpop pairwise scores. It does not claim independent DUO validation for other data. CSV inference must preserve the input schema.

Models include fast, original, guarded, paired (original and guarded from a single fit) and candidate. The original and fast controls can copy complete records. Candidate presets are cache, weak and mixed. Without a preset candidate uses the cache and exact guard. Custom options can be given as a JSON object via --config. Never treat a failed or pending output as publishable.

## Reproduce

~~~powershell
& $py benchmarks/validate_guarded_model.py --quick --out output/quick
& $py benchmarks/export_no_exact_matches.py output/guarded.csv
& $py benchmarks/reproduce_advanced.py all --root output/study
& $py -m cProfile -o output/profile.pstats run_my_optimized_model.py --model original --n 5000 --out output/profile
& $py -m pstats output/profile.pstats
~~~

Instead of all, run screen, intermediate, full, holdout, students and report in sequence with the same fresh study root. The students stage includes two intentionally retained failure cases. Check their tracebacks. The report stage reads completed trials, recalculates shared-range Gower distances for 50,000-row runs, and writes summary/dashboard.html plus CSVs. The archived decision in the dashboard refers to this experiment only. Sequential execution avoids cross-trial contention. The original runs used several concurrent processes on one host. Use the same concurrency for timing comparisons. The original benchmark's separate 80/20 protocol is available via optimize_quality.holdout() in a disposable checkout, since that function writes into results/quality.

## Design and integration

AdvancedCart inherits the original fit, table definitions and derived-expression logic. For synthpop-py 1.0.0 it encodes n predictors once, traverses the fitted target and missingness trees once each, tiles the leaf IDs in draw-major order and uses DUO's own empirical samplers. Other versions take the public repeated-frame path. The default 8 draws, 7 passes, 25 bins, clipped ratios and stochastic choice remain. Small batches retain original CART behavior. The optional masks remove forbidden draws when possible. The existing constrained wrapper still handles empty support, retries and fallback, with infeasibility set to raise.

For each table cell with training support c, weak and mixed blend the original target mass and candidate mass using weight c/(c+0.2) on the training target, then normalize the table. Empty cells receive proposal support rather than forced suppression. The experiment also implements global and within-predictor pooling, damping, clipping, binary-target draw reduction and an optional convergence check. Pooling never edits output categories. As in the original benchmark builder, when several expressions share a last predictor only the last expression calibrates that predictor. The rule engine still evaluates all derivations.

The supplied guard is unchanged. The experimental exact guard reuses the fitted generator with distinct SeedSequence streams and a 32-row minimum. Mixed rejects full rows below training-scaled Gower 0.05, then takes valid fresh rows in generation order. It starts at 110% of the deficit or 32 rows, with five attempts. A separate adaptive-batch ablation uses the preceding acceptance rate. Neither guard edits single values. All models recheck the CSV, schema and rules. The independent evaluator sees holdout data only after fitting and replacement.

For an application, invoke the entry point in a separate process with a fresh job directory. Consume the CSV only after a successful exit and report creation. Calling advanced_model alone returns a normal fitted-capable Synthesiser and bypasses export safeguards. Keep the existing guarded option selected. Rollback requires no migration. Switch back to the original branch with the local guard files preserved.

Testing was on Linux. Windows and PyCharm commands were not executed here. The candidate relies on private synthpop 1.0.0 internals for its speedup. Retest after dependency changes.
