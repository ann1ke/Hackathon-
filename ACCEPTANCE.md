# CalibratedCart acceptance report

**Do not promote mixed.** Keep the supplied guarded 8298a1b implementation. The experimental model reduces large pairwise errors, training-record proximity in the extreme tail, generation time and memory. It still fails three gates. All measurements below are new Linux runs. S_pMSE is lower-is-better. Each full-reference average uses five matched generation seeds and each holdout average uses five 50/50 splits.

| Gate | Reproduced baseline | Mixed | Target | Verdict |
|---|---|---|---|---|
| A · DUO validity | Guarded 0 invalid | 0 invalid, 0 unresolved across 500,000 rows | Exact size, schema, all 10 checks | PASS on DUO |
| B · exact training matches | Guarded 0 | 0 after reload, all 10 full-size runs | 0 or explicit failure | PASS |
| C · fidelity | Guarded mean 8.307, median 5.767 | 7.109, 5.857, 140/253 relationships worse | Absolute targets and no aggregate or important relationship deterioration | FAIL |
| D · disclosure indicators | Fast holdout P05 0.12563, median 0.22417, closer 68.427% | 0.11352, 0.21605, 72.723% | Match or beat fast and improve guarded | FAIL |
| E · generalization | Fast 200.384, guarded 311.821 | 195.514, P95 517.905, maximum 1729.867 | Average and upper tail at least as good as both | PASS on measured averages only |
| F · resources | Guarded 144.90 s, 828.3 MiB | 40.09 s, 327.0 MiB | Faster, lower memory, aim below 60 s | PASS, stretch mean missed |
| G · portability | 65 original tests passed | 75 passed, fixed cutoff exhausted on students | Working equivalent configuration on second dataset | FAIL |

## Official seed 2834727, 1,291 reference rows and 50,000 outputs

| Model | Mean | Median | P95 | Max | TVD | Exact | Invalid | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Fast | 24.3527 | 26.9242 | 44.0104 | 60.9159 | .014785 | 1 | 0 | 13.00 |
| Original | 8.3820 | 5.7685 | 21.2112 | 60.0310 | .009202 | 64 | 0 | 123.72 |
| Supplied guard | 8.3665 | 5.7445 | 21.2185 | 59.2155 | .009153 | 0 | 0 | 136.71 |
| Weak shrinkage and exact guard | 6.8678 | 5.4807 | 18.3357 | 24.1361 | .007709 | 0 | 0 | 47.33 |
| Mixed | 6.9683 | 5.5616 | 18.3773 | 24.2808 | .007949 | 0 | 0 | 40.72 |
| Historical targets | 8.171 | 5.978 | 22.509 | 44.983 | preserve | 0 | 0 | <60 |

The official seed clears the four absolute targets. Mixed replaced 444 full rows using 489 fresh draws. The supplied guard replaced 64 using 5,000 freshly fitted draws. The separate untouched export script measured 94.77 s plus 12.28 s and returned identical guarded scores. The original unmodified benchmark ran in 98.06 s. These timings varied with shared CPU load.

## Across five full-reference seeds

| Seed | Mixed mean | Median | P95 | Maximum | Seconds |
|---|---:|---:|---:|---:|---:|
| 2834727 | 6.9683 | 5.5616 | 18.3773 | 24.2808 | 40.72 |
| 42 | 7.2036 | 6.0021 | 18.8614 | 25.1914 | 43.65 |
| 123 | 7.1412 | 5.8064 | 18.4251 | 24.6142 | 45.98 |
| 2026 | 6.9665 | 5.8664 | 17.5395 | 24.3686 | 34.51 |
| 3407 | 7.2653 | 6.0479 | 19.2481 | 25.1487 | 35.58 |

Mixed minus guarded mean was −1.1980 (paired 95% t interval −1.4340 to −0.9620). Median increased 0.0896 (−0.1307 to 0.3098). Sampling variation could explain the median difference. Seeds 42 and 3407 exceeded 5.978. Average P95 fell from 22.017 to 18.490 and maximum from 56.897 to 24.721. TVD improved from .00899 to .00802 and mean absolute missing-rate error from .00506 to .00330.

Of 231 distinct pairs and 22 self-pairs, 140 worsened on average and 77 worsened on every seed. Urban versus rural with perpetrator birth country increased 11.71 and with victim birth country increased 10.15. Victim age versus age difference increased 7.64. These recurring regressions cannot be dismissed as one bad seed. Weighted conditional TVD over 462 directed comparisons improved from .04236 to .04158, but 220 deteriorated. The largest increase was .02747 for current crime date conditional on perpetrator birth city. The audit uses 20 training quantile bins for high-cardinality numeric fields, missing as a level, training weights, and distance one for an absent conditioning level. See conditionals.csv and relationship_changes.csv.

## Disclosure and generalization

| Full-reference average | DCR min | P01 | P05 | Median | <.01 | <.05 | Unique categorical signature |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fast | .001326 | .07119 | .11754 | .21302 | .057% | .373% | 1.365% |
| Original | 0 | .04597 | .10428 | .20735 | .457% | 1.282% | 2.240% |
| Guarded | .000046 | .04727 | .10504 | .20743 | .336% | 1.161% | 2.127% |
| Weak | .000168 | .05476 | .11001 | .20866 | .218% | .827% | 1.849% |
| Mixed | .049818 | .07416 | .11456 | .20921 | 0% | .003% | 1.212% |

The minimum column averages per-seed sampled minima. The final distance audit used 20,000 shared positions per trial, sample seed 0, pooled ranges across methods and references, categorical mismatch, clipped absolute numeric difference, missing/missing zero, missing/present one and half credit for ties. Raw per-run reports retain the early 2,000-sample diagnostics. Shared JSON and the leaderboard supersede those distance fields. The mixed training-only screen removed all rows under .05 on its own scale. The derived age difference reached 93 versus training maximum 86, which can lower pooled distances. Three of 100,000 full-reference sampled rows fell below .05. Unique signature means all nonnumeric fields match exactly one training row. This is a limited proxy and no formal privacy guarantee.

| Split | Fast | Original | Guarded | Mixed |
|---|---:|---:|---:|---:|
| 1901 | 173.868 | 288.160 | 289.074 | 174.435 |
| 7 | 196.732 | 316.686 | 316.287 | 198.100 |
| 99 reserved | 236.791 | 336.094 | 336.760 | 207.435 |
| 2024 reserved | 201.948 | 293.503 | 291.521 | 203.435 |
| 555 reserved | 192.579 | 325.802 | 325.461 | 194.166 |

Each split used the supplied permutation, 645 training rows, 646 test rows and seed 2834727. The locked configuration was selected using training fidelity and training distance evidence. Reserved controls ran separately and no reserved score informed configuration changes. Test records were excluded from fitting, guard selection and calibration. The five partitions overlap, so paired t intervals are descriptive. The mean lead over fast was 4.869 (candidate minus fast interval −21.873 to +12.134). Only split 99 beat fast. The remaining four average 1.352 points worse. Reserved average was 201.679 versus fast 210.439 and guarded 317.914. Five-split test median worsened versus fast (138.914 versus 134.186), while average P95 and maximum improved from 569.134 and 1927.032. A dependable generalization advantage over fast remains unproven.

On the same five splits, DCR below .05 was .015% versus guarded 2.268% and fast .322%. Closer-to-training remained 4.296 percentage points above fast (4.048 to 4.544). No mixed output exactly matched a test record. At the separate 5,000-row split 1901, mixed held-out mean was 14.132 versus guarded 15.884 and fast 14.650, meeting the quick target. Do not compare this scale with 50,000 rows.

## Experiments and cost

The original 5,000-row cProfile attributed 10.83 of 12.79 generation seconds to CART transform including repeated conversion and encoding. The target and missingness tree reuse addresses that work. Five-seed mixed mean fit was 4.01 s, generation 33.12 s including 7.32 s calibration, and guard 2.96 s. Guarded fit was 1.99 s, generation 127.74 s, guard 15.18 s. The unchanged original does not expose a separate calibration timer. Evaluation and distance times are separate in the leaderboard. Peak process RSS sampled every 25 ms excludes scoring and can miss brief peaks. Timings are same-host observations under varying concurrent load, not a controlled isolated speedup estimate.

Screening used global thresholds 2, 3, 5, 10, 15, 20, 30 and 50, conditional pooling, light and strong proposal shrinkage, damping/clipping, fewer bins, adaptive draws with early stopping, and candidate validity masks. At 5,000 rows on split 1901, pooling at 10 lowered near matches to .15% but fitted mean rose from 2.186 to 4.032. At 15,000 full-reference rows, guarded scored 2.585, cache 2.567, pool10 4.809, cutoff alone 2.640, weak 2.501 and mixed 2.534. Mixed traded some fidelity for fewer close records. Both weak and mixed were Pareto-efficient on all five full seeds under the recorded objectives, which exclude invalid or exact-matching runs and minimize mean, TVD, below-.05 rate, seconds, RSS and test mean where available. This is not an acceptance rule.

Students exposed a portability failure. The exact-only weak variant returned 5,000 valid rows with zero matches, mean 2.606, but 97.85% below .05. Mixed exhausted five attempts and emitted no CSV. A separate training half-to-half P05 cutoff of .0006484 also exhausted fixed batches. Adapting the next batch to observed acceptance succeeded but replaced 3,344 rows and degraded mean to 99.530 with TVD .21668. Reject this workaround. It was never used on the locked DUO splits.

## Reproducibility and limits

GitHub branch base 8298a1b8f75c62208852b37bbae2e9a6f0e0281a. Direct Git transport required credentials. Source, tests, examples and benchmarks were materialized from pinned GitHub blobs and checked against the tree. The standalone validation script consequently recorded local Git state as unknown. The matched dataset and normalized rules SHA-256 values begin 92263a43 and 74a3b96e. Full hashes and versions are in the leaderboard. Python 3.12.16 and the five benchmark packages match best_config.json. The Linux benchmark exactly reproduced the saved original. The supplied Windows result differed before guarding, so guard changes cannot explain the discrepancy. Windows environment and output hashes were unavailable. The committed 80/20 split also differs from the attached 50/50 protocol.

The archive contains 85 completed method results plus two explicit student failures, raw per-run reports and aggregate audits. File digests identify working snapshots, including pre-formatting versions, rather than a unique Git commit per trial. A post-formatting 5,000-row mixed replay matched the original CSV hash. The dashboard was exercised in a JavaScript DOM, not visually checked in a full browser. Additional empirical Bayes models, learned association budgets, more datasets, and Windows execution remain untested. No team model or official evaluator was changed.
