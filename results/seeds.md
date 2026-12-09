S_pMSE over 5 seeds (50,000 rows each; seeds [2834727, 1, 2, 3, 4]).
spmse_* are averages over seeds; delta = paired difference in mean S_pMSE with the baseline.

| approach | violating_rows_max | spmse_mean | spmse_mean_sd | spmse_median | spmse_max | delta_vs_baseline | delta_sd |
|---|---|---|---|---|---|---|---|
| baseline | 36299 | 22.02 | 0.08 | 23.17 | 54.95 | 0.00 | 0.00 |
| order_only | 36178 | 22.22 | 0.19 | 24.46 | 51.40 | 0.20 | 0.20 |
| enforce | 0 | 24.33 | 0.41 | 26.34 | 68.29 | 2.31 | 0.36 |
| enforce_rule1_country | 0 | 24.92 | 0.30 | 26.87 | 73.58 | 2.90 | 0.28 |
| enforce_no_features | 0 | 31.85 | 1.07 | 26.46 | 387.62 | 9.83 | 1.07 |

