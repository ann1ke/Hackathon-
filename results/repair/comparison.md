# Enforce during synthesis versus repair afterwards

50,000 rows, seed 2834727, DUO's data; rules and S_pMSE from DUO's rulecheck (`rulecheck.evaluate`, as `scripts/evaluate.py`). Written by `examples/homicide/compare_repair.py`.

| Rule | Description | baseline | repair | discard | fast | max_fidelity |
|---|---|---:|---:|---:|---:|---:|
| 1 | Birth city lies in birth country | 294 (0.59%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 2 | Age difference matches both ages | 35,556 (71.11%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.1 | Previous crime not after current crime | 260 (0.52%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.2 | Release not before current crime | 349 (0.70%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 4 | Max 10 years; empty if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 5 | Minors max 5 years, with exception | 105 (0.21%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.1 | No evidence if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.2 | Bullets/ballistics only with firearm | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.3 | No confession if mentally disturbed | 16 (0.03%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.4 | Confession only if record complete | 203 (0.41%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| | **Rows with at least 1 violation** | 35,935 (71.87%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| | Number of rows | 50,000 | 50,000 | 50,000 | 50,000 | 50,000 |
| | S_pMSE mean (lower is better) | 22.41 | 25.34 | 118.12 | 24.34 | 12.35 |
| | S_pMSE median (lower is better) | 23.38 | 26.03 | 50.95 | 26.91 | 9.23 |
| | S_pMSE maximum (lower is better) | 58.56 | 97.28 | 1764.83 | 60.82 | 36.50 |


## What the repair overwrote

Rows with at least one changed value: 35,935 of 50,000.

| column | values changed |
|---|---|
| Age difference | 35556 |
| Main evidence type | 208 |
| Birthcity of main perpetrator | 294 |
| Date of previous crime main perpetrator | 260 |
| Date of release from current crime main perpetrator | 349 |
| Years prison sentence main perpetrator | 105 |


## Holdout check (fit on half of the original rows, split 1901)

S_pMSE mean of the synthetic rows against the half the generator did not see (lower is better):

| approach | holdout S_pMSE mean |
|---|---|
| baseline | 169.190 |
| repair | 165.840 |
| discard | 312.480 |
| fast | 173.120 |


Column pairs whose S_pMSE increased most from baseline to repair:

| column1 | column2 | baseline | repair | difference |
|---|---|---|---|---|
| Solved vs unsolved homicide | Main evidence type | 10.305 | 97.281 | 86.976 |
| Main evidence type | Main evidence type | 10.305 | 97.281 | 86.976 |
| Age difference | Age difference | 17.529 | 60.774 | 43.246 |
| Single vs multiple homicide victims | Main evidence type | 20.284 | 59.954 | 39.670 |
| Gender of victim | Main evidence type | 18.602 | 47.535 | 28.933 |


Column pairs whose S_pMSE increased most from baseline to discard:

| column1 | column2 | baseline | discard | difference |
|---|---|---|---|---|
| Age difference | Age difference | 17.529 | 1764.829 | 1747.300 |
| Age of main perpetrator | Age of main perpetrator | 6.625 | 940.307 | 933.681 |
| Solved vs unsolved homicide | Age difference | 28.123 | 901.162 | 873.039 |
| Single vs multiple homicide victims | Age difference | 22.520 | 894.750 | 872.230 |
| Single vs multiple homicide perpetrators | Age difference | 35.999 | 629.159 | 593.160 |


Column pairs whose S_pMSE increased most from baseline to fast:

| column1 | column2 | baseline | fast | difference |
|---|---|---|---|---|
| Solved vs unsolved homicide | Main evidence type | 10.305 | 60.819 | 50.515 |
| Main evidence type | Main evidence type | 10.305 | 60.819 | 50.515 |
| Age difference | Age difference | 17.529 | 60.787 | 43.258 |
| Single vs multiple homicide victims | Main evidence type | 20.284 | 53.228 | 32.944 |
| Single vs multiple homicide victims | Birthcountry of main perpetrator | 16.186 | 42.131 | 25.945 |


Column pairs whose S_pMSE increased most from baseline to max_fidelity:

| column1 | column2 | baseline | max_fidelity | difference |
|---|---|---|---|---|
| Age of victim | Age difference | 28.645 | 33.627 | 4.982 |
| Type of crimescene | Type of crimescene | 1.633 | 4.893 | 3.259 |
| Birthcountry of main perpetrator | Birthcountry of main perpetrator | 0.981 | 4.174 | 3.193 |
| Time of day | Time of day | 0.715 | 3.153 | 2.438 |
| Age of main perpetrator | Age difference | 28.885 | 30.988 | 2.103 |


## Per-column distance to the original (total variation distance, lower is better)

| column | baseline | repair | discard | fast | max_fidelity |
|---|---|---|---|---|---|
| Urban vs rural | 0.002 | 0.002 | 0.005 | 0.002 | 0.001 |
| Time of day | 0.003 | 0.003 | 0.018 | 0.003 | 0.008 |
| Single vs multiple homicide victims | 0.002 | 0.002 | 0.004 | 0.002 | 0.001 |
| Single vs multiple homicide perpetrators | 0.001 | 0.001 | 0.024 | 0.001 | 0.002 |
| Type of crimescene | 0.006 | 0.006 | 0.016 | 0.006 | 0.009 |
| Type of weapon used | 0.003 | 0.003 | 0.030 | 0.003 | 0.007 |
| Context of homicide | 0.007 | 0.007 | 0.041 | 0.007 | 0.010 |
| Victim-perpetrator relationship | 0.011 | 0.011 | 0.052 | 0.011 | 0.011 |
| Solved vs unsolved homicide | 0.003 | 0.003 | 0.039 | 0.003 | 0.000 |
| Gender of victim | 0.012 | 0.012 | 0.016 | 0.012 | 0.001 |
| Gender of main perpetrator | 0.006 | 0.006 | 0.057 | 0.006 | 0.003 |
| Age of victim | 0.016 | 0.016 | 0.116 | 0.016 | 0.014 |
| Age of main perpetrator | 0.018 | 0.018 | 0.325 | 0.018 | 0.010 |
| Age difference | 0.037 | 0.060 | 0.421 | 0.060 | 0.011 |
| Main evidence type | 0.012 | 0.014 | 0.058 | 0.022 | 0.005 |
| Birthcountry of victim | 0.008 | 0.008 | 0.014 | 0.016 | 0.008 |
| Birthcity of main perpetrator | 0.018 | 0.019 | 0.053 | 0.022 | 0.005 |
| Birthcountry of main perpetrator | 0.003 | 0.003 | 0.034 | 0.012 | 0.007 |
| Date of current crime | 0.020 | 0.020 | 0.044 | 0.018 | 0.012 |
| Date of previous crime main perpetrator | 0.022 | 0.024 | 0.059 | 0.025 | 0.009 |
| Date of release from current crime main perpetrator | 0.032 | 0.033 | 0.066 | 0.029 | 0.008 |
| Years prison sentence main perpetrator | 0.033 | 0.033 | 0.063 | 0.031 | 0.008 |


## Share of each 'Main evidence type' (%)

| value | original | baseline | repair | discard | fast | max_fidelity |
|---|---|---|---|---|---|---|
| <missing> | 13.010 | 13.290 | 13.290 | 16.880 | 13.290 | 13.030 |
| DNA | 26.490 | 26.980 | 27.120 | 26.980 | 24.810 | 26.940 |
| ballistics | 5.030 | 5.480 | 5.490 | 6.500 | 5.940 | 4.780 |
| bullets | 3.800 | 3.640 | 3.650 | 2.860 | 3.730 | 3.620 |
| confession | 0.930 | 0.740 | 0.320 | 0.150 | 0.470 | 0.880 |
| fingerprints | 24.630 | 24.330 | 24.440 | 21.900 | 24.630 | 24.580 |
| witnesses | 26.100 | 25.540 | 25.690 | 24.730 | 27.130 | 26.160 |
