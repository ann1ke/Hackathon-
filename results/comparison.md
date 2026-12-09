| Rule | Description | baseline | discard | order_only | enforce | enforce_split | enforce_no_derive | enforce_no_features |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | Birth city lies in birth country | 297 (0.59%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 2 | Age difference matches both ages | 35,499 (71.00%) | 0 (0.00%) | 35,499 (71.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.1 | Previous crime not after current crime | 302 (0.60%) | 0 (0.00%) | 292 (0.58%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.2 | Release not before current crime | 348 (0.70%) | 0 (0.00%) | 350 (0.70%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 4 | Max 10 years; empty if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 5 | Minors max 5 years, with exception | 124 (0.25%) | 0 (0.00%) | 118 (0.24%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.1 | No evidence if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.2 | Bullets/ballistics only with firearm | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.3 | No confession if mentally disturbed | 15 (0.03%) | 0 (0.00%) | 17 (0.03%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.4 | Confession only if record complete | 210 (0.42%) | 0 (0.00%) | 312 (0.62%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| | **Rows with at least 1 violation** | 35,862 (71.72%) | 0 (0.00%) | 35,797 (71.59%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| | Number of rows | 50,000 | 50,000 | 50,000 | 50,000 | 50,000 | 50,000 | 50,000 |
| | S_pMSE mean (lower is better) | 21.92 | 114.89 | 22.36 | 24.32 | 25.61 | 25.13 | 31.52 |
| | S_pMSE median (lower is better) | 23.55 | 51.51 | 24.64 | 26.75 | 27.00 | 26.87 | 27.05 |
| | S_pMSE maximum (lower is better) | 54.86 | 1775.63 | 50.47 | 58.43 | 103.03 | 88.47 | 361.45 |


Column pairs whose S_pMSE increased most from baseline to discard:

| column1 | column2 | baseline | discard | difference |
|---|---|---|---|---|
| Age difference | Age difference | 17.778 | 1775.633 | 1757.855 |
| Age of main perpetrator | Age of main perpetrator | 6.644 | 939.988 | 933.344 |
| Single vs multiple homicide victims | Age difference | 21.050 | 897.313 | 876.263 |
| Solved vs unsolved homicide | Age difference | 28.159 | 900.310 | 872.151 |
| Single vs multiple homicide perpetrators | Age difference | 32.850 | 628.481 | 595.631 |


Column pairs whose S_pMSE increased most from baseline to order_only:

| column1 | column2 | baseline | order_only | difference |
|---|---|---|---|---|
| Single vs multiple homicide victims | Birthcountry of main perpetrator | 14.102 | 37.686 | 23.584 |
| Main evidence type | Birthcountry of victim | 16.084 | 37.812 | 21.728 |
| Birthcountry of main perpetrator | Birthcountry of main perpetrator | 2.260 | 20.728 | 18.468 |
| Time of day | Main evidence type | 20.721 | 35.714 | 14.994 |
| Victim-perpetrator relationship | Main evidence type | 25.916 | 38.165 | 12.249 |


Column pairs whose S_pMSE increased most from baseline to enforce:

| column1 | column2 | baseline | enforce | difference |
|---|---|---|---|---|
| Solved vs unsolved homicide | Main evidence type | 10.913 | 56.939 | 46.026 |
| Main evidence type | Main evidence type | 10.913 | 56.939 | 46.026 |
| Age difference | Age difference | 17.778 | 58.426 | 40.648 |
| Single vs multiple homicide victims | Main evidence type | 16.727 | 51.443 | 34.715 |
| Single vs multiple homicide victims | Birthcountry of main perpetrator | 14.102 | 44.998 | 30.896 |


Column pairs whose S_pMSE increased most from baseline to enforce_split:

| column1 | column2 | baseline | enforce_split | difference |
|---|---|---|---|---|
| Main evidence type | Main evidence type | 10.913 | 103.033 | 92.120 |
| Solved vs unsolved homicide | Main evidence type | 10.913 | 103.033 | 92.120 |
| Single vs multiple homicide victims | Main evidence type | 16.727 | 60.411 | 43.684 |
| Age difference | Age difference | 17.778 | 58.426 | 40.648 |
| Single vs multiple homicide perpetrators | Main evidence type | 10.590 | 44.541 | 33.951 |


Column pairs whose S_pMSE increased most from baseline to enforce_no_derive:

| column1 | column2 | baseline | enforce_no_derive | difference |
|---|---|---|---|---|
| Main evidence type | Main evidence type | 10.913 | 88.475 | 77.562 |
| Solved vs unsolved homicide | Main evidence type | 10.913 | 88.475 | 77.562 |
| Age difference | Age difference | 17.778 | 72.304 | 54.527 |
| Single vs multiple homicide victims | Main evidence type | 16.727 | 64.438 | 47.711 |
| Single vs multiple homicide victims | Age difference | 21.050 | 60.487 | 39.438 |


Column pairs whose S_pMSE increased most from baseline to enforce_no_features:

| column1 | column2 | baseline | enforce_no_features | difference |
|---|---|---|---|---|
| Solved vs unsolved homicide | Main evidence type | 10.913 | 361.446 | 350.533 |
| Main evidence type | Main evidence type | 10.913 | 361.446 | 350.533 |
| Single vs multiple homicide victims | Main evidence type | 16.727 | 183.858 | 167.131 |
| Gender of main perpetrator | Main evidence type | 21.514 | 138.255 | 116.741 |
| Single vs multiple homicide perpetrators | Main evidence type | 10.590 | 126.849 | 116.259 |


Per-column distance to the original distribution (total variation distance, lower is better):

| column | baseline | discard | order_only | enforce | enforce_split | enforce_no_derive | enforce_no_features |
|---|---|---|---|---|---|---|---|
| Urban vs rural | 0.002 | 0.006 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| Time of day | 0.003 | 0.023 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 |
| Single vs multiple homicide victims | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| Single vs multiple homicide perpetrators | 0.001 | 0.024 | 0.001 | 0.001 | 0.001 | 0.001 | 0.001 |
| Type of crimescene | 0.007 | 0.014 | 0.007 | 0.007 | 0.007 | 0.007 | 0.007 |
| Type of weapon used | 0.004 | 0.029 | 0.004 | 0.004 | 0.004 | 0.004 | 0.004 |
| Context of homicide | 0.005 | 0.041 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |
| Victim-perpetrator relationship | 0.010 | 0.054 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 |
| Solved vs unsolved homicide | 0.003 | 0.037 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 |
| Gender of victim | 0.010 | 0.009 | 0.010 | 0.010 | 0.010 | 0.010 | 0.010 |
| Gender of main perpetrator | 0.005 | 0.054 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 |
| Age of victim | 0.014 | 0.118 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 |
| Age of main perpetrator | 0.020 | 0.324 | 0.020 | 0.020 | 0.020 | 0.020 | 0.020 |
| Age difference | 0.038 | 0.419 | 0.038 | 0.060 | 0.060 | 0.066 | 0.060 |
| Main evidence type | 0.012 | 0.051 | 0.020 | 0.021 | 0.017 | 0.028 | 0.025 |
| Birthcountry of victim | 0.006 | 0.016 | 0.012 | 0.016 | 0.011 | 0.011 | 0.016 |
| Birthcity of main perpetrator | 0.015 | 0.052 | 0.022 | 0.019 | 0.018 | 0.021 | 0.019 |
| Birthcountry of main perpetrator | 0.005 | 0.027 | 0.015 | 0.011 | 0.008 | 0.014 | 0.011 |
| Date of current crime | 0.016 | 0.045 | 0.021 | 0.020 | 0.018 | 0.023 | 0.020 |
| Date of previous crime main perpetrator | 0.021 | 0.057 | 0.027 | 0.030 | 0.025 | 0.025 | 0.030 |
| Date of release from current crime main perpetrator | 0.031 | 0.065 | 0.027 | 0.032 | 0.033 | 0.030 | 0.031 |
| Years prison sentence main perpetrator | 0.032 | 0.058 | 0.031 | 0.033 | 0.034 | 0.033 | 0.035 |


Share of each 'Main evidence type' (%):

| value | original | baseline | discard | order_only | enforce | enforce_split | enforce_no_derive | enforce_no_features |
|---|---|---|---|---|---|---|---|---|
| <missing> | 13.010 | 13.280 | 16.690 | 13.280 | 13.280 | 13.280 | 13.280 | 13.280 |
| DNA | 26.490 | 26.990 | 26.380 | 25.890 | 25.140 | 27.410 | 24.370 | 25.820 |
| ballistics | 5.030 | 5.460 | 6.490 | 5.760 | 5.960 | 5.570 | 5.880 | 5.650 |
| bullets | 3.800 | 3.580 | 2.950 | 3.540 | 3.680 | 3.440 | 3.630 | 3.640 |
| confession | 0.930 | 0.730 | 0.180 | 0.730 | 0.470 | 0.320 | 0.400 | 0.130 |
| fingerprints | 24.630 | 24.490 | 22.220 | 23.720 | 24.490 | 24.000 | 24.970 | 23.730 |
| witnesses | 26.100 | 25.470 | 25.090 | 27.080 | 26.980 | 25.980 | 27.460 | 27.750 |
