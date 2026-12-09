| Rule | Description | baseline | fast | balanced | high_fidelity | calibrated_cart |
|---|---|---:|---:|---:|---:|---:|
| 1 | Birth city lies in birth country | 297 (0.59%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 2 | Age difference matches both ages | 35,499 (71.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.1 | Previous crime not after current crime | 302 (0.60%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.2 | Release not before current crime | 348 (0.70%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 4 | Max 10 years; empty if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 5 | Minors max 5 years, with exception | 124 (0.25%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.1 | No evidence if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.2 | Bullets/ballistics only with firearm | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.3 | No confession if mentally disturbed | 15 (0.03%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.4 | Confession only if record complete | 210 (0.42%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| | **Rows with at least 1 violation** | 35,862 (71.72%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| | Number of rows | 50,000 | 50,000 | 50,000 | 50,000 | 50,000 |
| | S_pMSE mean (lower is better) | 21.92 | 24.32 | 16.82 | 15.80 | 8.36 |
| | S_pMSE median (lower is better) | 23.55 | 26.75 | 16.21 | 13.06 | 5.79 |
| | S_pMSE maximum (lower is better) | 54.86 | 58.43 | 47.13 | 49.86 | 53.32 |


Column pairs whose S_pMSE increased most from baseline to fast:

| column1 | column2 | baseline | fast | difference |
|---|---|---|---|---|
| Solved vs unsolved homicide | Main evidence type | 10.913 | 56.939 | 46.026 |
| Main evidence type | Main evidence type | 10.913 | 56.939 | 46.026 |
| Age difference | Age difference | 17.778 | 58.426 | 40.648 |
| Single vs multiple homicide victims | Main evidence type | 16.727 | 51.443 | 34.715 |
| Single vs multiple homicide victims | Birthcountry of main perpetrator | 14.102 | 44.998 | 30.896 |
| Single vs multiple homicide victims | Age difference | 21.050 | 47.150 | 26.100 |
| Context of homicide | Main evidence type | 21.647 | 44.640 | 22.993 |
| Birthcountry of victim | Birthcountry of victim | 6.150 | 28.019 | 21.869 |
| Main evidence type | Birthcountry of victim | 16.084 | 36.591 | 20.507 |
| Solved vs unsolved homicide | Age difference | 28.159 | 46.375 | 18.216 |




Column pairs whose S_pMSE increased most from baseline to balanced:

| column1 | column2 | baseline | balanced | difference |
|---|---|---|---|---|
| Age of victim | Age difference | 26.497 | 33.837 | 7.341 |
| Time of day | Date of current crime | 27.660 | 32.671 | 5.011 |
| Age of main perpetrator | Age difference | 30.480 | 35.186 | 4.707 |
| Age difference | Birthcity of main perpetrator | 37.337 | 41.035 | 3.699 |
| Single vs multiple homicide victims | Single vs multiple homicide victims | 1.403 | 5.096 | 3.693 |
| Birthcity of main perpetrator | Date of previous crime main perpetrator | 36.463 | 40.088 | 3.626 |
| Context of homicide | Date of release from current crime main perpetrator | 27.970 | 31.365 | 3.395 |
| Victim-perpetrator relationship | Date of release from current crime main perpetrator | 32.296 | 35.239 | 2.943 |
| Time of day | Date of previous crime main perpetrator | 24.619 | 27.540 | 2.920 |
| Solved vs unsolved homicide | Birthcity of main perpetrator | 19.525 | 22.384 | 2.859 |




Column pairs whose S_pMSE increased most from baseline to high_fidelity:

| column1 | column2 | baseline | high_fidelity | difference |
|---|---|---|---|---|
| Age of victim | Age difference | 26.497 | 36.078 | 9.582 |
| Gender of victim | Date of previous crime main perpetrator | 34.877 | 41.337 | 6.460 |
| Type of crimescene | Gender of main perpetrator | 13.086 | 17.427 | 4.341 |
| Context of homicide | Birthcity of main perpetrator | 31.148 | 35.406 | 4.257 |
| Age of main perpetrator | Years prison sentence main perpetrator | 36.955 | 41.066 | 4.110 |
| Time of day | Date of previous crime main perpetrator | 24.619 | 27.967 | 3.348 |
| Birthcity of main perpetrator | Date of previous crime main perpetrator | 36.463 | 39.775 | 3.312 |
| Age of main perpetrator | Age difference | 30.480 | 33.719 | 3.239 |
| Type of weapon used | Victim-perpetrator relationship | 15.913 | 19.020 | 3.107 |
| Type of weapon used | Context of homicide | 7.605 | 10.382 | 2.777 |




Column pairs whose S_pMSE increased most from baseline to calibrated_cart:

| column1 | column2 | baseline | calibrated_cart | difference |
|---|---|---|---|---|
| Solved vs unsolved homicide | Main evidence type | 10.913 | 53.322 | 42.409 |
| Main evidence type | Main evidence type | 10.913 | 53.322 | 42.409 |
| Single vs multiple homicide victims | Main evidence type | 16.727 | 29.299 | 12.571 |
| Birthcity of main perpetrator | Birthcity of main perpetrator | 4.224 | 13.554 | 9.331 |
| Context of homicide | Main evidence type | 21.647 | 30.674 | 9.027 |
| Single vs multiple homicide perpetrators | Main evidence type | 10.590 | 19.329 | 8.739 |
| Birthcity of main perpetrator | Birthcountry of main perpetrator | 11.974 | 15.184 | 3.210 |
| Main evidence type | Years prison sentence main perpetrator | 28.297 | 31.227 | 2.930 |
| Gender of victim | Main evidence type | 22.520 | 24.678 | 2.158 |
| Main evidence type | Birthcountry of victim | 16.084 | 17.996 | 1.913 |


