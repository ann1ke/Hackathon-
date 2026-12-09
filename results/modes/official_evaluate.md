| Rule | Description | baseline | fast | balanced | high_fidelity | max_fidelity | calibrated_cart |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | Birth city lies in birth country | 297 (0.59%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 2 | Age difference matches both ages | 35,499 (71.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.1 | Previous crime not after current crime | 302 (0.60%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.2 | Release not before current crime | 348 (0.70%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 4 | Max 10 years; empty if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 5 | Minors max 5 years, with exception | 124 (0.25%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.1 | No evidence if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.2 | Bullets/ballistics only with firearm | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.3 | No confession if mentally disturbed | 15 (0.03%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.4 | Confession only if record complete | 210 (0.42%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| | **Rows with at least 1 violation** | 35,862 (71.72%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| | Number of rows | 50,000 | 50,000 | 50,000 | 50,000 | 50,000 | 50,000 |
| | S_pMSE mean (lower is better) | 21.92 | 24.30 | 16.80 | 15.79 | 12.37 | 8.36 |
| | S_pMSE median (lower is better) | 23.55 | 26.70 | 15.93 | 13.11 | 9.31 | 5.79 |
| | S_pMSE maximum (lower is better) | 54.86 | 58.36 | 41.82 | 42.23 | 42.96 | 53.32 |


Column pairs whose S_pMSE increased most from baseline to fast:

| column1 | column2 | baseline | fast | difference |
|---|---|---|---|---|
| Solved vs unsolved homicide | Main evidence type | 10.913 | 56.930 | 46.017 |
| Main evidence type | Main evidence type | 10.913 | 56.930 | 46.017 |
| Age difference | Age difference | 17.778 | 58.361 | 40.584 |
| Single vs multiple homicide victims | Main evidence type | 16.727 | 51.434 | 34.706 |
| Single vs multiple homicide victims | Birthcountry of main perpetrator | 14.102 | 45.059 | 30.958 |
| Single vs multiple homicide victims | Age difference | 21.050 | 47.075 | 26.025 |
| Context of homicide | Main evidence type | 21.647 | 44.642 | 22.995 |
| Birthcountry of victim | Birthcountry of victim | 6.150 | 27.944 | 21.794 |
| Main evidence type | Birthcountry of victim | 16.084 | 36.609 | 20.525 |
| Solved vs unsolved homicide | Age difference | 28.159 | 46.376 | 18.217 |




Column pairs whose S_pMSE increased most from baseline to balanced:

| column1 | column2 | baseline | balanced | difference |
|---|---|---|---|---|
| Age of victim | Age difference | 26.497 | 34.985 | 8.488 |
| Urban vs rural | Type of crimescene | 24.590 | 32.340 | 7.750 |
| Age difference | Birthcity of main perpetrator | 37.337 | 41.823 | 4.486 |
| Victim-perpetrator relationship | Date of release from current crime main perpetrator | 32.296 | 36.279 | 3.984 |
| Context of homicide | Date of release from current crime main perpetrator | 27.970 | 31.943 | 3.973 |
| Victim-perpetrator relationship | Birthcity of main perpetrator | 32.397 | 36.067 | 3.670 |
| Birthcountry of victim | Date of previous crime main perpetrator | 24.452 | 27.919 | 3.467 |
| Age of main perpetrator | Age difference | 30.480 | 33.934 | 3.454 |
| Type of weapon used | Context of homicide | 7.605 | 10.564 | 2.960 |
| Age of main perpetrator | Years prison sentence main perpetrator | 36.955 | 39.649 | 2.694 |




Column pairs whose S_pMSE increased most from baseline to high_fidelity:

| column1 | column2 | baseline | high_fidelity | difference |
|---|---|---|---|---|
| Age of victim | Age difference | 26.497 | 35.821 | 9.325 |
| Gender of victim | Date of previous crime main perpetrator | 34.877 | 39.992 | 5.114 |
| Victim-perpetrator relationship | Birthcity of main perpetrator | 32.397 | 37.458 | 5.061 |
| Age of main perpetrator | Age difference | 30.480 | 34.912 | 4.432 |
| Type of crimescene | Gender of main perpetrator | 13.086 | 17.378 | 4.292 |
| Time of day | Date of previous crime main perpetrator | 24.619 | 28.144 | 3.524 |
| Single vs multiple homicide victims | Single vs multiple homicide victims | 1.403 | 4.506 | 3.103 |
| Type of weapon used | Victim-perpetrator relationship | 15.913 | 18.287 | 2.373 |
| Single vs multiple homicide victims | Context of homicide | 0.781 | 2.873 | 2.093 |
| Time of day | Age of victim | 14.831 | 16.868 | 2.037 |




Column pairs whose S_pMSE increased most from baseline to max_fidelity:

| column1 | column2 | baseline | max_fidelity | difference |
|---|---|---|---|---|
| Age of victim | Age difference | 26.497 | 33.614 | 7.118 |
| Birthcountry of victim | Birthcountry of victim | 6.150 | 10.126 | 3.976 |
| Birthcity of main perpetrator | Date of previous crime main perpetrator | 36.463 | 40.084 | 3.622 |
| Birthcountry of main perpetrator | Birthcountry of main perpetrator | 2.260 | 5.284 | 3.024 |
| Type of weapon used | Birthcountry of main perpetrator | 12.430 | 15.082 | 2.653 |
| Time of day | Time of day | 0.715 | 3.326 | 2.611 |
| Context of homicide | Context of homicide | 0.752 | 2.655 | 1.903 |
| Type of crimescene | Type of crimescene | 2.223 | 3.911 | 1.689 |
| Age of main perpetrator | Age difference | 30.480 | 32.107 | 1.627 |
| Urban vs rural | Time of day | 0.629 | 2.144 | 1.515 |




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


