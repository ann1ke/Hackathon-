| Rule | Description | baseline | fast | balanced | max_fidelity | calibrated_cart |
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
| | S_pMSE mean (lower is better) | 22.41 | 24.34 | 16.70 | 12.35 | 8.38 |
| | S_pMSE median (lower is better) | 23.38 | 26.91 | 15.28 | 9.23 | 5.77 |
| | S_pMSE maximum (lower is better) | 58.56 | 60.82 | 43.78 | 36.50 | 60.03 |


Column pairs whose S_pMSE increased most from baseline to fast:

| column1 | column2 | baseline | fast | difference |
|---|---|---|---|---|
| Solved vs unsolved homicide | Main evidence type | 10.305 | 60.819 | 50.515 |
| Main evidence type | Main evidence type | 10.305 | 60.819 | 50.515 |
| Age difference | Age difference | 17.529 | 60.787 | 43.258 |
| Single vs multiple homicide victims | Main evidence type | 20.284 | 53.228 | 32.944 |
| Single vs multiple homicide victims | Birthcountry of main perpetrator | 16.186 | 42.131 | 25.945 |
| Single vs multiple homicide victims | Age difference | 22.520 | 47.705 | 25.185 |
| Time of day | Main evidence type | 19.479 | 40.970 | 21.491 |
| Birthcountry of victim | Birthcountry of victim | 6.872 | 27.744 | 20.871 |
| Solved vs unsolved homicide | Age difference | 28.123 | 47.949 | 19.826 |
| Main evidence type | Birthcountry of victim | 16.918 | 36.306 | 19.389 |




Column pairs whose S_pMSE increased most from baseline to balanced:

| column1 | column2 | baseline | balanced | difference |
|---|---|---|---|---|
| Gender of victim | Birthcity of main perpetrator | 36.568 | 43.777 | 7.210 |
| Age of victim | Age difference | 28.645 | 34.932 | 6.287 |
| Age of main perpetrator | Age difference | 28.885 | 34.557 | 5.672 |
| Age difference | Birthcity of main perpetrator | 34.628 | 39.097 | 4.469 |
| Urban vs rural | Date of previous crime main perpetrator | 28.016 | 31.844 | 3.829 |
| Context of homicide | Date of previous crime main perpetrator | 29.612 | 32.800 | 3.189 |
| Type of crimescene | Birthcity of main perpetrator | 24.304 | 27.380 | 3.077 |
| Type of crimescene | Date of release from current crime main perpetrator | 35.137 | 38.128 | 2.992 |
| Birthcountry of main perpetrator | Date of previous crime main perpetrator | 27.405 | 30.075 | 2.670 |
| Context of homicide | Age difference | 35.515 | 37.995 | 2.480 |




Column pairs whose S_pMSE increased most from baseline to max_fidelity:

| column1 | column2 | baseline | max_fidelity | difference |
|---|---|---|---|---|
| Age of victim | Age difference | 28.645 | 33.627 | 4.982 |
| Type of crimescene | Type of crimescene | 1.633 | 4.893 | 3.259 |
| Birthcountry of main perpetrator | Birthcountry of main perpetrator | 0.981 | 4.174 | 3.193 |
| Time of day | Time of day | 0.715 | 3.153 | 2.438 |
| Age of main perpetrator | Age difference | 28.885 | 30.988 | 2.103 |
| Birthcountry of victim | Birthcountry of victim | 6.872 | 8.971 | 2.098 |
| Victim-perpetrator relationship | Birthcity of main perpetrator | 32.188 | 34.258 | 2.070 |
| Context of homicide | Context of homicide | 1.462 | 3.182 | 1.720 |
| Type of weapon used | Type of weapon used | 0.539 | 2.006 | 1.466 |
| Single vs multiple homicide victims | Type of crimescene | 1.170 | 2.621 | 1.452 |




Column pairs whose S_pMSE increased most from baseline to calibrated_cart:

| column1 | column2 | baseline | calibrated_cart | difference |
|---|---|---|---|---|
| Solved vs unsolved homicide | Main evidence type | 10.305 | 60.031 | 49.726 |
| Main evidence type | Main evidence type | 10.305 | 60.031 | 49.726 |
| Single vs multiple homicide victims | Main evidence type | 20.284 | 31.673 | 11.390 |
| Single vs multiple homicide perpetrators | Main evidence type | 12.751 | 21.496 | 8.745 |
| Birthcity of main perpetrator | Birthcity of main perpetrator | 5.714 | 13.747 | 8.033 |
| Gender of victim | Main evidence type | 18.602 | 25.670 | 7.068 |
| Urban vs rural | Main evidence type | 16.489 | 20.608 | 4.119 |
| Main evidence type | Birthcountry of victim | 16.918 | 20.632 | 3.715 |
| Time of day | Main evidence type | 19.479 | 21.739 | 2.261 |
| Gender of main perpetrator | Main evidence type | 22.583 | 24.708 | 2.125 |


