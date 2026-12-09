| Rule | Description | baseline | rules enforced during synthesis | discard violating rows |
|---|---|---:|---:|---:|
| 1 | Birth city lies in birth country | 297 (0.59%) | 0 (0.00%) | 0 (0.00%) |
| 2 | Age difference matches both ages | 35,499 (71.00%) | 0 (0.00%) | 0 (0.00%) |
| 3.1 | Previous crime not after current crime | 302 (0.60%) | 0 (0.00%) | 0 (0.00%) |
| 3.2 | Release not before current crime | 348 (0.70%) | 0 (0.00%) | 0 (0.00%) |
| 4 | Max 10 years; empty if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 5 | Minors max 5 years, with exception | 124 (0.25%) | 0 (0.00%) | 0 (0.00%) |
| 6.1 | No evidence if unsolved | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.2 | Bullets/ballistics only with firearm | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| 6.3 | No confession if mentally disturbed | 15 (0.03%) | 0 (0.00%) | 0 (0.00%) |
| 6.4 | Confession only if record complete | 210 (0.42%) | 0 (0.00%) | 0 (0.00%) |
| | **Rows with at least 1 violation** | 35,862 (71.72%) | 0 (0.00%) | 0 (0.00%) |
| | Number of rows | 50,000 | 50,000 | 50,000 |
| | S_pMSE mean (lower is better) | 21.92 | 24.32 | 114.89 |
| | S_pMSE median (lower is better) | 23.55 | 26.75 | 51.51 |
| | S_pMSE maximum (lower is better) | 54.86 | 58.43 | 1775.63 |


Column pairs whose S_pMSE increased most from baseline to rules enforced during synthesis:

| column1 | column2 | baseline | rules enforced during synthesis | difference |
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




Column pairs whose S_pMSE increased most from baseline to discard violating rows:

| column1 | column2 | baseline | discard violating rows | difference |
|---|---|---|---|---|
| Age difference | Age difference | 17.778 | 1775.633 | 1757.855 |
| Age of main perpetrator | Age of main perpetrator | 6.644 | 939.988 | 933.344 |
| Single vs multiple homicide victims | Age difference | 21.050 | 897.313 | 876.263 |
| Solved vs unsolved homicide | Age difference | 28.159 | 900.310 | 872.151 |
| Single vs multiple homicide perpetrators | Age difference | 32.850 | 628.481 | 595.631 |
| Gender of victim | Age difference | 23.432 | 616.157 | 592.725 |
| Gender of main perpetrator | Age difference | 31.435 | 622.751 | 591.315 |
| Urban vs rural | Age difference | 35.923 | 615.086 | 579.163 |
| Solved vs unsolved homicide | Solved vs unsolved homicide | 3.047 | 487.826 | 484.779 |
| Gender of main perpetrator | Gender of main perpetrator | 7.376 | 479.612 | 472.236 |


