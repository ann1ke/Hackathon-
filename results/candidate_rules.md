Candidate rules (no exception in the original data; p_chance = probability of no exception by chance). Known rules: 11.

| kind | if | then | support | p_chance | known rule on same columns | broken in baseline | broken in enforce |
|---|---|---|---|---|---|---|---|
| missingness | isna(`Date of release from current crime main perpetrator`) | isna(`Years prison sentence main perpetrator`) | 381 | 1.2e-202 | -- new -- | 0 | 0 |
| missingness | isna(`Years prison sentence main perpetrator`) | isna(`Date of release from current crime main perpetrator`) | 381 | 1.2e-202 | -- new -- | 0 | 0 |
| implication | `Solved vs unsolved homicide` == 'Unsolved' | isna(`Main evidence type`) | 168 | 1.6e-149 | 6.1, 6.2, 6.3, 6.4 | 0 | 0 |
| missingness | isna(`Birthcountry of main perpetrator`) | isna(`Birthcity of main perpetrator`) | 571 | 6.6e-147 | 1, 6.4 | 0 | 0 |
| missingness | isna(`Age of main perpetrator`) | isna(`Age difference`) | 154 | 4.0e-124 | 2, 6.4 | 0 | 0 |
| missingness | isna(`Main evidence type`) | isna(`Date of release from current crime main perpetrator`) | 168 | 9.1e-90 | -- new -- | 0 | 0 |
| missingness | isna(`Main evidence type`) | isna(`Years prison sentence main perpetrator`) | 168 | 9.1e-90 | -- new -- | 0 | 0 |
| implication | `Solved vs unsolved homicide` == 'Unsolved' | isna(`Date of release from current crime main perpetrator`) | 168 | 9.1e-90 | -- new -- | 0 | 0 |
| implication | `Solved vs unsolved homicide` == 'Unsolved' | isna(`Years prison sentence main perpetrator`) | 168 | 9.1e-90 | 4a, 4b | 0 | 0 |
| implication | `Solved vs unsolved homicide` == 'Solved' | notna(`Main evidence type`) | 1123 | 1.0e-68 | 6.1, 6.2, 6.3, 6.4 | 0 | 0 |
| order | notna(`Date of previous crime main perpetrator`) and notna(`Date of current crime`) | `Date of previous crime main perpetrator` <= `Date of current crime` | 734 | 9.2e-61 | 3.1 | 302 | 0 |
| missingness | isna(`Age of victim`) | isna(`Age difference`) | 57 | 2.1e-46 | 2, 6.4 | 0 | 0 |
| order | notna(`Date of current crime`) and notna(`Date of release from current crime main perpetrator`) | `Date of current crime` <= `Date of release from current crime main perpetrator` | 910 | 6.9e-32 | 3.2 | 348 | 0 |
| implication | `Victim-perpetrator relationship` == '(Step)Child' | notna(`Context of homicide`) | 74 | 3.3e-05 | 6.4 | 28 | 28 |
