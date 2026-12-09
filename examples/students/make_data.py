"""Generate a small, entirely artificial 'pupils' dataset for the second example.

No real data is involved: every value is drawn from simple random distributions with a fixed
seed. The data follows the rules in rules.toml by construction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_YEAR = {"vmbo": 4, "havo": 5, "vwo": 6}
PROFILES = {"vmbo": ["technology", "care", "economics"], "havo": ["N&T", "N&H", "E&M", "C&M"],
            "vwo": ["N&T", "N&H", "E&M", "C&M"]}


def make_pupils(n: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    school = rng.choice(["vmbo", "havo", "vwo"], size=n, p=[0.5, 0.3, 0.2])
    max_year = np.array([MAX_YEAR[s] for s in school])
    year = np.array([rng.integers(1, m + 1) for m in max_year])
    profile = np.array([rng.choice(PROFILES[s]) if y >= 3 else None for s, y in zip(school, year, strict=True)])
    age = 11 + year + rng.choice([0, 0, 0, 1, 1, 2], size=n)
    enrolment = rng.integers(18_000, 20_000, size=n)  # days since 1970
    registration = enrolment + rng.integers(0, 30, size=n)  # registered within a month after enrolment
    final_year = year == max_year
    graduated = final_year & (rng.random(n) < 0.6)
    days = np.where(graduated, 365 * max_year + rng.integers(-30, 60, size=n), np.nan)
    grade = np.where(final_year, np.round(rng.normal(6.6, 0.9, size=n).clip(1, 10), 1), np.nan)
    diploma = np.where(graduated & (grade >= 5.5), "yes", np.where(final_year, "no", None))
    missing_age = rng.random(n) < 0.05
    return pd.DataFrame({
        "school_type": pd.Series(school, dtype="str"),
        "school_year": year.astype(float),
        "profile": pd.Series(profile, dtype="str"),
        "age": np.where(missing_age, np.nan, age).astype(float),
        "enrolment_date": enrolment,
        "registration_date": registration,
        "final_grade": grade,
        "days_to_graduate": days,
        "graduation_date": enrolment + days,
        "diploma": pd.Series(diploma, dtype="str"),
    })


if __name__ == "__main__":
    print(make_pupils().head())
