"""Exploratory sensitivity analysis after the fixed cutoff failed on students."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from trial import trial
from validate_guarded_model import gower_distances


def main(folder, adaptive=False):
    folder = Path(folder)
    data = folder / "students.csv"
    train = pd.read_csv(data).drop_duplicates().sample(frac=1, random_state=2026)
    half = len(train) // 2
    # A training-only scale diagnostic. No generated or held-out rows used.
    distances = gower_distances([train.iloc[:half]], [train.iloc[half:]], half)[0][0]
    cutoff = min(0.05, float(np.quantile(distances, 0.05)))
    print("Training half-to-half distance P05", cutoff, flush=True)
    trial(
        data,
        Path(__file__).resolve().parents[1] / "examples/students/rules.toml",
        5000,
        2834727,
        None,
        "candidate",
        folder / ("adaptiveStudents" if adaptive else "scaledStudents"),
        dict(shrink=0.2, cutoff=cutoff, adaptive_batch=adaptive),
    )


if __name__ == "__main__":
    main(sys.argv[1], "--adaptive" in sys.argv)
