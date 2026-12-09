"""Reproduce the staged experiment in fresh directories. Sequential by default."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from validate_guarded_model import SEEDS, SPLITS

ROOT = Path(__file__).resolve().parents[1]
SCREEN = {
    "cache": {},
    "pool2": {"minimum": 2},
    "pool3": {"minimum": 3},
    "pool5": {"minimum": 5},
    "pool10": {"minimum": 10},
    "pool15": {"minimum": 15},
    "pool20": {"minimum": 20},
    "pool30": {"minimum": 30},
    "pool50": {"minimum": 50},
    "cond": {"minimum": 3, "conditional": True},
    "soft": {"shrink": 2},
    "weak": {"shrink": 0.2},
    "gentle": {"damping": 0.4, "clip": 8},
    "lean": {"adaptive": True, "passes": 5, "tol": 0.002},
    "filter": {"filter_rules": True},
    "bins": {"bins": 15},
}
NEXT = {
    "weak": {"shrink": 0.2},
    "near": {"cutoff": 0.05},
    "mixed": {"shrink": 0.2, "cutoff": 0.05},
    "pool10": {"minimum": 10},
    "cache": {},
}
LOCK = NEXT["mixed"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["screen", "intermediate", "full", "holdout", "students", "report", "all"])
    p.add_argument("--root", type=Path, default=ROOT / "output" / "advanced")
    a = p.parse_args()
    base = a.root.resolve()
    base.mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")

    def execute(script, *args):
        subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], env=env, check=True)

    def job(n, split, seed, configs):
        for label in ["paired", "fast", *configs]:
            name = f"{label}-{n}-{split}-{seed}"
            method = label if label in ("paired", "fast") else "candidate"
            args = ["--n", n, "--seed", seed, "--out", base / name, "--model", method]
            if split:
                args += ["--split", split]
            if method == "candidate":
                args += ["--config", json.dumps(configs[label])]
            execute("run_my_optimized_model.py", *args)

    if a.stage in ("screen", "all"):
        job(5000, 1901, SEEDS[0], {**SCREEN, **NEXT})
        job(5000, 7, 42, NEXT)
    if a.stage in ("intermediate", "all"):
        job(15000, 0, SEEDS[0], NEXT)
    if a.stage in ("full", "all"):
        for seed in SEEDS:
            job(50000, 0, seed, {"weak": NEXT["weak"], "mixed": LOCK})
    if a.stage in ("holdout", "all"):
        for split in SPLITS:
            job(50000, split, SEEDS[0], {"mixed": LOCK})
    if a.stage in ("students", "all"):
        sys.path.insert(0, str(ROOT / "examples/students"))
        from make_data import make_pupils

        data = base / "students.csv"
        make_pupils().to_csv(data, index=False, mode="x")
        for label, cfg in [("students", NEXT["pool10"]), ("weakStudents", NEXT["weak"]), ("mixedStudents", LOCK)]:
            try:
                execute(
                    "run_my_optimized_model.py",
                    "--data",
                    data,
                    "--rules",
                    ROOT / "examples/students/rules.toml",
                    "--n",
                    5000,
                    "--out",
                    base / label,
                    "--model",
                    "candidate",
                    "--config",
                    json.dumps(cfg),
                )
            except subprocess.CalledProcessError:
                if label != "mixedStudents":
                    raise
                print("FAILED student fixed-cutoff trial. Inspect the error above.", file=sys.stderr)
                (base / label / "FAILED.txt").write_text("Student fixed-cutoff trial failed. See process traceback.")
        try:
            execute("benchmarks/student_sensitivity.py", base)
        except subprocess.CalledProcessError:
            (base / "scaledStudents" / "FAILED.txt").write_text("Scaled student trial failed. See process traceback.")
        execute("benchmarks/student_sensitivity.py", base, "--adaptive")
    if a.stage in ("report", "all"):
        execute("benchmarks/recheck_distances.py", base)
        execute("benchmarks/advanced_report.py", base, base / "summary")
        if any(base.glob("mixed-50000-0-*")):
            execute("benchmarks/conditional_audit.py", base, base / "summary" / "conditionals.csv")


if __name__ == "__main__":
    main()
