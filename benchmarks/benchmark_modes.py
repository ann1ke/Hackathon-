"""Benchmark the synthesis modes with DUO's official evaluation, on full data and on holdout splits.

    python benchmarks/benchmark_modes.py --challenge ../onegov3-synthpop-py            # everything
    python benchmarks/benchmark_modes.py --one high_fidelity --seed 2834727 --full     # a single run (JSON)

Two kinds of runs, each in its own process (so time and peak memory are per run):

* official: fit on all original rows, 50,000 synthetic rows, scored with ``scripts/evaluate.py``'s
  functions (rulecheck + pairwise S_pMSE) and checked with ``python -m rulecheck --strict``.
* holdout: fit on a random half of the original rows, score the 50,000 synthetic rows against the
  half the generator saw (train) and the half it did not (holdout); same for exact matches and
  distance to the closest record. A generator that copies looks better on train and worse on holdout.

The official-seed runs go first and their CSVs are also scored with DUO's ``scripts/evaluate.py``
itself (``official_evaluate.md``). They run one at a time, so their time and peak memory are clean; the other
runs are executed in parallel and only their quality numbers are used.

Controls: ``baseline`` (synthpop-py defaults, no rules) and ``copy`` (rows resampled from the
training half: what pure copying scores; only in holdout runs).
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = [2834727, 42, 123, 2026, 3407]
SPLITS = [1901, 7, 99, 2024, 555]
UNTOUCHED_SPLITS = [99, 2024, 555]   # never used while choosing the mode settings
METHODS = ["baseline", "fast", "balanced", "high_fidelity", "max_fidelity", "calibrated_cart"]


def one(args) -> dict:
    import numpy as np
    import pandas as pd

    sys.path[:0] = [str(ROOT / "src"), str(Path(args.challenge) / "src")]
    from rulecheck.evaluate import evaluate
    from synthpop import Synthesiser

    from synthpop_constraints import RuleSet
    from synthpop_constraints.api import synthesise
    from synthpop_constraints.modes import Profile, run_profile
    from synthpop_constraints.privacy import privacy_summary

    warnings.simplefilter("ignore")
    orig = pd.read_csv(Path(args.challenge) / "data" / "Synthetic_Homicide.csv")
    rules = RuleSet.from_file(args.rules)
    if args.split is None:
        train, holdout = orig, None
    else:
        order = np.random.default_rng(args.split).permutation(len(orig))
        half = len(orig) // 2
        train = orig.iloc[order[:half]].reset_index(drop=True)
        holdout = orig.iloc[order[half:]].reset_index(drop=True)

    custom = json.loads(args.profile) if args.profile else None
    t0 = time.perf_counter()
    report = None
    near_removed = None
    copies_removed = None   # only synthesise() removes copies; the controls and experiments keep theirs
    if args.one == "baseline":
        syn = Synthesiser(random_seed=args.seed).fit(train).generate(args.n)[list(orig.columns)]
    elif args.one == "copy":
        syn = train.sample(args.n, replace=True, random_state=args.seed).reset_index(drop=True)
    elif custom is not None or args.one == "calibrated_cart":
        # experiments, and the earlier 8.38 configuration (CART proposal calibration): not registered modes
        profile = Profile(**custom) if custom else Profile(oversample=1, proposals=8, proposal_passes=7)
        syn, report = run_profile(train, rules, args.n, args.seed, profile)
    else:   # a registered mode, through the one entry point the app uses
        syn, full_report = synthesise(train, rules, mode=args.one, n=args.n, seed=args.seed)
        report = full_report["details"]
        copies_removed = full_report["privacy"]["exact_copies_removed"]
        near_removed = full_report["privacy"]["near_copies_removed"]
        t0 = time.perf_counter() - full_report["seconds"]   # the mode itself, without synthesise()'s evaluation
    seconds = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / (1024 * 1024 if sys.platform == "darwin" else 1024)

    out = {"method": args.label or args.one, "seed": args.seed, "split": args.split, "n": args.n,
           "seconds": round(seconds, 2), "peak_memory_mb": round(peak_mb), "profile": custom}
    result = evaluate(train, syn, label=args.one)
    out["spmse_mean"] = result["spmse"]["mean"]
    out["spmse_median"] = result["spmse"]["median"]
    out["spmse_max"] = result["spmse"]["max"]
    out["rows_with_violation"] = result["rows_with_violation"]
    out["violations"] = {r["rule"]: r["violations"] for r in result["rules"]}
    if holdout is not None:
        out["holdout_spmse_mean"] = evaluate(holdout, syn, label="h")["spmse"]["mean"]
    out.update(privacy_summary(syn, train, holdout, sample=20_000))
    out["exact_copies_removed"] = copies_removed
    out["near_copies_removed"] = near_removed
    if report is not None:
        out["engine_seconds"] = report.get("seconds")
        out["selection"] = report.get("selection")
        out["fallback_rows"] = sum(r["fixed_by_fallback"] for r in report["enforcement"])
    if args.split is None:   # the official command-line check on the written CSV
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "syn.csv"
            syn.to_csv(path, index=False)
            if args.keep:
                Path(args.keep).parent.mkdir(parents=True, exist_ok=True)
                syn.to_csv(args.keep, index=False)
            env = os.environ | {"PYTHONPATH": str(Path(args.challenge) / "src")}
            strict = subprocess.run([sys.executable, "-m", "rulecheck", str(path), "--strict"],
                                    env=env, capture_output=True, text=True)
            out["rulecheck_strict_exit"] = strict.returncode
    return out


def provenance(args) -> dict:
    """What produced the numbers: code and input identity, package versions, platform and command."""
    import hashlib
    import platform
    from importlib.metadata import version

    def git(*cmd: str, cwd: Path = ROOT) -> str:
        return subprocess.run(["git", *cmd], cwd=cwd, capture_output=True, text=True).stdout.strip()

    data = Path(args.challenge) / "data" / "Synthetic_Homicide.csv"
    changed = [line for line in git("status", "--porcelain").splitlines()
               if not line[3:].startswith(("results/", "docs/modes.md", "README.md"))]
    return {
        "code_commit": git("rev-parse", "HEAD"),
        "code_changed_since_commit": changed,   # empty: the numbers come from exactly that commit
        "challenge_commit": git("rev-parse", "HEAD", cwd=Path(args.challenge)),
        "input_file": data.name,
        "input_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
        "rows": args.n, "seeds": SEEDS, "holdout_splits": SPLITS,
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("synthpop-py", "pandas", "scikit-learn", "numpy", "scipy")},
        "platform": platform.platform(),
        "command": "python benchmarks/benchmark_modes.py " + " ".join(
            a if a != args.challenge else "<onegov3-synthpop-py>" for a in sys.argv[1:]),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--challenge", default=os.environ.get("ONEGOV3_REPO", str(ROOT.parent / "onegov3-synthpop-py")))
    parser.add_argument("--rules", default=str(ROOT / "examples" / "homicide" / "rules.toml"))
    parser.add_argument("--n", type=int, default=50_000)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "modes")
    parser.add_argument("--workers", type=int, default=3, help="parallel runs (timings are noisier with more)")
    parser.add_argument("--methods", nargs="+", default=METHODS)
    parser.add_argument("--one", help="run a single method and print JSON")
    parser.add_argument("--label")
    parser.add_argument("--profile", help="JSON settings for a custom Profile (experiments)")
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--split", type=int, help="holdout split seed (omit: fit on all rows)")
    parser.add_argument("--keep", help="also write the synthetic CSV here (official runs)")
    args = parser.parse_args()
    if args.one:
        print(json.dumps(one(args)))
        return 0

    jobs = [(m, seed, None) for seed in SEEDS for m in args.methods]
    jobs += [(m, SEEDS[0], split) for split in SPLITS for m in [*args.methods, "copy"]]

    def launch(job, keep=None):
        method, seed, split = job
        cmd = [sys.executable, __file__, "--challenge", args.challenge, "--rules", args.rules, "--n", str(args.n),
               "--one", method, "--seed", str(seed)]
        if split is not None:
            cmd += ["--split", str(split)]
        if keep is not None:
            cmd += ["--keep", str(keep)]
        done = subprocess.run(cmd, capture_output=True, text=True,
                              env=os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
        if done.returncode:
            raise RuntimeError(f"{job}: {done.stderr[-2000:]}")
        print(job, "done", flush=True)
        return json.loads(done.stdout.strip().splitlines()[-1])

    alone = [j for j in jobs if j[1] == SEEDS[0] and j[2] is None]   # one at a time: clean time and memory
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "provenance.json").write_text(json.dumps(provenance(args), indent=1), encoding="utf-8")
    kept = {j[0]: args.out / f"{j[0]}_n{args.n}_seed{SEEDS[0]}.csv" for j in alone}
    runs = [launch(j, kept[j[0]]) | {"ran_alone": True} for j in alone]
    # DUO's own script on the written CSVs (first file = reference), as a participant would run it
    official = subprocess.run(
        [sys.executable, str(Path(args.challenge) / "scripts" / "evaluate.py"), *map(str, kept.values()),
         "--labels", *kept, "--md", str(args.out / "official_evaluate.md"),
         "--json", str(args.out / "official_evaluate.json")], capture_output=True, text=True)
    if official.returncode:
        raise RuntimeError(official.stderr[-2000:])
    with ThreadPoolExecutor(args.workers) as pool:
        runs += list(pool.map(launch, [j for j in jobs if j not in alone]))
    (args.out / "runs.json").write_text(json.dumps(runs, indent=1), encoding="utf-8")
    from report_modes import write_report  # noqa: PLC0415

    write_report(runs, args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
