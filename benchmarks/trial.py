"""One isolated process per trial. Holdout rows are used only after generation."""

import json
import platform
import threading
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from export_no_exact_matches import exact_mask, replace_matches
from optimize_quality import RuleSet, any_violation, build, digest, enforcement_report, violations
from rulecheck import COLUMNS
from validate_guarded_model import CONFIG

clock = time.perf_counter
BASE = "8298a1b8f75c62208852b37bbae2e9a6f0e0281a"


def trial(data, rules, n, seed, split, model, out, config=None, sample=2000):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    x = pd.read_csv(data)
    hold = None
    if split is not None:
        idx = np.random.default_rng(split).permutation(len(x))
        mid = len(x) // 2
        hold = x.iloc[idx[mid:]].reset_index(drop=True)
        x = x.iloc[idx[:mid]].reset_index(drop=True)
    spec = RuleSet.from_file(rules)
    duo = set(x) == set(COLUMNS)

    def validate(y):
        if list(y) != list(x) or not y.dtypes.equals(x.dtypes):
            raise ValueError("Schema mismatch")
        if spec.violations(y).any().any() or (duo and any_violation(y).any()):
            raise ValueError("Invalid rows")

    cfg = CONFIG if model in ("original", "guarded", "paired") else config or {}
    meta = dict(
        base=BASE,
        python=platform.python_version(),
        platform=platform.platform(),
        packages={k: version(k) for k in ["numpy", "scipy", "pandas", "synthpop-py", "scikit-learn", "psutil"]},
        data=digest(Path(data)),
        rules=digest(Path(rules)),
        seed=seed,
        split=split,
        n=n,
        train=len(x),
        holdout=0 if hold is None else len(hold),
        config=cfg,
        official=duo,
        source={
            p.name: digest(p)
            for p in [
                Path(__file__),
                *Path(__file__).parent.glob("*guard*.py"),
                Path(__file__).with_name("export_no_exact_matches.py"),
                *(Path(__file__).parents[1] / "src/synthpop_constraints").glob("*.py"),
            ]
        },
    )
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def monitor():
        while not stop.wait(0.025):
            peak[0] = max(peak[0], proc.memory_info().rss)

    threading.Thread(target=monitor, daemon=True).start()
    t = clock()
    if model == "candidate":
        from synthpop_constraints.advanced import advanced_model

        options = cfg.copy()
        cutoff = options.pop("cutoff", 0)
        adaptive_batch = options.pop("adaptive_batch", False)
        m = advanced_model(x, spec, seed, **options)
    else:
        m = build(x, spec, seed, **cfg)
    m.fit(x)
    fit = clock() - t
    t = clock()
    y = m.generate(n)[list(x)]
    gen = clock() - t
    audit = enforcement_report(m)
    meta.update(fit=fit, generation=gen, enforcement=audit.to_dict("records"), peak_mib=peak[0] / 2**20)
    if model == "candidate":
        meta["calibration"] = sum(
            getattr(getattr(v, "base_", v), "calibration_seconds_", 0) for v in m.models_.values()
        )
    validate(y)
    frames = []
    if model == "paired":
        frames.append(("original", y, 0, 0, peak[0]))
    guard = replaced = 0
    batches = []
    if model in ("guarded", "paired", "candidate"):
        t = clock()

        def fresh(count, attempt):
            batches.append(count)
            if model == "candidate":
                stream = int(np.random.SeedSequence([seed, attempt, 9137]).generate_state(1)[0])
                return m.generate(count, random_seed=stream)[list(x)]
            return build(x, spec, seed + 1 + attempt, **CONFIG).fit(x).generate(count)[list(x)]

        if model == "candidate" and cutoff:
            from synthpop_constraints.distance_guard import replace_near

            y, replaced = replace_near(x, y, fresh, validate, cutoff, adaptive_batch=adaptive_batch)
        else:
            y, replaced = replace_matches(x, y, fresh, validate, batch_size=32 if model == "candidate" else 5000)
        guard = clock() - t
    frames.append(("guarded" if model == "paired" else model, y, guard, replaced, peak[0]))
    stop.set()
    for name, y, g, r, mem in frames:
        dest = out / name
        dest.mkdir()
        temp = dest / "pending.csv"
        y.to_csv(temp, index=False)
        z = pd.read_csv(temp)
        validate(z)
        matches = int(exact_mask(x, z).sum())
        if len(z) != n or (name in ("guarded", "candidate") and matches):
            raise ValueError("CSV check failed")
        pd.testing.assert_frame_equal(y.reset_index(drop=True), z, check_exact=False, rtol=1e-14, atol=1e-14)
        temp.rename(dest / "synthetic.csv")
        row = dict(
            meta,
            method=name,
            guard=g,
            replaced=r,
            batches=batches if g else [],
            seconds=fit + gen + g,
            peak_mib=mem / 2**20,
            matches=matches,
            invalid=0,
            counts={k: int(v.sum()) for k, v in (violations(z) if duo else spec.violations(z)).items()},
            csv_sha=digest(dest / "synthetic.csv"),
        )
        from trial_metrics import evaluate

        evaluate(x, hold, z, dest, row, sample)
        (dest / "report.json").write_text(json.dumps(row, indent=2), encoding="utf8")
        print(dest, row["mean"], row.get("test_mean"), row["seconds"], flush=True)
