"""Run from the team checkout with ONEGOV3_REPO pointing at DUO's starter."""

import hashlib
import json
import os
import platform
import sys
import time
import traceback
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score
from synthpop import Synthesiser
from synthpop.methods.cart_synth import tune_cart

ROOT = Path(__file__).resolve().parents[1]
START = Path(os.environ.get("ONEGOV3_REPO", ROOT.parent / "onegov3-synthpop-py"))
sys.path[:0] = [str(ROOT / "src"), str(START / "src")]
from rulecheck import any_violation, violations  # noqa: E402
from rulecheck.evaluate import pairwise_quality  # noqa: E402

from synthpop_constraints import RuleSet, constrained_synthesiser, enforcement_report  # noqa: E402
from synthpop_constraints.diagnostics import tvd  # noqa: E402

OUT = ROOT / "results" / "quality"
DATA = START / "data/Synthetic_Homicide.csv"
RULES = ROOT / "examples/homicide/rules.toml"
SEED = 2834727
VALIDATION = [42, 123, 2026, 3407]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rule_digest():
    return hashlib.sha256((RULES.read_text().rstrip() + "\n").encode()).hexdigest()


def association(x):
    z = [
        (pd.qcut(s, 8, duplicates="drop") if s.nunique() > 20 and pd.api.types.is_numeric_dtype(s) else s)
        .astype("string")
        .fillna("?")
        for _, s in x.items()
    ]
    return np.array([[normalized_mutual_info_score(a, b) for b in z] for a in z])


def build(
    x, rules, seed, leaf=None, pca=None, order=None, overrides=None, features=True, calibration=None, derived=False
):
    from synthpop_constraints.calibrated import CalibratedCart

    def factory(k):
        return tune_cart(k, pca, rare_categories_threshold=5)

    methods = {c: factory(k) for c, k in (overrides or {}).items()}
    if derived:
        from synthpop_constraints import synthesis_plan

        planned = synthesis_plan(rules, x.columns, preferred_order=order)["column_order"]
        for d in rules.derivations:
            last = max(d.expression.columns, key=planned.index)
            methods[last] = CalibratedCart(**calibration, derived=d.expression)
    return constrained_synthesiser(
        rules,
        x,
        random_seed=seed,
        on_infeasible="raise",
        rule_features=features,
        preferred_order=order,
        default_syn_method=CalibratedCart(**calibration) if calibration else factory(leaf) if leaf else None,
        special_syn_method=methods,
    )


def run(label, n, seed=SEED, **cfg):
    x = pd.read_csv(DATA)
    rules = RuleSet.from_file(RULES)
    meta = dict(
        label=label,
        n=n,
        seed=seed,
        config=cfg,
        data=digest(DATA),
        rules=rule_digest(),
        python=platform.python_version(),
        versions={k: version(k) for k in ["numpy", "pandas", "scikit-learn", "synthpop-py", "scipy"]},
    )
    d = OUT / f"{n}-{seed}-{label}"
    d.mkdir(parents=True, exist_ok=True)
    f = d / "run.json"
    if f.exists():
        old = json.loads(f.read_text())
        if all(old[k] == v for k, v in meta.items()) and old["status"] != "error":
            return old
        raise ValueError(f"Stale or failed cache {d}, move it before rerunning")
    try:
        t = time.perf_counter()
        model = Synthesiser(random_seed=seed) if label == "default" else build(x, rules, seed, **cfg)
        y = model.fit(x).generate(n)
        meta.update(
            seconds=time.perf_counter() - t,
            rows=len(y),
            order=list(model.column_order_),
            enforcement=enforcement_report(model).to_dict("records"),
        )
        if sorted(y) != sorted(x):
            raise ValueError("wrong columns")
        y = y[list(x)]
        if y.shape != (n, 22) or list(y) != list(x) or not y.dtypes.equals(x.dtypes):
            raise ValueError(str(y.dtypes))
        meta.update(invalid=int(any_violation(y).sum()), counts={k: int(v.sum()) for k, v in violations(y).items()})
        meta["status"] = "control" if label == "default" else "invalid" if meta["invalid"] else "valid"
        if meta["status"] != "invalid":
            pairs = pairwise_quality(x, y)
            a = pairs.S_pMSE.astype(float)
            if len(a) != 253 or not np.isfinite(a).all():
                raise ValueError("incomplete quality results")
            pairs.to_csv(d / "pairs.csv", index=False)
            m = pd.DataFrame(
                dict(reference_na=x.isna().mean(), synthetic_na=y.isna().mean(), tvd={c: tvd(x[c], y[c]) for c in x})
            )
            m.to_csv(d / "marginals.csv")
            meta.update(
                mean=a.mean(),
                median=a.median(),
                p95=a.quantile(0.95),
                maximum=a.max(),
                mean_tvd=m.tvd.mean(),
                matches=int(y.merge(x.drop_duplicates(), how="inner").shape[0]),
            )
            if n == 50000:
                details(x, y, d)
    except Exception:
        meta.update(status="error", error=traceback.format_exc())
        print(meta["error"])
    f.write_text(json.dumps(meta, indent=2))
    print(d.name, meta["status"], meta.get("mean"), meta.get("maximum"), meta.get("seconds"), flush=True)
    return meta


def screen():
    for name, params in [
        ("original", {}),
        *((f"leaf{k}", dict(leaf=k)) for k in [3, 5, 8, 10, 15, 20]),
        *((f"pca{k}", dict(leaf=5, pca=k / 100)) for k in [80, 90, 95, 99]),
    ]:
        run(name, 5000, **params)


def details(x, y, d):
    for label, z in [("reference", x), ("generated", y)]:
        z.isna().astype(float).corr().to_csv(d / f"{label}_missing.csv")
        z.corr(numeric_only=True).to_csv(d / f"{label}_numeric.csv")
        for i, j in [(8, 14), (6, 7), (5, 14), (17, 16)]:
            pd.crosstab(z.iloc[:, i].fillna("<NA>"), z.iloc[:, j].fillna("<NA>"), normalize="index").to_csv(
                d / f"{label}_{i}_{j}.csv"
            )


def orders():
    x = pd.read_csv(DATA)
    c = list(x)
    a = association(x)
    for name, ids in [
        ("association", np.argsort(-a.sum(axis=1))),
        ("reverse", range(21, -1, -1)),
        ("age", [11, 12, 13, 7, 6, 8, 9, 10]),
        ("domain", [8, 7, 6, 11, 12, 13, 10, 9, 5, 4, 18, 19, 20, 21]),
        ("dates", [18, 19, 20]),
        ("swap", [1, 0]),
        ("random", np.random.default_rng(814).permutation(22)),
    ]:
        pref = [c[i] for i in ids]
        yield name, dict(order=pref + [v for v in c if v not in pref])


def groups():
    c = list(pd.read_csv(DATA))
    for name, idx, k in [
        ("ages", [11, 12], 3),
        ("evidence", [14], 3),
        ("evidence", [14], 15),
        ("numeric", [11, 12, 18, 19, 20, 21], 3),
        ("dates", [18, 19, 20], 3),
        ("sentence", [21], 15),
    ]:
        yield name + str(k), dict(overrides={c[i]: k for i in idx})


CAL = dict(draws=8, passes=7, bins=25)
FINAL = dict(calibration=CAL, derived=True)


def holdout():
    x = pd.read_csv(DATA)
    test = x.sample(frac=0.2, random_state=1901)
    train = x.drop(test.index).reset_index(drop=True)
    rules = RuleSet.from_file(RULES)
    rows = []
    for label, cfg in [("original", {}), ("derived8", FINAL)]:
        y = build(train, rules, 1901, **cfg).fit(train).generate(5000)[list(x)]
        if any_violation(y).any():
            raise ValueError("holdout rule violation")
        for split, z in [("train", train), ("test", test)]:
            a = pairwise_quality(z.reset_index(drop=True), y)
            rows.append(
                dict(
                    label=label,
                    split=split,
                    reference_rows=len(z),
                    generated=len(y),
                    mean=a.S_pMSE.astype(float).mean(),
                    matches=len(y.merge(z.drop_duplicates())),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "holdout.csv", index=False)


def summarize():
    records = [json.loads(p.read_text()) for p in sorted(OUT.glob("*-*/run.json"))]
    scores = []
    counts = []
    actions = []
    for r in records:
        key = {k: r[k] for k in ("n", "seed", "label")}
        row = {
            k: v
            for k, v in r.items()
            if k not in ("order", "counts", "enforcement", "versions", "data", "rules", "python")
        }
        row["config"] = json.dumps(r["config"], sort_keys=True)
        for col in ("invalid_first_draw", "fixed_by_resampling", "fixed_by_fallback", "infeasible"):
            row[col] = sum(v[col] for v in r.get("enforcement", []))
        scores.append(row)
        counts.append(key | r.get("counts", {}))
        actions.extend(key | v for v in r.get("enforcement", []))
    board = pd.DataFrame(scores).sort_values(["n", "seed", "mean"])
    board["valid_rank"] = board["mean"].where(board.status == "valid").groupby([board.n, board.seed]).rank()
    board.to_csv(OUT / "quality_experiments.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "per_rule_violations.csv", index=False)
    pd.DataFrame(actions).to_csv(OUT / "enforcement.csv", index=False)
    candidates = [r for r in records if r["n"] == 50000 and r["seed"] == SEED and r["status"] == "valid"]
    if not candidates:
        raise ValueError("No valid full run. See quality_experiments.csv")
    best = min(candidates, key=lambda r: r["mean"])
    (OUT / "best_config.json").write_text(json.dumps(best, indent=2))
    frames = []
    marg = []
    diagnostics = []
    for name in ["default", "original", best["label"]]:
        d = OUT / f"50000-{SEED}-{name}"
        frames.append(pd.read_csv(d / "pairs.csv").set_index(["column1", "column2"]).S_pMSE.rename(name))
        marg.append(pd.read_csv(d / "marginals.csv", index_col=0).assign(method=name))
        for f in sorted(d.glob("generated_*.csv")):
            a = pd.read_csv(f, index_col=0, keep_default_na=False, na_values=[""])
            b = pd.read_csv(
                d / f.name.replace("generated", "reference"), index_col=0, keep_default_na=False, na_values=[""]
            )
            # Symmetric correlation matrices need only one triangle.
            square = f.stem in ("generated_missing", "generated_numeric")
            for i in a.index.union(b.index):
                for j in a.columns.union(b.columns):
                    if square and i >= j:
                        continue
                    diagnostics.append(
                        (
                            name,
                            f.stem[10:],
                            i,
                            j,
                            b.reindex(index=[i], columns=[j]).iloc[0, 0],
                            a.reindex(index=[i], columns=[j]).iloc[0, 0],
                        )
                    )
    pd.DataFrame(diagnostics, columns=["method", "table", "row", "column", "reference", "generated"]).to_csv(
        OUT / "relationships.csv", index=False, float_format="%.7g"
    )
    pd.concat(marg).to_csv(OUT / "marginals.csv", index_label="column")
    pairs = pd.concat(frames, axis=1)
    pairs.columns = ["default", "original", "optimized"]
    pairs["enforcement_delta"] = pairs.original - pairs.default
    pairs["optimization_delta"] = pairs.optimized - pairs.original
    pairs.to_csv(OUT / "pairwise.csv")
    top = pd.concat(
        [pairs.nlargest(20, c).assign(ranked_by=c) for c in pairs]
        + [pairs.nsmallest(20, "optimization_delta").assign(ranked_by="largest gains")]
    )
    top.to_csv(OUT / "worst_and_changes.csv")
    print(board[["n", "seed", "label", "status", "mean", "valid_rank"]].to_string(index=False))


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["all", "screen", "full", "validate", "holdout", "report"])
    stage = p.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    if stage in ("all", "full"):
        run("default", 50000)
        run("original", 50000)
    if stage in ("all", "screen"):
        screen()
        for k, v in [
            *orders(),
            *groups(),
            ("no_features", dict(features=False)),
            ("cal4", dict(calibration=dict(draws=4))),
            ("cal8", dict(calibration=CAL)),
            ("derived8", FINAL),
        ]:
            run(k, 5000, **v)
    if stage in ("all", "full"):
        for k, v in [
            ("leaf3", dict(leaf=3)),
            ("evidence3", dict(groups())["evidence3"]),
            ("cal4", dict(calibration=dict(draws=4))),
            ("cal8", dict(calibration=CAL)),
            ("derived8", FINAL),
        ]:
            screen_path = OUT / f"5000-{SEED}-{k}" / "run.json"
            if screen_path.exists() and json.loads(screen_path.read_text())["status"] != "valid":
                continue
            run(k, 50000, **v)
    if stage in ("all", "validate"):
        for s in VALIDATION:
            run("original", 50000, s)
            run("derived8", 50000, s, **FINAL)
    if stage in ("all", "holdout"):
        holdout()
    if stage in ("all", "report"):
        summarize()


if __name__ == "__main__":
    main()
