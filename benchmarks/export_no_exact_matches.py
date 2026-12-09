"""Experimental exact-match guard for commit 8298a1b; place in benchmarks/.

Uses the original winning CalibratedCart configuration. No core code changes.
Run from the repository root:
  python benchmarks/export_no_exact_matches.py guarded.csv
Or reuse an existing 50,000-row export:
  python benchmarks/export_no_exact_matches.py guarded.csv --input calibrated.csv
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


def exact_mask(reference: pd.DataFrame, synthetic: pd.DataFrame) -> np.ndarray:
    """Full-row equality, using pandas merge semantics (missing matches missing)."""
    columns = list(reference.columns)
    marker = '__exact_match_guard_position__'
    while marker in columns:
        marker += '_'
    left = synthetic[columns].copy()
    left[marker] = np.arange(len(left))
    joined = left.merge(reference[columns].drop_duplicates(), on=columns, how='inner')
    mask = np.zeros(len(left), dtype=bool)
    mask[joined[marker].to_numpy(dtype=int)] = True
    return mask


def replace_matches(reference, synthetic, generate, validate, *, batch_size=5000, attempts=5):
    """Retain nonmatching positions, fill matching positions with fresh valid draws.

    generate(n, attempt) must return independently generated synthetic rows.
    validate(frame) must raise if schema or business rules fail.
    """
    original = synthetic.reset_index(drop=True).copy()
    validate(original)
    matched = exact_mask(reference, original)
    positions = np.flatnonzero(matched)
    result = original.copy()
    remaining = len(positions)
    filled = 0
    for attempt in range(attempts):
        if remaining == 0:
            break
        pool = generate(max(batch_size, remaining), attempt)
        validate(pool)
        good = pool.loc[~exact_mask(reference, pool)].reset_index(drop=True)
        take = min(remaining, len(good))
        # Use the first accepted draws; no target-driven cherry-picking.
        if take:
            dest = positions[filled:filled + take]
            for col in result.columns:
                result.iloc[dest, result.columns.get_loc(col)] = good[col].iloc[:take].to_numpy()
            filled += take
            remaining -= take
    if remaining:
        raise RuntimeError(f'Could not replace {remaining} matching rows; no output written.')
    validate(result)
    if exact_mask(reference, result).any():
        raise RuntimeError('Exact match remains; no output written.')
    pd.testing.assert_frame_equal(result.loc[~matched], original.loc[~matched], check_exact=True)
    return result, int(matched.sum())


def main():
    from optimize_quality import DATA, OUT, RULES, RuleSet, any_violation, build, digest, pairwise_quality, rule_digest

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('destination', type=Path)
    p.add_argument('--input', type=Path, help='Reuse an existing original-model CSV instead of generating again.')
    args = p.parse_args()
    dest = args.destination
    report_path = dest.with_suffix('.guard_report.json')
    if dest.exists() or report_path.exists() or dest == report_path:
        raise FileExistsError('Choose a fresh CSV filename; existing results will not be overwritten.')
    best = json.loads((OUT / 'best_config.json').read_text())
    if (best['status'] != 'valid' or digest(DATA) != best['data'] or rule_digest() != best['rules']):
        raise ValueError('Reference data, rule file or winning config does not match the recorded benchmark.')
    if best['config'] != {'calibration': {'draws': 8, 'passes': 7, 'bins': 25}, 'derived': True} or best['n'] != 50000 or best['seed'] != 2834727:
        raise ValueError('This script expects the original commit 8298a1b winning configuration.')
    ref = pd.read_csv(DATA)
    rules = RuleSet.from_file(RULES)
    n, seed, config = best['n'], best['seed'], best['config']

    def generate(count, attempt):
        # A fresh seed and fit per replacement batch: avoid replaying the same random stream.
        return build(ref, rules, seed + 1 + attempt, **config).fit(ref).generate(count)[list(ref.columns)]

    def validate(frame):
        if list(frame.columns) != list(ref.columns) or not frame.dtypes.equals(ref.dtypes):
            raise ValueError('Unexpected schema or dtypes.')
        if any_violation(frame).any() or rules.violations(frame).any().any():
            raise ValueError('Rule validation failed; no output written.')

    def metrics(frame):
        vals = pairwise_quality(ref, frame)['S_pMSE'].astype(float)
        if len(vals) != 253 or not np.isfinite(vals).all():
            raise ValueError('Incomplete pairwise score.')
        return {'mean': float(vals.mean()), 'median': float(vals.median()),
                'p95': float(vals.quantile(.95)), 'max': float(vals.max()),
                'exact_matches': int(exact_mask(ref, frame).sum()),
                'invalid_rows': int(any_violation(frame).sum()), 'rows': len(frame)}

    t = time.perf_counter()
    if args.input:
        before = pd.read_csv(args.input)
    else:
        before = build(ref, rules, seed, **config).fit(ref).generate(n)[list(ref.columns)]
    base_seconds = time.perf_counter() - t
    validate(before)
    if len(before) != n:
        raise ValueError(f'Expected {n} input rows.')
    old = metrics(before)
    print('BEFORE:', old, flush=True)
    t = time.perf_counter()
    after, replaced = replace_matches(ref, before, generate, validate)
    guard_seconds = time.perf_counter() - t
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Validate exactly what the CSV reader will see, not just the in-memory result.
    with TemporaryDirectory(dir=dest.parent) as tmp:
        candidate = Path(tmp) / 'candidate.csv'
        after.to_csv(candidate, index=False)
        reread = pd.read_csv(candidate)
        validate(reread)
        if len(reread) != n or exact_mask(ref, reread).any():
            raise RuntimeError('CSV round-trip failed zero-match or row count check; no output written.')
        new = metrics(reread)
        report = {'configuration': config, 'seed': seed, 'input': str(args.input) if args.input else 'fresh model generation',
                  'before': old, 'after': new, 'replaced_rows': replaced,
                  'unchanged_rows_in_memory': n - replaced,
                  'mean_spmse_change': new['mean'] - old['mean'],
                  'input_or_generation_seconds': base_seconds, 'guard_seconds': guard_seconds,
                  'note': 'Exact-match exclusion is not a privacy or generalization guarantee. Before uses the input frame; after uses the saved CSV representation.'}
        with dest.open('xb') as f:
            f.write(candidate.read_bytes())
    with report_path.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print('AFTER:', new, flush=True)
    print(f'Replaced {replaced} rows; retained {n - replaced} in memory. Guard: {guard_seconds:.2f} s')
    print(f'Mean S_pMSE change: {report["mean_spmse_change"]:+.6f}')
    print(f'CSV: {dest.resolve()}\nReport: {report_path.resolve()}')


if __name__ == '__main__':
    main()
