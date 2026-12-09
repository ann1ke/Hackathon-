"""Validate the original 8298a1b CalibratedCart with and without its match guard.
Place this file and export_no_exact_matches.py in benchmarks/ of the team repo.
Run from the root: python benchmarks/validate_guarded_model.py --quick
Full: python benchmarks/validate_guarded_model.py
No changes to model source or existing benchmark results.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime
from importlib.metadata import version
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from export_no_exact_matches import exact_mask, replace_matches

CONFIG = {"calibration": {"draws": 8, "passes": 7, "bins": 25}, "derived": True}
SEEDS = [2834727, 42, 123, 2026, 3407]
SPLITS = [1901, 7, 99, 2024, 555]


def csv_roundtrip(frame):
    return pd.read_csv(StringIO(frame.to_csv(index=False)))


def gower_distances(frames, references, sample, seed=0, chunk=256):
    """DCR with common ranges and category codes for all methods and references.
    Missing/missing = 0, missing/value = 1, category mismatch = 1;
    numerical absolute differences divided by the common range (clipped at 1).
    The pooled evaluation scale is used only for evaluation, never for fitting.
    Identical sample positions across methods facilitate paired comparisons.
    """
    columns = list(references[0].columns)
    selected = [f.sample(min(sample, len(f)), random_state=seed)[columns] for f in frames]
    all_frames = selected + [r[columns] for r in references]
    lengths = [len(f) for f in all_frames]
    merged = pd.concat(all_frames, ignore_index=True)
    blocks = [np.zeros((n, len(columns)), dtype=np.float64) for n in lengths]
    numeric = []
    for i, c in enumerate(columns):
        s = merged[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.to_numpy(dtype=float, na_value=np.nan)
            if np.isinf(v).any():
                raise ValueError(f'Infinite numeric values in {c}')
            valid = np.isfinite(v)
            if valid.any():
                low, high = v[valid].min(), v[valid].max()
                v = (v - low) / (high - low if high > low else 1.)
            v = np.where(valid, v, 2.)
            numeric.append(True)
        else:
            v = pd.factorize(s, sort=False)[0].astype(float)  # missing = -1
            numeric.append(False)
        for b, a in zip(blocks, np.split(v, np.cumsum(lengths)[:-1])):
            b[:, i] = a
    outputs = []
    for syn in blocks[:len(frames)]:
        ds = []
        for ref in blocks[len(frames):]:
            best = np.empty(len(syn))
            for start in range(0, len(syn), chunk):
                part = syn[start:start+chunk]
                d = np.zeros((len(part), len(ref)), dtype=np.float64)
                for i, is_num in enumerate(numeric):
                    a, b = part[:, i, None], ref[None, :, i]
                    d += np.minimum(np.abs(a-b), 1.) if is_num else (a != b)
                best[start:start+len(part)] = d.min(axis=1) / len(columns)
            ds.append(best)
        outputs.append(ds)
    return outputs


def distance_stats(dist, suffix):
    return {f'dcr_{suffix}_p05': float(np.quantile(dist, .05)),
            f'dcr_{suffix}_median': float(np.median(dist)),
            f'dcr_{suffix}_below_0.05_pct': float(100*np.mean(dist < .05))}


def main():
    from optimize_quality import (DATA, OUT, RULES, RuleSet, any_violation,
                                  build, digest, pairwise_quality, rule_digest)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick', action='store_true', help='Two seeds, one split, 5,000 rows, 2,000 DCR samples')
    p.add_argument('--n', type=int, help='Override generated rows per model')
    p.add_argument('--dcr-sample', type=int, help='Override DCR sample count')
    p.add_argument('--stage', choices=['all', 'seeds', 'holdout'], default='all')
    p.add_argument('--out', type=Path, help='Fresh result folder')
    args = p.parse_args()
    n = args.n if args.n is not None else (5000 if args.quick else 50000)
    sample = args.dcr_sample if args.dcr_sample is not None else (2000 if args.quick else 20000)
    if n < 256 or sample < 1:
        p.error('Use at least 256 generated rows and a positive DCR sample count')
    best = json.loads((OUT/'best_config.json').read_text())
    if best['config'] != CONFIG or best['data'] != digest(DATA) or best['rules'] != rule_digest():
        raise ValueError('Winning configuration, dataset or rules differ from the original benchmark.')
    original = pd.read_csv(DATA)
    rules = RuleSet.from_file(RULES)
    if any_violation(original).any() or rules.violations(original).any().any():
        raise ValueError('Reference data fails rule validation.')
    out = args.out or Path(__file__).resolve().parents[1]/'output'/('guard_validation_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1], text=True).strip()
    except (OSError, subprocess.SubprocessError):
        commit = 'unknown'
    metadata = {'commit': commit, 'config': CONFIG, 'data_sha256': digest(DATA), 'rules_sha256': rule_digest(),
                'n': n, 'dcr_sample': min(n, sample), 'quick': args.quick, 'stage': args.stage,
                'python': platform.python_version(), 'packages': {k: version(k) for k in ['numpy','pandas','scikit-learn','synthpop-py']},
                'holdout': '50/50, split seeds as in team benchmark; guard sees training only',
                'dcr': 'shared pooled evaluation ranges; sampled rows, exact matches counted on all rows'}
    (out/'settings.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print('Results folder:', out.resolve(), flush=True)
    rows = []

    def validate(frame):
        if list(frame.columns) != list(original.columns) or not frame.dtypes.equals(original.dtypes):
            raise ValueError('Schema or dtypes changed.')
        if any_violation(frame).any() or rules.violations(frame).any().any():
            raise ValueError('Rule validation failed.')

    def score(ref, syn):
        vals = pairwise_quality(ref, syn)['S_pMSE'].astype(float)
        if len(vals) != 253 or not np.isfinite(vals).all():
            raise ValueError('Invalid pairwise score')
        return {'mean': float(vals.mean()), 'median': float(vals.median()),
                'p95': float(vals.quantile(.95)), 'max': float(vals.max())}

    def job(train, holdout, seed, split):
        label = f'full seed {seed}' if split is None else f'holdout split {split}'
        print('\nRunning', label, flush=True)
        t = time.perf_counter()
        before = build(train, rules, seed, **CONFIG).fit(train).generate(n)[list(original.columns)]
        base_sec = time.perf_counter()-t
        validate(before)
        t = time.perf_counter()
        def generate(count, attempt):
            return build(train, rules, seed+1+attempt, **CONFIG).fit(train).generate(count)[list(original.columns)]
        after, replaced = replace_matches(train, before, generate, validate)
        guard_sec = time.perf_counter()-t
        t = time.perf_counter()
        fast = build(train, rules, seed).fit(train).generate(n)[list(original.columns)]
        fast_sec = time.perf_counter()-t
        # All metrics use the same CSV representation (not before in memory / after on disk).
        before, after, fast = map(csv_roundtrip, (before, after, fast))
        frames = [before, after, fast]
        for f in frames:
            validate(f)
            if len(f) != n:
                raise ValueError('Incorrect number of generated rows')
        if exact_mask(train, after).any():
            raise RuntimeError('Guard failed after CSV round-trip')
        refs = [train] if holdout is None else [train, holdout]
        distances = gower_distances(frames, refs, sample)
        for method, f, d, seconds in zip(['original_8298a1b','guarded_8298a1b','fast_control'], frames, distances, [base_sec,base_sec+guard_sec,fast_sec]):
            result = {'stage':'seeds' if split is None else 'holdout','seed':seed,'split':split,'method':method,
                      'rows':len(f),'invalid_rows':int(any_violation(f).sum()),'exact_matches_train':int(exact_mask(train,f).sum()),
                      'seconds':seconds,'guard_seconds':guard_sec if method=='guarded_8298a1b' else 0.,
                      'replaced_rows':replaced if method=='guarded_8298a1b' else 0,
                      **{f'spmse_train_{k}':v for k,v in score(train,f).items()}, **distance_stats(d[0],'train')}
            if holdout is not None:
                result.update({'exact_matches_holdout':int(exact_mask(holdout,f).sum()),
                               **{f'spmse_holdout_{k}':v for k,v in score(holdout,f).items()}, **distance_stats(d[1],'holdout'),
                               'closer_to_train_pct':float(100*np.mean((d[0]<d[1]).astype(float)+.5*(d[0]==d[1])))})
            rows.append(result)
            print(method, 'S_pMSE', round(result['spmse_train_mean'],3), 'matches', result['exact_matches_train'],
                  'holdout S_pMSE', round(result.get('spmse_holdout_mean',float('nan')),3), flush=True)
        pd.DataFrame(rows).to_csv(out/'all_results.csv', index=False)
        table = pd.DataFrame(rows)
        for stage in table.stage.unique():
            part = table[table.stage == stage]
            part.to_csv(out/f'{stage}_results.csv', index=False)
            numeric = part.select_dtypes(include='number').columns.difference(['seed','split'])
            part.groupby('method')[list(numeric)].mean().to_csv(out/f'{stage}_averages.csv')
        # Save representative full-run CSVs only, avoid many unnecessary large files.
        if split is None and seed == SEEDS[0]:
            for method, f in zip(['original','guarded','fast'], frames):
                f.to_csv(out/f'{method}.csv', index=False)

    if args.stage in ('all','seeds'):
        for seed in SEEDS[:2] if args.quick else SEEDS:
            job(original, None, seed, None)
    if args.stage in ('all','holdout'):
        for split in SPLITS[:1] if args.quick else SPLITS:
            order = np.random.default_rng(split).permutation(len(original))
            half = len(original)//2
            train = original.iloc[order[:half]].reset_index(drop=True)
            holdout = original.iloc[order[half:]].reset_index(drop=True)
            job(train, holdout, SEEDS[0], split)
    print('\nFinished. Read *_averages.csv and *_results.csv in', out.resolve(), flush=True)

if __name__ == '__main__':
    main()
