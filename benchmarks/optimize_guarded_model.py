"""Experimental regularization of the 8298a1b CalibratedCart, no core edits.
Place in benchmarks/ beside validate_guarded_model.py and export_no_exact_matches.py.
Screen: python benchmarks/optimize_guarded_model.py
Confirm: python benchmarks/optimize_guarded_model.py --confirm --profile pool10
"""
from __future__ import annotations
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from optimize_quality import DATA, RULES, OUT, RuleSet, build, any_violation, pairwise_quality, digest, rule_digest
from synthpop_constraints import constrained_synthesiser, synthesis_plan
from synthpop_constraints.calibrated import CalibratedCart
from synthpop.reproducibility import RandomStateManager
from export_no_exact_matches import replace_matches, exact_mask
from validate_guarded_model import csv_roundtrip, gower_distances, distance_stats, CONFIG

# min_count, damping exponent, proposals, iterations, numeric bins
PROFILES = {'original': (0,.65,8,7,25), 'pool3': (3,.65,8,7,25),
            'pool10': (10,.65,8,7,25), 'pool20': (20,.65,8,7,25),
            'gentle': (10,.35,8,7,25), 'faster': (10,.65,4,4,25)}


def pool_table(ix, probabilities, training_n, min_count):
    """Keep well-supported cells, group every rare/empty cell into one target."""
    if not min_count:
        return ix, probabilities
    keep = probabilities * training_n >= min_count - 1e-8
    mapping = np.zeros(len(probabilities), dtype=np.int32)
    mapping[keep] = np.arange(1, int(keep.sum())+1)
    return mapping[ix], np.r_[probabilities[~keep].sum(), probabilities[keep]]


class RegularizedCart(CalibratedCart):
    def __init__(self, draws=8, passes=7, bins=25, derived=None, min_count=10, damping=.65):
        super().__init__(draws=draws, passes=passes, bins=bins, derived=derived)
        self.min_count = min_count
        self.damping = damping

    def fit(self, X, y):
        self.training_n_ = len(y)
        return super().fit(X, y)

    def transform(self, X):
        # Preserve the parent's ordinary CART path for small batches/no tables.
        if len(X) < 256 or not self.tables_:
            return super().transform(X)
        n, k = len(X), self.draws
        # Bypass only CalibratedCart.transform; call the inherited CART draw.
        pool = super(CalibratedCart, self).transform(pd.concat([X]*k, ignore_index=True))
        target = self.target_bins_.codes(pool).reshape(k,n)
        tables = []
        def add(ix, p):
            ids, probs = pool_table(ix.astype(np.int32), p, self.training_n_, self.min_count)
            if len(probs) > 1:
                tables.append((ids, probs*n))
        for c,b,p in self.tables_:
            add(b.codes(X[c])*self.target_bins_.size+target,p)
        if self.extra_:
            prior = [c for c in self.derived.columns if c != pool.name]
            frame = pd.concat([X[prior]]*k, ignore_index=True)
            frame[pool.name] = pool
            z = self.derived_bins_.codes(self.derived.evaluate(frame)).reshape(k,n)
            for c,b,p in self.extra_:
                add(b.codes(X[c])*self.derived_bins_.size+z,p)
        weights = np.full((k,n),1/k)
        for _ in range(self.passes):
            for ix, expected in tables:
                observed = np.bincount(ix.ravel(), weights.ravel(), minlength=len(expected))
                ratio = np.clip((expected+1)/(observed+1),.05,20)
                weights *= np.power(ratio,self.damping)[ix]
                weights /= weights.sum(axis=0)
        rng = RandomStateManager.create_rng(self.seed_)
        chosen = (np.cumsum(weights[:-1],axis=0)<rng.random(n)).sum(axis=0)
        result = pool.iloc[chosen*n+np.arange(n)]
        result.index = X.index
        return result


def make_model(train,rules,seed,profile):
    if profile == 'fast':
        return build(train,rules,seed)
    if profile == 'original':
        return build(train,rules,seed,**CONFIG)
    threshold,damping,draws,passes,bins = PROFILES[profile]
    cfg = dict(min_count=threshold,damping=damping,draws=draws,passes=passes,bins=bins)
    order = synthesis_plan(rules,train.columns)['column_order']
    methods = {}
    for d in rules.derivations:
        last = max(d.expression.columns,key=order.index)
        methods[last] = RegularizedCart(**cfg,derived=d.expression)
    return constrained_synthesiser(rules,train,random_seed=seed,on_infeasible='raise',
                                   default_syn_method=RegularizedCart(**cfg),special_syn_method=methods)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm',action='store_true',help='50k rows, 5 full seeds and 3 reserved holdout splits')
    p.add_argument('--profile',choices=list(PROFILES),help='Candidate to test (required with --confirm)')
    p.add_argument('--n',type=int,help='Override row count')
    p.add_argument('--guard-batch',type=int,default=512,help='Fresh replacement batch size, same for all profiles')
    args=p.parse_args()
    if args.confirm and (not args.profile or args.profile=='original'):
        p.error('--confirm requires a candidate --profile')
    n=args.n or (50000 if args.confirm else 5000)
    if n<256 or args.guard_batch<256: p.error('Use at least 256 rows and guard-batch >= 256')
    best=json.loads((OUT/'best_config.json').read_text())
    if best['config']!=CONFIG or best['data']!=digest(DATA) or best['rules']!=rule_digest():
        raise ValueError('Reference/configuration differs from the original winning benchmark')
    original=pd.read_csv(DATA); rules=RuleSet.from_file(RULES)
    profiles=['fast','original']+([args.profile] if args.profile and args.profile!='original' else ([] if args.profile else list(PROFILES)[1:]))
    out=Path(__file__).resolve().parents[1]/'output'/('regularization_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True,exist_ok=False)
    (out/'settings.json').write_text(json.dumps({'n':n,'profiles':{k:PROFILES.get(k) for k in profiles},'guard_batch':args.guard_batch,'confirm':args.confirm,'data':digest(DATA),'rules':rule_digest()},indent=2))
    print('Results:',out,flush=True)
    rows=[]
    def validate(f):
        if list(f.columns)!=list(original.columns) or not f.dtypes.equals(original.dtypes): raise ValueError('Schema mismatch')
        if any_violation(f).any() or rules.violations(f).any().any(): raise ValueError('Rule violation')
    def score(ref,syn):
        v=pairwise_quality(ref,syn)['S_pMSE'].astype(float)
        if len(v)!=253 or not np.isfinite(v).all(): raise ValueError('Invalid pairwise score')
        return float(v.mean())
    def job(train,holdout,seed,split):
        frames=[]; info=[]
        for profile in profiles:
            print('Running',profile,'seed',seed,'split',split,flush=True)
            t=time.perf_counter()
            def generate(count,s):
                return csv_roundtrip(make_model(train,rules,s,profile).fit(train).generate(count)[list(original.columns)])
            before=generate(n,seed); base=time.perf_counter()-t
            validate(before); t=time.perf_counter()
            after,replaced=replace_matches(train,before,lambda count,attempt: generate(count,seed+1+attempt),validate,batch_size=args.guard_batch)
            guard=time.perf_counter()-t
            after=csv_roundtrip(after); validate(after)
            if len(after)!=n or exact_mask(train,after).any(): raise RuntimeError('Guard failed')
            frames.append(after); info.append((profile,base,guard,replaced))
            if split is None and seed==2834727: after.to_csv(out/f'{profile}.csv',index=False)
        refs=[train] if holdout is None else [train,holdout]
        ds=gower_distances(frames,refs,min(n,20000 if args.confirm else 2000))
        for f,(profile,base,guard,replaced),d in zip(frames,info,ds):
            r=dict(profile=profile,stage='full' if split is None else 'holdout',seed=seed,split=split,rows=len(f),invalid_rows=int(any_violation(f).sum()),exact_matches_train=int(exact_mask(train,f).sum()),replaced_rows=replaced,generation_seconds=base,guard_seconds=guard,seconds=base+guard,spmse_train_mean=score(train,f),**distance_stats(d[0],'train'))
            if holdout is not None:
                r.update(spmse_holdout_mean=score(holdout,f),exact_matches_holdout=int(exact_mask(holdout,f).sum()),closer_to_train_pct=float(100*np.mean((d[0]<d[1]).astype(float)+.5*(d[0]==d[1]))),**distance_stats(d[1],'holdout'))
            rows.append(r); print(profile,'train S_pMSE',round(r['spmse_train_mean'],3),'holdout',r.get('spmse_holdout_mean'),'DCR p05',r['dcr_train_p05'],flush=True)
        table=pd.DataFrame(rows); table.to_csv(out/'all_results.csv',index=False)
        for stage in table.stage.unique():
            part=table[table.stage==stage]; part.to_csv(out/f'{stage}_results.csv',index=False)
            numeric=part.select_dtypes(include='number').columns.difference(['seed','split'])
            part.groupby('profile')[list(numeric)].mean().to_csv(out/f'{stage}_averages.csv')
    for seed in ([2834727,42,123,2026,3407] if args.confirm else [2834727]): job(original,None,seed,None)
    for split in ([99,2024,555] if args.confirm else [1901,7]):
        order=np.random.default_rng(split).permutation(len(original)); half=len(original)//2
        train=original.iloc[order[:half]].reset_index(drop=True); holdout=original.iloc[order[half:]].reset_index(drop=True)
        job(train,holdout,2834727,split)
    print('Finished:',out,flush=True)

if __name__=='__main__': main()
