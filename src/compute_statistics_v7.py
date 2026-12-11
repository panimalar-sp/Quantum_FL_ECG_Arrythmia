"""
Statistics for the revision: any number of seeds, effect sizes, confidence intervals,
majority-class baseline, per-class summary.  No retraining.

Sources (later ones override earlier ones, key = <variant>_cfg<A|B|C>_seed<N>):
  1. results/confusion_matrices/full_results_with_confusion.json   (v6; seeds 42, 44 remain valid)
  2. results_v7*/all_results_*.json                                (seed 43 rerun + new seeds)
v6 seed-43 runs are DROPPED automatically as soon as any v7 seed-43 run exists (that split leaked subject 201/202).
Other seeds are merged key by key.

Usage: python src/compute_statistics_v7.py [--comparator quantum] [--out results/statistics_v7.json]
"""
import json, glob, os, re, argparse
import numpy as np
from scipy import stats

BASE = (os.environ.get('QFL_ECG_BASE_DIR') or (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else os.getcwd()))
ap = argparse.ArgumentParser(); ap.add_argument('--out', default=os.path.join(BASE, 'results', 'statistics_v7.json'))
args = ap.parse_args()

def f1_5(r):  # macro-F1 over all five AAMI classes
    return float(np.mean(r['f1_per_class'])) if 'f1_per_class' in r else r['test_f1_macro']

runs = {}
v6 = os.path.join(BASE, 'results', 'confusion_matrices', 'full_results_with_confusion.json')
for k, r in json.load(open(v6)).items(): runs[k] = r
new = {}
for p in sorted(glob.glob(os.path.join(BASE, 'results_v7*', 'all_results_*.json'))):
    for k, r in json.load(open(p)).items():
        if 'f1_per_class' in r: new[k] = r
LEAKY_V6_SEEDS = {43}   # v6 seed 43 split 201/202 across train and test
if any(int(re.search(r'seed(\d+)', k).group(1)) in LEAKY_V6_SEEDS for k in new):
    runs = {k: r for k, r in runs.items()
            if int(re.search(r'seed(\d+)', k).group(1)) not in LEAKY_V6_SEEDS}
runs.update(new)
fed = {k: r for k, r in runs.items() if '_cent_' not in k}
seeds = sorted({int(re.search(r'seed(\d+)', k).group(1)) for k in fed})
cfgs = ['A', 'B', 'C']
print('seeds used:', seeds, '| federated runs:', len(fed))

def cell(v, c, s):
    r = fed.get(f'{v}_cfg{c}_seed{s}'); return None if r is None else f1_5(r)

out = {'seeds': seeds, 'comparisons': {}, 'majority_baseline': {}}
for comp in sorted({k.split('_cfg')[0] for k in fed} - {'quantum'}):
    d, cfg_ids = [], []
    for c in cfgs:
        for s in seeds:
            q, o = cell('quantum', c, s), cell(comp, c, s)
            if q is not None and o is not None: d.append(q - o); cfg_ids.append(c)
    d = np.array(d); n = len(d)
    if n < 3: continue
    t, p = stats.ttest_rel(d, np.zeros(n)) if False else stats.ttest_1samp(d, 0.0)
    try: w = stats.wilcoxon(d)
    except ValueError: w = None
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, n, replace=True).mean() for _ in range(10000)]
    # seed-clustered bootstrap (resample whole seeds, keeps the 3 configs of a seed together)
    by_seed = {s: np.array([cell('quantum', c, s) - cell(comp, c, s) for c in cfgs
                            if cell('quantum', c, s) is not None and cell(comp, c, s) is not None]) for s in seeds}
    cb = [np.concatenate([by_seed[s] for s in rng.choice(seeds, len(seeds))]).mean() for _ in range(10000)]
    res = {'n_pairs': n, 'mean_diff': d.mean(), 'sd': d.std(ddof=1), 't': t, 'p_t': p,
           'wilcoxon_p': None if w is None else w.pvalue, 'cohens_dz': d.mean() / d.std(ddof=1),
           'ci95_t': [d.mean() - half, d.mean() + half], 'ci95_bootstrap': list(np.percentile(boot, [2.5, 97.5])),
           'ci95_seed_clustered_bootstrap': list(np.percentile(cb, [2.5, 97.5])), 'wins': int((d > 0).sum()),
           'per_config_mean_diff': {c: float(d[np.array(cfg_ids) == c].mean()) for c in cfgs if c in cfg_ids}}
    out['comparisons'][f'quantum_vs_{comp}'] = res
    print(f"\nQuantum - {comp}: n={n} mean={res['mean_diff']:+.4f} SD={res['sd']:.4f} "
          f"dz={res['cohens_dz']:.2f} t={t:.2f} p={p:.3f} wilcoxon_p={res['wilcoxon_p']}")
    print(f"   95% CI t=[{res['ci95_t'][0]:+.4f},{res['ci95_t'][1]:+.4f}]  boot=[{res['ci95_bootstrap'][0]:+.4f},{res['ci95_bootstrap'][1]:+.4f}]  "
          f"seed-clustered boot=[{res['ci95_seed_clustered_bootstrap'][0]:+.4f},{res['ci95_seed_clustered_bootstrap'][1]:+.4f}]  wins={res['wins']}/{n}")

# majority-class (always predict Normal) baseline from the confusion-matrix row sums
for s in seeds:
    k = next((k for k in fed if k.endswith(f'seed{s}')), None)
    cm = np.array(fed[k]['confusion_matrix']); sup = cm.sum(1); tot = sup.sum()
    p_, r_ = sup[0] / tot, 1.0
    f1n = 2 * p_ * r_ / (p_ + r_)
    out['majority_baseline'][s] = {'support': sup.tolist(), 'accuracy': sup[0] / tot, 'macro_f1_5class': f1n / 5}
    print(f"seed {s}: majority baseline acc={sup[0]/tot:.4f} macro-F1={f1n/5:.4f}  support={sup.tolist()}")

# runs that do not clear the baseline
for k, r in sorted(fed.items()):
    s = int(re.search(r'seed(\d+)', k).group(1)); b = out['majority_baseline'][s]['macro_f1_5class']
    if f1_5(r) <= b + 0.01: print(f"  near/below majority baseline: {k} macroF1={f1_5(r):.4f} (baseline {b:.4f})")

json.dump(out, open(args.out, 'w'), indent=2, default=float); print('\nwrote', args.out)
