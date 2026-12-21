"""Post-hoc sensitivity check: test metrics with and without the beats of record 217.

Uses only the exported per-beat predictions (no training). Run from the repository root:
    python src/sensitivity_exclude_record217.py
It needs predictions/test_index_seed<N>.csv and predictions/<group>/<run>.csv.gz.
Writes results/sensitivity_exclude_record217.csv and prints a summary.

Only the TEST set is changed. Record 217 may still be in the training split of a run,
so this does not remove its influence on training.
"""
import csv, gzip, glob, os, re, statistics as st
from collections import defaultdict

CLS = ['N', 'S', 'V', 'F', 'Q']
EXCLUDE = '217'

def macro_f1(y, p):
    f = []
    for c in range(5):
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(f) / 5

index = {}
for path in glob.glob('predictions/test_index_seed*.csv'):
    seed = int(re.search(r'seed(\d+)', path).group(1))
    with open(path) as f:
        r = list(csv.DictReader(f))
    index[seed] = ([int(x['true_label']) for x in r], [x['record'] for x in r])

rows = []
for path in sorted(glob.glob('predictions/*/*.csv.gz')):
    run = os.path.basename(path)[:-7]
    m = re.search(r'seed(\d+)', run)
    if not m or int(m.group(1)) not in index:
        continue
    seed = int(m.group(1))
    y, rec = index[seed]
    with gzip.open(path, 'rt') as f:
        p = [int(x['pred']) for x in csv.DictReader(f)]
    if len(p) != len(y):
        continue
    has = any(r == EXCLUDE for r in rec)
    keep = [i for i, r in enumerate(rec) if r != EXCLUDE]
    f_all = macro_f1(y, p)
    f_ex = macro_f1([y[i] for i in keep], [p[i] for i in keep]) if has else f_all
    rows.append(dict(run=run, seed=seed, has217=int(has), macro_f1_all=round(f_all, 4),
                     macro_f1_excl217=round(f_ex, 4), n_removed=len(y) - len(keep)))

os.makedirs('results', exist_ok=True)
with open('results/sensitivity_exclude_record217.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

print(f'{len(rows)} runs; seeds whose test split contains record {EXCLUDE}:',
      sorted({r["seed"] for r in rows if r["has217"]}))
# federated main comparison: Quantum minus each classical, by configuration, mean over seeds
fed = {}
for r in rows:
    m = re.match(r'(quantum|classical42|classical12)_cfg([ABC])_seed(\d+)$', r['run'])
    if m: fed[(m.group(1), m.group(2), r['seed'])] = r
for key, lab in (('macro_f1_all', 'all test beats'), ('macro_f1_excl217', 'record 217 removed from test')):
    print(f'\nQuantum minus classical, mean over seeds ({lab})')
    for cl in ('classical42', 'classical12'):
        d = [fed[('quantum', c, s)][key] - fed[(cl, c, s)][key]
             for (v, c, s) in fed if v == 'quantum' and (cl, c, s) in fed]
        if d: print(f'  vs {cl}: mean {st.mean(d):+.4f} over {len(d)} pairs')
