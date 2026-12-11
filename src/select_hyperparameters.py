"""
Validation-only hyperparameter selection. Reads results_tune_*/all_results_*.json written by
rerun_v7.py (one folder per grid point) and ranks grid points by mean best VALIDATION macro-F1.
Test metrics are never read here. Writes results/selected_hyperparameters.json.
"""
import glob, json, os, re, numpy as np
BASE = (os.environ.get('QFL_ECG_BASE_DIR') or (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else os.getcwd()))
rows = []
for d in sorted(glob.glob(os.path.join(BASE, 'results_tune_*'))):
    tag = os.path.basename(d)[len('results_'):]
    m = re.match(r'tune_lr([\d.]+)_os([\d.]+)', tag)
    vals = [r['best_val_f1'] for p in glob.glob(os.path.join(d, 'all_results_*.json'))
            for r in json.load(open(p)).values()]
    if m and vals: rows.append((float(np.mean(vals)), float(m.group(1)), float(m.group(2)), len(vals)))
rows.sort(reverse=True)
print('mean val macro-F1   fl_lr   os_scale   n_runs')
for v, lr, sc, n in rows: print(f'{v:.4f}            {lr:<7} {sc:<9} {n}')
if rows:
    best = rows[0]
    json.dump({'fl_lr': best[1], 'os_scale': best[2], 'mean_val_f1': best[0], 'n_runs': best[3],
               'selected_on': 'validation only'}, open(os.path.join(BASE, 'results', 'selected_hyperparameters.json'), 'w'), indent=2)
    print('\nselected:', best)
