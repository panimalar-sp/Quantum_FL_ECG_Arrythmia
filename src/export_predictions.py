"""
export_predictions.py  --  regenerate per-beat test predictions from saved checkpoints.

No training is done. For every run in RUN_SETS the best-validation weights stored in the
checkpoint ('best_state') are loaded, the pooled test partition of that seed is rebuilt with
the same code used for the experiments, and the model is evaluated once. For each run the
confusion matrix computed here is compared with the one stored in the results JSON, so any
run whose partition or weights do not reproduce the reported result is flagged.

Outputs (under <QFL_ECG_BASE_DIR>/predictions/):
  test_index_seed<S>.csv            row, client, record, beat_in_record, true_label, true_class
                                    (one per seed; identifies every test beat)
  <group>/<run>.csv.gz              row, pred, pred_class, p_N, p_S, p_V, p_F, p_Q  (one per run)
  predictions_manifest.csv          one line per run: group, run, n_test, confusion-matrix check, sha256

Colab (CPU runtime):

    import os
    os.environ['QFL_ECG_BASE_DIR'] = '/content/drive/MyDrive/quantum_fl_ecg'
    os.environ['QFL_TAG'] = 'predexport'
    os.environ['QFL_SEEDS'] = ''
    os.environ['QFL_CENT_SEEDS'] = ''
    %run /content/drive/MyDrive/quantum_fl_ecg/src/export_predictions.py

Resume-safe: runs whose output file already exists are skipped. To try a few runs first,
set  os.environ['QFL_EXPORT_LIMIT'] = '3'  before running.
"""
import os, sys, re, csv, json, gzip, glob, hashlib
import numpy as np
import torch

_b = os.environ['QFL_ECG_BASE_DIR']
for _p in (os.path.join(_b, 'src'), _b, os.getcwd(), os.path.join(os.getcwd(), 'src')):
    if os.path.exists(os.path.join(_p, 'rerun_v7.py')):
        sys.path.insert(0, _p); break
import rerun_v7 as r

BASE = _b
OUT = os.path.join(BASE, 'predictions')
os.makedirs(OUT, exist_ok=True)
CLS = ['N', 'S', 'V', 'F', 'Q']
LIMIT = int(os.environ.get('QFL_EXPORT_LIMIT', '0'))

# (group name, checkpoint/results tag, optional filter on (is_cent, variant, seed))
MAIN3 = ('quantum', 'classical42', 'classical12')
RUN_SETS = [
    # main federated comparison: seeds 42 and 44 come from the v6 folder, 43 and 45-47 from v7
    ('fed_main_v6', 'v6', lambda cent, v, s: (not cent) and s in (42, 44) and v in MAIN3),
    ('fed_main_v7', 'v7', lambda cent, v, s: (not cent) and v in MAIN3),
    # federated seeds 48-51 (notebook 2)
    ('fed_v7_fed2', 'v7_fed2', lambda cent, v, s: (not cent) and v in MAIN3),
    # centralized comparison, seeds 42-47 and 48-51
    ('cent_v7_cent', 'v7_cent', lambda cent, v, s: cent),
    ('cent_v7_cent2', 'v7_cent2', lambda cent, v, s: cent),
    # architecture controls
    ('arch_v7_arch', 'v7_arch', lambda cent, v, s: True),
    ('ctrl_direct', 'v7_ctrl_direct', lambda cent, v, s: True),
    ('ctrl_frozen', 'v7_ctrl_frozen', lambda cent, v, s: True),
]
PAT = re.compile(r'^(?P<variant>[a-z0-9_]+?)(?P<cent>_cent)?_cfg(?P<cfg>[ABC])_seed(?P<seed>\d+)_ckpt\.pt$')

_data_cache = {}
def seed_data(seed):
    """Pooled test set of a seed plus a per-beat index (client, record, beat within record)."""
    if seed in _data_cache: return _data_cache[seed]
    _, _, (test_X, test_y), manifest = r.build_corrected_dataset(seed)
    idx = []
    for m in manifest:
        for rec in m['test_records']:
            n = len(r.patient_data[rec][1])
            idx += [(m['client'], rec, j) for j in range(n)]
    assert len(idx) == len(test_y), 'index length differs from test set'
    chk = np.concatenate([r.patient_data[rec][1] for m in manifest for rec in m['test_records']])
    assert (chk == test_y).all(), 'record order does not reproduce the test labels'
    path = os.path.join(OUT, f'test_index_seed{seed}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['row', 'client', 'record', 'beat_in_record', 'true_label', 'true_class'])
        for i, ((c, rec, j), y) in enumerate(zip(idx, test_y)):
            w.writerow([i, c, rec, j, int(y), CLS[int(y)]])
    _data_cache[seed] = (test_X, test_y)
    return _data_cache[seed]

def predict(variant, state, X, y):
    model = r.make_model(variant)
    model.load_state_dict(state)
    model.eval()
    loader = torch.utils.data.DataLoader(r.ECGDataset(X, y), batch_size=256)
    P = []
    with torch.no_grad():
        for xb, _ in loader:
            P.append(torch.softmax(model(xb), 1).numpy())
    return np.concatenate(P)

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()

manifest_rows, done, n_bad = [], 0, 0
for group, tag, keep in RUN_SETS:
    ckdir = os.path.join(BASE, f'checkpoints_{tag}')
    rj = os.path.join(BASE, f'results_{tag}', f'all_results_{tag}.json')
    stored = json.load(open(rj)) if os.path.exists(rj) else {}
    os.makedirs(os.path.join(OUT, group), exist_ok=True)
    for path in sorted(glob.glob(os.path.join(ckdir, '*_ckpt.pt'))):
        m = PAT.match(os.path.basename(path))
        if not m: continue
        v, cent, cfg, seed = m['variant'], bool(m['cent']), m['cfg'], int(m['seed'])
        if not keep(cent, v, seed): continue
        run = f"{v}{'_cent' if cent else ''}_cfg{cfg}_seed{seed}"
        outp = os.path.join(OUT, group, run + '.csv.gz')
        if os.path.exists(outp): continue
        if LIMIT and done >= LIMIT: break
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if ck.get('best_state') is None:
            manifest_rows.append([group, run, 0, 'no best_state in checkpoint', '']); continue
        X, y = seed_data(seed)
        P = predict(v, ck['best_state'], X, y)
        pred = P.argmax(1)
        cm = np.zeros((5, 5), dtype=int)
        for t, p_ in zip(y, pred): cm[int(t), int(p_)] += 1
        ref = stored.get(run)
        refcm = None
        if ref is not None:
            for k_ in ('confusion_matrix', 'cm', 'conf_matrix', 'confusion'):
                if k_ in ref: refcm = ref[k_]; break
        if ref is None: status = 'no stored result to compare'
        elif refcm is None:
            # older result files hold only accuracy and macro-F1: compare those instead
            from sklearn.metrics import f1_score
            acc_ = float((pred == y).mean())
            f5 = float(f1_score(y, pred, labels=[0, 1, 2, 3, 4], average='macro', zero_division=0))
            fp = float(f1_score(y, pred, average='macro', zero_division=0))
            ra, rf = ref.get('test_accuracy'), ref.get('test_f1_macro')
            if ra is None: status = 'stored result has no confusion matrix or accuracy; keys: ' + ' '.join(ref.keys())
            elif abs(acc_ - ra) < 1e-4 and rf is not None and min(abs(f5 - rf), abs(fp - rf)) < 1e-3:
                status = 'matches stored accuracy and macro-F1 (no stored confusion matrix)'
            else:
                status = f'MISMATCH acc {acc_:.4f} vs {ra}, macroF1 {f5:.4f}/{fp:.4f} vs {rf}'; n_bad += 1
        elif np.array(refcm).tolist() == cm.tolist(): status = 'matches stored confusion matrix'
        else: status = 'MISMATCH with stored confusion matrix'; n_bad += 1
        with gzip.open(outp, 'wt', newline='') as f:
            w = csv.writer(f); w.writerow(['row', 'pred', 'pred_class'] + [f'p_{c}' for c in CLS])
            for i in range(len(pred)):
                w.writerow([i, int(pred[i]), CLS[int(pred[i])]] + [f'{x:.4f}' for x in P[i]])
        manifest_rows.append([group, run, len(y), status, sha256(outp)])
        done += 1
        print(f'{group:14s} {run:42s} n={len(y):6d}  {status}', flush=True)

mp = os.path.join(OUT, 'predictions_manifest.csv')
old = list(csv.reader(open(mp))) if os.path.exists(mp) else [['group', 'run', 'n_test', 'check', 'sha256']]
with open(mp, 'w', newline='') as f:
    w = csv.writer(f); w.writerows(old + manifest_rows)
print(f'\nexported {done} runs; {n_bad} with a confusion-matrix mismatch. Manifest: {mp}')
