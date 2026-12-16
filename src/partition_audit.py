"""
partition_audit.py  --  per-seed, per-client, per-split AAMI class counts and lead audit.

Run from the repository root in the same Colab session/runtime you use for the
experiments (needs the MIT-BIH files in data/ and `wfdb`, pennylane, torch installed):

    import os
    os.environ['QFL_ECG_BASE_DIR'] = '/content/drive/MyDrive/<your project folder>'
    os.environ['QFL_TAG'] = 'audit'
    os.environ['QFL_SEEDS'] = ''          # empty -> importing rerun_v7 trains nothing
    os.environ['QFL_CENT_SEEDS'] = ''
    %run src/partition_audit.py

Writes results/partition_class_counts.csv and results/lead_audit.csv
(under QFL_ECG_BASE_DIR) and prints a short summary.
"""
import os, sys, csv
import numpy as np
import wfdb

_b = os.environ['QFL_ECG_BASE_DIR']
for _p in (os.path.join(_b, 'src'), _b, os.getcwd(), os.path.join(os.getcwd(), 'src')):
    if os.path.exists(os.path.join(_p, 'rerun_v7.py')): sys.path.insert(0, _p); break
import rerun_v7 as r

CLASSES = ['N', 'S', 'V', 'F', 'Q']
OUT = os.path.join(os.environ['QFL_ECG_BASE_DIR'], 'results')
os.makedirs(OUT, exist_ok=True)

def counts(rec_list):
    c = np.zeros(5, dtype=int)
    for rec in rec_list:
        y = r.patient_data[rec][1]
        c += np.bincount(y, minlength=5)[:5]
    return c

rows = []
SEEDS = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]   # 42-47 federated + centralized, 48-51 centralized only
WHERE = {}                                          # (seed, record) -> split
for seed in SEEDS:
    units = r.partition_clients_subject_disjoint(r.SUBJECT_UNITS, seed)
    for ci, recs in enumerate(units):
        _, _, _, man = r.split_client_by_recording(recs, r.patient_data, seed)
        for split in ('train', 'val', 'test'):
            rl = man[f'{split}_records']
            c = counts(rl)
            rows.append([seed, ci, split, len(rl), ' '.join(rl)] + c.tolist() + [int(c.sum())])
            for rec in rl:
                assert (seed, rec) not in WHERE, f'record {rec} appears in more than one partition at seed {seed}'
                WHERE[(seed, rec)] = (ci, split)
    # subject-level checks: records 201 and 202 (same subject) must share client and split
    if ('201' in r.patient_data) and ('202' in r.patient_data):
        assert WHERE[(seed, '201')] == WHERE[(seed, '202')], f'201/202 separated at seed {seed}'
with open(os.path.join(OUT, 'partition_class_counts.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['seed', 'client', 'split', 'n_records', 'records'] + CLASSES + ['total'])
    w.writerows(rows)

print('subject-disjointness assertions passed for seeds', SEEDS)
for rec in ('114', '217'):
    print('record', rec, 'split by seed:', {sd: WHERE[(sd, rec)][1] for sd in SEEDS if (sd, rec) in WHERE})

# Lead audit: which signal is channel 0 in every one of the 48 database records?
all48 = sorted(set(r.RECORDS_ALL) if hasattr(r, 'RECORDS_ALL') else
               [str(x) for x in list(range(100, 125)) if x not in (110, 120)] +
               [str(x) for x in (200, 201, 202, 203, 205, 207, 208, 209, 210, 212, 213, 214, 215,
                                 217, 219, 220, 221, 222, 223, 228, 230, 231, 232, 233, 234)])
used = set(r.patient_data.keys())
lead_rows = []
for rec in all48:
    try:
        try:
            h = wfdb.rdheader(os.path.join(r.DATA_DIR, rec))
        except Exception:
            h = wfdb.rdheader(rec, pn_dir='mitdb')   # falls back to PhysioNet (needs internet)
        lead_rows.append([rec, rec in used, h.sig_name[0], ' '.join(h.sig_name)])
    except Exception as e:
        lead_rows.append([rec, rec in used, 'NA', f'header unavailable: {e}'])
with open(os.path.join(OUT, 'lead_audit.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['record', 'used', 'channel0', 'all_channels']); w.writerows(lead_rows)

print('records in database list:', len(all48), '| used:', len(used))
print('excluded:', [x[0] for x in lead_rows if not x[1]])
print('used records whose channel 0 is not MLII:', [(x[0], x[2]) for x in lead_rows if x[1] and x[2] != 'MLII'])
print('excluded records channel 0:', [(x[0], x[2], x[3]) for x in lead_rows if not x[1]])
