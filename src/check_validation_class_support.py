"""
Checks whether the pooled validation set, for each seed, contains at least
one true example of every AAMI class (N, S, V, F, Q). This resolves the
checkpoint-selection concern raised about the seed-44 test-set finding:
if validation always has full 5-class support, the sklearn macro-F1 bug
found in test-set reporting never had a chance to affect which checkpoint
was selected as "best" during training, since that selection used the
validation set, not the test set.

No models are loaded and no evaluation is performed; this only reconstructs
the deterministic train/val/test split (identical logic to the training
script) and counts labels in the validation portion.

Upload to your quantum_fl_ecg Drive folder and run with:
    exec(open('/content/drive/MyDrive/quantum_fl_ecg/check_validation_class_support.py').read())
"""

import os, pickle, random
import numpy as np

BASE_DIR = '/content/drive/MyDrive/quantum_fl_ecg'
DATA_DIR = os.path.join(BASE_DIR, 'data')

with open(os.path.join(DATA_DIR, 'processed_beats.pkl'), 'rb') as f:
    patient_data = pickle.load(f)

NUM_CLIENTS = 5
CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']
SUBJECT_GROUPS = [('201', '202')]

def build_subject_units(patient_data):
    grouped = set()
    for pair in SUBJECT_GROUPS:
        grouped.update(pair)
    units = {}
    for pair in SUBJECT_GROUPS:
        present = [r for r in pair if r in patient_data]
        if present:
            units['SUBJECT_' + '_'.join(present)] = present
    for rec in patient_data:
        if rec not in grouped:
            units[rec] = [rec]
    return units

SUBJECT_UNITS = build_subject_units(patient_data)

def partition_clients_subject_disjoint(subject_units, seed, num_clients=NUM_CLIENTS):
    rng = random.Random(seed)
    unit_ids = list(subject_units.keys())
    rng.shuffle(unit_ids)
    groups = np.array_split(unit_ids, num_clients)
    clients_records = []
    for group in groups:
        records = []
        for uid in group:
            records.extend(subject_units[uid])
        clients_records.append(records)
    return clients_records

def split_client_by_recording(records, patient_data, seed, val_frac=0.11, test_frac=0.22):
    rng = random.Random(seed + 1000)
    recs = list(records)
    rng.shuffle(recs)
    n = len(recs)
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    if n_test + n_val >= n:
        n_test = max(1, n // 3)
        n_val = max(1, n // 6)
    test_recs = recs[:n_test]
    val_recs = recs[n_test:n_test + n_val]
    train_recs = recs[n_test + n_val:]

    def gather(rec_list):
        y_list = []
        for r in rec_list:
            _, y = patient_data[r]
            y_list.append(y)
        if not y_list:
            return np.empty((0,), dtype=np.int64)
        return np.concatenate(y_list)

    return gather(train_recs), gather(val_recs), gather(test_recs)

print(f"{'Seed':<8}{'Split':<12}{'N':<8}{'S':<8}{'V':<8}{'F':<8}{'Q':<8}{'Any class missing?'}")
for seed in [42, 43, 44]:
    client_records = partition_clients_subject_disjoint(SUBJECT_UNITS, seed)
    pooled_train, pooled_val, pooled_test = [], [], []
    for records in client_records:
        tr_y, va_y, te_y = split_client_by_recording(records, patient_data, seed)
        pooled_train.append(tr_y); pooled_val.append(va_y); pooled_test.append(te_y)

    for split_name, pooled in [('train', pooled_train), ('val', pooled_val), ('test', pooled_test)]:
        all_y = np.concatenate(pooled)
        counts = np.bincount(all_y, minlength=5)
        missing = [CLASS_NAMES[i] for i in range(5) if counts[i] == 0]
        missing_str = ', '.join(missing) if missing else 'None'
        print(f"{seed:<8}{split_name:<12}{counts[0]:<8}{counts[1]:<8}{counts[2]:<8}{counts[3]:<8}{counts[4]:<8}{missing_str}")
    print()
