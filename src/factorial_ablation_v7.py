"""
v7 NOTE: split is subject-safe (201/202 never separated); seed 42/44 splits are unchanged from
the original; seed 43 differs. Select seeds with QFL_SEEDS=42,43,44. Results are merged into
factorial_results.json so a resumed session does not lose earlier cells.
FACTORIAL ABLATION: isolates class weighting and oversampling as independent
factors, holding local epochs fixed at 3 throughout (removing the confound
present in the original A/B/C comparison, where Configuration A also used
2 local epochs instead of 3).

2x2 design:
    A1: no weighting,  no oversampling,  3 local epochs
    A2: weighting,     no oversampling,  3 local epochs
    B1: weighting,     oversampling,     3 local epochs
    B2: no weighting,  oversampling,     3 local epochs

This isolates:
    - effect of weighting alone:      A1 vs A2   (no oversampling)
                                       B2 vs B1   (with oversampling)
    - effect of oversampling alone:   A1 vs B2   (no weighting)
                                       A2 vs B1   (with weighting)
    - the weighting x oversampling interaction, if any

Reuses the same corrected pipeline as the main study: subject-disjoint client
assignment (records 201/202 merged), recording-level train/val/test splitting,
and validation-based checkpoint selection for every run. Evaluated across the
same three seeds (42, 43, 44) and the same three federated variants (quantum,
classical42, classical12) used throughout the rest of this paper, giving
4 x 3 x 3 = 36 additional federated runs.

Upload to your quantum_fl_ecg Drive folder and run with:
    exec(open('/content/drive/MyDrive/quantum_fl_ecg/factorial_ablation.py').read())

Fully resume-safe. Edit CONFIG_NAMES / SEEDS / FEDERATED_VARIANTS near the
bottom to control scope for a given session.
"""

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pennylane', 'wfdb'])

import os, pickle, random, time, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pennylane as qml
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, confusion_matrix

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # not running in Colab; BASE_DIR below is used as-is

import os as _os
BASE_DIR = (_os.environ.get('QFL_ECG_BASE_DIR') or (_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if '__file__' in globals() else _os.getcwd()))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints_factorial')
RESULTS_DIR = os.path.join(BASE_DIR, 'results_factorial')
for d in [CHECKPOINT_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

with open(os.path.join(DATA_DIR, 'processed_beats.pkl'), 'rb') as f:
    patient_data = pickle.load(f)
print(f"Loaded {len(patient_data)} cached recordings")

N_QUBITS = 6
N_QLAYERS = 2
NUM_CLIENTS = 5

# ---------------------------------------------------------------------------
# Identical corrected-pipeline logic used throughout the rest of this study:
# subject merging + recording-level partitioning and splitting.
# ---------------------------------------------------------------------------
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

def keep_subject_pairs_together(recs, n_test_val=None, val_frac=0.11, test_frac=0.22):
    """Order-preserving repair. Compute the same test/val/train boundaries v6 would use;
    if a subject pair straddles two of them, move the later member into the partition of
    the first member (a swap with a record of that partition is NOT needed: we simply
    relocate it and keep every other record where it was). When no pair is split this is
    a no-op, so v6 splits are reproduced exactly."""
    n = len(recs)
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    if n_test + n_val >= n:
        n_test = max(1, n // 3)
        n_val = max(1, n // 6)
    def part(i):
        return 0 if i < n_test else (1 if i < n_test + n_val else 2)
    recs = list(recs)
    for a, b in SUBJECT_GROUPS:
        if a in recs and b in recs:
            ia, ib = recs.index(a), recs.index(b)
            if part(ia) != part(ib):
                # swap b with another record of a's partition; if a is alone there, swap a with
                # another record of b's partition instead. Partition sizes are unchanged.
                cands = [i for i in range(n) if part(i) == part(ia) and i != ia]
                if cands:
                    j = cands[0]; recs[ib], recs[j] = recs[j], recs[ib]
                else:
                    cands = [i for i in range(n) if part(i) == part(ib) and i != ib]
                    j = cands[0]; recs[ia], recs[j] = recs[j], recs[ia]
                assert part(recs.index(a)) == part(recs.index(b))
    return recs

def split_client_by_recording(records, patient_data, seed, val_frac=0.11, test_frac=0.22):
    rng = random.Random(seed + 1000)
    recs = list(records)
    rng.shuffle(recs)
    recs = keep_subject_pairs_together(recs, val_frac=val_frac, test_frac=test_frac)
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
        X_list, y_list = [], []
        for r in rec_list:
            X, y = patient_data[r]
            X_list.append(X); y_list.append(y)
        if not X_list:
            return np.empty((0, 300), dtype=np.float32), np.empty((0,), dtype=np.int64)
        return np.concatenate(X_list), np.concatenate(y_list)

    train_X, train_y = gather(train_recs)
    val_X, val_y = gather(val_recs)
    test_X, test_y = gather(test_recs)
    return (train_X, train_y), (val_X, val_y), (test_X, test_y)

def build_corrected_dataset(seed):
    client_records = partition_clients_subject_disjoint(SUBJECT_UNITS, seed)
    train_clients, val_parts, test_parts = [], [], []
    for records in client_records:
        (trX, trY), (vaX, vaY), (teX, teY) = split_client_by_recording(records, patient_data, seed)
        train_clients.append((trX, trY))
        val_parts.append((vaX, vaY))
        test_parts.append((teX, teY))
    val_X = np.concatenate([v[0] for v in val_parts])
    val_y = np.concatenate([v[1] for v in val_parts])
    test_X = np.concatenate([t[0] for t in test_parts])
    test_y = np.concatenate([t[1] for t in test_parts])
    return train_clients, (val_X, val_y), (test_X, test_y)

# ---------------------------------------------------------------------------
# Oversampling, model factory, dataset, evaluate, checkpoint utils
# (identical to the main study's corrected pipeline)
# ---------------------------------------------------------------------------
OVERSAMPLE_MULT = {1: 4, 3: 3, 4: 6}  # S, F, Q

def oversample_client(X, y, multipliers, seed):
    if len(y) == 0:
        return X, y
    rng = np.random.RandomState(seed)
    X_parts, y_parts = [X], [y]
    for cls, factor in multipliers.items():
        idx = np.where(y == cls)[0]
        if len(idx) == 0:
            continue
        n_extra = len(idx) * (factor - 1)
        if n_extra <= 0:
            continue
        dup_idx = rng.choice(idx, size=n_extra, replace=True)
        X_parts.append(X[dup_idx]); y_parts.append(y[dup_idx])
    X_new = np.concatenate(X_parts); y_new = np.concatenate(y_parts)
    perm = rng.permutation(len(y_new))
    return X_new[perm], y_new[perm]

class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

weight_shapes = {"weights": (N_QLAYERS, N_QUBITS)}

class DiagonalAffine12(nn.Module):
    def __init__(self, n=N_QUBITS):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(n))
        self.bias = nn.Parameter(torch.zeros(n))
    def forward(self, x):
        return torch.tanh(x * self.scale + self.bias)

def make_model(variant):
    class HybridECGNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                nn.AdaptiveAvgPool1d(1)
            )
            self.reduce = nn.Linear(32, N_QUBITS)
            if variant == 'quantum':
                self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
            elif variant == 'classical42':
                self.qlayer = nn.Sequential(nn.Linear(N_QUBITS, N_QUBITS), nn.Tanh())
            elif variant == 'classical12':
                self.qlayer = DiagonalAffine12(N_QUBITS)
            else:
                raise ValueError(variant)
            self.classifier = nn.Linear(N_QUBITS, 5)

        def forward(self, x):
            x = self.conv(x).squeeze(-1)
            x = torch.tanh(self.reduce(x)) * np.pi
            x = self.qlayer(x)
            return self.classifier(x)
    return HybridECGNet()

def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb)
            preds.extend(out.argmax(1).tolist())
            targets.extend(yb.tolist())
    if not targets:
        return float('nan'), float('nan')
    return accuracy_score(targets, preds), f1_score(targets, preds, average='macro', zero_division=0)

def evaluate_full(model, loader, labels=(0, 1, 2, 3, 4)):
    """Test-set evaluation with macro-F1 averaged over ALL five AAMI classes
    (a class with zero support contributes F1 = 0), matching the manuscript and
    rerun_v7.py. Also returns per-class F1 and the confusion matrix."""
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.extend(model(xb).argmax(1).tolist())
            targets.extend(yb.tolist())
    labels = list(labels)
    p, r, f, sup = precision_recall_fscore_support(targets, preds, labels=labels, zero_division=0)
    return {'test_accuracy': float(accuracy_score(targets, preds)),
            'test_f1_macro': float(np.mean(f)),
            'f1_per_class': [float(x) for x in f],
            'support': [int(x) for x in sup],
            'confusion_matrix': confusion_matrix(targets, preds, labels=labels).tolist()}

def save_checkpoint(state, name):
    torch.save(state, os.path.join(CHECKPOINT_DIR, name))
    print(f"  [checkpoint saved -> {name}]")

def load_checkpoint(name):
    path = os.path.join(CHECKPOINT_DIR, name)
    if os.path.exists(path):
        print(f"  [resuming from checkpoint -> {name}]")
        return torch.load(path, map_location='cpu')
    return None

def compute_class_weights(train_clients, weighted):
    if not weighted:
        return None
    all_y = np.concatenate([y for X, y in train_clients])
    counts = np.clip(np.bincount(all_y, minlength=5).astype(np.float32), 1, None)
    sqrt_inv = np.sqrt(1.0 / counts)
    return torch.tensor(sqrt_inv / sqrt_inv.sum() * 5, dtype=torch.float32)

# ---------------------------------------------------------------------------
# THE FACTORIAL DESIGN: local_epochs fixed at 3 for all four cells, isolating
# weighting and oversampling as the only two varying factors.
# ---------------------------------------------------------------------------
FACTORIAL_CONFIGS = {
    'A1': {'weighted': False, 'oversample': False, 'local_epochs': 3, 'fl_lr': 0.005},
    'A2': {'weighted': True,  'oversample': False, 'local_epochs': 3, 'fl_lr': 0.005},
    'B1': {'weighted': True,  'oversample': True,  'local_epochs': 3, 'fl_lr': 0.005},
    'B2': {'weighted': False, 'oversample': True,  'local_epochs': 3, 'fl_lr': 0.005},
}

def train_federated(variant, config_name, seed, train_clients, val_X, val_y, test_X, test_y,
                     num_rounds=20):
    cfg = FACTORIAL_CONFIGS[config_name]
    run_name = f"{variant}_fac{config_name}_seed{seed}"
    ckpt_name = f"{run_name}_ckpt.pt"
    ckpt = load_checkpoint(ckpt_name)

    global_model = make_model(variant)
    start_round, history, best_val_f1, best_state = 0, [], -1.0, None
    if ckpt is not None:
        global_model.load_state_dict(ckpt['model_state'])
        start_round = ckpt['round'] + 1
        history = ckpt['history']
        best_val_f1 = ckpt['best_val_f1']
        best_state = ckpt['best_state']

    class_weights = compute_class_weights(train_clients, cfg['weighted'])
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    val_loader = DataLoader(ECGDataset(val_X, val_y), batch_size=256)
    test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)

    if start_round < num_rounds:
        for rnd in range(start_round, num_rounds):
            t0 = time.time()
            client_states, client_sizes = [], []
            for X, y in train_clients:
                if cfg['oversample']:
                    X, y = oversample_client(X, y, OVERSAMPLE_MULT, seed)
                if len(y) == 0:
                    continue
                local_model = make_model(variant)
                local_model.load_state_dict(global_model.state_dict())
                optimizer = optim.Adam(local_model.parameters(), lr=cfg['fl_lr'])
                loader = DataLoader(ECGDataset(X, y), batch_size=64, shuffle=True)
                local_model.train()
                for _ in range(cfg['local_epochs']):
                    for xb, yb in loader:
                        optimizer.zero_grad()
                        loss = criterion(local_model(xb), yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=1.0)
                        optimizer.step()
                client_states.append(local_model.state_dict())
                client_sizes.append(len(y))

            total = sum(client_sizes)
            new_state = {}
            for key in client_states[0]:
                new_state[key] = sum(client_states[i][key].float() * (client_sizes[i]/total)
                                      for i in range(len(client_states)))
            global_model.load_state_dict(new_state)

            val_acc, val_f1 = evaluate(global_model, val_loader)
            elapsed = time.time() - t0
            history.append({'round': rnd, 'val_accuracy': val_acc, 'val_f1_macro': val_f1})
            print(f"[{run_name}] Round {rnd+1}/{num_rounds} - Val Acc: {val_acc:.4f}  Val F1: {val_f1:.4f}  ({elapsed:.1f}s)")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in global_model.state_dict().items()}
                print(f"  [new best val F1: {best_val_f1:.4f}]")

            save_checkpoint({'round': rnd, 'model_state': global_model.state_dict(),
                              'best_state': best_state, 'best_val_f1': best_val_f1,
                              'history': history}, ckpt_name)

    if best_state is not None:
        global_model.load_state_dict(best_state)
    full = evaluate_full(global_model, test_loader)
    print(f"[{run_name}] FINAL (val F1={best_val_f1:.4f}) -> Test Acc: {full['test_accuracy']:.4f}  Test F1(5): {full['test_f1_macro']:.4f}")
    full['best_val_f1'] = best_val_f1
    return full

# ---------------------------------------------------------------------------
# RUN PLAN: 4 factorial cells x 3 seeds x 3 variants = 36 federated runs.
# Edit these lists to control scope for a given session.
# ---------------------------------------------------------------------------
SEEDS = [int(x) for x in os.environ.get('QFL_SEEDS', '42,43,44').split(',')]
CONFIG_NAMES = ['A1', 'A2', 'B1', 'B2']
FEDERATED_VARIANTS = ['quantum', 'classical42', 'classical12']

results = {}

for seed in SEEDS:
    print(f"\n{'='*70}\nBuilding corrected dataset for seed {seed}\n{'='*70}")
    train_clients, (val_X, val_y), (test_X, test_y) = build_corrected_dataset(seed)
    print(f"val={len(val_y)} beats, test={len(test_y)} beats")

    for config_name in CONFIG_NAMES:
        for variant in FEDERATED_VARIANTS:
            key = f"{variant}_fac{config_name}_seed{seed}"
            print(f"\n--- {key} ---")
            results[key] = train_federated(variant, config_name, seed, train_clients,
                                            val_X, val_y, test_X, test_y)

_fp = os.path.join(RESULTS_DIR, 'factorial_results.json')
_prev = json.load(open(_fp)) if os.path.exists(_fp) else {}
_prev.update(results); results = _prev
with open(_fp, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\n{'='*70}\nFACTORIAL ABLATION COMPLETE\n{'='*70}")
for k, v in results.items():
    print(f"{k:35s} Acc={v['test_accuracy']:.4f}  F1={v['test_f1_macro']:.4f}")

# ---------------------------------------------------------------------------
# Quick main-effects summary (averaged over seeds and variants), printed at
# the end so you can eyeball the weighting and oversampling effects directly.
# ---------------------------------------------------------------------------
print(f"\n{'='*70}\nMAIN EFFECTS (mean test F1, averaged over all seeds and variants)\n{'='*70}")
for config_name in CONFIG_NAMES:
    f1s = [results[k]['test_f1_macro'] for k in results if f"_fac{config_name}_" in k]
    if f1s:
        print(f"{config_name}: mean F1 = {np.mean(f1s):.4f}  (n={len(f1s)})")

weighting_off = [results[k]['test_f1_macro'] for k in results if '_facA1_' in k or '_facB2_' in k]
weighting_on  = [results[k]['test_f1_macro'] for k in results if '_facA2_' in k or '_facB1_' in k]
oversample_off = [results[k]['test_f1_macro'] for k in results if '_facA1_' in k or '_facA2_' in k]
oversample_on  = [results[k]['test_f1_macro'] for k in results if '_facB1_' in k or '_facB2_' in k]
print(f"\nWeighting OFF (A1+B2): mean F1 = {np.mean(weighting_off):.4f}")
print(f"Weighting ON  (A2+B1): mean F1 = {np.mean(weighting_on):.4f}")
print(f"Oversampling OFF (A1+A2): mean F1 = {np.mean(oversample_off):.4f}")
print(f"Oversampling ON  (B1+B2): mean F1 = {np.mean(oversample_on):.4f}")
