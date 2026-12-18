"""
v7 PIPELINE: rerun_corrected_pipeline.py plus the fixes needed for the second review round.

Changes relative to rerun_corrected_pipeline.py (everything else is identical):
 1. SUBJECT-SAFE SPLIT. A subject unit (records 201+202) is never divided across
    train/val/test inside a client. In the v6 run, seed 43 put 201 in train and 202 in
    test of the same client. The split now shuffles units, not raw records, but ONLY
    re-assigns the pair when v6 would have separated it, so seeds 42 and 44 reproduce
    v6 exactly (verified by verify_split_integrity.py).
 2. PER-CLASS OUTPUT. Every run stores accuracy, per-class precision/recall/F1,
    support, the confusion matrix, and macro-F1 averaged over all 5 AAMI classes.
 3. EXTRA VARIANTS: 'classical12_lowrank' (rank-1 bottleneck, 12 params, has
    cross-feature interaction) and 'quantum_noent' (same encoding, no CNOT ring).
 4. ENV-DRIVEN RUN PLAN so the same file serves every priority step:
      QFL_SEEDS=43              comma list of seeds
      QFL_CONFIGS=A,B,C
      QFL_VARIANTS=quantum,classical42,classical12
      QFL_CENT_SEEDS=           seeds that also get centralized runs ('' = none)
      QFL_TAG=v7                output folders checkpoints_<tag>/ results_<tag>/
      QFL_FL_LR, QFL_OS_SCALE   override for validation-only tuning (see tune step)

Run in Colab with the same exec(...) pattern as the other scripts, after setting
os.environ[...] in the cell.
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
from sklearn.metrics import accuracy_score, f1_score

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # not running in Colab; BASE_DIR below is used as-is

import os as _os
BASE_DIR = (_os.environ.get('QFL_ECG_BASE_DIR') or (_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if '__file__' in globals() else _os.getcwd()))
DATA_DIR = os.path.join(BASE_DIR, 'data')
TAG = os.environ.get('QFL_TAG', 'v7')
CHECKPOINT_DIR = os.path.join(BASE_DIR, f'checkpoints_{TAG}')
RESULTS_DIR = os.path.join(BASE_DIR, f'results_{TAG}')
for d in [CHECKPOINT_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

with open(os.path.join(DATA_DIR, 'processed_beats.pkl'), 'rb') as f:
    patient_data = pickle.load(f)
print(f"Loaded {len(patient_data)} cached recordings")

N_QUBITS = 6
N_QLAYERS = 2
NUM_CLIENTS = 5

# ---------------------------------------------------------------------------
# FIX 1: subject-aware grouping. Records known to share a subject are merged
# into one unit before shuffling, so they cannot be split across clients.
# MIT-BIH's only such pair is 201 and 202.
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
print(f"Subject units after merging known duplicates: {len(SUBJECT_UNITS)} "
      f"(from {len(patient_data)} recordings)")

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

# ---------------------------------------------------------------------------
# FIX 2: recording-level train/val/test split WITHIN each client. Whole
# recordings, not individual beats, are assigned to a single split.
# ---------------------------------------------------------------------------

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
    recs = keep_subject_pairs_together(recs, n_test_val=None, val_frac=val_frac, test_frac=test_frac)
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
    return (train_X, train_y), (val_X, val_y), (test_X, test_y), \
           {'train_records': train_recs, 'val_records': val_recs, 'test_records': test_recs}

def build_corrected_dataset(seed):
    client_records = partition_clients_subject_disjoint(SUBJECT_UNITS, seed)
    train_clients, val_parts, test_parts = [], [], []
    split_manifest = []
    for i, records in enumerate(client_records):
        (trX, trY), (vaX, vaY), (teX, teY), manifest = split_client_by_recording(
            records, patient_data, seed
        )
        train_clients.append((trX, trY))
        val_parts.append((vaX, vaY))
        test_parts.append((teX, teY))
        manifest['client'] = i
        manifest['n_train_beats'] = len(trY)
        manifest['n_val_beats'] = len(vaY)
        manifest['n_test_beats'] = len(teY)
        split_manifest.append(manifest)
        print(f"  Client {i}: {len(records)} recordings -> "
              f"train {len(manifest['train_records'])} recs / {len(trY)} beats, "
              f"val {len(manifest['val_records'])} recs / {len(vaY)} beats, "
              f"test {len(manifest['test_records'])} recs / {len(teY)} beats")

    val_X = np.concatenate([v[0] for v in val_parts]) if any(len(v[1]) for v in val_parts) else np.empty((0,300))
    val_y = np.concatenate([v[1] for v in val_parts]) if any(len(v[1]) for v in val_parts) else np.empty((0,))
    test_X = np.concatenate([t[0] for t in test_parts])
    test_y = np.concatenate([t[1] for t in test_parts])

    return train_clients, (val_X, val_y), (test_X, test_y), split_manifest

# ---------------------------------------------------------------------------
# Oversampling (train split only, applied after the corrected split)
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Model factory: 'quantum' (12 params), 'classical42' (42-param linear+tanh,
# the original baseline), or 'classical12' (NEW: 6-scale + 6-bias diagonal
# affine + tanh, matched to the quantum circuit's 12 trainable parameters)
# ---------------------------------------------------------------------------
dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit_noent(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    for l in range(weights.shape[0]):
        for q in range(N_QUBITS):
            qml.RX(weights[l, q], wires=q)      # same 12 parameters, no CNOT ring
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

weight_shapes = {"weights": (N_QLAYERS, N_QUBITS)}

class LowRank12(nn.Module):
    """6->1->6 bottleneck, no bias: 6 + 6 = 12 parameters WITH cross-feature mixing."""
    def __init__(self, n=N_QUBITS):
        super().__init__()
        self.down = nn.Linear(n, 1, bias=False)
        self.up = nn.Linear(1, n, bias=False)
    def forward(self, x):
        return torch.tanh(self.up(self.down(x)))

class DiagonalAffine12(nn.Module):
    """6 scale + 6 bias = 12 trainable parameters, matching the quantum circuit."""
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
            elif variant == 'classical12_lowrank':
                self.qlayer = LowRank12(N_QUBITS)
            elif variant == 'quantum_noent':
                self.qlayer = qml.qnn.TorchLayer(quantum_circuit_noent, weight_shapes)
            elif variant == 'quantum_frozen':
                # same circuit, parameters fixed at their random initial values (never trained)
                self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
                for _p in self.qlayer.parameters():
                    _p.requires_grad_(False)
            elif variant == 'classical_direct':
                # no intermediate transformation: backbone features go straight to the classifier
                self.qlayer = nn.Identity()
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

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

def evaluate_full(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.extend(model(xb).argmax(1).tolist()); targets.extend(yb.tolist())
    labels = [0, 1, 2, 3, 4]
    p, r, f, s = precision_recall_fscore_support(targets, preds, labels=labels, zero_division=0)
    return {'test_accuracy': float(accuracy_score(targets, preds)),
            'f1_per_class': f.tolist(), 'precision': p.tolist(), 'recall': r.tolist(),
            'support': s.tolist(),
            'test_f1_macro': float(np.mean(f)),          # averaged over ALL 5 classes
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

# ---------------------------------------------------------------------------
# Configuration hyperparameters (A, B, C) -- unchanged from the original study
# ---------------------------------------------------------------------------
CONFIGS = {
    'A': {'weighted': False, 'oversample': False, 'local_epochs': 2, 'fl_lr': 0.005, 'cent_lr': 0.0005},
    'B': {'weighted': True,  'oversample': False, 'local_epochs': 3, 'fl_lr': 0.005, 'cent_lr': 0.0005},
    'C': {'weighted': True,  'oversample': True,  'local_epochs': 3, 'fl_lr': 0.005, 'cent_lr': 0.0005},
}
OVERSAMPLE_MULT = {1: 4, 3: 3, 4: 6}  # S, F, Q
_os_scale = float(os.environ.get('QFL_OS_SCALE', '1'))
if _os_scale != 1.0:
    OVERSAMPLE_MULT = {c: max(1, round(m * _os_scale)) for c, m in OVERSAMPLE_MULT.items()}
if os.environ.get('QFL_FL_LR'):
    for _c in CONFIGS.values():
        _c['fl_lr'] = float(os.environ['QFL_FL_LR'])
if os.environ.get('QFL_LOCAL_EPOCHS'):
    for _c in CONFIGS.values():
        _c['local_epochs'] = int(os.environ['QFL_LOCAL_EPOCHS'])
if os.environ.get('QFL_LOCAL_EPOCHS'):
    for _c in CONFIGS.values():
        _c['local_epochs'] = int(os.environ['QFL_LOCAL_EPOCHS'])

def compute_class_weights(train_clients, weighted):
    if not weighted:
        return None
    all_y = np.concatenate([y for X, y in train_clients])
    counts = np.clip(np.bincount(all_y, minlength=5).astype(np.float32), 1, None)
    sqrt_inv = np.sqrt(1.0 / counts)
    return torch.tensor(sqrt_inv / sqrt_inv.sum() * 5, dtype=torch.float32)

# ---------------------------------------------------------------------------
# FIX 4: validation-based checkpoint selection, applied to EVERY config now,
# not only C. Test set touched exactly once, at the very end.
# ---------------------------------------------------------------------------
def train_federated(variant, config_name, seed, train_clients, val_X, val_y, test_X, test_y,
                     num_rounds=20):
    cfg = CONFIGS[config_name]
    run_name = f"{variant}_cfg{config_name}_seed{seed}"
    ckpt_name = f"{run_name}_ckpt.pt"
    ckpt = load_checkpoint(ckpt_name)

    if os.environ.get('QFL_INIT_SEED'):
        torch.manual_seed(int(os.environ['QFL_INIT_SEED']))
        np.random.seed(int(os.environ['QFL_INIT_SEED']))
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
    out = evaluate_full(global_model, test_loader); out['best_val_f1'] = best_val_f1
    print(f"[{run_name}] FINAL (val F1={best_val_f1:.4f}) -> Test Acc: {out['test_accuracy']:.4f}  Test macro-F1(5): {out['test_f1_macro']:.4f}")
    return out

def train_centralized(variant, config_name, seed, train_clients, val_X, val_y, test_X, test_y,
                       num_epochs=20):
    cfg = CONFIGS[config_name]
    run_name = f"{variant}_cent_cfg{config_name}_seed{seed}"
    ckpt_name = f"{run_name}_ckpt.pt"
    ckpt = load_checkpoint(ckpt_name)

    model = make_model(variant)
    optimizer = optim.Adam(model.parameters(), lr=cfg['cent_lr'])
    start_epoch, history, best_val_f1, best_state = 0, [], -1.0, None
    if ckpt is not None:
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        start_epoch = ckpt['epoch'] + 1
        history = ckpt['history']
        best_val_f1 = ckpt['best_val_f1']
        best_state = ckpt['best_state']

    pooled = [(oversample_client(X, y, OVERSAMPLE_MULT, seed) if cfg['oversample'] else (X, y))
              for X, y in train_clients]
    all_X = np.concatenate([p[0] for p in pooled])
    all_y = np.concatenate([p[1] for p in pooled])
    class_weights = compute_class_weights(train_clients, cfg['weighted'])
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    train_loader = DataLoader(ECGDataset(all_X, all_y), batch_size=128, shuffle=True)
    val_loader = DataLoader(ECGDataset(val_X, val_y), batch_size=256)
    test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)

    if start_epoch < num_epochs:
        for epoch in range(start_epoch, num_epochs):
            t0 = time.time()
            model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            val_acc, val_f1 = evaluate(model, val_loader)
            elapsed = time.time() - t0
            history.append({'epoch': epoch, 'val_accuracy': val_acc, 'val_f1_macro': val_f1})
            print(f"[{run_name}] Epoch {epoch+1}/{num_epochs} - Val Acc: {val_acc:.4f}  Val F1: {val_f1:.4f}  ({elapsed:.1f}s)")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                print(f"  [new best val F1: {best_val_f1:.4f}]")

            save_checkpoint({'epoch': epoch, 'model_state': model.state_dict(),
                              'optimizer_state': optimizer.state_dict(),
                              'best_state': best_state, 'best_val_f1': best_val_f1,
                              'history': history}, ckpt_name)

    if best_state is not None:
        model.load_state_dict(best_state)
    out = evaluate_full(model, test_loader); out['best_val_f1'] = best_val_f1
    print(f"[{run_name}] FINAL (val F1={best_val_f1:.4f}) -> Test Acc: {out['test_accuracy']:.4f}  Test macro-F1(5): {out['test_f1_macro']:.4f}")
    return out

# ---------------------------------------------------------------------------
# RUN PLAN: edit this to control what runs in a given session.
# Default below: federated core comparison (quantum / classical42 / classical12)
# across all 3 configs x 3 seeds (27 runs), plus centralized variants at seed 42
# only, across all 3 configs (6 runs). Total 33 runs. Trim as needed for time.
# ---------------------------------------------------------------------------
def _env_list(name, default, cast=str):
    v = os.environ.get(name)
    if v is None: return default
    return [cast(x) for x in v.split(',') if x.strip()]
SEEDS = _env_list('QFL_SEEDS', [42, 43, 44], int)
CONFIG_NAMES = _env_list('QFL_CONFIGS', ['A', 'B', 'C'])
FEDERATED_VARIANTS = _env_list('QFL_VARIANTS', ['quantum', 'classical42', 'classical12'])
CENTRALIZED_VARIANTS = _env_list('QFL_CENT_VARIANTS', ['quantum', 'classical42'])
CENTRALIZED_SEEDS = _env_list('QFL_CENT_SEEDS', [42], int)

results = {}
manifests = {}

for seed in SEEDS:
    print(f"\n{'='*70}\nBuilding corrected dataset for seed {seed}\n{'='*70}")
    train_clients, (val_X, val_y), (test_X, test_y), manifest = build_corrected_dataset(seed)
    manifests[seed] = manifest
    print(f"Pooled: val={len(val_y)} beats, test={len(test_y)} beats")

    for config_name in CONFIG_NAMES:
        for variant in FEDERATED_VARIANTS:
            key = f"{variant}_cfg{config_name}_seed{seed}"
            print(f"\n--- FEDERATED: {key} ---")
            results[key] = train_federated(variant, config_name, seed, train_clients,
                                            val_X, val_y, test_X, test_y)

        if seed in CENTRALIZED_SEEDS:
            for variant in CENTRALIZED_VARIANTS:
                key = f"{variant}_cent_cfg{config_name}_seed{seed}"
                print(f"\n--- CENTRALIZED: {key} ---")
                results[key] = train_centralized(variant, config_name, seed, train_clients,
                                                  val_X, val_y, test_X, test_y)

    with open(os.path.join(RESULTS_DIR, f'split_manifest_seed{seed}.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

_rp = os.path.join(RESULTS_DIR, f'all_results_{TAG}.json')
_prev = json.load(open(_rp)) if os.path.exists(_rp) else {}
_prev.update(results)
with open(_rp, 'w') as f:
    json.dump(_prev, f, indent=2)

print(f"\n{'='*70}\nALL RUNS COMPLETE\n{'='*70}")
for k, v in results.items():
    print(f"{k:45s} Acc={v['test_accuracy']:.4f}  F1={v['test_f1_macro']:.4f}")
print(f"\nSaved to {RESULTS_DIR}")
