"""
Quantum Feature Extraction in Federated Learning for Multi-Center ECG Arrhythmia Classification
--------------------------------------------------------------------------------------------
Upload this file to Colab and run it with:

    exec(open('/content/quantum_fl_ecg.py').read())

That's it - one line, no pasting of multi-line code, no indentation issues.

All checkpoints and cached data are saved to Google Drive under quantum_fl_ecg/, so if
your Colab session disconnects, just re-run the same exec() line again - every training
function detects existing checkpoints and resumes automatically from the last completed
round/epoch instead of starting over.
"""

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pennylane', 'wfdb', 'neurokit2'])

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # not running in Colab; BASE_DIR below is used as-is

import os

import os as _os
BASE_DIR = (_os.environ.get('QFL_ECG_BASE_DIR') or (_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if '__file__' in globals() else _os.getcwd()))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')

for d in [BASE_DIR, DATA_DIR, CHECKPOINT_DIR, RESULTS_DIR]:
    os.makedirs(d, exist_ok=True)

print("Drive mounted. Working directory:", BASE_DIR)

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import numpy as np
import random
import pickle
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import wfdb
import pennylane as qml

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------------------------------------------------------------------------
# Download MIT-BIH Arrhythmia Database (cached in Drive, downloads once)
# ---------------------------------------------------------------------------
RECORDS = ['100','101','103','105','106','108','109','111','112','113','114','115','116',
           '117','118','119','121','122','123','124','200','201','202','203','205','207',
           '208','209','210','212','213','214','215','217','219','220','221','222','223',
           '228','230','231','232','233','234']

def download_mitbih():
    sentinel = os.path.join(DATA_DIR, '100.dat')
    if os.path.exists(sentinel):
        print("MIT-BIH already downloaded, skipping.")
        return
    print("Downloading MIT-BIH Arrhythmia Database (this may take a few minutes)...")
    wfdb.dl_database('mitdb', dl_dir=DATA_DIR)
    print("Download complete.")

download_mitbih()

# ---------------------------------------------------------------------------
# Preprocessing: R-peak-centered beat segmentation + AAMI 5-class mapping
# (cached to Drive as a pickle so this only runs once)
# ---------------------------------------------------------------------------
AAMI_MAP = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
    '/': 'Q', 'f': 'Q', 'Q': 'Q'
}
CLASS_TO_IDX = {'N': 0, 'S': 1, 'V': 2, 'F': 3, 'Q': 4}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}

WINDOW_PRE = 100
WINDOW_POST = 200

def extract_beats(record_name):
    record = wfdb.rdrecord(os.path.join(DATA_DIR, record_name))
    ann = wfdb.rdann(os.path.join(DATA_DIR, record_name), 'atr')
    signal = record.p_signal[:, 0]
    signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)

    beats, labels = [], []
    for sym, loc in zip(ann.symbol, ann.sample):
        if sym not in AAMI_MAP:
            continue
        if loc - WINDOW_PRE < 0 or loc + WINDOW_POST > len(signal):
            continue
        beat = signal[loc - WINDOW_PRE: loc + WINDOW_POST]
        beats.append(beat)
        labels.append(CLASS_TO_IDX[AAMI_MAP[sym]])
    return np.array(beats, dtype=np.float32), np.array(labels, dtype=np.int64)


CACHE_FILE = os.path.join(DATA_DIR, 'processed_beats.pkl')

def build_patient_dataset():
    if os.path.exists(CACHE_FILE):
        print("Loading cached preprocessed beats from Drive.")
        with open(CACHE_FILE, 'rb') as f:
            return pickle.load(f)

    print("Preprocessing raw records (first run only)...")
    patient_data = {}
    for rec in RECORDS:
        try:
            beats, labels = extract_beats(rec)
            if len(beats) > 0:
                patient_data[rec] = (beats, labels)
                print(f"  {rec}: {len(beats)} beats")
        except Exception as e:
            print(f"  Skipping {rec}: {e}")

    with open(CACHE_FILE, 'wb') as f:
        pickle.dump(patient_data, f)
    print("Preprocessing complete, cached to Drive.")
    return patient_data


patient_data = build_patient_dataset()
print(f"Total patients loaded: {len(patient_data)}")

# ---------------------------------------------------------------------------
# Federated partitioning (by patient) and train/test split
# ---------------------------------------------------------------------------
NUM_CLIENTS = 5

def partition_clients(patient_data, num_clients=NUM_CLIENTS):
    patient_ids = list(patient_data.keys())
    random.shuffle(patient_ids)
    groups = np.array_split(patient_ids, num_clients)

    clients = []
    for group in groups:
        X_list, y_list = [], []
        for pid in group:
            beats, labels = patient_data[pid]
            X_list.append(beats)
            y_list.append(labels)
        X = np.concatenate(X_list)
        y = np.concatenate(y_list)
        clients.append((X, y))
    return clients


def split_train_test(clients, test_ratio=0.2):
    train_clients, test_X_list, test_y_list = [], [], []
    for X, y in clients:
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=test_ratio, stratify=y, random_state=SEED
        )
        train_clients.append((Xtr, ytr))
        test_X_list.append(Xte)
        test_y_list.append(yte)
    test_X = np.concatenate(test_X_list)
    test_y = np.concatenate(test_y_list)
    return train_clients, (test_X, test_y)


def split_train_val_test(clients, test_ratio=0.2, val_ratio=0.1, seed=SEED):
    """Per client: carve off a test slice (natural distribution, never touched again
    until final reporting), then carve a smaller validation slice from what remains
    (used only for picking the best checkpoint during training). Falls back to a
    non-stratified split for any client/class combo too small to stratify."""
    train_clients, val_X_list, val_y_list, test_X_list, test_y_list = [], [], [], [], []
    for X, y in clients:
        try:
            X_trval, X_te, y_trval, y_te = train_test_split(
                X, y, test_size=test_ratio, stratify=y, random_state=seed
            )
        except ValueError:
            X_trval, X_te, y_trval, y_te = train_test_split(
                X, y, test_size=test_ratio, random_state=seed
            )

        rel_val = val_ratio / (1 - test_ratio)
        try:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_trval, y_trval, test_size=rel_val, stratify=y_trval, random_state=seed
            )
        except ValueError:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_trval, y_trval, test_size=rel_val, random_state=seed
            )

        train_clients.append((X_tr, y_tr))
        val_X_list.append(X_val)
        val_y_list.append(y_val)
        test_X_list.append(X_te)
        test_y_list.append(y_te)

    val_X = np.concatenate(val_X_list)
    val_y = np.concatenate(val_y_list)
    test_X = np.concatenate(test_X_list)
    test_y = np.concatenate(test_y_list)
    return train_clients, (val_X, val_y), (test_X, test_y)


clients = partition_clients(patient_data)
for i, (X, y) in enumerate(clients):
    dist = np.bincount(y, minlength=5)
    print(f"Client {i}: {len(X)} beats | class dist (N,S,V,F,Q) = {dist}")

train_clients, (val_X, val_y), (test_X, test_y) = split_train_val_test(clients)
print(f"\nValidation set (for best-checkpoint selection): {len(val_X)} beats")
print(f"Held-out test set (reported only once, at the end): {len(test_X)} beats")

# ---------------------------------------------------------------------------
# Oversampling for underrepresented classes - rebalanced from the previous run.
# F was previously oversampled 8x and got WORSE (likely confused with the
# structurally similar V class); it now gets a gentler multiplier. Q's 6x
# multiplier worked well previously (0% -> 40% recall) and is kept.
# V is left alone; it doesn't need help.
# Applied to the TRAIN split only, per client - validation and test sets keep
# their natural distribution so evaluation stays honest.
# ---------------------------------------------------------------------------
OVERSAMPLE_MULTIPLIERS = {1: 4, 3: 3, 4: 6}  # class_idx -> duplication factor (S, F, Q)

def oversample_client(X, y, multipliers=OVERSAMPLE_MULTIPLIERS, seed=SEED):
    rng = np.random.RandomState(seed)
    X_parts, y_parts = [X], [y]
    for cls, factor in multipliers.items():
        idx = np.where(y == cls)[0]
        if len(idx) == 0:
            continue
        n_extra = len(idx) * (factor - 1)
        dup_idx = rng.choice(idx, size=n_extra, replace=True)
        X_parts.append(X[dup_idx])
        y_parts.append(y[dup_idx])
    X_new = np.concatenate(X_parts)
    y_new = np.concatenate(y_parts)
    perm = rng.permutation(len(y_new))
    return X_new[perm], y_new[perm]


train_clients_raw = train_clients
train_clients = [oversample_client(X, y) for X, y in train_clients_raw]

print("\nAfter oversampling (per client, train split only):")
for i, (X, y) in enumerate(train_clients):
    dist = np.bincount(y, minlength=5)
    print(f"Client {i}: {len(X)} beats | class dist (N,S,V,F,Q) = {dist}")

# ---------------------------------------------------------------------------
# Class weights (inverse frequency) to counter severe S/F/Q class imbalance
# Computed once from the full pooled training set, reused by every variant
# ---------------------------------------------------------------------------
all_train_y = np.concatenate([y for X, y in train_clients])
class_counts = np.bincount(all_train_y, minlength=5).astype(np.float32)
class_counts = np.clip(class_counts, 1, None)  # avoid divide-by-zero for empty classes
inv_freq = 1.0 / class_counts
sqrt_inv_freq = np.sqrt(inv_freq)  # softened weighting: much smaller spread than raw inverse freq
CLASS_WEIGHTS = torch.tensor(sqrt_inv_freq / sqrt_inv_freq.sum() * 5, dtype=torch.float32)
print("Class counts (N,S,V,F,Q):", class_counts.astype(int))
print("Class weights (N,S,V,F,Q):", CLASS_WEIGHTS.numpy().round(3))

# ---------------------------------------------------------------------------
# PyTorch Dataset wrapper
# ---------------------------------------------------------------------------
class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ---------------------------------------------------------------------------
# Quantum feature extraction layer (PennyLane)
# ---------------------------------------------------------------------------
N_QUBITS = 6
N_QLAYERS = 2

dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
    qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

weight_shapes = {"weights": (N_QLAYERS, N_QUBITS)}

# ---------------------------------------------------------------------------
# Hybrid model (use_quantum=False gives the classical baseline)
# ---------------------------------------------------------------------------
class HybridECGNet(nn.Module):
    def __init__(self, use_quantum=True, n_classes=5, n_qubits=N_QUBITS):
        super().__init__()
        self.use_quantum = use_quantum

        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1)
        )
        self.reduce = nn.Linear(32, n_qubits)

        if use_quantum:
            self.qlayer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)
        else:
            self.qlayer = nn.Sequential(nn.Linear(n_qubits, n_qubits), nn.Tanh())

        self.classifier = nn.Linear(n_qubits, n_classes)

    def forward(self, x):
        x = self.conv(x).squeeze(-1)
        x = torch.tanh(self.reduce(x)) * np.pi
        x = self.qlayer(x)
        return self.classifier(x)

# ---------------------------------------------------------------------------
# Checkpoint utilities (everything saved to Drive)
# ---------------------------------------------------------------------------
def save_checkpoint(state, name):
    path = os.path.join(CHECKPOINT_DIR, name)
    torch.save(state, path)
    print(f"  [checkpoint saved -> {path}]")

def load_checkpoint(name):
    path = os.path.join(CHECKPOINT_DIR, name)
    if os.path.exists(path):
        print(f"  [resuming from checkpoint -> {path}]")
        return torch.load(path, map_location='cpu')
    return None

# ---------------------------------------------------------------------------
# Federated training loop (FedAvg) - checkpoints every round, resumes automatically
# ---------------------------------------------------------------------------
def fedavg_aggregate(client_states, client_sizes):
    total = sum(client_sizes)
    keys = client_states[0].keys()
    new_state = {}
    for key in keys:
        new_state[key] = sum(
            client_states[i][key].float() * (client_sizes[i] / total)
            for i in range(len(client_states))
        )
    return new_state


def evaluate(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb)
            preds.extend(out.argmax(1).tolist())
            targets.extend(yb.tolist())
    acc = accuracy_score(targets, preds)
    f1 = f1_score(targets, preds, average='macro')
    return acc, f1, preds, targets


def train_federated(use_quantum=True, num_rounds=20, local_epochs=2, lr=0.01,
                     run_name="quantum_fl"):
    ckpt_name = f"{run_name}_ckpt.pt"
    ckpt = load_checkpoint(ckpt_name)

    global_model = HybridECGNet(use_quantum=use_quantum)
    start_round = 0
    history = []
    best_val_f1 = -1.0
    best_state = None

    if ckpt is not None:
        global_model.load_state_dict(ckpt['model_state'])
        start_round = ckpt['round'] + 1
        history = ckpt['history']
        best_val_f1 = ckpt.get('best_val_f1', -1.0)
        best_state = ckpt.get('best_state', None)
        print(f"  Resuming '{run_name}' at round {start_round} (best val F1 so far: {best_val_f1:.4f})")

    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)
    val_loader = DataLoader(ECGDataset(val_X, val_y), batch_size=256)
    test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)

    if start_round >= num_rounds:
        print(f"  '{run_name}' already completed ({num_rounds} rounds).")
    else:
        for rnd in range(start_round, num_rounds):
            t0 = time.time()
            client_states, client_sizes = [], []

            for X, y in train_clients:
                local_model = HybridECGNet(use_quantum=use_quantum)
                local_model.load_state_dict(global_model.state_dict())
                optimizer = optim.Adam(local_model.parameters(), lr=lr)
                loader = DataLoader(ECGDataset(X, y), batch_size=64, shuffle=True)

                local_model.train()
                for _ in range(local_epochs):
                    for xb, yb in loader:
                        optimizer.zero_grad()
                        loss = criterion(local_model(xb), yb)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=1.0)
                        optimizer.step()

                client_states.append(local_model.state_dict())
                client_sizes.append(len(X))

            global_model.load_state_dict(fedavg_aggregate(client_states, client_sizes))

            val_acc, val_f1, _, _ = evaluate(global_model, val_loader)
            elapsed = time.time() - t0
            history.append({'round': rnd, 'val_accuracy': val_acc, 'val_f1_macro': val_f1})
            print(f"[{run_name}] Round {rnd+1}/{num_rounds} - Val Acc: {val_acc:.4f}  Val F1: {val_f1:.4f}  ({elapsed:.1f}s)")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in global_model.state_dict().items()}
                print(f"  [new best val F1: {best_val_f1:.4f}]")

            save_checkpoint({
                'round': rnd,
                'model_state': global_model.state_dict(),
                'best_state': best_state,
                'best_val_f1': best_val_f1,
                'history': history
            }, ckpt_name)

    # Final reporting: load the checkpoint that scored best on VALIDATION,
    # then touch the test set exactly once.
    if best_state is not None:
        global_model.load_state_dict(best_state)
    test_acc, test_f1, _, _ = evaluate(global_model, test_loader)
    print(f"[{run_name}] BEST MODEL (by val F1={best_val_f1:.4f}) -> Test Acc: {test_acc:.4f}  Test F1: {test_f1:.4f}")

    return global_model, history, {'test_accuracy': test_acc, 'test_f1_macro': test_f1, 'best_val_f1': best_val_f1}


# ---------------------------------------------------------------------------
# Centralized training loop - checkpoints every epoch, resumes automatically
# ---------------------------------------------------------------------------
def train_centralized(use_quantum=True, num_epochs=20, lr=0.001, run_name="centralized_quantum"):
    ckpt_name = f"{run_name}_ckpt.pt"
    ckpt = load_checkpoint(ckpt_name)

    model = HybridECGNet(use_quantum=use_quantum)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    start_epoch = 0
    history = []
    best_val_f1 = -1.0
    best_state = None

    if ckpt is not None:
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        start_epoch = ckpt['epoch'] + 1
        history = ckpt['history']
        best_val_f1 = ckpt.get('best_val_f1', -1.0)
        best_state = ckpt.get('best_state', None)
        print(f"  Resuming '{run_name}' at epoch {start_epoch} (best val F1 so far: {best_val_f1:.4f})")

    all_X = np.concatenate([X for X, y in train_clients])
    all_y = np.concatenate([y for X, y in train_clients])
    train_loader = DataLoader(ECGDataset(all_X, all_y), batch_size=128, shuffle=True)
    val_loader = DataLoader(ECGDataset(val_X, val_y), batch_size=256)
    test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)
    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)

    if start_epoch >= num_epochs:
        print(f"  '{run_name}' already completed ({num_epochs} epochs).")
    else:
        for epoch in range(start_epoch, num_epochs):
            t0 = time.time()
            model.train()
            for xb, yb in train_loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            val_acc, val_f1, _, _ = evaluate(model, val_loader)
            elapsed = time.time() - t0
            history.append({'epoch': epoch, 'val_accuracy': val_acc, 'val_f1_macro': val_f1})
            print(f"[{run_name}] Epoch {epoch+1}/{num_epochs} - Val Acc: {val_acc:.4f}  Val F1: {val_f1:.4f}  ({elapsed:.1f}s)")

            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                print(f"  [new best val F1: {best_val_f1:.4f}]")

            save_checkpoint({
                'epoch': epoch,
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'best_state': best_state,
                'best_val_f1': best_val_f1,
                'history': history
            }, ckpt_name)

    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc, test_f1, _, _ = evaluate(model, test_loader)
    print(f"[{run_name}] BEST MODEL (by val F1={best_val_f1:.4f}) -> Test Acc: {test_acc:.4f}  Test F1: {test_f1:.4f}")

    return model, history, {'test_accuracy': test_acc, 'test_f1_macro': test_f1, 'best_val_f1': best_val_f1}


# ---------------------------------------------------------------------------
# Run all four experiments
# (each is resume-safe: re-running this script after a disconnect picks up
#  where it left off automatically)
# ---------------------------------------------------------------------------
print("\n=== 1. Quantum-FL (proposed method) - rebalanced oversampling, val-selected best checkpoint ===")
model_qfl, hist_qfl, test_qfl = train_federated(
    use_quantum=True, num_rounds=20, local_epochs=3, lr=0.005, run_name="quantum_fl_v5"
)

print("\n=== 2. Classical-FL (ablation) - rebalanced oversampling, val-selected best checkpoint ===")
model_cfl, hist_cfl, test_cfl = train_federated(
    use_quantum=False, num_rounds=20, local_epochs=3, lr=0.005, run_name="classical_fl_v5"
)

print("\n=== 3. Centralized-Classical (ablation) - rebalanced oversampling, val-selected best checkpoint ===")
model_cc, hist_cc, test_cc = train_centralized(
    use_quantum=False, num_epochs=20, lr=0.0005, run_name="centralized_classical_v5"
)

print("\n=== 4. Centralized-Quantum (ablation) - rebalanced oversampling, val-selected best checkpoint ===")
model_cq, hist_cq, test_cq = train_centralized(
    use_quantum=True, num_epochs=20, lr=0.0005, run_name="centralized_quantum_v5"
)

# ---------------------------------------------------------------------------
# Save consolidated results and plots
# ---------------------------------------------------------------------------
results_summary = {
    'quantum_fl': {'history': hist_qfl, 'test': test_qfl},
    'classical_fl': {'history': hist_cfl, 'test': test_cfl},
    'centralized_classical': {'history': hist_cc, 'test': test_cc},
    'centralized_quantum': {'history': hist_cq, 'test': test_cq},
}

with open(os.path.join(RESULTS_DIR, 'results_summary_v5.json'), 'w') as f:
    json.dump(results_summary, f, indent=2)

print("\nFinal TEST SET results per variant (best checkpoint selected via validation F1):")
for name, r in results_summary.items():
    t = r['test']
    print(f"  {name:25s} test_acc={t['test_accuracy']:.4f}  test_f1={t['test_f1_macro']:.4f}  (best val F1={t['best_val_f1']:.4f})")

plt.figure(figsize=(8, 5))
plt.plot([h['val_f1_macro'] for h in hist_qfl], label='Quantum-FL (proposed)')
plt.plot([h['val_f1_macro'] for h in hist_cfl], label='Classical-FL')
plt.xlabel('Communication Round')
plt.ylabel('Validation F1 (macro)')
plt.title('Federated Convergence: Quantum vs. Classical Feature Extraction')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig(os.path.join(RESULTS_DIR, 'fl_convergence_v5.png'), dpi=150, bbox_inches='tight')
plt.show()

test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)
acc, f1, preds, targets = evaluate(model_qfl, test_loader)

cm = confusion_matrix(targets, preds, labels=[0, 1, 2, 3, 4])
class_names = ['N', 'S', 'V', 'F', 'Q']

fig, ax = plt.subplots(figsize=(5, 5))
im = ax.imshow(cm, cmap='Blues')
ax.set_xticks(range(5)); ax.set_xticklabels(class_names)
ax.set_yticks(range(5)); ax.set_yticklabels(class_names)
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
ax.set_title(f'Quantum-FL Confusion Matrix (Acc={acc:.3f}, F1={f1:.3f})')
for i in range(5):
    for j in range(5):
        ax.text(j, i, cm[i, j], ha='center', va='center',
                color='white' if cm[i, j] > cm.max()/2 else 'black')
plt.colorbar(im)
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix_quantum_fl_v5.png'), dpi=150, bbox_inches='tight')
plt.show()


print("\nAll done. Results saved to:", RESULTS_DIR)
