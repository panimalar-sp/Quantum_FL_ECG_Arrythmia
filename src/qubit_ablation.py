"""
Qubit-count ablation: reruns Quantum-FL and Centralized-Quantum under the
EXACT Configuration B protocol (sqrt inverse-frequency class weighting, no
oversampling, final-round/epoch reporting, lr=0.005 federated / 0.0005
centralized, local_epochs=3, gradient clipping tau=1.0) with N_QUBITS = 4
and N_QUBITS = 8, so results are directly comparable to your existing
6-qubit Configuration B numbers (Quantum-FL: Acc=0.9257, F1=0.4361;
Centralized-Quantum: Acc=0.9346, F1=0.7031).

Classical-FL and Centralized-Classical are NOT rerun here - they don't use
qubits and are identical to your existing Configuration B results.

Upload to your quantum_fl_ecg Drive folder and run with:
    exec(open('/content/drive/MyDrive/quantum_fl_ecg/qubit_ablation.py').read())

Fully resume-safe: checkpoints saved after every round/epoch to Drive.
Re-running the same exec() line after a disconnect picks up where it left off.
"""

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pennylane', 'wfdb'])

import os, pickle, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pennylane as qml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # not running in Colab; BASE_DIR below is used as-is

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

import os as _os
BASE_DIR = (_os.environ.get('QFL_ECG_BASE_DIR') or (_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if '__file__' in globals() else _os.getcwd()))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Data (identical partitioning/split to all prior configs)
# ---------------------------------------------------------------------------
with open(os.path.join(DATA_DIR, 'processed_beats.pkl'), 'rb') as f:
    patient_data = pickle.load(f)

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
            X_list.append(beats); y_list.append(labels)
        clients.append((np.concatenate(X_list), np.concatenate(y_list)))
    return clients

def split_train_test(clients, test_ratio=0.2):
    train_clients, test_X_list, test_y_list = [], [], []
    for X, y in clients:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_ratio, stratify=y, random_state=SEED)
        train_clients.append((Xtr, ytr))
        test_X_list.append(Xte); test_y_list.append(yte)
    return train_clients, (np.concatenate(test_X_list), np.concatenate(test_y_list))

clients = partition_clients(patient_data)
train_clients, (test_X, test_y) = split_train_test(clients)
print(f"Test set: {len(test_X)} beats")

# Configuration B class weights (sqrt inverse frequency, no oversampling)
all_train_y = np.concatenate([y for X, y in train_clients])
class_counts = np.bincount(all_train_y, minlength=5).astype(np.float32)
class_counts = np.clip(class_counts, 1, None)
sqrt_inv_freq = np.sqrt(1.0 / class_counts)
CLASS_WEIGHTS = torch.tensor(sqrt_inv_freq / sqrt_inv_freq.sum() * 5, dtype=torch.float32)
print("Class weights (N,S,V,F,Q):", CLASS_WEIGHTS.numpy().round(3))

class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

# ---------------------------------------------------------------------------
# Model factory - qubit count is now a parameter
# ---------------------------------------------------------------------------
N_QLAYERS = 2

def make_model(n_qubits):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (N_QLAYERS, n_qubits)}

    class HybridECGNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                nn.AdaptiveAvgPool1d(1)
            )
            self.reduce = nn.Linear(32, n_qubits)
            self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
            self.classifier = nn.Linear(n_qubits, 5)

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
    return accuracy_score(targets, preds), f1_score(targets, preds, average='macro')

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
# Federated training (Configuration B protocol exactly)
# ---------------------------------------------------------------------------
def train_federated_qubits(n_qubits, num_rounds=20, local_epochs=3, lr=0.005, run_name="quantum_fl"):
    ckpt_name = f"{run_name}_ckpt.pt"
    ckpt = load_checkpoint(ckpt_name)

    global_model = make_model(n_qubits)
    start_round = 0
    history = []

    if ckpt is not None:
        global_model.load_state_dict(ckpt['model_state'])
        start_round = ckpt['round'] + 1
        history = ckpt['history']

    if start_round >= num_rounds:
        print(f"  '{run_name}' already completed. Final: Acc={history[-1]['accuracy']:.4f} F1={history[-1]['f1_macro']:.4f}")
        return history

    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)
    test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)

    for rnd in range(start_round, num_rounds):
        t0 = time.time()
        client_states, client_sizes = [], []
        for X, y in train_clients:
            local_model = make_model(n_qubits)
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

        total = sum(client_sizes)
        new_state = {}
        for key in client_states[0]:
            new_state[key] = sum(client_states[i][key].float() * (client_sizes[i]/total) for i in range(len(client_states)))
        global_model.load_state_dict(new_state)

        acc, f1 = evaluate(global_model, test_loader)
        elapsed = time.time() - t0
        history.append({'round': rnd, 'accuracy': acc, 'f1_macro': f1})
        print(f"[{run_name}] Round {rnd+1}/{num_rounds} - Acc: {acc:.4f}  F1: {f1:.4f}  ({elapsed:.1f}s)")

        save_checkpoint({'round': rnd, 'model_state': global_model.state_dict(), 'history': history}, ckpt_name)

    return history

# ---------------------------------------------------------------------------
# Centralized training (Configuration B protocol exactly)
# ---------------------------------------------------------------------------
def train_centralized_qubits(n_qubits, num_epochs=20, lr=0.0005, run_name="centralized_quantum"):
    ckpt_name = f"{run_name}_ckpt.pt"
    ckpt = load_checkpoint(ckpt_name)

    model = make_model(n_qubits)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    start_epoch = 0
    history = []

    if ckpt is not None:
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        start_epoch = ckpt['epoch'] + 1
        history = ckpt['history']

    if start_epoch >= num_epochs:
        print(f"  '{run_name}' already completed. Final: Acc={history[-1]['accuracy']:.4f} F1={history[-1]['f1_macro']:.4f}")
        return history

    all_X = np.concatenate([X for X, y in train_clients])
    all_y = np.concatenate([y for X, y in train_clients])
    train_loader = DataLoader(ECGDataset(all_X, all_y), batch_size=128, shuffle=True)
    test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)
    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)

    for epoch in range(start_epoch, num_epochs):
        t0 = time.time()
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        acc, f1 = evaluate(model, test_loader)
        elapsed = time.time() - t0
        history.append({'epoch': epoch, 'accuracy': acc, 'f1_macro': f1})
        print(f"[{run_name}] Epoch {epoch+1}/{num_epochs} - Acc: {acc:.4f}  F1: {f1:.4f}  ({elapsed:.1f}s)")

        save_checkpoint({'epoch': epoch, 'model_state': model.state_dict(),
                          'optimizer_state': optimizer.state_dict(), 'history': history}, ckpt_name)

    return history

# ---------------------------------------------------------------------------
# Run: 4 qubits, then 8 qubits, for both Quantum-FL and Centralized-Quantum
# ---------------------------------------------------------------------------
results = {}

for n_qubits in [4, 8]:
    print(f"\n{'='*60}\nQUBIT COUNT = {n_qubits}\n{'='*60}")

    print(f"\n--- Quantum-FL, {n_qubits} qubits ---")
    hist_fl = train_federated_qubits(n_qubits, run_name=f"quantum_fl_qubits{n_qubits}")
    results[f'quantum_fl_qubits{n_qubits}'] = hist_fl[-1]

    print(f"\n--- Centralized-Quantum, {n_qubits} qubits ---")
    hist_c = train_centralized_qubits(n_qubits, run_name=f"centralized_quantum_qubits{n_qubits}")
    results[f'centralized_quantum_qubits{n_qubits}'] = hist_c[-1]

print(f"\n{'='*60}\nQUBIT ABLATION SUMMARY (Configuration B protocol)\n{'='*60}")
print(f"{'Variant':<35}{'Accuracy':<12}{'Macro-F1':<12}")
print(f"{'Quantum-FL (4 qubits)':<35}{results['quantum_fl_qubits4']['accuracy']:<12.4f}{results['quantum_fl_qubits4']['f1_macro']:<12.4f}")
print(f"{'Quantum-FL (6 qubits, existing)':<35}{'0.9257':<12}{'0.4361':<12}")
print(f"{'Quantum-FL (8 qubits)':<35}{results['quantum_fl_qubits8']['accuracy']:<12.4f}{results['quantum_fl_qubits8']['f1_macro']:<12.4f}")
print(f"{'Centralized-Quantum (4 qubits)':<35}{results['centralized_quantum_qubits4']['accuracy']:<12.4f}{results['centralized_quantum_qubits4']['f1_macro']:<12.4f}")
print(f"{'Centralized-Quantum (6, existing)':<35}{'0.9346':<12}{'0.7031':<12}")
print(f"{'Centralized-Quantum (8 qubits)':<35}{results['centralized_quantum_qubits8']['accuracy']:<12.4f}{results['centralized_quantum_qubits8']['f1_macro']:<12.4f}")

import json
with open(os.path.join(BASE_DIR, 'results', 'qubit_ablation_summary.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved summary to results/qubit_ablation_summary.json")
