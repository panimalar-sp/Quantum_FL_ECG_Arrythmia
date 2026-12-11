"""
Multi-seed variance check for the core Configuration B comparison
(Quantum-FL vs Classical-FL). Reruns the FULL pipeline (patient partitioning,
train/test split, model initialization) with seeds 43 and 44, under the exact
same Configuration B protocol used for your existing seed-42 results
(Quantum-FL: Acc=0.9257, F1=0.4361; Classical-FL: Acc=0.8799, F1=0.3147).

Deliberately varies the ENTIRE pipeline per seed (not just model init) -
this captures both data-partitioning variance and optimization variance,
which is what "run-to-run variance" should mean for this comparison.

Upload to your quantum_fl_ecg Drive folder and run with:
    exec(open('/content/drive/MyDrive/quantum_fl_ecg/seed_variance.py').read())

Resume-safe: checkpoints saved after every round to Drive, per seed.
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
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # not running in Colab; BASE_DIR below is used as-is

import os as _os
BASE_DIR = (_os.environ.get('QFL_ECG_BASE_DIR') or (_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if '__file__' in globals() else _os.getcwd()))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

with open(os.path.join(DATA_DIR, 'processed_beats.pkl'), 'rb') as f:
    patient_data = pickle.load(f)

NUM_CLIENTS = 5
N_QUBITS = 6
N_QLAYERS = 2

# ---------------------------------------------------------------------------
# Everything below is parameterized by SEED - the whole pipeline (partition,
# split, model init) is reseeded for each run, not just model weights.
# ---------------------------------------------------------------------------
def partition_clients(patient_data, seed, num_clients=NUM_CLIENTS):
    rng = random.Random(seed)
    patient_ids = list(patient_data.keys())
    rng.shuffle(patient_ids)
    groups = np.array_split(patient_ids, num_clients)
    clients = []
    for group in groups:
        X_list, y_list = [], []
        for pid in group:
            beats, labels = patient_data[pid]
            X_list.append(beats); y_list.append(labels)
        clients.append((np.concatenate(X_list), np.concatenate(y_list)))
    return clients

def split_train_test(clients, seed, test_ratio=0.2):
    train_clients, test_X_list, test_y_list = [], [], []
    for X, y in clients:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_ratio, stratify=y, random_state=seed)
        train_clients.append((Xtr, ytr))
        test_X_list.append(Xte); test_y_list.append(yte)
    return train_clients, (np.concatenate(test_X_list), np.concatenate(test_y_list))

class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

def make_model(use_quantum):
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(N_QUBITS))
        qml.BasicEntanglerLayers(weights, wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    weight_shapes = {"weights": (N_QLAYERS, N_QUBITS)}

    class HybridECGNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, 16, kernel_size=7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(16, 32, kernel_size=5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
                nn.AdaptiveAvgPool1d(1)
            )
            self.reduce = nn.Linear(32, N_QUBITS)
            if use_quantum:
                self.qlayer = qml.qnn.TorchLayer(circuit, weight_shapes)
            else:
                self.qlayer = nn.Sequential(nn.Linear(N_QUBITS, N_QUBITS), nn.Tanh())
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

def train_federated_seed(seed, use_quantum, train_clients, test_X, test_y,
                          num_rounds=20, local_epochs=3, lr=0.005, run_name="quantum_fl"):
    ckpt_name = f"{run_name}_ckpt.pt"
    ckpt = load_checkpoint(ckpt_name)

    global_model = make_model(use_quantum)
    start_round = 0
    history = []

    if ckpt is not None:
        global_model.load_state_dict(ckpt['model_state'])
        start_round = ckpt['round'] + 1
        history = ckpt['history']

    if start_round >= num_rounds:
        print(f"  '{run_name}' already completed. Final: Acc={history[-1]['accuracy']:.4f} F1={history[-1]['f1_macro']:.4f}")
        return history[-1]['accuracy'], history[-1]['f1_macro']

    all_train_y = np.concatenate([y for X, y in train_clients])
    class_counts = np.clip(np.bincount(all_train_y, minlength=5).astype(np.float32), 1, None)
    sqrt_inv_freq = np.sqrt(1.0 / class_counts)
    class_weights = torch.tensor(sqrt_inv_freq / sqrt_inv_freq.sum() * 5, dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)

    for rnd in range(start_round, num_rounds):
        t0 = time.time()
        client_states, client_sizes = [], []
        for X, y in train_clients:
            local_model = make_model(use_quantum)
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

    return history[-1]['accuracy'], history[-1]['f1_macro']

# ---------------------------------------------------------------------------
# Run seeds 43 and 44 for both Quantum-FL and Classical-FL
# ---------------------------------------------------------------------------
results = {
    42: {'quantum_fl': {'accuracy': 0.9257, 'f1_macro': 0.4361},
         'classical_fl': {'accuracy': 0.8799, 'f1_macro': 0.3147}}  # existing result
}

for seed in [43, 44]:
    print(f"\n{'='*60}\nSEED = {seed}\n{'='*60}")
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    clients = partition_clients(patient_data, seed)
    train_clients, (test_X, test_y) = split_train_test(clients, seed)
    print(f"Seed {seed} test set: {len(test_X)} beats")

    results[seed] = {}
    for variant_name, use_quantum in [('quantum_fl', True), ('classical_fl', False)]:
        print(f"\n--- {variant_name}, seed {seed} ---")
        acc, f1 = train_federated_seed(
            seed, use_quantum, train_clients, test_X, test_y,
            run_name=f"{variant_name}_seed{seed}"
        )
        results[seed][variant_name] = {'accuracy': acc, 'f1_macro': f1}

# ---------------------------------------------------------------------------
# Summary: mean +/- std across all 3 seeds
# ---------------------------------------------------------------------------
print(f"\n{'='*60}\nSEED VARIANCE SUMMARY (Configuration B, 3 seeds: 42, 43, 44)\n{'='*60}")

for variant_name in ['quantum_fl', 'classical_fl']:
    accs = [results[s][variant_name]['accuracy'] for s in [42, 43, 44]]
    f1s = [results[s][variant_name]['f1_macro'] for s in [42, 43, 44]]
    print(f"\n{variant_name}:")
    for s in [42, 43, 44]:
        print(f"  seed {s}: Acc={results[s][variant_name]['accuracy']:.4f}  F1={results[s][variant_name]['f1_macro']:.4f}")
    print(f"  MEAN +/- STD: Acc={np.mean(accs):.4f} +/- {np.std(accs):.4f}   F1={np.mean(f1s):.4f} +/- {np.std(f1s):.4f}")

q_f1s = [results[s]['quantum_fl']['f1_macro'] for s in [42, 43, 44]]
c_f1s = [results[s]['classical_fl']['f1_macro'] for s in [42, 43, 44]]
gaps = [q - c for q, c in zip(q_f1s, c_f1s)]
print(f"\nDelta F1 (Quantum - Classical) per seed: {[round(g,4) for g in gaps]}")
print(f"Mean gap: {np.mean(gaps):.4f} +/- {np.std(gaps):.4f}")

with open(os.path.join(BASE_DIR, 'results', 'seed_variance_summary.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to results/seed_variance_summary.json")
