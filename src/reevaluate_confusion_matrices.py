"""
Re-evaluation only: reloads every checkpoint from the corrected pipeline
(checkpoints_v6) and computes full confusion matrices and per-class
precision/recall/F1 for all 27 federated runs and 6 centralized runs.

NO TRAINING HAPPENS IN THIS SCRIPT. It only:
  1. Reconstructs the exact corrected test set for each seed (subject-merged,
     recording-level split, identical logic to the training script), and
  2. Loads each checkpoint's best_state (the validation-selected model) and
     evaluates it once on that seed's test set.

This fills the per-class / confusion-matrix gap left by the corrected
training script, which only logged aggregate accuracy and macro-F1 per
round and did not save predictions.

Upload to your quantum_fl_ecg Drive folder and run with:
    exec(open('/content/drive/MyDrive/quantum_fl_ecg/reevaluate_confusion_matrices.py').read())

Should take a few minutes total (pure forward passes, no backprop, no
communication rounds).
"""

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pennylane', 'wfdb'])

import os, pickle, random, json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pennylane as qml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

try:
    from google.colab import drive
    drive.mount('/content/drive')
except ImportError:
    pass  # not running in Colab; BASE_DIR below is used as-is

import os as _os
BASE_DIR = (_os.environ.get('QFL_ECG_BASE_DIR') or (_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if '__file__' in globals() else _os.getcwd()))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints_v6')
OUT_DIR = os.path.join(BASE_DIR, 'results_v6', 'confusion_matrices')
os.makedirs(OUT_DIR, exist_ok=True)

with open(os.path.join(DATA_DIR, 'processed_beats.pkl'), 'rb') as f:
    patient_data = pickle.load(f)
print(f"Loaded {len(patient_data)} cached recordings")

N_QUBITS = 6
N_QLAYERS = 2
NUM_CLIENTS = 5
CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']

# ---------------------------------------------------------------------------
# Identical corrected-pipeline dataset reconstruction (must match the
# training script exactly so the test set is the same one each model
# was actually evaluated against).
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

    def gather(rec_list):
        X_list, y_list = [], []
        for r in rec_list:
            X, y = patient_data[r]
            X_list.append(X); y_list.append(y)
        if not X_list:
            return np.empty((0, 300), dtype=np.float32), np.empty((0,), dtype=np.int64)
        return np.concatenate(X_list), np.concatenate(y_list)

    test_X, test_y = gather(test_recs)
    return test_X, test_y

def build_test_set_for_seed(seed):
    client_records = partition_clients_subject_disjoint(SUBJECT_UNITS, seed)
    test_parts = []
    for records in client_records:
        teX, teY = split_client_by_recording(records, patient_data, seed)
        test_parts.append((teX, teY))
    test_X = np.concatenate([t[0] for t in test_parts])
    test_y = np.concatenate([t[1] for t in test_parts])
    return test_X, test_y

# ---------------------------------------------------------------------------
# Model factory (identical to training script)
# ---------------------------------------------------------------------------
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

class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

def evaluate_full(model, loader):
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            out = model(xb)
            preds.extend(out.argmax(1).tolist())
            targets.extend(yb.tolist())
    acc = accuracy_score(targets, preds)
    f1_macro = f1_score(targets, preds, average='macro', zero_division=0)
    precision = precision_score(targets, preds, average=None, labels=[0,1,2,3,4], zero_division=0)
    recall = recall_score(targets, preds, average=None, labels=[0,1,2,3,4], zero_division=0)
    f1_per_class = f1_score(targets, preds, average=None, labels=[0,1,2,3,4], zero_division=0)
    cm = confusion_matrix(targets, preds, labels=[0,1,2,3,4])
    return {
        'accuracy': acc, 'f1_macro': f1_macro,
        'precision': precision.tolist(), 'recall': recall.tolist(),
        'f1_per_class': f1_per_class.tolist(), 'confusion_matrix': cm.tolist()
    }

def plot_confusion_matrix(cm, title, out_path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(cm, cmap='Blues', norm=mcolors.LogNorm(vmin=1, vmax=max(cm.max(), 2)))
    ax.set_xticks(range(5)); ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticks(range(5)); ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    ax.set_title(title, fontsize=10)
    row_sums = cm.sum(axis=1, keepdims=True)
    for i in range(5):
        for j in range(5):
            pct = cm[i,j]/row_sums[i,0]*100 if row_sums[i,0] > 0 else 0
            color = 'white' if cm[i,j] > cm.max()**0.5 else 'black'
            ax.text(j, i, f"{cm[i,j]}\n({pct:.1f}%)", ha='center', va='center', fontsize=7.5, color=color)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)

# ---------------------------------------------------------------------------
# Run: reload every federated and centralized checkpoint, evaluate once
# ---------------------------------------------------------------------------
CONFIGS = ['A', 'B', 'C']
SEEDS = [42, 43, 44]
FEDERATED_VARIANTS = ['quantum', 'classical42', 'classical12']
CENTRALIZED_VARIANTS = ['quantum', 'classical42']
CENTRALIZED_SEEDS = [42]

all_results = {}
test_sets_cache = {}

for seed in SEEDS:
    if seed not in test_sets_cache:
        test_X, test_y = build_test_set_for_seed(seed)
        test_sets_cache[seed] = (test_X, test_y)
        print(f"Seed {seed} test set reconstructed: {len(test_y)} beats")

for seed in SEEDS:
    test_X, test_y = test_sets_cache[seed]
    test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)

    for cfg in CONFIGS:
        for variant in FEDERATED_VARIANTS:
            run_name = f"{variant}_cfg{cfg}_seed{seed}"
            ckpt_path = os.path.join(CHECKPOINT_DIR, f"{run_name}_ckpt.pt")
            if not os.path.exists(ckpt_path):
                print(f"  [MISSING] {run_name}")
                continue
            ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
            model = make_model(variant)
            state = ckpt.get('best_state', None) or ckpt['model_state']
            model.load_state_dict(state)
            result = evaluate_full(model, test_loader)
            all_results[run_name] = result
            print(f"[{run_name}] Acc={result['accuracy']:.4f}  F1={result['f1_macro']:.4f}")
            plot_confusion_matrix(
                result['confusion_matrix'],
                f"{variant} - Config {cfg} - seed {seed}\nAcc={result['accuracy']:.3f} F1={result['f1_macro']:.3f}",
                os.path.join(OUT_DIR, f"cm_{run_name}.png")
            )

        if seed in CENTRALIZED_SEEDS:
            for variant in CENTRALIZED_VARIANTS:
                run_name = f"{variant}_cent_cfg{cfg}_seed{seed}"
                ckpt_path = os.path.join(CHECKPOINT_DIR, f"{run_name}_ckpt.pt")
                if not os.path.exists(ckpt_path):
                    print(f"  [MISSING] {run_name}")
                    continue
                ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                model = make_model(variant)
                state = ckpt.get('best_state', None) or ckpt['model_state']
                model.load_state_dict(state)
                result = evaluate_full(model, test_loader)
                all_results[run_name] = result
                print(f"[{run_name}] Acc={result['accuracy']:.4f}  F1={result['f1_macro']:.4f}")
                plot_confusion_matrix(
                    result['confusion_matrix'],
                    f"{variant} centralized - Config {cfg} - seed {seed}\nAcc={result['accuracy']:.3f} F1={result['f1_macro']:.3f}",
                    os.path.join(OUT_DIR, f"cm_{run_name}.png")
                )

# ---------------------------------------------------------------------------
# Save consolidated results and a compact per-class summary CSV
# ---------------------------------------------------------------------------
with open(os.path.join(OUT_DIR, 'full_results_with_confusion.json'), 'w') as f:
    json.dump(all_results, f, indent=2)

import csv
csv_path = os.path.join(OUT_DIR, 'per_class_summary.csv')
with open(csv_path, 'w', newline='') as f:
    fieldnames = ['run', 'accuracy', 'f1_macro'] + [f'precision_{c}' for c in CLASS_NAMES] + \
                 [f'recall_{c}' for c in CLASS_NAMES] + [f'f1_{c}' for c in CLASS_NAMES]
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    for run_name, r in all_results.items():
        row = {'run': run_name, 'accuracy': round(r['accuracy'],4), 'f1_macro': round(r['f1_macro'],4)}
        for i, c in enumerate(CLASS_NAMES):
            row[f'precision_{c}'] = round(r['precision'][i], 4)
            row[f'recall_{c}'] = round(r['recall'][i], 4)
            row[f'f1_{c}'] = round(r['f1_per_class'][i], 4)
        writer.writerow(row)

print(f"\nDone. {len(all_results)} runs evaluated.")
print(f"Confusion matrix images, full JSON, and per-class CSV saved to:\n  {OUT_DIR}")
