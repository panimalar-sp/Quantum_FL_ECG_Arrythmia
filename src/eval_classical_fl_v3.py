"""
Reload the Configuration B (v3) Classical-FL checkpoint and evaluate it on the
held-out test set, to obtain its confusion matrix for direct comparison against
the Quantum-FL Configuration B confusion matrix already reported in the paper.

Upload this file to Colab and run with:
    exec(open('/content/drive/MyDrive/quantum_fl_ecg/eval_classical_fl_v3.py').read())

This rebuilds the exact same data pipeline (same seed, same partitioning, same
test split) used when classical_fl_v3 was originally trained, so the test set
here is identical to the one used for the Quantum-FL Configuration B numbers
already in the manuscript. It does NOT retrain anything - it only loads the
saved checkpoint and evaluates it once.
"""

import os
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import wfdb
import pennylane as qml
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

import os as _os
BASE_DIR = (_os.environ.get('QFL_ECG_BASE_DIR') or (_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if '__file__' in globals() else _os.getcwd()))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')

# ---------------------------------------------------------------------------
# Rebuild the exact same preprocessed dataset (loads from cache, no reprocessing)
# ---------------------------------------------------------------------------
CACHE_FILE = os.path.join(DATA_DIR, 'processed_beats.pkl')
with open(CACHE_FILE, 'rb') as f:
    patient_data = pickle.load(f)
print(f"Loaded {len(patient_data)} cached patients")

RECORDS = ['100','101','103','105','106','108','109','111','112','113','114','115','116',
           '117','118','119','121','122','123','124','200','201','202','203','205','207',
           '208','209','210','212','213','214','215','217','219','220','221','222','223',
           '228','230','231','232','233','234']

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
        clients.append((np.concatenate(X_list), np.concatenate(y_list)))
    return clients

def split_train_test(clients, test_ratio=0.2):
    """Matches the ORIGINAL v3 split function (test set only, no validation split -
    Configuration B pre-dates the validation-based protocol introduced in Configuration C)."""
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

clients = partition_clients(patient_data)
train_clients, (test_X, test_y) = split_train_test(clients)
print(f"Reconstructed test set: {len(test_X)} beats (should match the Quantum-FL Config B test set size)")

# ---------------------------------------------------------------------------
# Model definition (must match the architecture used to train classical_fl_v3)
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

class ECGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]

# ---------------------------------------------------------------------------
# Load the saved Configuration B Classical-FL checkpoint
# ---------------------------------------------------------------------------
ckpt_path = os.path.join(CHECKPOINT_DIR, 'classical_fl_v3_ckpt.pt')
ckpt = torch.load(ckpt_path, map_location='cpu')

model = HybridECGNet(use_quantum=False)
model.load_state_dict(ckpt['model_state'])
model.eval()
print(f"Loaded checkpoint from round {ckpt.get('round', 'unknown')}")

# ---------------------------------------------------------------------------
# Evaluate on the test set
# ---------------------------------------------------------------------------
test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)
preds, targets = [], []
with torch.no_grad():
    for xb, yb in test_loader:
        out = model(xb)
        preds.extend(out.argmax(1).tolist())
        targets.extend(yb.tolist())

acc = accuracy_score(targets, preds)
f1 = f1_score(targets, preds, average='macro')
precision = precision_score(targets, preds, average=None, labels=[0,1,2,3,4], zero_division=0)
recall = recall_score(targets, preds, average=None, labels=[0,1,2,3,4], zero_division=0)
f1_per_class = f1_score(targets, preds, average=None, labels=[0,1,2,3,4], zero_division=0)
cm = confusion_matrix(targets, preds, labels=[0,1,2,3,4])

class_names = ['N', 'S', 'V', 'F', 'Q']

print(f"\n=== Classical-FL, Configuration B ===")
print(f"Test Accuracy: {acc:.4f}")
print(f"Test Macro-F1: {f1:.4f}")
print(f"\nPer-class metrics:")
print(f"{'Class':<6}{'Precision':<12}{'Recall':<12}{'F1':<12}")
for i, c in enumerate(class_names):
    print(f"{c:<6}{precision[i]:<12.3f}{recall[i]:<12.3f}{f1_per_class[i]:<12.3f}")

print(f"\nConfusion matrix (rows=true, cols=predicted, order N,S,V,F,Q):")
print(cm)

# ---------------------------------------------------------------------------
# Plot and save the confusion matrix (same style as the Quantum-FL figure)
# ---------------------------------------------------------------------------
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

fig, ax = plt.subplots(figsize=(5.6, 5.6))
im = ax.imshow(cm, cmap='Blues', norm=mcolors.LogNorm(vmin=1, vmax=cm.max()))
ax.set_xticks(range(5)); ax.set_xticklabels(class_names, fontsize=11)
ax.set_yticks(range(5)); ax.set_yticklabels(class_names, fontsize=11)
ax.set_xlabel('Predicted', fontsize=10.5)
ax.set_ylabel('True', fontsize=10.5)
ax.set_title(f'Classical-FL confusion matrix\n(Configuration B, Acc={acc:.3f}, F1={f1:.3f})', fontsize=11.5)

row_sums = cm.sum(axis=1, keepdims=True)
for i in range(5):
    for j in range(5):
        val = cm[i, j]
        pct = val / row_sums[i, 0] * 100 if row_sums[i, 0] > 0 else 0
        color = 'white' if val > cm.max() ** 0.5 else 'black'
        ax.text(j, i, f"{val}\n({pct:.1f}%)", ha='center', va='center', fontsize=8.3, color=color)

plt.tight_layout()
out_path = os.path.join(BASE_DIR, 'results', 'confusion_matrix_classical_fl_configB.png')
plt.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
plt.show()
print(f"\nSaved confusion matrix to: {out_path}")
