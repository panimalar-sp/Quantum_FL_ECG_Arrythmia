"""
Full results extraction across all 4 variants x 3 configurations (12 total),
reloading already-trained checkpoints. NO RETRAINING happens in this script -
it only evaluates saved models on the shared held-out test set and extracts
convergence history from the checkpoints' saved training logs.

Upload to your quantum_fl_ecg Drive folder and run with:
    exec(open('/content/drive/MyDrive/quantum_fl_ecg/extract_all_results.py').read())

Outputs (all saved under results/full_extraction/):
    - summary_all_12.csv           : accuracy, macro-F1, per-class P/R/F1 for all 12 combos
    - confusion_matrix_<combo>.png : confusion matrix figure for each of the 12 combos
    - convergence_<config>.png     : convergence curves per configuration (federated variants)
    - communication_efficiency.csv : rounds-to-90%-of-final-F1 for each federated variant/config
"""

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pennylane', 'wfdb'])

import os, json, csv
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pennylane as qml
import random
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

import os as _os
BASE_DIR = (_os.environ.get('QFL_ECG_BASE_DIR') or (_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))) if '__file__' in globals() else _os.getcwd()))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')
OUT_DIR = os.path.join(BASE_DIR, 'results', 'full_extraction')
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Reconstruct the shared test set (identical across all 3 configurations -
# only the TRAINING split differs between configs; test_ratio=0.2, seed=42
# applied directly to per-client data was used in every config)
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

def get_shared_test_set(clients, test_ratio=0.2):
    test_X_list, test_y_list = [], []
    for X, y in clients:
        _, Xte, _, yte = train_test_split(X, y, test_size=test_ratio, stratify=y, random_state=SEED)
        test_X_list.append(Xte); test_y_list.append(yte)
    return np.concatenate(test_X_list), np.concatenate(test_y_list)

clients = partition_clients(patient_data)
test_X, test_y = get_shared_test_set(clients)
print(f"Shared test set reconstructed: {len(test_X)} beats")

# ---------------------------------------------------------------------------
# Model definition (identical across all configs)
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

test_loader = DataLoader(ECGDataset(test_X, test_y), batch_size=256)
CLASS_NAMES = ['N', 'S', 'V', 'F', 'Q']

# ---------------------------------------------------------------------------
# Checkpoint map: config -> variant -> (checkpoint filename, use_quantum)
# ---------------------------------------------------------------------------
CONFIGS = {
    'A': {
        'quantum_fl':            ('quantum_fl_ckpt.pt', True),
        'classical_fl':          ('classical_fl_ckpt.pt', False),
        'centralized_classical': ('centralized_classical_ckpt.pt', False),
        'centralized_quantum':   ('centralized_quantum_ckpt.pt', True),
    },
    'B': {
        'quantum_fl':            ('quantum_fl_v3_ckpt.pt', True),
        'classical_fl':          ('classical_fl_v3_ckpt.pt', False),
        'centralized_classical': ('centralized_classical_v3_ckpt.pt', False),
        'centralized_quantum':   ('centralized_quantum_v3_ckpt.pt', True),
    },
    'C': {
        'quantum_fl':            ('quantum_fl_v5_ckpt.pt', True),
        'classical_fl':          ('classical_fl_v5_ckpt.pt', False),
        'centralized_classical': ('centralized_classical_v5_ckpt.pt', False),
        'centralized_quantum':   ('centralized_quantum_v5_ckpt.pt', True),
    },
}

# ---------------------------------------------------------------------------
# Evaluate one checkpoint: returns metrics dict + confusion matrix
# ---------------------------------------------------------------------------
def evaluate_checkpoint(ckpt_path, use_quantum):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    model = HybridECGNet(use_quantum=use_quantum)
    state = ckpt.get('best_state', None) or ckpt['model_state']
    model.load_state_dict(state)
    model.eval()

    preds, targets = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            out = model(xb)
            preds.extend(out.argmax(1).tolist())
            targets.extend(yb.tolist())

    acc = accuracy_score(targets, preds)
    f1_macro = f1_score(targets, preds, average='macro')
    precision = precision_score(targets, preds, average=None, labels=[0,1,2,3,4], zero_division=0)
    recall = recall_score(targets, preds, average=None, labels=[0,1,2,3,4], zero_division=0)
    f1_per_class = f1_score(targets, preds, average=None, labels=[0,1,2,3,4], zero_division=0)
    cm = confusion_matrix(targets, preds, labels=[0,1,2,3,4])

    return {
        'accuracy': acc, 'f1_macro': f1_macro,
        'precision': precision.tolist(), 'recall': recall.tolist(), 'f1_per_class': f1_per_class.tolist(),
        'confusion_matrix': cm.tolist(), 'history': ckpt.get('history', []),
        'checkpoint_round_or_epoch': ckpt.get('round', ckpt.get('epoch', None)),
        'best_val_f1': ckpt.get('best_val_f1', None),
    }

# ---------------------------------------------------------------------------
# Run extraction across all 12 combinations
# ---------------------------------------------------------------------------
all_results = {}
csv_rows = []

for config_name, variants in CONFIGS.items():
    for variant_name, (ckpt_file, use_quantum) in variants.items():
        ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt_file)
        if not os.path.exists(ckpt_path):
            print(f"  [MISSING] {config_name} / {variant_name} -> {ckpt_file} not found, skipping")
            continue
        try:
            result = evaluate_checkpoint(ckpt_path, use_quantum)
        except Exception as e:
            print(f"  [ERROR] {config_name} / {variant_name}: {e}")
            continue

        key = f"{config_name}_{variant_name}"
        all_results[key] = result
        print(f"[{config_name} / {variant_name}] Acc={result['accuracy']:.4f}  F1={result['f1_macro']:.4f}  "
              f"(selected via {'validation' if result['best_val_f1'] else 'final round/epoch'})")

        csv_rows.append({
            'configuration': config_name, 'variant': variant_name,
            'accuracy': round(result['accuracy'], 4), 'macro_f1': round(result['f1_macro'], 4),
            **{f'precision_{c}': round(result['precision'][i], 4) for i, c in enumerate(CLASS_NAMES)},
            **{f'recall_{c}': round(result['recall'][i], 4) for i, c in enumerate(CLASS_NAMES)},
            **{f'f1_{c}': round(result['f1_per_class'][i], 4) for i, c in enumerate(CLASS_NAMES)},
        })

        # Save confusion matrix figure
        cm = np.array(result['confusion_matrix'])
        fig, ax = plt.subplots(figsize=(5, 5))
        im = ax.imshow(cm, cmap='Blues', norm=mcolors.LogNorm(vmin=1, vmax=max(cm.max(), 2)))
        ax.set_xticks(range(5)); ax.set_xticklabels(CLASS_NAMES)
        ax.set_yticks(range(5)); ax.set_yticklabels(CLASS_NAMES)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        ax.set_title(f'{variant_name} - Config {config_name}\nAcc={result["accuracy"]:.3f} F1={result["f1_macro"]:.3f}', fontsize=10)
        row_sums = cm.sum(axis=1, keepdims=True)
        for i in range(5):
            for j in range(5):
                pct = cm[i,j]/row_sums[i,0]*100 if row_sums[i,0] > 0 else 0
                color = 'white' if cm[i,j] > cm.max()**0.5 else 'black'
                ax.text(j, i, f"{cm[i,j]}\n({pct:.1f}%)", ha='center', va='center', fontsize=7.5, color=color)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f'confusion_matrix_{key}.png'), dpi=150, bbox_inches='tight', facecolor='white')
        plt.close(fig)

# ---------------------------------------------------------------------------
# Save consolidated CSV summary
# ---------------------------------------------------------------------------
csv_path = os.path.join(OUT_DIR, 'summary_all_12.csv')
if csv_rows:
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_rows[0].keys())
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nSaved summary CSV: {csv_path}")

# Save full JSON (includes confusion matrices, history)
json_path = os.path.join(OUT_DIR, 'full_results.json')
with open(json_path, 'w') as f:
    json.dump(all_results, f, indent=2)
print(f"Saved full JSON: {json_path}")

# ---------------------------------------------------------------------------
# Convergence curves per configuration (federated variants only)
# ---------------------------------------------------------------------------
for config_name in CONFIGS:
    qkey, ckey = f"{config_name}_quantum_fl", f"{config_name}_classical_fl"
    if qkey not in all_results or ckey not in all_results:
        continue
    q_hist = all_results[qkey]['history']
    c_hist = all_results[ckey]['history']
    if not q_hist or not c_hist:
        continue

    # handle both history formats: {'accuracy','f1_macro'} (A/B) or {'val_accuracy','val_f1_macro'} (C)
    def extract_f1(hist):
        return [h.get('f1_macro', h.get('val_f1_macro')) for h in hist]

    q_f1 = extract_f1(q_hist)
    c_f1 = extract_f1(c_hist)
    metric_label = 'Validation Macro-F1' if 'val_f1_macro' in q_hist[0] else 'Test Macro-F1 (monitored each round)'

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(range(1, len(q_f1)+1), q_f1, marker='o', markersize=3, label='Quantum-FL', color='#DD8452')
    ax.plot(range(1, len(c_f1)+1), c_f1, marker='s', markersize=3, label='Classical-FL', color='#4C72B0')
    ax.set_xlabel('Communication round')
    ax.set_ylabel(metric_label)
    ax.set_title(f'Convergence under Configuration {config_name}')
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f'convergence_config_{config_name}.png'), dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved convergence plot for Configuration {config_name}")

# ---------------------------------------------------------------------------
# Communication efficiency: rounds to reach 90% of final F1
# ---------------------------------------------------------------------------
comm_eff_rows = []
for config_name in CONFIGS:
    for variant_name in ['quantum_fl', 'classical_fl']:
        key = f"{config_name}_{variant_name}"
        if key not in all_results:
            continue
        hist = all_results[key]['history']
        if not hist:
            continue
        f1_series = [h.get('f1_macro', h.get('val_f1_macro')) for h in hist]
        final_f1 = f1_series[-1]
        threshold = 0.9 * final_f1
        rounds_to_90 = next((i+1 for i, v in enumerate(f1_series) if v >= threshold), None)
        comm_eff_rows.append({
            'configuration': config_name, 'variant': variant_name,
            'final_f1': round(final_f1, 4), 'rounds_to_90pct_of_final': rounds_to_90,
            'total_rounds': len(f1_series)
        })
        print(f"[{config_name}/{variant_name}] reached 90% of final F1 ({final_f1:.4f}) at round {rounds_to_90}/{len(f1_series)}")

comm_eff_path = os.path.join(OUT_DIR, 'communication_efficiency.csv')
if comm_eff_rows:
    with open(comm_eff_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=comm_eff_rows[0].keys())
        writer.writeheader()
        writer.writerows(comm_eff_rows)
    print(f"\nSaved communication efficiency CSV: {comm_eff_path}")

print(f"\nAll outputs saved under: {OUT_DIR}")
print("Done. No models were retrained - this only evaluated existing checkpoints.")
