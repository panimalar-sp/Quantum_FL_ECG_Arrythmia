# Run order

The order in which the experiments were run, with the commands. All cells
assume Colab with Drive mounted, `BASE = '/content/drive/MyDrive/quantum_fl_ecg'`,
and the contents of `src/` copied to `BASE/src`. Runs write checkpoints to
Drive and resume after an interruption. Clear the environment between steps
(helper at the end), otherwise settings from one step leak into the next.

| Step | Purpose | Cost |
|---|---|---|
| 0. Integrity and environment | Check splits, record versions | minutes |
| 1. Main federated runs, seeds 42 to 47 | 9 runs per seed | about 1.5 h per seed on CPU |
| 2. Validation-only tuning | Learning rate, oversampling scale | 2 variants per setting |
| 3. Additional seeds 48 to 51 | Same protocol, fresh partitions | 9 runs per seed |
| 4. Factorial ablation | Weighting x oversampling | 36 runs |
| 5. Architecture controls | Low-rank Classical12, quantum without entanglement | 18 runs per seed |
| 6. Centralized runs | All ten seeds, three variants | 3 runs per seed |
| 7. Local-epoch and initialization variance | Sensitivity checks | see `logs/` |
| 8. Export and statistics | Predictions, tables | minutes |

A quantum run takes about 50 minutes at Configuration B, a Classical42 run
about 15 minutes, on a CPU runtime.

## Step 0: integrity and environment (no training)
```python
import os; os.environ['QFL_ECG_BASE_DIR'] = BASE
exec(open(f'{BASE}/src/verify_split_integrity.py').read())
exec(open(f'{BASE}/src/capture_environment.py').read())   # environment.json, requirements.lock.txt
```
Results from v6 seed 43 report a failure here by design (see `CORRECTIONS.md`).

## Step 1: main federated runs
```python
os.environ.update(QFL_TAG='v7', QFL_SEEDS='43,45,46,47', QFL_CENT_SEEDS='')
exec(open(f'{BASE}/src/rerun_v7.py').read())
```
Seeds 42 and 44 come from the v6 runs, which `rerun_v7.py` reproduces
exactly.

## Step 2: validation-only tuning
Selection reads only `best_val_f1`.
```python
import itertools
for lr, sc in itertools.product(['0.002', '0.005', '0.01'], ['1']):   # full grid: sc in ['0.5','1','2']
    os.environ.update(QFL_TAG=f'tune_lr{lr}_os{sc}', QFL_SEEDS='42,43,44', QFL_CONFIGS='C',
                      QFL_VARIANTS='quantum,classical42', QFL_CENT_SEEDS='',
                      QFL_FL_LR=lr, QFL_OS_SCALE=sc)
    exec(open(f'{BASE}/src/rerun_v7.py').read())
for k in ('QFL_FL_LR', 'QFL_OS_SCALE'): os.environ.pop(k, None)
exec(open(f'{BASE}/src/select_hyperparameters.py').read())
```
Validation is a single recording per client, so it is noisy. Compare the
whole ranking, not only the winner.

## Step 3: seeds 48 to 51
```python
os.environ.update(QFL_TAG='v7_fed2', QFL_SEEDS='48,49,50,51', QFL_CENT_SEEDS='')
exec(open(f'{BASE}/src/rerun_v7.py').read())
```

## Step 4: factorial ablation (resume-safe)
```python
os.environ['QFL_SEEDS'] = '42,43,44'
exec(open(f'{BASE}/src/factorial_ablation_v7.py').read())
```

## Step 5: architecture controls
`classical12_lowrank` is a 6-1-6 bottleneck with 12 parameters and
cross-feature mixing. `quantum_noent` is the same circuit without the CNOT
ring.
```python
os.environ.update(QFL_TAG='v7_arch', QFL_SEEDS='42,43,44,45,46,47,48,49',
                  QFL_VARIANTS='classical12_lowrank,quantum_noent', QFL_CENT_SEEDS='')
exec(open(f'{BASE}/src/rerun_v7.py').read())
```
The frozen-circuit and direct-input controls (`v7_ctrl_frozen`,
`v7_ctrl_direct`) are described in section 5 of `README.md`.

## Step 6: centralized runs
```python
os.environ.update(QFL_TAG='v7_cent', QFL_SEEDS='42,43,44,45,46,47', QFL_VARIANTS='',
                  QFL_CENT_SEEDS='42,43,44,45,46,47',
                  QFL_CENT_VARIANTS='quantum,classical42,classical12')
exec(open(f'{BASE}/src/rerun_v7.py').read())
os.environ.update(QFL_TAG='v7_cent2', QFL_SEEDS='48,49,50,51', QFL_CENT_SEEDS='48,49,50,51')
exec(open(f'{BASE}/src/rerun_v7.py').read())
```

## Step 7: sensitivity runs
`v7_ep2` varies the number of local epochs through `QFL_LOCAL_EPOCHS`.
`v7_var1` and `v7_var2` fix the data partition and change only the weight
initialization through `QFL_INIT_SEED`. The exact settings of each run are
printed at the top of its log in `logs/`.

## Step 8: export and statistics
```python
os.system(f'python {BASE}/src/export_predictions.py')      # per-beat predictions, checked against stored confusion matrices
os.system(f'python {BASE}/src/compute_statistics_v7.py')   # CIs, Cohen's dz, seed-clustered bootstrap, baseline
```

## Reset between steps
```python
for k in [k for k in os.environ if k.startswith('QFL_') and k != 'QFL_ECG_BASE_DIR']: os.environ.pop(k)
```
