# Quantum feature extraction in federated learning for ECG arrhythmia classification

Code, run logs and machine-readable results for the manuscript *An Evaluation of Robustness in Quantum Feature Extraction for Federated ECG Arrhythmia Classification Across Class-Imbalance Handling Strategies*.

The study compares a hybrid model whose intermediate feature-transformation
block is a six-qubit variational quantum circuit (Quantum-FL) with two
parameter-matched classical blocks (Classical42-FL, Classical12-FL), trained by
federated averaging (FedAvg) on five simulated clients built from the MIT-BIH
Arrhythmia Database. The quantum circuit is simulated classically on a CPU; no
quantum hardware is involved. Each comparison is repeated over ten random
partitions of the data, under three class-imbalance configurations, and the
same models are also trained centrally for reference.

This README explains what the experiments are, how the code is organised, which
file produces which table or figure in the manuscript, and how to rerun
everything.

---

## 1. What is being tested

**Task.** Beat-level classification of single-lead ECG into the five AAMI
classes: N (normal and bundle-branch), S (supraventricular ectopic),
V (ventricular ectopic), F (fusion) and Q (paced/unclassifiable). The classes
are strongly imbalanced: N makes up about 88% of beats and class Q only about 1,800
beats, almost all from one paced recording (217).

**Models.** All variants share the same pipeline,

```
beat (300 samples) -> Conv1d(1->16, k=7) -> ReLU -> MaxPool
                   -> Conv1d(16->32, k=5) -> ReLU -> MaxPool -> global average pool
                   -> Linear(32 -> 6) -> tanh x pi
                   -> [ six-feature transformation block ]
                   -> Linear(6 -> 5)
```

and differ only in the six-feature block:

| Variant | Block | Trainable parameters in the block |
|---|---|---|
| `quantum` (Quantum-FL) | angle embedding, two `BasicEntanglerLayers` (RX rotations plus a CNOT ring), Pauli-Z read-out on six qubits | 12 |
| `classical42` (Classical42-FL) | `Linear(6,6)` + tanh | 42 |
| `classical12` (Classical12-FL) | per-feature scale and bias + tanh (diagonal affine) | 12 |

Further controls, used to ask what the circuit contributes:

| Control | Description |
|---|---|
| `quantum_noent` | same encoding and 12 parameters, CNOT ring removed |
| `classical12_lowrank` | 6 -> 1 -> 6 bottleneck, 12 parameters, with cross-feature mixing |
| Quantum-Frozen | circuit kept, rotation angles fixed at their random initial values |
| Classical-Direct | no intermediate block; the six-dimensional representation goes straight to the classifier |

**Federated protocol.** Five clients, 20 communication rounds, FedAvg with
weights proportional to the number of local training beats (counted after oversampling where it is used). Each client trains
a local copy with Adam (learning rate 0.005, batch size 64, gradient-norm clip
1.0). The pooled validation set (one validation recording per client) is used
to pick the best round; the test set is evaluated once, at the end, with the
weights of that round.

**Configurations.** Three training settings, which differ in how class imbalance
is handled and in the number of local epochs:

| Config | Class-weighted loss | Oversampling of S, F, Q (x4, x3, x6) | Local epochs |
|---|---|---|---|
| A | no | no | 2 |
| B | yes (square-root inverse frequency) | no | 3 |
| C | yes | yes | 3 |

Because A, B and C change more than one factor at a time, additional runs
separate the factors: a 2 x 2 factorial of weighting and oversampling at a fixed
three local epochs, and a repeat of Configurations B and C at two local epochs.

**Partitioning.** Whole recordings, not single beats, are assigned to clients and
to the train/validation/test splits inside each client, so no recording appears
in more than one split and no subject is split across clients. Records 201 and
202 come from the same subject and are always kept together. The partition
depends on the seed (42-51). Records 102, 104 and 107 are not used (45 of the 48
MIT-BIH recordings remain).

**Evaluation.** Macro-F1 is the mean of the per-class F1 scores over all five
AAMI classes (a class absent from the test set counts as 0). A majority-class
baseline (always predict N) is computed from each seed's test counts and is
reported next to every result. Per-class precision, recall, specificity and
balanced accuracy are reported for every run.

**Statistics.** Quantum-FL is compared with each classical variant by paired
differences in macro-F1 over configuration-seed pairs: mean difference, SD,
Cohen's d_z, paired t-test, Wilcoxon signed-rank test, t-based 95% interval and a
seed-clustered bootstrap interval (whole seeds are resampled, so the three
configurations of one seed stay together). No equivalence margin is set; the
results are described as absence of a detectable difference, not as equivalence.

---

## 2. Main findings, in numbers

(Test macro-F1, ten seeds; see the manuscript for the full tables.)

* Federated, mean over seeds: Quantum-FL 0.295 / 0.300 / 0.264 under A / B / C;
  Classical42-FL 0.301 / 0.297 / 0.292; Classical12-FL 0.291 / 0.308 / 0.297.
* Quantum minus Classical42: -0.010 (SD 0.059, t(29) = -0.96, p = 0.34); Quantum
  minus Classical12: -0.012 (SD 0.069, p = 0.34). Quantum-FL is higher than
  Classical42-FL in 13 of 30 configuration-seed pairs.
* Centralized (ten seeds), Quantum minus Classical42: +0.014 (seed-clustered
  interval 0.000 to +0.029); the circuit shows no consistent advantage there either.
* Controls (seeds 42-44): freezing the circuit, removing the entanglement, or
  removing the intermediate block altogether moves mean macro-F1 by at most 0.014.
* Class weighting without oversampling lowers macro-F1 by 0.035 on average in
  the factorial design (95% CI -0.061 to -0.009).
* Variation between runs is large. Rerunning the same partition with different
  random initializations changes macro-F1 by up to about 0.17, which is as large
  as the variation between partitions.
* S, F and Q are close to undetected by every model (mean F1 below 0.03 for S and
  below 0.005 for F and Q); results are driven by N and V.

---

## 3. Repository layout

```
.
├── src/                    all training, evaluation and analysis scripts
├── data/
│   └── download_mitbih.py  fetches the MIT-BIH recordings from PhysioNet
├── results/                result JSON/CSV files, split manifests, audits
│   ├── results_v7*/        one folder per experiment set (see section 5)
│   └── ...
├── predictions/            per-beat test predictions (manifest and index files;
│                           the compressed per-run files go to the archive)
├── logs/                   console logs of the runs (see logs/README)
├── notebooks/              Colab driver notebook, kept for provenance
├── environment.json, requirements.lock.txt   versions used for the reported runs
├── requirements.txt
├── RUN_ORDER.md            priority-ordered run plan used for the revision
├── CORRECTIONS.md          notes on differences between the first and the revised runs
├── CITATION.cff
└── LICENSE
```

Checkpoints (`checkpoints_<tag>/*.pt`) are produced by every run and are not
tracked in git; they are deposited in the archive together with the
compressed prediction files.

Folder names for experiment sets follow the `QFL_TAG` used when the run was
started: `checkpoints_<tag>/` for model checkpoints and `results_<tag>/` for the
metrics. List what is present with `ls results*` and `ls checkpoints*`.

---

## 4. Scripts

| Script | Purpose |
|---|---|
| `data/download_mitbih.py` | downloads the 45 recordings used |
| `src/rerun_v7.py` | **main experiment driver.** Builds the partition, trains federated (and optionally centralized) models for any set of seeds, configurations and variants, stores accuracy, per-class metrics, confusion matrices, validation histories and checkpoints |
| `src/factorial_ablation_v7.py` | 2 x 2 factorial of class weighting and oversampling (fixed 3 local epochs) |
| `src/compute_statistics_v7.py` | paired comparisons, effect sizes, intervals, majority baseline, per-class summary, for any number of seeds |
| `src/verify_split_integrity.py` | checks that no recording is in two splits and that records 201/202 are together; exit code 1 on a violation |
| `src/partition_audit.py` | writes AAMI class counts per seed, client and split, and a lead audit |
| `src/check_validation_class_support.py` | checks that the pooled validation set contains all five classes for each seed |
| `src/export_predictions.py` | regenerates per-beat test predictions from saved checkpoints (no training) and checks each run against the stored confusion matrix |
| `src/select_hyperparameters.py` | validation-only selection of learning rate and oversampling scale; test metrics are never read |
| `src/capture_environment.py` | writes `environment.json` and `requirements.lock.txt` |
| `src/rerun_corrected_pipeline.py` | first corrected pipeline (seeds 42-44); superseded by `rerun_v7.py`, which reproduces seeds 42 and 44 exactly |
| `src/qubit_ablation.py`, `src/client_count_ablation.py`, `src/seed_variance.py` | exploratory single-seed checks from the earlier study; not part of the reported comparison |
| `src/quantum_fl_ecg_v2.py` ... `v5.py`, `src/eval_classical_fl_v3.py`, `src/extract_all_results.py` | earlier pipeline versions, kept for provenance only |

### Environment variables read by `rerun_v7.py`

| Variable | Meaning | Default |
|---|---|---|
| `QFL_ECG_BASE_DIR` | root folder holding `data/`, `checkpoints_*`, `results_*` | repository root |
| `QFL_TAG` | name of the experiment set; selects the output folders | `v7` |
| `QFL_SEEDS` | comma-separated partition seeds | `42,43,44` |
| `QFL_CONFIGS` | any of `A,B,C` | `A,B,C` |
| `QFL_VARIANTS` | federated variants to train | `quantum,classical42,classical12` |
| `QFL_CENT_SEEDS` | seeds that also get centralized runs (empty = none) | `42` |
| `QFL_CENT_VARIANTS` | centralized variants | `quantum,classical42` |
| `QFL_FL_LR`, `QFL_OS_SCALE` | override the federated learning rate and the oversampling scale (used only for validation-based tuning) | unset |
| `QFL_LOCAL_EPOCHS` | override the number of local epochs for B and C (local-epoch sensitivity) | unset |
| `QFL_INIT_SEED` | fix the initial weights and mini-batch order (initialization-variance runs) | unset |

**A note on seeds.** `seed` fixes the *data*: the subject partition, the
within-client splits and the oversampling draw. Unless `QFL_INIT_SEED` is set,
the initial weights and the mini-batch order are not seeded, so repeating a run
with the same `seed` gives the same data but not bit-identical results. The
main comparison was run without `QFL_INIT_SEED`; the initialization-variance
experiment (section 5) quantifies the effect. Resuming from a checkpoint
restores the weights but not the shuffling state.

---

## 5. Experiment sets and where their results are

| Tag (folder `results_<tag>`) | Content | Runs |
|---|---|---|
| `v6` (`results/all_results_v6.json`, `checkpoints_v6/`) | main federated comparison, seeds 42 and 44 (first corrected pipeline; the splits are reproduced exactly by `rerun_v7.py`) | 18 |
| `v7` | main federated comparison, seeds 43, 45, 46, 47. Seed 43 differs from the v6 seed 43, whose split put record 201 in training and record 202 in test | 36 |
| `v7_fed2` | main federated comparison, seeds 48-51 | 36 |
| `v7_cent`, `v7_cent2` | centralized comparison, seeds 42-47 and 48-51, three configurations, three variants | 90 |
| `v7_arch` | Quantum-NoEnt and Classical12-LowRank controls, seeds 42-44 | 18 |
| `v7_ctrl_frozen`, `v7_ctrl_direct` | Quantum-Frozen and Classical-Direct controls, seeds 42-44 | 18 |
| factorial (`factorial_results.json`) | 2 x 2 weighting x oversampling, seeds 42-44, three variants | 36 |
| `v7_ep2` | two local epochs under Configurations B and C, seeds 42-44 | 18 |
| `v7_var1`, `v7_var2` | initialization variance: Configuration B, Quantum-FL and Classical42-FL, partitions 42-44, initial seeds 1001 and 1002 | 12 |
| `tune_*` | learning-rate selection runs (validation scores only) | - |

Each `all_results_<tag>.json` is keyed `<variant>_cfg<A|B|C>_seed<N>` (centralized
runs use `<variant>_cent_cfg...`), with the fields `test_accuracy`,
`test_f1_macro`, `f1_per_class`, `precision`, `recall`, `support`,
`confusion_matrix` and `best_val_f1`. Split manifests (`split_manifest_seed<N>.json`)
list the recordings of every client and split. Machine-readable per-class
metrics for all runs are in `results/per_class_metrics_all_runs.csv`.

Per-beat predictions: `predictions/test_index_seed<N>.csv` identifies every test
beat of a seed (client, record, position in the record, true class);
`predictions/<group>/<run>.csv.gz` holds the predicted class and class
probabilities of one run in the same row order; `predictions_manifest.csv`
lists every file with a SHA-256 hash and the result of the confusion-matrix
check. For each of the 222 exported runs the matrix recomputed from the
checkpoint equals the stored one.

---

## 6. How to run

### 7.1 Setup

```bash
git clone <repository URL>
cd <repository>
pip install -r requirements.lock.txt        # exact versions used; requirements.txt is the unpinned list
python data/download_mitbih.py              # writes the recordings into data/
```

`rerun_v7.py` expects `data/processed_beats.pkl`, a cache of the preprocessed
beats. The cache is created by `build_patient_dataset()` in
`src/quantum_fl_ecg_v5.py` the first time that script runs on the downloaded
recordings (section 7); afterwards every script reuses the file. Everything runs on a CPU; a GPU is not
needed because the circuit is simulated with PennyLane's `default.qubit`.

### 7.2 One seed of the main comparison

```bash
export QFL_ECG_BASE_DIR=$PWD
export QFL_TAG=v7 QFL_SEEDS=45 QFL_CENT_SEEDS=
python src/rerun_v7.py
```

This trains nine federated models (three variants x three configurations) and
writes `results_v7/all_results_v7.json` and `checkpoints_v7/`. Runs are
resume-safe: an interrupted run restarts from its last checkpoint, and finished
runs are skipped.

Approximate cost on a CPU (a free Colab runtime): about 50 minutes for one
Quantum-FL run under Configuration B, about 15 minutes for one Classical42-FL
run; about five hours for one seed of the nine-run comparison. One round of
Quantum-FL takes roughly 160-185 s, of Classical42-FL 65-75 s.

### 7.3 Other experiment sets

```bash
# centralized runs for seeds 48-51
QFL_TAG=v7_cent2 QFL_SEEDS= QFL_CENT_SEEDS=48,49,50,51 QFL_CENT_VARIANTS=quantum,classical42,classical12 \
  python src/rerun_v7.py

# local-epoch sensitivity: Configurations B and C at two local epochs
QFL_TAG=v7_ep2 QFL_SEEDS=42,43,44 QFL_CONFIGS=B,C QFL_LOCAL_EPOCHS=2 QFL_CENT_SEEDS= \
  python src/rerun_v7.py

# initialization variance: Configuration B, fixed initial seed 1001
QFL_TAG=v7_var1 QFL_INIT_SEED=1001 QFL_SEEDS=42,43,44 QFL_CONFIGS=B \
  QFL_VARIANTS=quantum,classical42 QFL_CENT_SEEDS= python src/rerun_v7.py

# 2 x 2 factorial
QFL_SEEDS=42,43,44 python src/factorial_ablation_v7.py
```

The architecture controls (`quantum_noent`, `classical12_lowrank`) run through
the same driver with `QFL_VARIANTS=quantum_noent,classical12_lowrank`; the
Quantum-Frozen and Classical-Direct controls are the variants added to
`make_model` in the later commits (see the script header for the variant names).

In Colab, set the same variables with `os.environ[...]` and call
`%run src/rerun_v7.py`; the script mounts Google Drive if it is available and
otherwise uses `QFL_ECG_BASE_DIR`.

### 7.4 Checks and statistics (no training)

```bash
python src/verify_split_integrity.py results results_v7 results_v7_fed2   # leakage checks
python src/check_validation_class_support.py                              # validation-set class support
python src/compute_statistics_v7.py --out results/statistics_v7.json      # paired statistics, baselines
```

`compute_statistics_v7.py` merges the v6 file with every `results_v7*/all_results_*.json`
(later files override earlier ones, and the superseded v6 seed 43 is dropped
automatically), and prints the paired t-test, Wilcoxon test, effect size, the
three interval types, win counts, per-configuration means, the majority baseline
per seed, and every run within 0.01 of the baseline.

### 7.5 Regenerating the per-beat predictions

```bash
QFL_ECG_BASE_DIR=$PWD QFL_TAG=predexport python src/export_predictions.py
```

Set `QFL_EXPORT_LIMIT=3` first to try a few runs. The script loads each
checkpoint's best-validation weights, rebuilds the test partition, evaluates
once, writes the prediction file, and compares the confusion matrix with the
stored one; a mismatch is reported in the manifest.

---

## 7. Data and preprocessing

* **Source.** MIT-BIH Arrhythmia Database v1.0.0, PhysioNet
  (https://physionet.org/content/mitdb/1.0.0/, doi:10.13026/C2F305; Open Data
  Commons Attribution License v1.0). The recordings are not redistributed here.
* **Beat segmentation.** For each annotated beat whose symbol maps to an AAMI
  class (Table 1), 100 samples before and 200 after the R-peak are taken from
  the first signal channel, 300 samples at 360 Hz. Each recording is z-scored
  before segmentation. Beats too close to the start or end of a recording are
  dropped.
* **Cache.** `build_patient_dataset()` in `src/quantum_fl_ecg_v5.py` applies the
  segmentation above to every recording and writes `data/processed_beats.pkl`
  (a dictionary record -> (beats, labels)); it is loaded, not rebuilt, on later
  runs. After building it, the class totals should equal the counts below.
* **Lead.** The first channel is used for all recordings. Record 114 has its
  channels in a different order, so the first channel there is V5, not MLII; it
  enters the test split only at some seeds.
* **Class counts.** The 45 recordings contain 90,327 N, 2,781 S, 7,170 V, 802 F
  and 1,817 Q beats. Of the Q beats, 1,802 belong to the paced recording 217.
  The pooled test set of a seed therefore has very few Q beats unless 217 is
  assigned to it (it is at seeds 47 and 51), and at seeds 44 and 45 class Q is
  absent from the test set.

---

## 8. Reproducing the numbers exactly

Partitions, splits and oversampling are deterministic functions of the seed and
are reproduced exactly (`verify_split_integrity.py`, `partition_audit.py`,
`export_predictions.py` confirm this against the stored manifests and
confusion matrices). Retraining a model is not bit-reproducible, for the reason
given in section 4, and different PyTorch and PennyLane versions can change the
result of individual runs; the initialization-variance runs show that individual
runs can differ by a few hundredths in macro-F1. Reproducing a table from the
stored results (rather than retraining) is exact.

---

## 9. Limitations of the study

* The five clients are simulated by splitting one public database (44 subjects);
  this is not a multi-institution deployment.
* Heterogeneity between clients was not varied, no other aggregation rule was
  tried, and no external cohort was evaluated.
* Class Q rests almost entirely on one paced recording, so Q-detection results
  do not generalize across subjects.
* The difference between Configurations A, B and C includes local epochs; the
  factorial and local-epoch runs (three seeds) separate the factors only
  partly.
* The circuit is simulated on classical hardware; the timing comparison says
  nothing about hardware execution.

---

## 10. Citation, license, archive

Please cite the manuscript (see `CITATION.cff`) and the MIT-BIH database
(Moody and Mark, 2001; Goldberger et al., 2000). The code is released under the
MIT License for research use. A permanent archive of the code, result files,
checkpoints and per-beat prediction files will be deposited on Zenodo
(DOI: *to be added at release*).
