# Change log: pipeline versions and corrections

This file records where earlier versions of the pipeline differed from the
current one, so that old result files and old scripts kept in the repository
are not mistaken for current ones. Current results are the ones listed in
section 5 of `README.md`.

## 1. Pipeline versions

| Version | Scripts | Status |
|---|---|---|
| v2 to v5 | `src/quantum_fl_ecg_v2.py` ... `v5.py` | Kept for provenance only. Early preprocessing split beats rather than recordings, and `v2` to `v4` compared the 12-parameter circuit with a 42-parameter classical layer only. |
| v6 | `rerun_corrected_pipeline.py` | Recording-level splits, same-subject recordings merged before client assignment, Classical12 added. Seeds 42 and 44 from this version are identical to v7 (see below). Its seed-43 results are superseded. |
| v7 | `rerun_v7.py` | Current pipeline. All reported results come from it (or from v6 where the two coincide). |

### Changes introduced in v5 and v6

| Issue | Fix |
|---|---|
| Beats of one recording could fall into both train and test of a client. | Splits are made per recording, never per beat, within each client. |
| Recordings of one subject (201 and 202) could be assigned to different clients. | They are merged into one unit before client assignment. |
| The 12-parameter circuit was compared only with a 42-parameter classical layer. | Added Classical12, a per-dimension scale and bias with the same 12 parameters. |

### Change introduced in v7

With v6 and seed 43, record 201 landed in the training split and record 202
(same subject) in the test split of the same client. `rerun_v7.py` moves the
pair together only when the v6 assignment would have separated it. Seeds 42
and 44 therefore reproduce v6 exactly, and only seed 43 differs. The v6
seed-43 results are kept under `results_v6/` but are not used in any
summary; `verify_split_integrity.py` reports the failure on them by design.

## 2. Definition of macro-F1

Macro-F1 is the mean of the per-class F1 over all five AAMI classes. A class
with no test beats or no correct predictions contributes 0. Some early result
files stored a `test_f1_macro` averaged only over classes present in the test
set (four of five for some partitions). All summaries now use the five-class
value, computed by `compute_statistics_v7.py` from the stored confusion
matrices. The majority-class baseline is F1 of class N divided by 5.

## 3. Hyperparameters

The oversampling multipliers, the class-weighting formula and the learning
rate of the three configurations were chosen during development, when test
performance was visible. They were not re-derived afterwards. A
validation-only comparison of learning rates and oversampling scale was run
for Configuration C (`results_tune_*`, summarised by
`select_hyperparameters.py`, which reads only `best_val_f1`). The reported
runs keep the original settings. Seeds 45 to 51 were run after the settings
were fixed and were not used for any decision.

## 4. Randomness

* The run seed fixes the partition of recordings to clients, the
  train/validation/test split and the oversampling draw. It does not seed
  the initialization of model weights in the main runs, so retraining the
  same seed gives slightly different numbers. Stored confusion matrices
  and per-beat predictions are exact records of the reported runs.
* `QFL_INIT_SEED` (added later, used only for the initialization-variance
  runs `v7_var1`, `v7_var2`) fixes the initialization separately from the
  partition. `QFL_LOCAL_EPOCHS` (used for `v7_ep2`) sets the number of local
  epochs. Neither is set in the main runs.

## 5. Run counts and bookkeeping

* Federated main runs: ten seeds (42 to 51), three configurations, three
  variants, 90 runs. Centralized: ten seeds, three variants, 30 runs.
  Per-beat predictions are exported for 222 runs (`predictions/`).
* The commit message of the factorial results reads "seed 42,43,45". The file
  holds seeds 42, 43 and 44.
* The earlier text describing 33 runs (27 federated and 6 centralized)
  refers to the three-seed stage and is out of date. `README.md` section 2
  gives the current counts.
* `results/factorial_results_OLD_4class_seed44.json` (if present locally) is a
  superseded file using the four-class macro-F1 and is not in the repository.

## 6. Data handling

Records 102, 104 and 107 are not used (45 of 48 recordings). Record 114 has
its channels in a different order, so the first channel there is V5. Record
217 is paced and is retained. See section 7 of `README.md` for the class
counts.
