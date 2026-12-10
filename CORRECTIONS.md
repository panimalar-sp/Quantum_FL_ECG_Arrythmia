# Reviewer concerns -> code changes

This file maps specific concerns raised in peer review to what actually
changed (or needs to change) in this codebase, with file-level pointers so a
reviewer can verify directly rather than take the manuscript's word for it.

## 1. Pipeline correction history (leaky -> corrected)

An earlier iteration of this project's pipeline had three issues, each fixed
in a later script version:

| Issue | Where it lived | Fix | Where the fix lives |
|---|---|---|---|
| Beats from the same patient recording could appear in both a client's train and test split | early preprocessing in `quantum_fl_ecg_v2.py` | Split at the **recording level**, never the beat level, within each client | `quantum_fl_ecg_v5.py` / `rerun_corrected_pipeline.py` |
| Two recordings from the same subject (201, 202) could be assigned to different clients | client-assignment logic in `v2`-`v4` | Merge same-subject recordings into one unit before client assignment, so they can't be split across clients | `rerun_corrected_pipeline.py` (`RECORDS` + subject-merge logic) |
| Quantum circuit (12 trainable rotation angles) was compared only against a 42-parameter classical layer | `v2`-`v4` | Added `Classical12-FL`, a second baseline with the *exact* same parameter count (12: a per-dimension scale + bias) | `rerun_corrected_pipeline.py` (Classical12 variant) |

`src/quantum_fl_ecg_v2.py` through `v5.py` are kept in this repo, unedited
apart from path portability, specifically so a reviewer can diff them against
`rerun_corrected_pipeline.py` and see these three changes land, rather than
just reading a prose claim in the Discussion section.

**Open item, not yet verified in code by this write-up:** whether the
subject-merge logic that keeps record pairs like 201/202 on the same *client*
also guarantees they land in the same *train/val/test split* within that
client. This needs to be checked directly against the partitioning function in
`rerun_corrected_pipeline.py` (search for where `RECORDS` are assigned to
`train`/`val`/`test` after client assignment) before responding to this
specific reviewer concern.

## 2. "Leak-free" hyperparameter claim

The oversampling multipliers, class-weighting formula, and learning rates used
in all three configurations (Table 6) were originally selected during earlier
development that observed test-set performance. This is acknowledged in the
manuscript (Section 6) but is **not yet re-derived** using a strictly
validation-only procedure anywhere in this codebase. No script here currently
performs nested/held-out hyperparameter search. This remains an open rerun,
not a completed fix.

## 3. Per-class metrics and confusion matrices

`src/reevaluate_confusion_matrices.py` computes full per-class precision,
recall, F1, and the 5x5 confusion matrix for **all 33 runs** (27 federated +
6 centralized), saved to
`results/confusion_matrices/full_results_with_confusion.json`. The manuscript
currently shows this for only 3 representative runs (Fig. 9) and its
Limitations section (Section 6) incorrectly states this data "was not
generated" for the remaining runs — it was. This is a manuscript-text fix,
not a code gap: the full per-run, per-class table can be built directly from
the JSON already in this repo without rerunning anything.

## 4. Numerical inconsistencies in the manuscript (confirmed via `src/compute_statistics.py`)

Running `python src/compute_statistics.py` against
`results/confusion_matrices/full_results_with_confusion.json` reproduces
Table 9 exactly:

```
Quantum vs Classical42-FL: mean +0.0152, SD 0.0880, t(8)=0.52, p=0.617
Quantum vs Classical12-FL: mean +0.0265, SD 0.0397, t(8)=2.00, p=0.080
```

This confirms a real, previously-unflagged inconsistency: the manuscript's
Abstract and Section 4.1 prose instead report SD = 0.107 / 0.046 and mean
+0.030 against Classical12-FL. Those numbers come from
`results/all_results_v6.json`'s own `test_f1_macro` field, which for the 9
runs at seed 44 averages only over AAMI classes with test-set support (4 of
5), not all 5 as Section 3.10 defines macro-F1. Table 7/Table 9 use the
correct 5-class ("harmonized") value; the Abstract/Section 4.1 prose does
not. **Fix:** update the Abstract and Section 4.1 text to SD = 0.088 / 0.040
and mean +0.0265, matching Table 9, rather than rerunning anything.

The manuscript's separate "36 runs" reference in Section 6 is also wrong —
the design is 27 federated + 6 centralized = 33 runs, matching the 33 keys in
`full_results_with_confusion.json`.

## 5. Incomplete ablations

- `src/qubit_ablation.py` -> `results/qubit_ablation_summary.json`: complete
  (4/6/8-qubit comparison, federated and centralized, Configuration B).
- `src/seed_variance.py` -> `results/seed_variance_summary.json`: complete
  (Configuration B, 3 seeds, quantum vs. classical).
- `src/factorial_ablation.py`: **incomplete**. The script's own docstring
  describes a 2x2 design (weighting x oversampling) x 3 seeds x 3 variants =
  36 runs, isolating the confound the manuscript's Configuration A/B/C
  comparison explicitly admits it cannot isolate (Section 3.12). Only 3 of
  those 36 runs have finished (condition A1, seed 42, all 3 variants); no
  summary file exists. This is the single most load-bearing unfinished piece
  of work for responding to the "confounded sensitivity analysis" reviewer
  comment — it should not be cited as resolving that comment until it
  actually finishes.

## 6. Source code and reproducibility

This repository itself is the response to the "no accessible repository"
reviewer comment. See `README.md` for the script-to-manuscript mapping,
`requirements.txt` for dependencies (versions still need to be pinned from
the actual run environment), and `data/download_mitbih.py` for a
non-redistributing way to reproduce the raw dataset.
