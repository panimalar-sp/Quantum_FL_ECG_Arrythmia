# Quantum Feature Extraction in Federated Learning for ECG Arrhythmia Classification

Code and results accompanying the manuscript *"Quantum Feature Extraction in
Federated Learning for Multi-Center ECG Arrhythmia Classification"* (submitted
to *Discover Artificial Intelligence*).

This repository is provided in response to peer-review requests for source
code, machine-readable results, and verification of the corrected,
leak-checked data-partitioning pipeline. See `CORRECTIONS.md` for a direct
mapping between reviewer concerns and what changed in the code.

## Status of this repository

This is a research-script codebase extracted from an iterative Google Colab
workflow, not a packaged library. Scripts are being published close to as-run,
with only the Google-Drive-specific paths made portable (see below) — they
have not been refactored into a clean pipeline, and some analyses referenced
in reviewer responses are **incomplete** (see "Known incomplete runs" below).
Please read that section before citing anything from this repo as a finished
result.

## Repository layout

```
.
├── src/                     Training, evaluation, and analysis scripts
├── data/
│   └── download_mitbih.py   Fetches the 45 MIT-BIH recordings used, from PhysioNet
├── results/                 Machine-readable metrics (JSON/CSV) from completed runs
├── checkpoints_v6/           Trained model checkpoints for the 27 federated + 6
│                             centralized runs reported in the manuscript's
│                             Table 7 / Table 8 (the corrected pipeline)
├── notebooks/                Colab driver notebook, kept for provenance
├── requirements.txt
└── CORRECTIONS.md           Reviewer-concern-to-code mapping
```

## Script-to-manuscript mapping

| Manuscript artifact | Script |
|---|---|
| Table 2 (partition), Table 7 (27+6 run results), Fig. 5–8 | `src/rerun_corrected_pipeline.py` |
| Table 9 (paired t-test / Wilcoxon / CI) | `src/compute_statistics.py` (added in this repo; verified to reproduce Table 9 exactly — see `CORRECTIONS.md` #4 for a numerical inconsistency this surfaced) |
| Fig. 9 confusion matrices, per-class precision/recall/F1 for all 33 runs | `src/reevaluate_confusion_matrices.py` → `results/confusion_matrices/full_results_with_confusion.json` |
| Fig. 10 (accuracy vs. macro-F1 scatter) | derived from `results/all_results_v6.json` |
| Fig. 11 (validation-test generalization gap) | derived from `results/all_results_v6.json` |
| Fig. 12 / Table 8 (computational cost) | timing logged directly in `src/rerun_corrected_pipeline.py` |
| Qubit-count ablation (not yet in manuscript body) | `src/qubit_ablation.py` → `results/qubit_ablation_summary.json` |
| Seed-variance check, Configuration B (not yet in manuscript body) | `src/seed_variance.py` → `results/seed_variance_summary.json` |
| Factorial ablation (weighting × oversampling) — **incomplete, see below** | `src/factorial_ablation.py` |
| Earlier pipeline iterations (superseded, kept for provenance) | `src/quantum_fl_ecg_v2.py` – `v5.py`, `src/eval_classical_fl_v3.py`, `src/extract_all_results.py` |

## Running a script

Every script in `src/` was originally run inside Google Colab via
`exec(open('/content/drive/MyDrive/quantum_fl_ecg/<script>.py').read())`, with
all data and checkpoints cached on Google Drive. For portability, each
script's `BASE_DIR` now defaults to the repository root (one level above
`src/`) and falls back to Google Drive only when actually running in Colab:

```bash
pip install -r requirements.txt
python data/download_mitbih.py          # populates data/ from PhysioNet
python src/rerun_corrected_pipeline.py   # reproduces Table 7 / Figs. 5-8
```

To use a different data/checkpoint location, set `QFL_ECG_BASE_DIR`:

```bash
QFL_ECG_BASE_DIR=/path/to/storage python src/rerun_corrected_pipeline.py
```

Scripts are resume-safe: they check for existing checkpoints before training
and resume from the last completed round/epoch, matching the original Colab
workflow (sessions there disconnect periodically).

## Known incomplete runs

- **`src/factorial_ablation.py`** implements the full 2×2 design (weighting ×
  oversampling) described in its own docstring, across 3 seeds and 3
  variants — 36 runs total. **Only 3 of those 36 runs have completed**
  (Quantum-FL, Classical42-FL, Classical12-FL, configuration A1, seed 42
  only); no summary file exists yet. Do not cite this ablation as resolving
  the reviewer's confounded-configuration concern until the remaining 33 runs
  are completed and `results_factorial/` contains a summary.
- The qubit ablation and seed-variance checks (`qubit_ablation.py`,
  `seed_variance.py`) did complete and their summaries are in `results/`.

## Dataset

MIT-BIH Arrhythmia Database v1.0.0, PhysioNet.
https://physionet.org/content/mitdb/1.0.0/, DOI:
https://doi.org/10.13026/C2F305, Open Data Commons Attribution License v1.0.
Not redistributed here; fetch via `data/download_mitbih.py`.

## Citation

See `CITATION.cff`. If you build on this code, please cite the manuscript
once published.
