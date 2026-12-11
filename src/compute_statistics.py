"""
Reproduces the manuscript's Table 9: paired statistical comparison of
Quantum-FL against each classical comparator (Classical42-FL, Classical12-FL)
across the 9 configuration-seed combinations (3 configurations x 3 seeds).

This script did not exist as a standalone file in the original Colab workflow
(the computation was done ad hoc); it is added here so the formal statistics
reported in Table 9 / Section 4.1.1 are independently reproducible with no
retraining required.

IMPORTANT - macro-F1 source and a confirmed manuscript inconsistency:
----------------------------------------------------------------------
There are two macro-F1 values floating around this project for the 9 runs at
seed 44, and they do not agree:

  - results/all_results_v6.json ("test_f1_macro") averages per-class F1 only
    over the classes that had test-set support for that run. For seed 44,
    one AAMI class has zero support in several runs, so this divides by 4
    instead of 5.
  - results/confusion_matrices/full_results_with_confusion.json
    ("f1_per_class") lets you average over all 5 AAMI classes explicitly
    (treating an absent class as F1 = 0), matching the macro-F1 definition
    actually stated in the manuscript (Section 3.10: "macro-averaged F1 score
    across the five AAMI classes").

Table 7 and Table 9 in the manuscript were built from the 5-class ("harmonized")
version. The Abstract and Section 4.1 prose (SD = 0.107 / 0.046, mean DeltaF1
+0.015 / +0.030) were NOT updated when Table 9 was added, and still reflect
the unharmonized all_results_v6.json values. This script reproduces Table 9
exactly using the harmonized definition; running it is how you confirm which
numbers in the manuscript text need correcting (SD 0.107->0.088, 0.046->0.040,
mean +0.030->+0.0265) to match Table 9 and Section 3.10's own metric
definition.

Usage:
    python src/compute_statistics.py
"""
import json
import os
import numpy as np
from scipy import stats

BASE_DIR = (os.environ.get('QFL_ECG_BASE_DIR') or (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else os.getcwd()))
CONFUSION_FILE = os.path.join(BASE_DIR, 'results', 'confusion_matrices', 'full_results_with_confusion.json')

CONFIGS = ['A', 'B', 'C']
SEEDS = [42, 43, 44]
N_AAMI_CLASSES = 5


def load_confusion_results():
    with open(CONFUSION_FILE) as f:
        return json.load(f)


def harmonized_macro_f1(results, variant, cfg, seed):
    """Macro-F1 averaged over all N_AAMI_CLASSES classes, matching Section 3.10's
    stated definition, regardless of whether every class had test-set support."""
    key = f"{variant}_cfg{cfg}_seed{seed}"
    per_class_f1 = results[key]['f1_per_class']
    assert len(per_class_f1) == N_AAMI_CLASSES, (
        f"{key}: expected {N_AAMI_CLASSES} per-class F1 values, got {len(per_class_f1)}"
    )
    return sum(per_class_f1) / N_AAMI_CLASSES


def paired_diffs(results, variant_a, variant_b):
    return np.array([
        harmonized_macro_f1(results, variant_a, cfg, seed) - harmonized_macro_f1(results, variant_b, cfg, seed)
        for cfg in CONFIGS for seed in SEEDS
    ])


def report(name, diffs):
    mean = diffs.mean()
    sd = diffs.std(ddof=1)
    n = len(diffs)
    t_stat, p_t = stats.ttest_rel(diffs, np.zeros(n))
    sem = sd / np.sqrt(n)
    ci = stats.t.interval(0.95, df=n - 1, loc=mean, scale=sem)
    w_stat, p_w = stats.wilcoxon(diffs)
    wins = int((diffs > 0).sum())
    print(f"--- {name} (n={n} paired configuration-seed combinations) ---")
    print(f"  mean DeltaF1 = {mean:+.4f}   SD = {sd:.4f}")
    print(f"  paired t-test: t({n-1}) = {t_stat:.2f}, p = {p_t:.3f}")
    print(f"  95% CI (t-based): [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    print(f"  Wilcoxon signed-rank: W = {w_stat:.0f}, p = {p_w:.3f}")
    print(f"  wins (DeltaF1 > 0): {wins} / {n}")
    print()


if __name__ == '__main__':
    results = load_confusion_results()
    diffs_c42 = paired_diffs(results, 'quantum', 'classical42')
    diffs_c12 = paired_diffs(results, 'quantum', 'classical12')

    report('Quantum vs Classical42-FL', diffs_c42)
    report('Quantum vs Classical12-FL', diffs_c12)

    r, _ = stats.pearsonr(diffs_c42, diffs_c12)
    print(f"Correlation between the two DeltaF1 series: r = {r:.2f}")

    quantum = np.array([harmonized_macro_f1(results, 'quantum', c, s) for c in CONFIGS for s in SEEDS])
    c42 = np.array([harmonized_macro_f1(results, 'classical42', c, s) for c in CONFIGS for s in SEEDS])
    c12 = np.array([harmonized_macro_f1(results, 'classical12', c, s) for c in CONFIGS for s in SEEDS])
    best_classical = np.maximum(c42, c12)
    wins_best = int((quantum > best_classical).sum())
    print(f"Quantum wins against the better-performing classical comparator per run: {wins_best} / 9")
