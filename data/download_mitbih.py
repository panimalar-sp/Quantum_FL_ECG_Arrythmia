"""
Downloads the MIT-BIH Arrhythmia Database records used in this study directly
from PhysioNet, instead of redistributing the raw .dat/.hea/.atr files in this
repository (they are ~220 MB and PhysioNet is the canonical, citable source).

Usage:
    python download_mitbih.py

Requires: pip install wfdb

Source: MIT-BIH Arrhythmia Database v1.0.0
  https://physionet.org/content/mitdb/1.0.0/
  DOI: https://doi.org/10.13026/C2F305
  License: Open Data Commons Attribution License v1.0
"""
import os
import wfdb

# The exact 45-recording list used in this study, copied verbatim from the
# RECORDS list in src/quantum_fl_ecg_v5.py. Records 102, 104, and 107 are the
# 3 of the original 48 MIT-BIH recordings excluded here (they use a non-MLII
# primary lead / paced-beat morphology atypical of the rest of the database) —
# confirm the precise exclusion rationale against your own preprocessing notes
# before stating it in the manuscript response to reviewers; this comment only
# records WHICH records are excluded, verified directly from the code.
RECORDS = [
    "100", "101", "103", "105", "106", "108", "109", "111", "112", "113",
    "114", "115", "116", "117", "118", "119", "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207", "208", "209", "210", "212",
    "213", "214", "215", "217", "219", "220", "221", "222", "223", "228",
    "230", "231", "232", "233", "234",
]

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Downloading {len(RECORDS)} candidate records to {OUT_DIR} ...")
    for rec in RECORDS:
        try:
            wfdb.dl_database("mitdb", dl_dir=OUT_DIR, records=[rec])
            print(f"  {rec}: OK")
        except Exception as e:
            print(f"  {rec}: FAILED ({e})")
    print("Done.")
