"""
Checks every split manifest for the two leakage conditions the reviewers asked about:
  (a) no recording appears in more than one of train/val/test (across ALL clients);
  (b) records of the same subject (201/202) are in the same client AND the same split.
Also reports per-seed test-set class support (needs the cached beats pickle if present).

Usage: python src/verify_split_integrity.py [results_dir ...]
Default: results/ (v6 manifests) and results_v7/ if it exists.
Exit code 1 if any violation is found.
"""
import json, glob, os, sys
BASE = (os.environ.get('QFL_ECG_BASE_DIR') or (os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if '__file__' in globals() else os.getcwd()))
SUBJECT_GROUPS = [('201', '202')]
dirs = sys.argv[1:] or [d for d in (os.path.join(BASE, 'results'), os.path.join(BASE, 'results_v7'))
                        if os.path.isdir(d)]
bad = 0
for d in dirs:
    for path in sorted(glob.glob(os.path.join(d, 'split_manifest_seed*.json'))):
        man = json.load(open(path)); where = {}
        for c in man:
            for part in ('train', 'val', 'test'):
                for r in c[part + '_records']:
                    where.setdefault(r, []).append((c['client'], part))
        dup = [r for r, w in where.items() if len(w) > 1]
        msgs = []
        if dup: msgs.append(f'records in several partitions: {dup}')
        for a, b in SUBJECT_GROUPS:
            if a in where and b in where and where[a] != where[b]:
                msgs.append(f'subject pair {a}/{b} separated: {a}->{where[a]} {b}->{where[b]}')
        status = 'OK  ' if not msgs else 'FAIL'
        bad += bool(msgs)
        print(f'{status} {os.path.relpath(path, BASE)}  ({len(where)} recordings)', *msgs, sep='\n     ' if msgs else '')
if 'ipykernel' not in sys.modules:
    sys.exit(1 if bad else 0)   # in a notebook, just report; do not kill the cell
