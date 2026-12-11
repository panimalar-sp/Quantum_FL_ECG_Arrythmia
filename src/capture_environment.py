"""Writes environment.json + requirements.lock.txt (answers 'software/hardware versions').
Run it in the SAME Colab session that produced the results."""
import json, platform, subprocess, sys, os
info = {'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor()}
for m in ['torch', 'pennylane', 'numpy', 'scipy', 'sklearn', 'wfdb', 'matplotlib']:
    try: info[m] = __import__(m).__version__
    except Exception as e: info[m] = f'unavailable ({e})'
try:
    import torch
    info['cuda_available'] = torch.cuda.is_available()
    info['torch_threads'] = torch.get_num_threads()
    if torch.cuda.is_available(): info['gpu'] = torch.cuda.get_device_name(0)
except Exception: pass
def sh(c):
    try: return subprocess.run(c, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception: return ''
info['cpu_model'] = sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")
info['cpu_cores'] = os.cpu_count()
info['ram'] = sh("grep MemTotal /proc/meminfo")
info['pennylane_device'] = 'default.qubit (statevector simulation, diff_method=backprop)'
base = os.environ.get('QFL_ECG_BASE_DIR', '.')
json.dump(info, open(os.path.join(base, 'environment.json'), 'w'), indent=2)
open(os.path.join(base, 'requirements.lock.txt'), 'w').write(sh(f'{sys.executable} -m pip freeze'))
print(json.dumps(info, indent=2))
