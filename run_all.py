import subprocess
import sys
import os

SEED = 42

dirs = [
    'outputs/realnvp_outputs',
    'outputs/wgan_outputs',
    'outputs/cnf_outputs',
    'outputs/nhf_outputs',
    'outputs/topology',
    'outputs/volume',
    'outputs/three_models',
    'outputs/experiment',
]
for d in dirs:
    os.makedirs(d, exist_ok=True)

scripts = [
    'real_nvp.py',
    'wgan_gp.py',
    'cnf_ffjord.py',
    'nhf.py',
    'exp_topology.py',
    'exp_volume.py',
    'exp_three_models.py',
    'cnf_ffjord.py --ablation',
    'nhf.py --ablation',
]

for s in scripts:
    parts = s.split()
    cmd = [sys.executable] + parts + ['--seed', str(SEED)]
    print(f"\n{'='*60}\nRunning: {' '.join(cmd)}\n{'='*60}")
    subprocess.run(cmd, check=False)