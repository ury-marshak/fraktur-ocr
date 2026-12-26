"""Summarize decoder trajectories; no inferred line correspondences here."""
import json
from pathlib import Path
from statistics import median


def read(stem):
    p = json.loads(Path(f'tmp/orli/{stem}.json').read_text())
    print(stem, p['seconds'], p['n'], 'EOS', p['eos'])
    return p['lines']


def extent(lines):
    ys = [median(y for x,y in line) for line in lines]
    return min(ys), max(ys)


for name in ('09','10','20','simple'):
    lines = read('mps-'+name)
    print('median y range', extent(lines), 'last 256', extent(lines[-256:]))

ref = read('mps-09')[:12]
mps = read('mps-09-cap12')
cpu = read('cpu-09-cap12')
print('index: full-MPS, cap-MPS, cap-CPU endpoints')
for i, trio in enumerate(zip(ref,mps,cpu)):
    print(i, *(f'{line[0]}→{line[-1]}' for line in trio))
for earlier in [ref,cpu]:
    err = [abs(x-y) for a,b in zip(earlier,mps) for p,q in zip(a,b) for x,y in zip(p,q)]
    print('cap MPS vs', 'full MPS' if earlier is ref else 'cap CPU', 'coordinate absolute error median/max', median(err), max(err))
