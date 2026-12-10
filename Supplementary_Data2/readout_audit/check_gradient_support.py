"""Bound the support of Z-readout derivatives for the fixed eight-qubit gate lists."""
import json
import sys
from pathlib import Path
import numpy as np

base = Path(sys.argv[1]).resolve()
sys.path.insert(0,str(base))
import qsim

def possibly_influential(circuit):
    n = circuit['n']
    terms = {1 << (n+circuit['readout'])}
    active = set()
    for gate in reversed(circuit['ops']):
        if gate[0] == 'cx':
            c,t = gate[1:3]
            terms = {p ^ (((p >> c) & 1) << t) ^ (((p >> (n+t)) & 1) << (n+c)) for p in terms}
            continue
        j = gate[1]
        x,z = 1<<j,1<<(j+n)
        generator = z if gate[0]=='rz' else (x|z)
        if gate[0]=='rz':
            noncommuting = [p for p in terms if p & x]
        elif gate[0]=='ry':
            noncommuting = [p for p in terms if bool(p & x) != bool(p & z)]
        else:
            raise ValueError(gate)
        if noncommuting and gate[2]=='t':
            active.add(gate[3])
        terms.update(p ^ generator for p in noncommuting)
    return active

g=json.loads((base/'results/gradient_statistics.json').read_text())['results']
for name in ['reup1','reup2','reup4','reup6','reup8','qcnn']:
    c=qsim.make_circuit(name,8)
    counts=possibly_influential(c)
    print(name, 'potentially influential',len(counts),'of',c['n_params'],end='')
    for init in ['small','full']:
        stored=next(r for r in g if (r['circuit'],r['n_qubits'],r['init'])==(name,8,init))
        observed=set(stored['bce']['active_index'])
        print(' /',init,'observed',len(observed),'extra possible',len(counts-observed),end='')
        assert observed<=counts
    print()
