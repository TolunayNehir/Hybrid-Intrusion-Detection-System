"""Post hoc E1 sensitivity restricted to test fingerprints present in just one realization."""
from pathlib import Path
import json
import sys

import numpy as np

def macro(y, v):
    tn,fp,fn,tp=np.bincount(2*y.astype(int)+v.astype(int),minlength=4)
    return tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)

base=Path(sys.argv[1])
sizes=[1311,3700,11100,37000,74000]
for name in ('cicids','nslkdd','unsw'):
    paths=sorted((base/'results'/name).glob('real*/predictions.npz'))
    sets=[]; ids={}
    for p in paths:
        with np.load(p) as z:
            gg=z['group_test']; sets.append(set(gg))
            for row,g in zip(z['test_rows'],gg):
                if row in ids: assert ids[row]==g
                ids[row]=g
    rows=[];before=[];after=[]
    for idx,p in enumerate(paths):
        others=set().union(*(s for j,s in enumerate(sets) if j!=idx))
        thresholds={(r['arm'],r['size']):r['thr'] for r in json.loads(p.with_name('metrics.json').read_text())['rows']}
        with np.load(p) as z:
            sel=~np.isin(z['group_test'],list(others));rows.append(int(sel.sum()))
            y=z['y_test']
            def delta(n,mask):
                def score(arm):
                    v=z[f'{arm}|{n}'].astype(float)>thresholds[arm,n];return macro(y[mask],v[mask])
                return np.mean([score('qcnn_exact_m8|'+str(i)) for i in range(3)])-score('c8d')
            before.append([delta(n,slice(None)) for n in sizes])
            after.append([delta(n,sel) for n in sizes])
    b,a=np.array(before),np.array(after)
    print(name,'retained test rows',min(rows),max(rows),'original mean deltas',np.round(b.mean(0),5),'restricted',np.round(a.mean(0),5),'positive splits',(b>0).sum(0),(a>0).sum(0), 'sign changes',np.count_nonzero(np.sign(b)!=np.sign(a)))
