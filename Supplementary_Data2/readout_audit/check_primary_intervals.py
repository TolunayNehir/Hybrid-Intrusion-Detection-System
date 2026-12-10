"""Rebuild the 150 primary percentile intervals from the event-level arrays."""
import json
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

base = Path(sys.argv[1])
summary = json.loads((base/'analysis/size_study_summary.json').read_text())
datasets = ['cicids','nslkdd','unsw']
sizes = [1311,3700,11100,37000,74000]

def check(args):
    ds,i = args
    source = base/'results'/ds/f'real{i:02}'
    rows = {(r['arm'],r['size']):r for r in json.loads((source/'metrics.json').read_text())['rows']}
    with np.load(source/'predictions.npz') as data:
        y = data['y_test'].astype(int)
        _,g = np.unique(data['group_test'],return_inverse=True)
        n_groups = int(g.max())+1
        parts = []
        for size in sizes:
            for model in ['c8d','qcnn_exact_m8|0','qcnn_exact_m8|1','qcnn_exact_m8|2']:
                pred = data[f'{model}|{size}'].astype(float)>rows[model,size]['thr']
                counts = np.bincount(g*4+2*y+pred.astype(int),minlength=4*n_groups)
                parts.append(counts.reshape(n_groups,4))
    all_counts = np.concatenate(parts,axis=1).astype(float)
    rng = np.random.RandomState(777+i+100*datasets.index(ds))
    p = np.full(n_groups,1/n_groups)
    samples = []
    for _ in range(20):
        w = rng.multinomial(n_groups,p,size=100)
        comp = (w @ all_counts).reshape(100,5,4,4)
        tn,fp,fn,tp = comp.transpose(3,0,1,2)
        f = tn/(2*tn+fp+fn)+tp/(2*tp+fp+fn)
        samples.append(f[:,:,1:].mean(axis=2)-f[:,:,0])
    endpoint = np.quantile(np.concatenate(samples),[.025,.975],axis=0)
    published = np.array([[summary['primary'][f'{ds}|qcnn_exact_m8-c8d|{size}']['per_realisation'][i][field] for size in sizes] for field in ['lo','hi']])
    err = float(np.max(abs(endpoint-published)))
    assert err<1e-12,(ds,i,err)
    return err

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as workers:
        err = list(workers.map(check,[(ds,i) for ds in datasets for i in range(10)]))
    print('All 150 primary paired 95% intervals reproduced from event-level scores and fingerprint groups with 2000 bootstrap draws each. Maximum absolute endpoint discrepancy',max(err))
