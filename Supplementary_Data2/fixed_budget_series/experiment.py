"""Larger-sample offline benchmark. Run with one BLAS/OpenMP thread per process."""
import argparse
import ast
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import qiskit
import scipy
import sklearn
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--bundle', type=Path, default=ROOT.parent)
parser.add_argument('--source', type=Path, default=ROOT/'inputs/KDDTrain+.txt')
parser.add_argument('--dataset', choices=['nsl','unsw'],default='nsl')
parser.add_argument('--out', type=Path, default=ROOT/'results')
args = parser.parse_args()
OUT = args.out
OUT.mkdir(exist_ok=True, parents=True)
sys.path.insert(0, str(args.bundle.resolve()))
sys.path.insert(0, str((args.bundle/'vendored_repo').resolve()))
from qarch import QCNNPool
# Isolate the submitted reducer from its application logger, which otherwise
# creates a logs directory alongside the source.
import logging
from typing import Optional
reducer_file=args.bundle/'vendored_repo/agents/quantum_ai/quantum_module.py'
reducer_node=next(n for n in ast.parse(reducer_file.read_text()).body
                  if isinstance(n,ast.ClassDef) and n.name=='DimensionReducerNormalizer')
reducer_env={'np':np,'Optional':Optional,'logger':logging.getLogger(__name__)}
exec(compile(ast.Module([reducer_node],type_ignores=[]),str(reducer_file),'exec'),reducer_env)
DimensionReducerNormalizer=reducer_env['DimensionReducerNormalizer']

EXPECTED = '1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95'
IDENTITY = np.eye(2, dtype=complex)
PAULI = [IDENTITY, np.array([[0,1],[1,0]]), np.array([[0,-1j],[1j,0]]), np.diag([1,-1])]
PRODUCTS = np.array([np.kron(a,b) for a in PAULI for b in PAULI])
OBS = np.array([np.kron(p,IDENTITY) for p in PAULI[1:]] + [np.kron(IDENTITY,p) for p in PAULI[1:]])
CX_AB = np.eye(4)[[0,1,3,2]]
CX_BA = np.eye(4)[[0,3,2,1]]
PAIRS = [(0,1),(2,3),(4,5),(6,7),(1,3),(5,7),(3,7)]


def ry(angle):
    c,s=np.cos(angle/2),np.sin(angle/2)
    return np.array([[c,-s],[s,c]])


def rz(angle):
    return np.diag(np.exp(0.5j*angle*np.array([-1,1])))


def bloch_marginals(angles, weights):
    # Each pair of active qubits comes from disjoint subtrees. Its input reduced
    # density matrix is the tensor product of the two incoming single-qubit states.
    # Later unitaries on other qubits leave a retired qubit's marginal unchanged.
    angles=np.asarray(angles,dtype=float)
    s,c=np.sin(angles),np.cos(angles)
    n=len(angles)
    states=np.stack([np.ones_like(s),s*c,s*s,c],axis=-1)
    for k,(a,b) in enumerate(PAIRS):
        w=weights[6*k:6*k+6]
        u=CX_AB @ np.kron(rz(w[4]),rz(w[5])) @ CX_BA @ np.kron(ry(w[2]),ry(w[3])) @ CX_AB @ np.kron(ry(w[0]),ry(w[1]))
        observable=u.conj().T@OBS@u
        transfer=np.einsum('oji,kij->ko',observable,PRODUCTS).real/4
        pair=(states[:,a,:,None]*states[:,b,None,:]).reshape(n,16) @ transfer
        states[:,a,1:]=pair[:,:3]
        states[:,b,1:]=pair[:,3:]
    return np.clip((1-states[:,:,3])/2,0,1)


class FastPool(QCNNPool):
    def marginals_batch(self,X,weights=None):
        return bloch_marginals(X,self.weights if weights is None else weights)

    def forward_batch(self,X,weights=None):
        return self.marginals_batch(X,weights)[:,7]


def prepare_data():
    source_hash=hashlib.sha256(args.source.read_bytes()).hexdigest()
    expected=EXPECTED if args.dataset=='nsl' else 'bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa'
    if source_hash!=expected:
        raise ValueError('Unexpected public source SHA-256')
    # Read the exact column, mapping and quota declarations from the supplied
    # replication program without importing its neural-network dependencies.
    tree=ast.parse((args.bundle/'11_replication.py').read_text())
    selected=[]
    for item in tree.body:
        if isinstance(item,ast.Assign) and isinstance(item.targets[0],ast.Name) and item.targets[0].id in ('NSL_COLS','NSL_FAMILY'):
            selected.append(item)
        if isinstance(item,ast.For) and 'NSL_FAMILY' in ast.unparse(item):
            selected.append(item)
    definitions={}
    exec(compile(ast.Module(selected,type_ignores=[]),'replication-definitions','exec'),definitions)
    if args.dataset=='nsl':
        df=pd.read_csv(args.source,header=None,names=definitions['NSL_COLS'])
        fam=df.label.map(lambda x:'Normal' if x=='normal' else definitions['NSL_FAMILY'].get(x,'Other'))
        quota=[('Normal',750),('DoS',334),('Probe',333),('R2L',333),('U2R',21)]
        model=df.drop(columns=['protocol_type','service','flag','label','difficulty'])
        y=(df.label!='normal').to_numpy(dtype=int)
    else:
        df=pd.read_csv(args.source)
        fam=df.attack_cat
        quota=[('Normal',750),('Exploits',334),('Fuzzers',333),('Reconnaissance',333),('Worms',21)]
        model=df.drop(columns=['id','proto','service','state','attack_cat','label'])
        y=df.label.to_numpy(dtype=int)
    rng=np.random.RandomState(42)
    old=[]
    for f,count in quota:
        choices=np.flatnonzero(fam==f)
        old.extend(rng.choice(choices,count,replace=False).tolist())
    x=model.to_numpy(float)
    rounded=np.round(x,6)
    assert np.isfinite(rounded).all()
    # Exact equality on complete tuples; a hash collision cannot merge two rows.
    _,representative,group=np.unique(rounded,axis=0,return_index=True,return_inverse=True)
    ng=len(representative)
    group=np.asarray(group).reshape(-1)
    positives=np.bincount(group,weights=y,minlength=ng)
    counts=np.bincount(group,minlength=ng)
    conflict=(positives>0)&(positives<counts)
    old_group=np.zeros(ng,dtype=bool)
    old_group[group[old]]=True
    eligible=np.sort(representative[~(conflict|old_group)])
    assert len(np.unique(group[eligible]))==len(eligible) and not set(group[eligible]).intersection(group[old])
    return x,y,eligible,{
        'source_sha256':source_hash,'source_rows':len(x),'n_unique':ng,'original_quota_rows':len(old),
        'original_quota_groups':int(old_group.sum()),'all_rows_in_original_groups':int(counts[old_group].sum()),
        'conflicting_groups':int(conflict.sum()),'conflicting_groups_outside_original':int((conflict&~old_group).sum()),
        'eligible_unique_rows':len(eligible),'eligible_positives':int(y[eligible].sum()),'features':model.columns.tolist()
    }


def threshold(y,prob):
    candidates=np.arange(0.01,1,0.01)
    scores=[f1_score(y,prob>t,average='macro') for t in candidates]
    return float(candidates[np.argmax(scores)])


def paired(y,q,l,seed):
    # Multinomial over the eight joint (label, QCNN call, logistic call) cells
    # is exactly the common-row bootstrap for these two binary macro-F1 scores.
    cells=np.bincount(4*y+2*q+l,minlength=8)
    reps=np.random.default_rng(seed).multinomial(len(y),cells/len(y),2000).reshape(-1,2,2,2)
    def macro(counts):
        tn,fp,fn,tp=counts.reshape(-1,4).T
        return tp/(2*tp+fp+fn)+tn/(2*tn+fn+fp)
    delta=macro(reps.sum(axis=3))-macro(reps.sum(axis=2))
    b=int(((q==y)&(l!=y)).sum())
    c=int(((l==y)&(q!=y)).sum())
    return dict(q_only_correct=b,lr_only_correct=c,delta_macro_f1=float(f1_score(y,q,average='macro')-f1_score(y,l,average='macro')),ci95=np.quantile(delta,[.025,.975]).tolist(),mcnemar_p=binomtest(b,b+c).pvalue if b+c else 1.)


def main():
    rng=np.random.default_rng(519)
    ref=QCNNPool()
    maxerr=0
    for trial in range(3):
        w=rng.normal(size=42)
        angles=rng.uniform(-np.pi,np.pi,(12,8))
        discrepancy=np.abs(ref.marginals_batch(angles,w)-bloch_marginals(angles,w)).max()
        maxerr=max(maxerr,float(discrepancy))
    assert maxerr<1e-12,maxerr
    x,y,eligible,manifest=prepare_data()
    manifest.update(qiskit_max_abs_discrepancy=maxerr,reference_vectors=36,reference_marginals=288,
                    versions={m.__name__:m.__version__ for m in (qiskit,np,pd,scipy,sklearn)},python=platform.python_version())
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(manifest,flush=True)
    results=[]
    for split in (101,202,303):
        permutation=np.random.default_rng(split).permutation(eligible)
        test=permutation[:7000];val=permutation[7000:14000];pool=permutation[14000:]
        largest=100000 if args.dataset=='nsl' else 80000
        assert len(pool)>=largest
        np.savez_compressed(OUT/f'row_ids_{split}.npz',test=test,validation=val,training_order=pool[:largest])
        for n in (1314,10000,50000,largest):
            train=pool[:n];ids=np.r_[train,val,test];v=slice(n,n+len(val));t=slice(n+len(val),None)
            yy=y[train];xm=x[train].mean(axis=0);xs=x[train].std(axis=0);xs[xs<1e-8]=1
            z=np.clip((x[ids]-xm)/xs,-5,5).astype(np.float32)
            reducer=DimensionReducerNormalizer(8);reducer.fit(z[:n],yy)
            angles=reducer.transform(z)
            ranks=QuantileTransformer(n_quantiles=min(1000,n),subsample=10**9,random_state=0)
            qa=np.pi*ranks.fit(angles[:n]).transform(angles)
            qc=FastPool();qc.train(qa[:n],yy,seed=0)
            m=np.concatenate([qc.marginals_batch(qa[j:j+2048]) for j in range(0,len(qa),2048)])
            untrained=FastPool();untrained.reset_weights(0)
            m0=np.concatenate([untrained.marginals_batch(qa[j:j+2048]) for j in range(0,len(qa),2048)])
            lr=lambda:LogisticRegression(max_iter=1000,random_state=0)
            models={'QCNN':(lr(),m),'LR_rank':(lr(),qa),'LR_original':(lr(),angles),
                    'QCNN_initial':(lr(),m0), 'HGB_8D':(HistGradientBoostingClassifier(random_state=0,early_stopping=False,max_iter=100,max_leaf_nodes=7,learning_rate=0.1,l2_regularization=1),qa),
                    ('HGB_38D' if args.dataset=='nsl' else 'HGB_39D'):(HistGradientBoostingClassifier(random_state=0,early_stopping=False,max_iter=100),x[ids])}
            row={'split':split,'training_n':n,'training_positives':int(yy.sum()),'validation_positives':int(y[val].sum()),'test_positives':int(y[test].sum()),'models':{}}
            calls={};preds={}
            for name,(model,features) in models.items():
                model.fit(features[:n],yy)
                pv=model.predict_proba(features[v])[:,1]
                tau=threshold(y[val],pv);pt=model.predict_proba(features[t])[:,1];yh=(pt>tau).astype(int)
                row['models'][name]={'threshold':tau,'macro_f1':f1_score(y[test],yh,average='macro'),'mcc':matthews_corrcoef(y[test],yh),'confusion':confusion_matrix(y[test],yh).tolist()}
                calls[name]=yh;preds['val_'+name]=pv;preds['test_'+name]=pt
            row['paired']=paired(y[test],calls['QCNN'],calls['LR_rank'],split+n)
            np.savez_compressed(OUT/f'scores_{split}_{n}.npz',test_y=y[test],val_y=y[val],weights=qc.weights,**preds)
            results.append(row)
            print(split,n,{k:round(v['macro_f1'],4) for k,v in row['models'].items()},flush=True)
            (OUT/'measurements.json').write_text(json.dumps(results,indent=2))
    p=np.array([r['paired']['mcnemar_p'] for r in results])
    order=np.argsort(p);adjusted=np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    for i,a in zip(order,adjusted):
        results[i]['paired']['mcnemar_holm_p']=float(a)
    (OUT/'measurements.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
