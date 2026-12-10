"""Measure transformed-input coincidences on the fixed size-study partitions.

Example: python3 projection_overlap.py --dataset nsl --source inputs/KDDTrain+.txt --out results_complete
Pass --bundle as in experiment.py if needed.
"""
import numpy as np
import pandas as pd
import json
from sklearn.metrics import f1_score
from sklearn.preprocessing import QuantileTransformer
from experiment import OUT, args, prepare_data, DimensionReducerNormalizer


def matches(train, test):
    merged=np.ascontiguousarray(np.concatenate([train,test]))
    # Exact numerical tuple equality rather than byte equality of signed zero.
    _,inv=np.unique(merged,axis=0,return_inverse=True)
    inv=inv.reshape(-1)
    return np.isin(inv[len(train):],inv[:len(train)])


def main():
    x,y,_,_=prepare_data()
    rows=[]
    runs=json.loads((OUT/'measurements.json').read_text())
    for seed in [101,202,303]:
        saved=np.load(OUT/f'row_ids_{seed}.npz')
        val,test=saved['validation'],saved['test']
        for n in [1314,10000,50000,len(saved['training_order'])]:
            train=saved['training_order'][:n]
            joined=x[np.r_[train,val,test]]
            means=joined[:n].mean(0)
            scales=joined[:n].std(0)
            scales[scales<1e-8]=1
            z=np.clip((joined-means)/scales,-5,5).astype(np.float32)
            reducer=DimensionReducerNormalizer(8)
            reducer.fit(z[:n],y[train])
            a=reducer.transform(z)
            transformer=QuantileTransformer(n_quantiles=min(1000,n),subsample=10**9,random_state=0)
            qa=np.pi*transformer.fit(a[:n]).transform(a)
            overlap={}
            for name,table in [('raw6',np.round(joined,6)),('clipped',z),('projected',a),('quantile_angle',qa)]:
                overlap[name+'_train_test']=int(matches(table[:n],table[n+len(val):]).sum())
                overlap[name+'_val_test']=int(matches(table[n:n+len(val)],table[n+len(val):]).sum())
            assert not overlap['raw6_train_test'] and not overlap['raw6_val_test']
            # Conditional sensitivity after removal of post-transform matches,
            # retaining the original trained model and validation cutoff.
            novel=~matches(qa[:n+len(val)],qa[n+len(val):])
            scores=np.load(OUT/f'scores_{seed}_{n}.npz')
            run=next(r for r in runs if r['split']==seed and r['training_n']==n)
            overlap['distinct_from_train_and_val_n']=int(novel.sum())
            for model in ['QCNN','LR_rank']:
                call=scores['test_'+model] > run['models'][model]['threshold']
                overlap[model+'_macro_f1_distinct']=f1_score(y[test][novel],call[novel],average='macro')
            rows.append(dict(dataset=args.dataset,split=seed,n=n,test_n=len(test),**overlap))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'projection_overlap.csv',index=False)
    print(frame.groupby('n')[['clipped_train_test','projected_train_test','quantile_angle_train_test']].agg(['min','max']))


if __name__=='__main__':
    main()
