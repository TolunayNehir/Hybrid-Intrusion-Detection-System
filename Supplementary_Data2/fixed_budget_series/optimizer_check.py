"""Reproduce the optimizer path and count training-example draws for each fit."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import QuantileTransformer
from experiment import OUT, FastPool, DimensionReducerNormalizer, prepare_data


class CountedPool(FastPool):
    calls=0

    def forward_batch(self, X, weights=None):
        self.calls+=1
        return super().forward_batch(X,weights)


def main():
    x,y,_,_=prepare_data()
    records=[]
    for split in (101,202,303):
        ii=np.load(OUT/f'row_ids_{split}.npz')['training_order']
        for n in (1314,10000,50000,len(ii)):
            train=ii[:n]
            raw=x[train]
            s=raw.std(0);s[s<1e-8]=1
            z=np.clip((raw-raw.mean(0))/s,-5,5).astype(np.float32)
            reducer=DimensionReducerNormalizer(8)
            reducer.fit(z,y[train])
            angles=reducer.transform(z)
            tr=QuantileTransformer(n_quantiles=min(1000,n),subsample=10**9,random_state=0)
            q=np.pi*tr.fit(angles).transform(angles)
            model=CountedPool()
            model.train(q,y[train],seed=0)
            previous=np.load(OUT/f'scores_{split}_{n}.npz')['weights']
            diff=float(np.abs(previous-model.weights).max())
            # Transform of the training rows may be last-bit-sensitive to GEMM
            # batch shape. Count only if the saved optimizer result is reproduced.
            assert diff<1e-6,(split,n,diff)
            steps=model.calls//2
            rng=np.random.RandomState(10000)
            sampled=[]
            for _ in range(steps):
                sampled.extend(rng.randint(0,n,size=5))
                rng.randint(0,2,42)
            records.append(dict(split=split,n=n,steps=steps,example_draws=5*steps,distinct_examples=len(set(sampled)),max_abs_weight_error=diff))
    pd.DataFrame(records).to_csv(OUT/'optimizer_check.csv',index=False)
    print(pd.DataFrame(records).groupby('n')[['steps','distinct_examples']].agg(['min','max']))


if __name__=='__main__':
    main()
