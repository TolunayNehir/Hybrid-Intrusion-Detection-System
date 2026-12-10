"""Matched readout ablation on the original primary training and validation partitions.

python paired_readout_training.py SIZE_STUDY ORIGINAL_SUPPLEMENTARY_DATA2 OUTPUT_JSON
Fixed design: 5 paired seeds, 200 Adam steps, minibatch 32, logistic training
head on q7 or all eight marginals. Same angles, head initializer, batches and
step sizes within seed. Both arms refit the identical eight-feature ridge
logistic head on training after step 200. Primary outcome: validation log loss.
The unfitted circuit uses the same initial angles. No use of the test partition.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import QuantileTransformer

STEPS = 200
BATCH = 32


def read_partitions(bundle):
    base = bundle / "results"
    with np.load(base / "fisher_pca_features.npz") as f:
        transform = QuantileTransformer(n_quantiles=1000, subsample=10**9, random_state=0).fit(f["R_train"])
        X = {k:np.pi*transform.transform(f["R_"+k]) for k in ("train","val")}
    y = {}
    for k in X:
        with np.load(base/"predictions"/f"classical8d_{k}.npz") as f:
            y[k] = f["y"].astype(int)
    return X, y


def validation_loss(qsim, circuit, X, y, theta):
    train = qsim.marginals(circuit, X["train"], theta)
    val = qsim.marginals(circuit, X["val"], theta)
    h = LogisticRegression(C=1., max_iter=1000, random_state=0).fit(train,y["train"])
    return float(log_loss(y["val"], h.predict_proba(val)[:,1]))


def train(qsim,circuit,X,y,seed,theta,head,mask):
    # Keep the dense parameter indexing and order of the original initializer.
    count = circuit["n_params"]
    par = np.r_[theta,head,0.]
    lr = np.r_[np.full(count,.02),np.full(9,.05)]
    m1 = np.zeros_like(par)
    m2 = np.zeros_like(par)
    order_rng = np.random.RandomState(seed+20_000)
    step = 0
    while step < STEPS:
        order = order_rng.permutation(len(y))
        for start in range(0,len(y),BATCH):
            idx = order[start:start+BATCH]
            w = par[count:-1] * mask
            def derivative(M):
                error = (expit(M @ w + par[-1]) - y[idx]) / len(idx)
                return error[:,None] * w
            M, rawg = qsim.marginals_and_grad(circuit,X[idx],par[:count],derivative)
            err = (expit(M @ w + par[-1]) - y[idx]) / len(idx)
            grad = np.r_[rawg, (M.T @ err)*mask, err.sum()]
            step += 1
            m1 = .9*m1 + .1*grad
            m2 = .999*m2 + .001*grad**2
            par -= lr*(m1/(1-.9**step))/(np.sqrt(m2/(1-.999**step))+1e-8)
            if step == STEPS:
                break
    return par[:count]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("study","bundle","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    sys.path.insert(0,str(a.study.resolve()))
    import qsim
    X,y=read_partitions(a.bundle)
    c=qsim.make_circuit("qcnn",8)
    result={"train_n":len(y["train"]), "validation_n":len(y["val"]), "steps":STEPS,
            "batch":BATCH, "circuit":"qcnn", "outcome":"validation log loss after common eight-output refit", "by_seed":[]}
    single=np.zeros(8)
    single[c["readout"]]=1.
    for seed in range(5):
        rng=np.random.RandomState(seed)
        theta=rng.uniform(-.2,.2,c["n_params"])
        head=rng.randn(8)*.05
        row={"seed":seed,"initial_circuit":validation_loss(qsim,c,X,y,theta)}
        for key,mask in (("single",single),("eight",np.ones(8))):
            fitted=train(qsim,c,X["train"],y["train"],seed,theta,head,mask)
            row[key]=validation_loss(qsim,c,X,y,fitted)
        row["eight_minus_single"]=row["eight"]-row["single"]
        result["by_seed"].append(row)
        print(row,flush=True)
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
