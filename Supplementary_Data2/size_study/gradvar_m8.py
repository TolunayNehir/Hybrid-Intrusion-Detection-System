"""Gradient statistics for the eight-marginal objective (companion to gradvar.py).

Usage:  python gradvar_m8.py <primary_csv> <out_json> [--ninit 200]

gradvar.py differentiates the single-qubit readout loss of the submitted paper. Here the
loss is the one the size study trains: cross-entropy of a logistic head on all eight final
marginals. For each of 200 draws of the circuit parameters the head is fitted by logistic
regression (C = 1) on the marginals of a fixed batch of 256 encoded training events of the
primary corpus, and the exact gradient of the batch cross-entropy with respect to the
circuit parameters is taken with that head. Eight qubits; re-uploading circuits with 1, 2
and 4 layers and the QCNN-style circuit; start distribution of the paper (uniform in +-0.2)
and parameters uniform in +-pi. "Active" = absolute derivative above 1e-10 in at least one
draw.
"""
import os, sys, json, time, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from sklearn.linear_model import LogisticRegression
import qsim
from gradvar import encoded_batch

ap = argparse.ArgumentParser(); ap.add_argument("primary_csv"); ap.add_argument("out_json"); ap.add_argument("--ninit", type=int, default=200)
a = ap.parse_args()
X, y = encoded_batch(a.primary_csv, 8, nb=256); B = len(y); res = []
for key in ("reup1", "reup2", "reup4", "qcnn"):
    c = qsim.make_circuit(key, 8)
    for init, lim in (("small", 0.2), ("full", np.pi)):
        t0 = time.perf_counter(); rng = np.random.RandomState(4321 + c["n_params"] + (0 if init == "small" else 1))
        g = np.empty((a.ninit, c["n_params"])); hn = np.empty(a.ninit)
        for k in range(a.ninit):
            th = rng.uniform(-lim, lim, c["n_params"])
            M = qsim.marginals(c, X, th); h = LogisticRegression(C=1.0, max_iter=1000).fit(M, y.astype(int))
            w = h.coef_[0]; b = float(h.intercept_[0]); hn[k] = np.linalg.norm(w)
            _, g[k] = qsim.marginals_and_grad(c, X, th, lambda m: ((qsim._sig(m @ w + b) - y) / B)[:, None] * w[None, :])
        act = np.abs(g).max(axis=0) > 1e-10; v = g.var(axis=0, ddof=1)
        r = {"circuit": key, "n_qubits": 8, "n_params": c["n_params"], "init": init, "n_init": a.ninit, "batch": B,
             "n_active": int(act.sum()), "active_index": np.flatnonzero(act).tolist(),
             "var_median_active": float(np.median(v[act])), "var_min_active": float(v[act].min()), "var_max": float(v.max()),
             "mean_grad_norm": float(np.linalg.norm(g, axis=1).mean()), "mean_head_norm": float(hn.mean()),
             "seconds": round(time.perf_counter() - t0, 1)}
        res.append(r)
        print("%-6s %-5s active %d/%d  var_median_active %.2e  var_min_active %.2e  mean grad norm %.3f  (%.0f s)" % (
            key, init, r["n_active"], r["n_params"], r["var_median_active"], r["var_min_active"], r["mean_grad_norm"], r["seconds"]), flush=True)
json.dump({"note": "loss = cross-entropy of a logistic head (refitted at each draw) on the eight final marginals", "results": res}, open(a.out_json, "w"), indent=1)
