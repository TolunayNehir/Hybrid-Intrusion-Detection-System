"""Gradient statistics at initialisation for the circuits of the paper.

Usage:  python gradvar.py <primary_csv> <out_json> [--ncpu N] [--ninit 200] [--quick]

For each circuit (re-uploading VQC with n qubits and L layers; QCNN-style pooling circuit
with n qubits) and each start distribution, the circuit parameters are drawn 200 times and
the exact gradient is evaluated on one fixed batch of 32 training events of the primary
corpus, encoded as in the paper (z-score and clip, class-mean-difference direction plus
n-1 residual principal directions, quantile map to [0, pi], all fitted on the 1311
training events).

Two functions are differentiated:
  bce     cross-entropy of the single readout qubit (the training loss of the paper)
  prob    batch mean of the readout probability P(readout = 1)
Reported per configuration: the number of parameters whose derivative is not identically
zero (those inside the backward light cone of the readout qubit), the variance over the
200 draws of each of these partial derivatives (median, mean, min over parameters, and the
maximum), and the mean gradient norm.
"""
import os, sys, json, time, argparse
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, pandas as pd, multiprocessing as mp
from sklearn.preprocessing import QuantileTransformer
import qsim
from run_size import fit_reducer, reduce

DATA = {}


def encoded_batch(primary_csv, n, nb=32):
    df = pd.read_csv(primary_csv)
    fc = [c for c in df.columns if c not in ("row_id", "partition", "label", "target_binary")]
    tr = (df["partition"] == "train").to_numpy()
    X = df[fc].to_numpy(np.float64); y = df["target_binary"].to_numpy().astype(int)
    mean = X[tr].mean(0); std = X[tr].std(0); std[std < 1e-8] = 1.0
    Z = np.clip((X - mean) / std, -5, 5).astype(np.float32).astype(np.float64)
    rd = fit_reducer(Z[tr], y[tr], q=n); R = reduce(rd, Z[tr])
    A = np.pi * QuantileTransformer(n_quantiles=1000, output_distribution="uniform", subsample=int(1e9),
                                    random_state=0).fit_transform(R)
    idx = np.random.RandomState(7).choice(len(A), nb, replace=False)
    return A[idx], y[tr][idx].astype(np.float64)


def one(cfg):
    key, n, init, ninit = cfg
    t0 = time.perf_counter()
    c = qsim.make_circuit(key, n); X, y = DATA[n]; ro = c["readout"]; B = len(y)
    rng = np.random.RandomState(12345 + 1000 * n + (0 if init == "small" else 1) + 17 * c["n_params"])
    lim = 0.2 if init == "small" else np.pi
    gb = np.empty((ninit, c["n_params"])); gp = np.empty_like(gb); loss = np.empty(ninit)

    def d_bce(m):
        p = np.clip(m[:, ro], 1e-6, 1 - 1e-6); d = np.zeros_like(m)
        d[:, ro] = (p - y) / (p * (1 - p)) / B; return d

    def d_prob(m):
        d = np.zeros_like(m); d[:, ro] = 1.0 / B; return d
    for k in range(ninit):
        th = rng.uniform(-lim, lim, c["n_params"])
        m, gb[k] = qsim.marginals_and_grad(c, X, th, d_bce)
        _, gp[k] = qsim.marginals_and_grad(c, X, th, d_prob)
        p = np.clip(m[:, ro], 1e-6, 1 - 1e-6); loss[k] = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    def summ(g):
        # A parameter outside the backward light cone of the readout qubit has a gradient
        # that is zero for every draw (to rounding). "active" parameters are the others.
        v = g.var(axis=0, ddof=1); act = np.abs(g).max(axis=0) > 1e-10; va = v[act]
        return {"n_active": int(act.sum()), "active_index": np.flatnonzero(act).tolist(),
                "var_median_active": float(np.median(va)) if len(va) else 0.0,
                "var_mean_active": float(va.mean()) if len(va) else 0.0,
                "var_min_active": float(va.min()) if len(va) else 0.0,
                "var_max": float(v.max()), "var_mean_all": float(v.mean()),
                "mean_grad_norm": float(np.linalg.norm(g, axis=1).mean())}
    return {"circuit": key, "n_qubits": n, "n_params": c["n_params"], "init": init, "n_init": ninit, "batch": B,
            "bce": summ(gb), "prob": summ(gp), "loss_mean": float(loss.mean()), "loss_std": float(loss.std(ddof=1)),
            "seconds": round(time.perf_counter() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("primary_csv"); ap.add_argument("out_json")
    ap.add_argument("--ncpu", type=int, default=1); ap.add_argument("--ninit", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    ns = [4, 6, 8, 10, 12]; Ls = [1, 2, 4, 6, 8]; qn = [4, 8, 16]
    if a.quick: ns, Ls, qn, a.ninit = [4, 8], [1, 4], [4, 8], 10
    for n in sorted(set(ns + qn)): DATA[n] = encoded_batch(a.primary_csv, n)
    cfgs = [("reup%d" % L, n, init, a.ninit) for n in ns for L in Ls for init in ("small", "full")]
    cfgs += [("qcnn", n, init, a.ninit) for n in qn for init in ("small", "full")]
    cfgs.sort(key=lambda c: -(2 ** c[1]) * (int(c[0][4:]) if c[0].startswith("reup") else 3))
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        res = []
        for r in pool.imap_unordered(one, cfgs):
            res.append(r); print(r["circuit"], r["n_qubits"], r["init"], "active %d/%d" % (r["bce"]["n_active"], r["n_params"]), "var_median_active(bce)=%.3e" % r["bce"]["var_median_active"],
                                 r["seconds"], "s", flush=True)
    res.sort(key=lambda r: (r["circuit"], r["n_qubits"], r["init"]))
    json.dump({"note": "small = uniform(-0.2, 0.2), the start distribution of the paper; full = uniform(-pi, pi)",
               "results": res}, open(a.out_json, "w"), indent=1)
    print("wrote", a.out_json)


if __name__ == "__main__":
    main()
