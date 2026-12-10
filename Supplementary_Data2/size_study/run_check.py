"""Size study, sensitivity checks added after the main run (post hoc, labelled as such).

Usage:  python run_check.py <benchmark> <realisation> <raw_dir> <primary_csv> <out_dir> [--ncpu N] [--smoke]

(a) qcnn_exact_long: the exact-gradient QCNN fit of run_size.py with the step limit raised from
    4,000 to 40,000; every other setting (batch 128, steps 0.02 / 0.05, validation check interval,
    stop after 10 checks without an improvement of 1e-4, best parameters kept) unchanged. Scored
    with the refitted logistic head (_m8, as in the main run) and with the jointly trained head
    (_joint). The validation-loss history is stored, so the step of the returned parameters is known.
(b) mlp4_matched: a tanh network with one hidden layer of four units (41 parameters) on the same
    quantile angles, trained with the same procedure as the circuit: Adam, batch 128, step 0.02
    for the hidden layer and 0.05 for the output layer, the same validation checks and stopping
    rule on the external validation rows, limit 40,000 steps. Scored with its own output layer
    (mlp4_matched) and with a logistic regression refitted on its four hidden activations
    (mlp4_matched_refit).
Same pools, splits and test events as the size study (checked against its stored row indices).
"""
import sys, os, json, time, argparse, hashlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, multiprocessing as mp
from pathlib import Path
from sklearn.linear_model import LogisticRegression
import pools, qsim, run_size as rs

LIMIT = 40000
G = {}


def mlp_forward(p, X, d, h):
    """Hidden activations and output probability of the 8 -> 4 (tanh) -> 1 network."""
    n1 = d * h + h
    H = np.tanh(X @ p[:d * h].reshape(d, h) + p[d * h:n1]); return H, qsim._sig(H @ p[n1:-1] + p[-1])


def mlp_loss_grad(p, X, y, d, h):
    """Mean cross-entropy and its gradient with respect to all 41 parameters."""
    n1 = d * h + h; H, q = mlp_forward(p, X, d, h); e = (q - y) / len(y)
    gH = np.outer(e, p[n1:-1]) * (1 - H ** 2)
    qc = np.clip(q, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(qc) + (1 - y) * np.log(1 - qc))), np.concatenate([(X.T @ gH).ravel(), gH.sum(0), H.T @ e, [e.sum()]])


def mlp_self_test():
    rng = np.random.RandomState(0); X = rng.uniform(0, np.pi, (16, 8)); y = rng.randint(0, 2, 16).astype(float); p = rng.randn(41) * 0.5
    g = mlp_loss_grad(p, X, y, 8, 4)[1]; gn = np.zeros(41)
    for k in range(41):
        e = np.zeros(41); e[k] = 1e-6; gn[k] = (mlp_loss_grad(p + e, X, y, 8, 4)[0] - mlp_loss_grad(p - e, X, y, 8, 4)[0]) / 2e-6
    err = float(np.abs(g - gn).max()); print("mlp4   params= 41 max|analytic - finite difference| = %.2e" % err, flush=True)
    assert err < 1e-6, "network gradient self-test failed"


def train_mlp(Xtr, ytr, Xva, yva, seed, batch_size=128, lr_hidden=0.02, lr_out=0.05, max_steps=LIMIT, patience=10, min_delta=1e-4):
    rng0 = np.random.RandomState(seed); d = Xtr.shape[1]; h = 4
    W1 = rng0.uniform(-1, 1, (d, h)) * np.sqrt(6.0 / (d + h)); b1 = np.zeros(h)
    w2 = rng0.uniform(-1, 1, h) * np.sqrt(6.0 / (h + 1)); b2 = 0.0
    par = np.concatenate([W1.ravel(), b1, w2, [b2]]); n1 = d * h + h
    lr = np.concatenate([np.full(n1, lr_hidden), np.full(h + 1, lr_out)])
    rng = np.random.RandomState(seed + 20_000); ytr = ytr.astype(np.float64); yva = yva.astype(np.float64)
    N = len(Xtr); bs = min(batch_size, N); spe = int(np.ceil(N / bs)); every = max(50, min(spe, 200))
    m1 = np.zeros_like(par); m2 = np.zeros_like(par); t = 0; best = (float("inf"), par.copy(), 0); pc = patience; step = 0; hist = []

    def fwd(p, X):
        return mlp_forward(p, X, d, h)
    done = False
    while not done:
        order = rng.permutation(N)
        for s in range(0, N, bs):
            idx = order[s:s + bs]; Xb, yb = Xtr[idx], ytr[idx]
            g = mlp_loss_grad(par, Xb, yb, d, h)[1]
            t += 1; m1 = 0.9 * m1 + 0.1 * g; m2 = 0.999 * m2 + 0.001 * g * g
            par = par - lr * (m1 / (1 - 0.9 ** t)) / (np.sqrt(m2 / (1 - 0.999 ** t)) + 1e-8); step += 1
            if step % every == 0 or step == max_steps:
                pv = np.clip(fwd(par, Xva)[1], 1e-9, 1 - 1e-9); vl = float(-np.mean(yva * np.log(pv) + (1 - yva) * np.log(1 - pv)))
                hist.append((step, vl))
                if vl < best[0] - min_delta: best = (vl, par.copy(), step); pc = patience
                else: pc -= 1
                if pc <= 0 or step >= max_steps: done = True; break
    return (lambda X: fwd(best[1], X)), {"steps": step, "returned_step": best[2], "best_val_loss": best[0], "val_loss_history": hist}


def unit(task):
    kind, si, seed = task; t0 = time.perf_counter()
    Z, R, A, Y = G["feat"][si]
    if kind == "qcnn_exact_long":
        c = qsim.make_circuit("qcnn", 8); kw = dict(rs.EXACT); kw["max_steps"] = G["limit"]
        th, hw, hb, info = qsim.train_exact(c, A["tr"], Y["tr"], A["va"], Y["va"], seed, **kw)
        # step of the returned parameters: replay the acceptance rule of train_exact (a check is accepted
        # only if it improves the last accepted loss by more than min_delta)
        best_vl, ret = float("inf"), 0
        for st, vl in info["val_loss_history"]:
            if vl < best_vl - kw["min_delta"]: best_vl, ret = vl, int(st)
        assert abs(best_vl - info["best_val_loss"]) < 1e-15
        info["returned_step"] = ret
        M = {k: qsim.marginals(c, A[k], th) for k in A}
        hd = LogisticRegression(C=1.0, max_iter=1000, random_state=0).fit(M["tr"], Y["tr"])
        outs = {"qcnn_exact_long_m8": (hd.predict_proba(M["va"])[:, 1], hd.predict_proba(M["te"])[:, 1]),
                "qcnn_exact_long_joint": (qsim._sig(M["va"] @ hw + hb), qsim._sig(M["te"] @ hw + hb))}
    else:
        f, info = train_mlp(A["tr"], Y["tr"], A["va"], Y["va"], seed, max_steps=G["limit"])
        Hs = {k: f(A[k]) for k in A}
        hd = LogisticRegression(C=1.0, max_iter=1000, random_state=0).fit(Hs["tr"][0], Y["tr"])
        outs = {"mlp4_matched": (Hs["va"][1], Hs["te"][1]),
                "mlp4_matched_refit": (hd.predict_proba(Hs["va"][0])[:, 1], hd.predict_proba(Hs["te"][0])[:, 1])}
    res = []
    for arm, (pv, pt) in outs.items():
        t = rs.threshold(pv, Y["va"]); pred = pt > t
        res.append({"arm": "%s|%d" % (arm, seed), "size": rs.TRAIN_SIZES[si], "thr": t,
                    "val_macro_f1": float(rs.macro_f1(Y["va"], pv > t)), "test_macro_f1": float(rs.macro_f1(Y["te"], pred)),
                    "test_accuracy": float(np.mean(pred == Y["te"].astype(bool))), "info": info, "prob_test": pt, "pred_test": pred})
    return task, time.perf_counter() - t0, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark"); ap.add_argument("realisation", type=int)
    ap.add_argument("raw_dir"); ap.add_argument("primary_csv"); ap.add_argument("out_dir")
    ap.add_argument("--ncpu", type=int, default=1); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); G["limit"] = LIMIT
    mlp_self_test()
    if a.smoke:
        rs.TRAIN_SIZES[:] = [300, 600]; rs.VAL_SIZES[:] = [100, 200]; rs.N_TEST = 400; rs.N_VAL = 200; G["limit"] = 300
    t0 = time.time()
    X, y, fam, g, fcols, info = pools.load_pool(a.benchmark, a.raw_dir, a.primary_csv)
    gmax = np.zeros(g.max() + 1, dtype=np.int8); gmin = np.ones(g.max() + 1, dtype=np.int8)
    np.maximum.at(gmax, g, y); np.minimum.at(gmin, g, y)
    keep = (gmax == gmin)[g]; pool_index = np.flatnonzero(keep)
    X, y, g = X[keep], y[keep], g[keep]; _, g = np.unique(g, return_inverse=True)
    te, va, tr = rs.draw_split(g, 1000 + a.realisation)
    out = Path(a.out_dir) / a.benchmark / ("real%02d" % a.realisation)
    if not a.smoke:
        z = np.load(out / "predictions.npz")
        assert np.array_equal(z["test_rows"], pool_index[te]) and np.array_equal(z["val_rows"], pool_index[va]) \
            and np.array_equal(z["train_rows"], pool_index[tr]) and np.array_equal(z["y_test"], y[te])
    rs.G.update(X=X, y=y, te=te, va=va, tr=tr)
    G["feat"] = [rs.prepare(si) for si in range(len(rs.TRAIN_SIZES))]
    tasks = [(k, si, s) for si in reversed(range(len(rs.TRAIN_SIZES))) for k in ("qcnn_exact_long", "mlp4_matched") for s in rs.SEEDS]
    rows = []; probs = {}
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        for task, dt, res in pool.imap_unordered(unit, tasks):
            for r in res:
                key = "%s|%d" % (r["arm"], r["size"]); probs[key] = r.pop("prob_test").astype(np.float64); probs["decision|" + key] = r.pop("pred_test")
                r["seconds_unit"] = round(dt, 1); rows.append(r)
            print("done", task, round(dt, 1), "s steps", res[0]["info"]["steps"], "returned", res[0]["info"]["returned_step"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions_check.npz", **probs)
    meta = {"benchmark": a.benchmark, "realisation": a.realisation, "smoke": bool(a.smoke), "step_limit": G["limit"],
            "train_sizes": rs.TRAIN_SIZES, "val_sizes": rs.VAL_SIZES, "wall_seconds": round(time.time() - t0, 1),
            "code_sha256": {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest() for f in ("run_check.py", "run_size.py", "qsim.py", "pools.py")},
            "rows": sorted(rows, key=lambda r: (r["size"], r["arm"]))}
    (out / "metrics_check.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out, "wall", meta["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
