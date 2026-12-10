"""Size study: one benchmark, one split realisation, all training sizes and all models.

Usage:  python run_size.py <benchmark> <realisation> <raw_dir> <primary_csv> <out_dir> [--ncpu N] [--smoke]

benchmark    cicids | nslkdd | unsw
realisation  integer 0..9; the split is drawn with NumPy RandomState(1000 + realisation)

The design is fixed in PROTOCOL.md (written before any test score of this study existed).
Everything that is fitted (z-score, reducer, quantile map, models, heads, thresholds) uses
the training and validation rows of the given size only. Test rows are scored once per
model, size and seed with the threshold chosen on validation.
"""
import sys, os, json, time, argparse, hashlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import multiprocessing as mp
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
import pools, qsim

N_TEST, N_VAL = 13000, 13000
TRAIN_SIZES = [1311, 3700, 11100, 37000, 74000]
VAL_SIZES = [232, 650, 1950, 6500, 13000]
SEEDS = [0, 1, 2]
EXACT = dict(batch_size=128, lr_theta=0.02, lr_head=0.05, max_steps=4000, patience=10, min_delta=1e-4)
G = {}   # data shared with worker processes through fork


# ----------------------------------------------------------------------------- helpers
def macro_f1(y, yhat):
    y = y.astype(bool); yhat = yhat.astype(bool)
    tp = np.sum(y & yhat); fp = np.sum(~y & yhat); fn = np.sum(y & ~yhat); tn = np.sum(~y & ~yhat)
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    f1n = 2 * tn / (2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else 0.0
    return 0.5 * (f1p + f1n)


def threshold(pv, yv):
    """Rule of the paper: grid 0.01..0.99, first maximum of validation macro-F1, score > t."""
    best_t, best = 0.5, -1.0
    for t in np.arange(0.01, 1.0, 0.01):
        f = macro_f1(yv, pv > t)
        if f > best: best, best_t = f, t
    return float(best_t)


def sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20, 20)))


def draw_split(g, seed):
    """Group-disjoint test / validation / training rows. Groups (identical feature vectors
    after rounding to six decimals) are shuffled and laid out whole; a group cut by a
    partition boundary keeps its first part and the rest of that group is not used."""
    rng = np.random.RandomState(seed)
    rank = rng.permutation(g.max() + 1)[g]
    order = np.lexsort((rng.rand(len(g)), rank))
    gs = g[order]; parts = []; pos = 0
    for need in (N_TEST, N_VAL, TRAIN_SIZES[-1]):
        if pos + need > len(order): raise RuntimeError("pool too small")
        parts.append(order[pos:pos + need]); pos += need
        last = gs[pos - 1]
        while pos < len(order) and gs[pos] == last: pos += 1
    te, va, tr = parts
    return te, va[rng.permutation(len(va))], tr[rng.permutation(len(tr))]


def fit_reducer(Z, y, q=8):
    """Port of DimensionReducerNormalizer.fit (supervised branch) of the prototype:
    second standardisation, unit difference of class means, q-1 principal directions of
    the residual, min-max to [0, pi] with training extrema."""
    mean = Z.mean(0, keepdims=True); std = Z.std(0, keepdims=True); std = np.where(std > 0, std, 1.0)
    Xs = (Z - mean) / std
    f = Xs[y == 1].mean(0) - Xs[y == 0].mean(0); f = f / np.linalg.norm(f)
    res = Xs - np.outer(Xs @ f, f); res = res - res.mean(0)
    _, _, Vt = np.linalg.svd(res, full_matrices=False)
    P = np.column_stack([f.reshape(-1, 1), Vt[:q - 1].T]).astype(np.float32)
    red = Xs @ P
    return {"mean": mean, "std": std, "P": P, "mn": red.min(0), "mx": red.max(0)}


def reduce(rd, Z):
    red = ((Z - rd["mean"]) / rd["std"]) @ rd["P"]
    return ((red - rd["mn"]) / (rd["mx"] - rd["mn"] + 1e-8) * np.pi).astype(np.float32).astype(np.float64)


def prepare(si):
    """Features of training size index si: Z (all numeric inputs), R (reduced, min-max
    angles), A (quantile angles); everything fitted on the training rows of that size."""
    X, y = G["X"], G["y"]
    tr = G["tr"][:TRAIN_SIZES[si]]; va = G["va"][:VAL_SIZES[si]]; te = G["te"]
    mean = X[tr].mean(0); std = X[tr].std(0); std[std < 1e-8] = 1.0
    Z = {k: np.clip((X[r] - mean) / std, -5.0, 5.0).astype(np.float32).astype(np.float64)
         for k, r in (("tr", tr), ("va", va), ("te", te))}
    rd = fit_reducer(Z["tr"], y[tr])
    R = {k: reduce(rd, Z[k]) for k in Z}
    qt = QuantileTransformer(n_quantiles=min(1000, len(tr)), output_distribution="uniform",
                             subsample=int(1e9), random_state=0).fit(R["tr"])
    A = {k: np.pi * qt.transform(R[k]) for k in R}
    Y = {"tr": y[tr].astype(int), "va": y[va].astype(int), "te": y[te].astype(int)}
    return Z, R, A, Y


def lr_fit(Xtr, ytr, C=1.0):
    return LogisticRegression(C=C, max_iter=5000 if C > 1e6 else 1000, random_state=0).fit(Xtr, ytr)


def gd_head(F, y, seed, n_epochs=300, lr=0.1):
    """Linear head of the prototype: 300 full-batch gradient steps, start values drawn as
    in 11_replication.py (64 circuit start values first, then 8 head weights)."""
    rng = np.random.RandomState(seed); rng.uniform(-0.2, 0.2, 64)
    w = rng.randn(8) * 0.05; b = 0.0; yf = y.astype(np.float64)
    for _ in range(n_epochs):
        e = sig(F @ w + b) - yf
        w = w - lr * (F.T @ e) / len(yf); b = b - lr * e.mean()
    return w, b


def angle_overlap(A):
    """Test rows whose eight quantile angles (6 decimals) also occur in training or validation."""
    def keys(M):
        Mr = np.ascontiguousarray(np.round(M, 6)) + 0.0
        return Mr.view(np.dtype((np.void, Mr.dtype.itemsize * Mr.shape[1]))).ravel()
    return np.isin(keys(A["te"]), np.concatenate([keys(A["tr"]), keys(A["va"])]))


# ----------------------------------------------------------------------------- work units
def unit(task):
    kind, si, seed = task
    t0 = time.perf_counter()
    Z, R, A, Y = G["feat"][si]
    out = {}   # arm -> (prob_val, prob_test, info)

    def head_on(Mtr, Mva, Mte):
        h = lr_fit(Mtr, Y["tr"]); return h.predict_proba(Mva)[:, 1], h.predict_proba(Mte)[:, 1]

    if kind == "det":
        for arm, F in (("c8d", R), ("lr_quantile", A)):
            h = lr_fit(F["tr"], Y["tr"]); out[arm] = (h.predict_proba(F["va"])[:, 1], h.predict_proba(F["te"])[:, 1], {})
        h = lr_fit(R["tr"][:, :1], Y["tr"])
        out["fisher1d"] = (h.predict_proba(R["va"][:, :1])[:, 1], h.predict_proba(R["te"][:, :1])[:, 1], {})
        S = {k: R[k] / np.pi for k in R}
        h = lr_fit(S["tr"], Y["tr"], C=1e10); out["head_converged"] = (h.predict_proba(S["va"])[:, 1], h.predict_proba(S["te"])[:, 1], {})
        h = lr_fit(S["tr"], Y["tr"], C=1.0); out["lr_c1_scaled"] = (h.predict_proba(S["va"])[:, 1], h.predict_proba(S["te"])[:, 1], {})
        for s in SEEDS:
            w, b = gd_head(S["tr"], Y["tr"], s); out["head_gd300|%d" % s] = (sig(S["va"] @ w + b), sig(S["te"] @ w + b), {})
            w, b = gd_head(R["tr"], Y["tr"], s); out["gd300_unscaled|%d" % s] = (sig(R["va"] @ w + b), sig(R["te"] @ w + b), {})
        h = HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=0).fit(R["tr"], Y["tr"])
        out["hgb_8d"] = (h.predict_proba(R["va"])[:, 1], h.predict_proba(R["te"])[:, 1], {})
        h = HistGradientBoostingClassifier(max_iter=200, early_stopping=False, random_state=0).fit(Z["tr"], Y["tr"])
        out["hgb_all"] = (h.predict_proba(Z["va"])[:, 1], h.predict_proba(Z["te"])[:, 1], {})
    elif kind == "mlp4":
        h = MLPClassifier(hidden_layer_sizes=(4,), activation="tanh", solver="adam", learning_rate_init=0.01,
                          max_iter=2000, early_stopping=True, n_iter_no_change=20, random_state=seed).fit(A["tr"], Y["tr"])
        out["mlp4|%d" % seed] = (h.predict_proba(A["va"])[:, 1], h.predict_proba(A["te"])[:, 1], {"n_iter": int(h.n_iter_)})
    elif kind == "qcnn_spsa":
        c = qsim.make_circuit("qcnn", 8)
        th, info = qsim.train_spsa(c, A["tr"], Y["tr"], seed)
        M = {k: qsim.marginals(c, A[k], th) for k in A}
        out["qcnn_spsa_q7|%d" % seed] = (M["va"][:, 7], M["te"][:, 7], info)
        pv, pt = head_on(M["tr"], M["va"], M["te"]); out["qcnn_spsa_m8|%d" % seed] = (pv, pt, info)
    elif kind == "qcnn_fixed":
        c = qsim.make_circuit("qcnn", 8)
        th = np.random.RandomState(seed).uniform(-0.2, 0.2, c["n_params"])     # start values, untrained
        M = {k: qsim.marginals(c, A[k], th) for k in A}
        pv, pt = head_on(M["tr"], M["va"], M["te"]); out["qcnn_start_m8|%d" % seed] = (pv, pt, {})
        th = np.random.RandomState(seed + 500).uniform(-np.pi, np.pi, c["n_params"])  # random circuit
        M = {k: qsim.marginals(c, A[k], th) for k in A}
        pv, pt = head_on(M["tr"], M["va"], M["te"]); out["qcnn_random_m8|%d" % seed] = (pv, pt, {})
    elif kind in ("qcnn_exact", "reup1_exact", "reup2_exact", "reup4_exact"):
        key = kind.split("_")[0]; c = qsim.make_circuit(key, 8)
        th, hw, hb, info = qsim.train_exact(c, A["tr"], Y["tr"], A["va"], Y["va"], seed, **EXACT)
        info = dict(info); info.pop("val_loss_history")
        M = {k: qsim.marginals(c, A[k], th) for k in A}
        out["%s_exact_joint|%d" % (key, seed)] = (sig(M["va"] @ hw + hb), sig(M["te"] @ hw + hb), info)
        pv, pt = head_on(M["tr"], M["va"], M["te"]); out["%s_exact_m8|%d" % (key, seed)] = (pv, pt, info)
    elif kind == "reup4_spsa":
        c = qsim.make_circuit("reup4", 8)
        th, info = qsim.train_spsa(c, R["tr"], Y["tr"], seed)
        out["reup4_spsa_q0|%d" % seed] = (qsim.marginals(c, R["va"], th)[:, 0], qsim.marginals(c, R["te"], th)[:, 0], info)
    else:
        raise ValueError(kind)
    res = []
    for arm, (pv, pt, info) in out.items():
        t = threshold(pv, Y["va"]); pred = pt > t
        res.append({"arm": arm, "size": TRAIN_SIZES[si], "thr": t,
                    "val_macro_f1": float(macro_f1(Y["va"], pv > t)),
                    "test_macro_f1": float(macro_f1(Y["te"], pred)),
                    "test_accuracy": float(np.mean(pred == Y["te"].astype(bool))),
                    "info": info, "prob_test": pt.astype(np.float32)})
    return task, time.perf_counter() - t0, res


# ----------------------------------------------------------------------------- main
def main():
    global TRAIN_SIZES, VAL_SIZES, N_TEST, N_VAL
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark"); ap.add_argument("realisation", type=int)
    ap.add_argument("raw_dir"); ap.add_argument("primary_csv"); ap.add_argument("out_dir")
    ap.add_argument("--ncpu", type=int, default=1); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:   # tiny end-to-end check of the code path; its output is not a result
        TRAIN_SIZES[:] = [300, 600]; VAL_SIZES[:] = [100, 200]; N_TEST = 400; N_VAL = 200
        EXACT.update(max_steps=100, patience=2)
    t0 = time.time()
    X, y, fam, g, fcols, info = pools.load_pool(a.benchmark, a.raw_dir, a.primary_csv)
    # drop groups whose rows carry both labels
    gmax = np.zeros(g.max() + 1, dtype=np.int8); gmin = np.ones(g.max() + 1, dtype=np.int8)
    np.maximum.at(gmax, g, y); np.minimum.at(gmin, g, y)
    keep = (gmax == gmin)[g]
    pool_index = np.flatnonzero(keep)
    X, y, g = X[keep], y[keep], g[keep]
    _, g = np.unique(g, return_inverse=True)
    te, va, tr = draw_split(g, 1000 + a.realisation)
    assert not (set(g[te]) & set(g[va])) and not (set(g[te]) & set(g[tr])) and not (set(g[va]) & set(g[tr]))
    G.update(X=X, y=y, te=te, va=va, tr=tr)
    G["feat"] = [prepare(si) for si in range(len(TRAIN_SIZES))]
    ovl = [angle_overlap(G["feat"][si][2]) for si in range(len(TRAIN_SIZES))]
    print("pool", json.dumps(info), "rows used after conflict removal", len(X), "prep s", round(time.time() - t0, 1), flush=True)

    kinds_seeded = ["reup4_exact", "qcnn_exact", "reup2_exact", "reup1_exact", "qcnn_spsa", "qcnn_fixed",
                    "reup4_spsa", "mlp4"]
    tasks = [(k, si, s) for si in reversed(range(len(TRAIN_SIZES))) for k in kinds_seeded for s in SEEDS]
    tasks += [("det", si, -1) for si in reversed(range(len(TRAIN_SIZES)))]
    rows = []; probs = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(a.ncpu) as pool:
        for task, dt, res in pool.imap_unordered(unit, tasks):
            for r in res:
                probs["%s|%d" % (r["arm"], r["size"])] = r.pop("prob_test"); r["seconds_unit"] = round(dt, 2); rows.append(r)
            print("done", task, round(dt, 1), "s", flush=True)
    out = Path(a.out_dir) / a.benchmark / ("real%02d" % a.realisation); out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions.npz", y_test=y[te].astype(np.int8), group_test=g[te].astype(np.int32),
                        test_rows=pool_index[te].astype(np.int32), val_rows=pool_index[va].astype(np.int32),
                        train_rows=pool_index[tr].astype(np.int32),
                        **{"angle_overlap|%d" % TRAIN_SIZES[si]: ovl[si] for si in range(len(TRAIN_SIZES))},
                        **probs)
    meta = {"benchmark": a.benchmark, "realisation": a.realisation, "split_seed": 1000 + a.realisation,
            "pool": info, "rows_after_conflict_removal": int(len(X)), "n_groups": int(g.max() + 1),
            "n_test": int(len(te)), "n_test_groups": int(len(np.unique(g[te]))),
            "attack_fraction_test": float(y[te].mean()), "train_sizes": TRAIN_SIZES, "val_sizes": VAL_SIZES,
            "exact_training": EXACT, "smoke": bool(a.smoke), "wall_seconds": round(time.time() - t0, 1),
            "python": sys.version.split()[0], "numpy": np.__version__,
            "sklearn": __import__("sklearn").__version__,
            "code_sha256": {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                            for f in ("run_size.py", "qsim.py", "pools.py")},
            "angle_overlap_test_rows": {str(TRAIN_SIZES[si]): int(ovl[si].sum()) for si in range(len(TRAIN_SIZES))},
            "rows": sorted(rows, key=lambda r: (r["size"], r["arm"]))}
    (out / "metrics.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out, "wall", meta["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
