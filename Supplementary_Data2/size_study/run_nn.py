"""Size study, add-on: the prototype's CNN and feature-grouped RNN on the same splits.

Usage:  python run_nn.py <benchmark> <realisation> <raw_dir> <primary_csv> <out_dir> [--ncpu N] [--smoke]

Uses the split of run_size.py (same pool, same RandomState) and checks that its test, validation
and training rows are identical to those stored by the size study before anything is fitted.
Inputs: all numeric features, z-scored on the training rows of the given size and clipped at +-5,
as in the paper. Settings: the documented ones (Adam, step 0.001, 40 epochs, batch 32,
class-weighted cross-entropy; RNN with weight decay 1e-4, gradient clipping and step schedule).
Threshold on the validation rows of the given size; one test evaluation per model, size and seed.
"""
import sys, os, json, time, argparse, hashlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, multiprocessing as mp
from pathlib import Path
import torch
import pools, run_size as rs, nn_models as nm

G = {}


def unit(task):
    kind, si, seed = task
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    X, y = G["X"], G["y"]
    tr = G["tr"][:rs.TRAIN_SIZES[si]]; va = G["va"][:rs.VAL_SIZES[si]]; te = G["te"]
    mean = X[tr].mean(0); std = X[tr].std(0); std[std < 1e-8] = 1.0
    z = lambda r: np.clip((X[r] - mean) / std, -5.0, 5.0).astype(np.float32)
    ytr = y[tr].astype(np.float32)
    net = (nm.train_cnn if kind == "cnn" else nm.train_rnn)(z(tr), ytr, seed)
    pv = nm.predict(net, z(va)); pt = nm.predict(net, z(te))
    yv = y[va].astype(int); yt = y[te].astype(int)
    t = rs.threshold(pv, yv); pred = pt > t
    return task, time.perf_counter() - t0, {"arm": "%s|%d" % (kind, seed), "size": rs.TRAIN_SIZES[si], "thr": t,
            "val_macro_f1": float(rs.macro_f1(yv, pv > t)), "test_macro_f1": float(rs.macro_f1(yt, pred)),
            "test_accuracy": float(np.mean(pred == yt.astype(bool))), "prob_test": pt, "pred_test": pred}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("benchmark"); ap.add_argument("realisation", type=int)
    ap.add_argument("raw_dir"); ap.add_argument("primary_csv"); ap.add_argument("out_dir")
    ap.add_argument("--ncpu", type=int, default=1); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        rs.TRAIN_SIZES[:] = [300, 600]; rs.VAL_SIZES[:] = [100, 200]; rs.N_TEST = 400; rs.N_VAL = 200
    t0 = time.time()
    X, y, fam, g, fcols, info = pools.load_pool(a.benchmark, a.raw_dir, a.primary_csv)
    gmax = np.zeros(g.max() + 1, dtype=np.int8); gmin = np.ones(g.max() + 1, dtype=np.int8)
    np.maximum.at(gmax, g, y); np.minimum.at(gmin, g, y)
    keep = (gmax == gmin)[g]; pool_index = np.flatnonzero(keep)
    X, y, g = X[keep], y[keep], g[keep]; _, g = np.unique(g, return_inverse=True)
    te, va, tr = rs.draw_split(g, 1000 + a.realisation)
    out = Path(a.out_dir) / a.benchmark / ("real%02d" % a.realisation)
    if not a.smoke:   # same events as the size study, in the same order
        z = np.load(out / "predictions.npz")
        assert np.array_equal(z["test_rows"], pool_index[te]) and np.array_equal(z["val_rows"], pool_index[va]) \
            and np.array_equal(z["train_rows"], pool_index[tr]) and np.array_equal(z["y_test"], y[te])
    G.update(X=X, y=y, te=te, va=va, tr=tr)
    tasks = [(k, si, s) for si in reversed(range(len(rs.TRAIN_SIZES))) for k in ("rnn", "cnn") for s in rs.SEEDS]
    rows = []; probs = {}
    with mp.get_context("fork").Pool(a.ncpu) as pool:
        for task, dt, r in pool.imap_unordered(unit, tasks):
            key = "%s|%d" % (r["arm"], r["size"])
            probs[key] = r.pop("prob_test").astype(np.float64); probs["decision|" + key] = r.pop("pred_test")
            r["seconds_unit"] = round(dt, 1); rows.append(r); print("done", task, round(dt, 1), "s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "predictions_nn.npz", **probs)
    meta = {"benchmark": a.benchmark, "realisation": a.realisation, "smoke": bool(a.smoke), "train_sizes": rs.TRAIN_SIZES,
            "val_sizes": rs.VAL_SIZES, "torch": torch.__version__, "numpy": np.__version__, "python": sys.version.split()[0],
            "wall_seconds": round(time.time() - t0, 1),
            "code_sha256": {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                            for f in ("run_nn.py", "nn_models.py", "run_size.py", "pools.py")},
            "rows": sorted(rows, key=lambda r: (r["size"], r["arm"]))}
    (out / "metrics_nn.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out, "wall", meta["wall_seconds"], flush=True)


if __name__ == "__main__":
    main()
