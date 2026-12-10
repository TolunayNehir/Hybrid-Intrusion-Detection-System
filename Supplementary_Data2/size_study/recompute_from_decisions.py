"""Recompute the size-study tables from the packed per-event decisions in results/ and compare
them with analysis/size_study_summary.json and analysis/check_and_nn_summary.json.
Usage (from this directory):  python recompute_from_decisions.py
Each results/<benchmark>/realNN/decisions.npz holds the test labels, the group id of every test
event, the row indices of the split, and one bit per test event and model (1 = classified as
attack) for every model, training size and seed. The score arrays themselves are larger and
are kept in the public repository."""
import json
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent
S = json.load(open(H / "analysis" / "size_study_summary.json")); X = json.load(open(H / "analysis" / "check_and_nn_summary.json"))
SZ = [1311, 3700, 11100, 37000, 74000]

def f1(y, p):
    tp = np.sum(y & p); fp = np.sum(~y & p); fn = np.sum(y & ~p); tn = np.sum(~y & ~p)
    return 0.5 * (2 * tp / max(2 * tp + fp + fn, 1e-12) + 2 * tn / max(2 * tn + fp + fn, 1e-12))

worst = 0.0; n = 0; prim = []; exceptions = []
for b in ("cicids", "nslkdd", "unsw"):
    R = [np.load(H / "results" / b / ("real%02d" % r) / "decisions.npz") for r in range(10)]
    arms = sorted({k.split("|")[2] for k in R[0].files if k.startswith("packed|decision|")})
    for arm in arms:
        for size in SZ:
            per = []
            for z in R:
                y = z["y_test"].astype(bool)
                keys = [k for k in z.files if k.startswith("packed|decision|%s|" % arm) and k.endswith("|%d" % size)]
                per.append(np.mean([f1(y, np.unpackbits(z[k])[:len(y)].astype(bool)) for k in keys]))
            key = "%s|%s|%d" % (b, arm, size)
            ref = X["means"][key]["mean"] if key in X["means"] else S["arms"][key]["mean"]
            dev = abs(np.mean(per) - ref); n += 1
            # one documented cell (README): its summary mean was computed from single-precision scores
            tol = 1e-5 if key == "nslkdd|head_gd300|37000" else 1e-9
            if dev > tol: raise SystemExit("MISMATCH in %s: %.3e" % (key, dev))
            if dev > 1e-12: exceptions.append((key, dev))
            worst = max(worst, dev)
            if arm in ("qcnn_exact_m8", "c8d"): prim.append((b, arm, size, per))
    for size in SZ:
        q = next(p for (bb, a, s, p) in prim if bb == b and a == "qcnn_exact_m8" and s == size); c = next(p for (bb, a, s, p) in prim if bb == b and a == "c8d" and s == size)
        d = np.array(q) - np.array(c); ref = S["primary"]["%s|qcnn_exact_m8-c8d|%d" % (b, size)]
        if abs(d.mean() - ref["mean_diff"]) > 1e-9 or int((d > 0).sum()) != ref["n_positive"]: raise SystemExit("MISMATCH in the primary comparison %s %d" % (b, size))
        print("%-7s %6d  primary difference %+.4f  positive in %d of 10" % (b, size, d.mean(), (d > 0).sum()))
if n != 435: raise SystemExit("expected 435 cells, found %d" % n)
print("cells compared:", n, "| equal to 1e-12:", n - len(exceptions), "| documented exception:", exceptions, "| largest deviation: %.2e" % worst)
