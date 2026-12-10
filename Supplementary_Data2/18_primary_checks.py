"""Checks on the 1771-event CICIDS2017 corpus of the main experiment (fixed split).

Usage:  python primary_checks.py <Supplementary_Data2 dir> <out_dir> [A] [B] [C]

A  Linear-head ablation: input scaling x optimiser x penalty, on the stored eight reduced
   coordinates. Shows which of the three differences between the prototype's head and
   Classical-8D produces the gap in the main table.
B  Architecture screen revisited: the four circuits are trained again with the paper's SPSA
   budget (seeds 0-2); the validation scores are compared with the stored ones, and the
   dependence of each single-qubit readout on the eight input coordinates is measured.
C  Stacker fitted on out-of-fold training predictions (five group-disjoint folds of the
   training partition), threshold on validation, one test evaluation per seed.

All three use the test partition that earlier analyses already used, so their results are
descriptive (see the manuscript for how they are labelled).
"""
import sys, os, json, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer
from sklearn.model_selection import GroupKFold

B2 = Path(sys.argv[1]).resolve(); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
PARTS = sys.argv[3:] or ["A", "B", "C"]
sys.path.insert(0, str(Path(__file__).resolve().parent / "size_study"))
import qsim
from run_size import macro_f1, threshold, sig, gd_head
from pools import group_ids

df = pd.read_csv(B2 / "results" / "locked_dataset.csv")
FC = [c for c in df.columns if c not in ("row_id", "partition", "label", "target_binary")]
part = df["partition"].to_numpy(); yall = df["target_binary"].to_numpy().astype(int)
Xraw = df[FC].to_numpy(np.float64); gall = group_ids(Xraw)
TR, VA, TE = part == "train", part == "validation", part == "test"
ytr, yva, yte = yall[TR], yall[VA], yall[TE]; gte = gall[TE]
Rz = np.load(B2 / "results" / "fisher_pca_features.npz")
R = {"tr": Rz["R_train"].astype(np.float64), "va": Rz["R_val"].astype(np.float64), "te": Rz["R_test"].astype(np.float64)}
SEEDS5 = [0, 1, 2, 3, 4]


def score(pv, pt):
    t = threshold(pv, yva); pred = pt > t
    return {"thr": t, "val_macro_f1": float(macro_f1(yva, pv > t)), "test_macro_f1": float(macro_f1(yte, pred)),
            "test_accuracy": float(np.mean(pred == yte.astype(bool))), "pred_test": pred}


def paired_boot(preds_a, preds_b, n_boot=10000, seed=20261210):
    """Mean-over-fits macro-F1 difference a - b with a percentile interval from resampling
    test fingerprint groups (same draw for both models and all fits)."""
    ug, inv = np.unique(gte, return_inverse=True); G = len(ug)
    def counts(pred):
        c = np.zeros((G, 4)); y = yte.astype(bool)
        np.add.at(c[:, 0], inv, y & pred); np.add.at(c[:, 1], inv, ~y & pred)
        np.add.at(c[:, 2], inv, y & ~pred); np.add.at(c[:, 3], inv, ~y & ~pred); return c
    def f1(c):
        tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
        return 0.5 * (2 * tp / np.maximum(2 * tp + fp + fn, 1e-12) + 2 * tn / np.maximum(2 * tn + fp + fn, 1e-12))
    W = np.random.RandomState(seed).multinomial(G, np.full(G, 1.0 / G), size=n_boot).astype(np.float64)
    fa = np.mean([f1(W @ counts(p)) for p in preds_a], axis=0); fb = np.mean([f1(W @ counts(p)) for p in preds_b], axis=0)
    pa = np.mean([f1(counts(p).sum(0)) for p in preds_a]); pb = np.mean([f1(counts(p).sum(0)) for p in preds_b])
    d = fa - fb
    return {"difference": float(pa - pb), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "n_groups": int(G), "n_boot": n_boot}


def lr(F, C=1.0):
    return LogisticRegression(C=C, max_iter=20000 if C > 1e6 else 1000, tol=1e-10 if C > 1e6 else 1e-4, random_state=0).fit(F["tr"], ytr)


# =============================================================================== A
if "A" in PARTS:
    S = {k: R[k] / np.pi for k in R}
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="uniform", subsample=int(1e9), random_state=0).fit(R["tr"])
    A = {k: np.pi * qt.transform(R[k]) for k in R}
    arms = {}
    def add(name, pv, pt, fit):
        arms.setdefault(name, {"fits": [], "desc": fit})["fits"].append(score(pv, pt))
    for s in SEEDS5:
        for steps in (300, 3000, 30000, 300000):
            w, b = gd_head(S["tr"], ytr, s, n_epochs=steps)
            add("gd%d_scaled" % steps, sig(S["va"] @ w + b), sig(S["te"] @ w + b), "coordinates/pi, %d gradient steps, no penalty" % steps)
            if steps == 300:
                st = np.load(B2 / "results" / "predictions" / ("quantumai_seed%d_test.npz" % s))["p_deploy"]
                arms["gd300_scaled"].setdefault("max_abs_diff_to_stored_test_probabilities", []).append(float(np.abs(st - sig(S["te"] @ w + b)).max()))
        w, b = gd_head(R["tr"], ytr, s, n_epochs=300)
        add("gd300_unscaled", sig(R["va"] @ w + b), sig(R["te"] @ w + b), "coordinates not divided by pi, 300 gradient steps, no penalty")
    h = lr(S, 1e10); add("converged_nopenalty", h.predict_proba(S["va"])[:, 1], h.predict_proba(S["te"])[:, 1], "no penalty, solved to convergence (scale-free)")
    h = lr(S, 1.0); add("c1_scaled", h.predict_proba(S["va"])[:, 1], h.predict_proba(S["te"])[:, 1], "coordinates/pi, L2 penalty C=1, converged")
    h = lr(R, 1.0); add("classical8d", h.predict_proba(R["va"])[:, 1], h.predict_proba(R["te"])[:, 1], "Classical-8D of the paper: coordinates, L2 penalty C=1, converged")
    st = np.load(B2 / "results" / "predictions" / "classical8d_test.npz")["prob"]
    arms["classical8d"]["max_abs_diff_to_stored_test_probabilities"] = float(np.abs(st - h.predict_proba(R["te"])[:, 1]).max())
    F1 = {k: R[k][:, :1] for k in R}; h = lr(F1, 1.0)
    add("fisher1d", h.predict_proba(F1["va"])[:, 1], h.predict_proba(F1["te"])[:, 1], "first coordinate only, logistic regression")
    h = lr(A, 1.0); add("lr_quantile", h.predict_proba(A["va"])[:, 1], h.predict_proba(A["te"])[:, 1], "quantile angles, logistic regression C=1")
    ref = [f["pred_test"] for f in arms["classical8d"]["fits"]]
    res = {}
    for k, v in arms.items():
        f = v["fits"]; tm = [x["test_macro_f1"] for x in f]
        res[k] = {"description": v["desc"], "n_fits": len(f), "test_macro_f1_mean": float(np.mean(tm)),
                  "test_macro_f1_sd": float(np.std(tm, ddof=1)) if len(tm) > 1 else 0.0, "test_macro_f1_per_fit": tm,
                  "val_macro_f1_mean": float(np.mean([x["val_macro_f1"] for x in f])), "thresholds": [x["thr"] for x in f],
                  "minus_classical8d": paired_boot([x["pred_test"] for x in f], ref) if k != "classical8d" else None}
        for extra in ("max_abs_diff_to_stored_test_probabilities",):
            if extra in v: res[k][extra] = v[extra]
        print("A %-22s test macro-F1 %.4f +- %.4f  val %.4f  thr %s" % (k, res[k]["test_macro_f1_mean"], res[k]["test_macro_f1_sd"],
              res[k]["val_macro_f1_mean"], sorted(set(round(t, 2) for t in res[k]["thresholds"]))),
              "" if k == "classical8d" else "diff vs C8D %.4f [%.4f, %.4f]" % (res[k]["minus_classical8d"]["difference"], *res[k]["minus_classical8d"]["ci95"]))
    # same decision rule for all: what does the threshold alone do?  AUC is threshold-free
    from sklearn.metrics import roc_auc_score
    json.dump(res, open(OUT / "A_head_ablation.json", "w"), indent=1)

# =============================================================================== B
if "B" in PARTS:
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="uniform", subsample=int(1e9), random_state=0).fit(R["tr"])
    A = {k: np.pi * qt.transform(R[k]) for k in R}
    stored = json.load(open(B2 / "results_quantum_improved" / "quantum_improvements.json"))["stageB"]
    res = {}
    for key, skey in (("reup1", "reup-L1"), ("reup2", "reup-L2"), ("reup4", "reup-L4"), ("qcnn", "qcnn-pool")):
        c = qsim.make_circuit(key, 8); ro = c["readout"]; rows = []
        for s in (0, 1, 2):
            th, info = qsim.train_spsa(c, A["tr"], ytr, s)
            pv = qsim.marginals(c, A["va"], th)[:, ro]; t = threshold(pv, yva); f = float(macro_f1(yva, pv > t))
            # dependence of the readout on each coordinate: mean |change| when that coordinate is permuted
            rng = np.random.RandomState(99); sens = []
            for j in range(8):
                Ap = A["va"].copy(); Ap[:, j] = Ap[rng.permutation(len(Ap)), j]
                sens.append(float(np.mean(np.abs(qsim.marginals(c, Ap, th)[:, ro] - pv))))
            # exact structural dependence: derivative of the readout with respect to each input angle (finite difference)
            dep = []
            for j in range(8):
                e = np.zeros(8); e[j] = 1e-4
                dep.append(float(np.max(np.abs(qsim.marginals(c, A["va"] + e, th)[:, ro] - qsim.marginals(c, A["va"] - e, th)[:, ro])) / 2e-4))
            rows.append({"seed": s, "val_macro_f1": f, "stored_val_macro_f1": stored[skey]["per_seed"][s]["val_macro_f1"], "thr": t,
                         "corr_readout_coordinate0": float(np.corrcoef(pv, A["va"][:, 0])[0, 1]),
                         "permutation_sensitivity": sens, "max_abs_derivative_wrt_input": dep, "spsa": info})
            print("B %-6s seed %d val macro-F1 %.10f stored %.10f corr(readout,x0) %.3f |d readout/d x_j|max %s" % (
                key, s, f, rows[-1]["stored_val_macro_f1"], rows[-1]["corr_readout_coordinate0"], np.round(dep, 3)))
        res[key] = {"n_params": c["n_params"], "per_seed": rows, "val_macro_f1_mean": float(np.mean([r["val_macro_f1"] for r in rows]))}
    # one-coordinate thresholds on validation
    best = max((float(macro_f1(yva, A["va"][:, 0] > t)), float(t)) for t in np.linspace(0, np.pi, 315))
    h = LogisticRegression(max_iter=1000).fit(A["tr"][:, :1], ytr); pv = h.predict_proba(A["va"][:, :1])[:, 1]
    res["coordinate0_only"] = {"best_threshold_val_macro_f1": best[0], "logistic_val_macro_f1": float(macro_f1(yva, pv > threshold(pv, yva)))}
    print("B coordinate 0 alone: best threshold val macro-F1 %.4f ; logistic %.4f" % (best[0], res["coordinate0_only"]["logistic_val_macro_f1"]))
    json.dump(res, open(OUT / "B_architecture_screen.json", "w"), indent=1)

# =============================================================================== C
if "C" in PARTS:
    import torch
    torch.set_num_threads(4)
    sys.path.insert(0, str(B2 / "vendored_repo")); sys.path.insert(0, str(B2))
    from agents.classical_ml.cnn_model import ClassicalCNNModel
    from agents.classical_ml.rnn_model import ClassicalRNNModel
    from cosine_scoring import cosine_knn_scores
    from run_size import fit_reducer, reduce
    Xtr_raw = Xraw[TR]; gtr = gall[TR]; ytr32 = ytr.astype(np.float32)
    folds = list(GroupKFold(n_splits=5).split(Xtr_raw, ytr, gtr))
    P = B2 / "results" / "predictions"
    cos_val = np.load(P / "cosine_val.npz")["prob"]; cos_te = np.load(P / "cosine_test.npz")["prob"]
    stored = json.load(open(B2 / "results" / "fusion_per_seed.json"))
    out = {"n_folds": 5, "fold_sizes": [int(len(te)) for _, te in folds], "per_seed": []}
    t0 = time.time()
    for seed in SEEDS5:
        oof = np.zeros((len(ytr), 4))          # columns: quantumai (linear head), cosine, rnn, cnn
        for a, b in folds:
            mean = Xtr_raw[a].mean(0); std = Xtr_raw[a].std(0); std[std < 1e-8] = 1.0
            Za = np.clip((Xtr_raw[a] - mean) / std, -5, 5).astype(np.float32); Zb = np.clip((Xtr_raw[b] - mean) / std, -5, 5).astype(np.float32)
            rd = fit_reducer(Za.astype(np.float64), ytr[a]); w, bb = gd_head(reduce(rd, Za.astype(np.float64)) / np.pi, ytr[a], seed)
            oof[b, 0] = sig(reduce(rd, Zb.astype(np.float64)) / np.pi @ w + bb)
            oof[b, 1] = cosine_knn_scores(Za, ytr32[a], Zb)
            torch.manual_seed(seed); np.random.seed(seed)
            m = ClassicalRNNModel(); m.train(Za, ytr32[a], batch_size=32); m.net.eval()
            with torch.no_grad(): oof[b, 2] = torch.sigmoid(m.net(torch.tensor(Zb))).numpy().ravel()
            torch.manual_seed(seed); np.random.seed(seed)
            m = ClassicalCNNModel(); m.train(Za, ytr32[a], batch_size=32); m.net.eval()
            with torch.no_grad(): oof[b, 3] = torch.sigmoid(m.net(torch.tensor(Zb))).numpy().ravel()
        V = np.column_stack([np.load(P / ("quantumai_seed%d_val.npz" % seed))["p_deploy"], cos_val,
                             np.load(P / ("rnn_seed%d_val.npz" % seed))["prob"].ravel(), np.load(P / ("cnn_seed%d_val.npz" % seed))["prob"].ravel()])
        T = np.column_stack([np.load(P / ("quantumai_seed%d_test.npz" % seed))["p_deploy"], cos_te,
                             np.load(P / ("rnn_seed%d_test.npz" % seed))["prob"].ravel(), np.load(P / ("cnn_seed%d_test.npz" % seed))["prob"].ravel()])
        st_oof = LogisticRegression(max_iter=1000, random_state=seed).fit(oof, ytr)
        st_val = LogisticRegression(max_iter=1000, random_state=seed).fit(V, yva)
        r = {"seed": seed,
             "oof_macro_f1_at_0.5_per_agent": [float(macro_f1(ytr, oof[:, j] > 0.5)) for j in range(4)],
             "stacker_oof": {k: v for k, v in score(st_oof.predict_proba(V)[:, 1], st_oof.predict_proba(T)[:, 1]).items() if k != "pred_test"},
             "stacker_val_fitted": {k: v for k, v in score(st_val.predict_proba(V)[:, 1], st_val.predict_proba(T)[:, 1]).items() if k != "pred_test"},
             "equal_weight": {k: v for k, v in score(V.mean(1), T.mean(1)).items() if k != "pred_test"},
             "stored_equal_weight_test_macro_f1": stored["equal_weight"][seed]["macro_f1"],
             "stored_val_fitted_test_macro_f1": stored["calibrated"][seed]["macro_f1"],
             "stacker_oof_coef": st_oof.coef_[0].tolist(), "stacker_val_coef": st_val.coef_[0].tolist()}
        out["per_seed"].append(r)
        print("C seed %d  OOF-stacker test %.4f | val-fitted stacker %.4f (stored %.4f) | equal weight %.4f (stored %.4f) | %.0f s" % (
            seed, r["stacker_oof"]["test_macro_f1"], r["stacker_val_fitted"]["test_macro_f1"], r["stored_val_fitted_test_macro_f1"],
            r["equal_weight"]["test_macro_f1"], r["stored_equal_weight_test_macro_f1"], time.time() - t0), flush=True)
    for k in ("stacker_oof", "stacker_val_fitted", "equal_weight"):
        v = [r[k]["test_macro_f1"] for r in out["per_seed"]]; out[k + "_mean_sd"] = [float(np.mean(v)), float(np.std(v, ddof=1))]
    d = np.array([r["stacker_oof"]["test_macro_f1"] - r["equal_weight"]["test_macro_f1"] for r in out["per_seed"]])
    out["oof_minus_equal_weight_per_seed"] = d.tolist()
    print("C means:", {k: out[k] for k in out if k.endswith("_mean_sd")})
    json.dump(out, open(OUT / "C_out_of_fold_stacker.json", "w"), indent=1)

# =============================================================================== D
# Table of intervals: variation across training seeds (t-interval over five fits) next to
# test-sample uncertainty (bootstrap over the 227 test fingerprint groups, fits held fixed).
if "D" in PARTS:
    from scipy import stats
    P = B2 / "results" / "predictions"
    def ld(name, split, key="prob"): return np.load(P / ("%s_%s.npz" % (name, split)))[key].ravel()
    agents = {"CNN": [(ld("cnn_seed%d" % s, "val"), ld("cnn_seed%d" % s, "test")) for s in SEEDS5],
              "RNN": [(ld("rnn_seed%d" % s, "val"), ld("rnn_seed%d" % s, "test")) for s in SEEDS5],
              "Prototype linear head": [(ld("quantumai_seed%d" % s, "val", "p_deploy"), ld("quantumai_seed%d" % s, "test", "p_deploy")) for s in SEEDS5],
              "QMLP circuit readout": [(ld("quantumai_seed%d" % s, "val", "p_circ"), ld("quantumai_seed%d" % s, "test", "p_circ")) for s in SEEDS5],
              "Re-uploading VQC": [(ld("vqc_seed%d" % s, "val"), ld("vqc_seed%d" % s, "test")) for s in SEEDS5],
              "Classical-8D": [(ld("classical8d", "val"), ld("classical8d", "test"))],
              "Cosine/k-NN": [(ld("cosine", "val"), ld("cosine", "test"))]}
    agents["Fusion (equal weight)"] = [tuple(np.mean([agents[a][i][j] if len(agents[a]) > 1 else agents[a][0][j]
                                       for a in ("Prototype linear head", "Cosine/k-NN", "RNN", "CNN")], axis=0) for j in (0, 1)) for i in range(5)]
    ug, inv = np.unique(gte, return_inverse=True); Gn = len(ug)
    W = np.random.RandomState(20261210).multinomial(Gn, np.full(Gn, 1.0 / Gn), size=2000).astype(np.float64)
    def cnt(pred):
        c = np.zeros((Gn, 4)); y = yte.astype(bool)
        for j, sel in enumerate((y & pred, ~y & pred, y & ~pred, ~y & ~pred)): np.add.at(c[:, j], inv[sel], 1.0)
        return c
    def f1c(c):
        tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
        return 0.5 * (2 * tp / np.maximum(2 * tp + fp + fn, 1e-12) + 2 * tn / np.maximum(2 * tn + fp + fn, 1e-12))
    def mccc(c):
        tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
        den = np.sqrt(np.maximum((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn), 1e-12)); return (tp * tn - fp * fn) / den
    res = {}
    for name, fits in agents.items():
        C = [cnt(pt > threshold(pv, yva)) for pv, pt in fits]
        r = {}
        for mname, fn in (("macro_f1", f1c), ("mcc", mccc)):
            per = np.array([fn(c.sum(0)) for c in C]); boot = np.mean([fn(W @ c) for c in C], axis=0)
            r[mname] = {"mean": float(per.mean()), "per_fit": per.tolist(),
                        "test_group_bootstrap_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                        "seed_t_ci95": (None if len(per) == 1 else [float(per.mean() - stats.t.ppf(0.975, len(per) - 1) * per.std(ddof=1) / np.sqrt(len(per))),
                                                                   float(per.mean() + stats.t.ppf(0.975, len(per) - 1) * per.std(ddof=1) / np.sqrt(len(per)))])}
        res[name] = r
        s = r["macro_f1"]; print("D %-24s macro-F1 %.3f  seeds %s  test sample [%.3f, %.3f] | MCC %.3f seeds %s test sample [%.3f, %.3f]" % (
            name, s["mean"], "-" if s["seed_t_ci95"] is None else "[%.3f, %.3f]" % tuple(s["seed_t_ci95"]), *s["test_group_bootstrap_ci95"],
            r["mcc"]["mean"], "-" if r["mcc"]["seed_t_ci95"] is None else "[%.3f, %.3f]" % tuple(r["mcc"]["seed_t_ci95"]), *r["mcc"]["test_group_bootstrap_ci95"]))
    json.dump({"n_test": int(len(yte)), "n_test_groups": int(Gn), "n_boot": 2000, "agents": res}, open(OUT / "D_intervals.json", "w"), indent=1)
