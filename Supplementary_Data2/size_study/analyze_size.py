"""Analysis of the size study from the stored test scores (no model is fitted here).

Usage:  python analyze_size.py <results_dir> <out_dir>

Every number is recomputed from predictions.npz (float32 test scores) and the thresholds
recorded in metrics.json. Macro-F1 values recomputed that way are compared with the values
the fitting job recorded from float64 scores; disagreements are counted and reported.
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest

RES = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
BENCH = ["cicids", "nslkdd", "unsw"]; SIZES = [1311, 3700, 11100, 37000, 74000]; SEEDS = [0, 1, 2]
VAL = {1311: 232, 3700: 650, 11100: 1950, 37000: 6500, 74000: 13000}
DET = ["c8d", "lr_quantile", "fisher1d", "head_converged", "lr_c1_scaled", "hgb_8d", "hgb_all"]
SEEDED = ["head_gd300", "gd300_unscaled", "mlp4", "qcnn_spsa_q7", "qcnn_spsa_m8", "qcnn_start_m8", "qcnn_random_m8",
          "qcnn_exact_joint", "qcnn_exact_m8", "reup1_exact_joint", "reup1_exact_m8", "reup2_exact_joint",
          "reup2_exact_m8", "reup4_exact_joint", "reup4_exact_m8", "reup4_spsa_q0"]
PRIMARY = ("qcnn_exact_m8", "c8d")
SECONDARY = [("qcnn_exact_m8", "lr_quantile"), ("qcnn_exact_m8", "mlp4"), ("qcnn_exact_m8", "hgb_8d"),
             ("qcnn_exact_m8", "qcnn_spsa_m8"), ("qcnn_exact_m8", "qcnn_start_m8"), ("qcnn_exact_m8", "qcnn_random_m8"),
             ("qcnn_exact_m8", "qcnn_exact_joint"), ("qcnn_spsa_m8", "qcnn_start_m8"), ("qcnn_spsa_m8", "qcnn_spsa_q7"),
             ("reup1_exact_m8", "c8d"), ("reup2_exact_m8", "c8d"), ("reup4_exact_m8", "c8d"),
             ("reup4_exact_m8", "qcnn_exact_m8"), ("head_gd300", "c8d"), ("gd300_unscaled", "c8d"),
             ("head_converged", "c8d"), ("lr_c1_scaled", "c8d"), ("lr_quantile", "c8d"), ("fisher1d", "c8d"),
             ("mlp4", "c8d"), ("hgb_8d", "c8d"), ("reup4_spsa_q0", "c8d"), ("qcnn_spsa_m8", "c8d"), ("qcnn_spsa_m8", "lr_quantile")]
NBOOT = 2000


def f1_from_counts(c):
    tp, fp, fn, tn = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    return 0.5 * (2 * tp / np.maximum(2 * tp + fp + fn, 1e-12) + 2 * tn / np.maximum(2 * tn + fp + fn, 1e-12))


class Real:
    def __init__(self, bench, r):
        d = RES / bench / ("real%02d" % r)
        self.z = np.load(d / "predictions.npz"); self.meta = json.load(open(d / "metrics.json"))
        self.y = self.z["y_test"].astype(bool); g = self.z["group_test"]
        self.ug, self.inv = np.unique(g, return_inverse=True); self.G = len(self.ug)
        self.rows = {(x["arm"], x["size"]): x for x in self.meta["rows"]}
        first = np.zeros(len(g), dtype=bool); first[np.unique(self.inv, return_index=True)[1]] = True
        self.first = first
        rng = np.random.RandomState(777 + r + 100 * BENCH.index(bench))
        self.W = rng.multinomial(self.G, np.full(self.G, 1.0 / self.G), size=NBOOT).astype(np.uint8)   # multiplicities are small integers

    def boot(self, c):
        """Bootstrap totals (NBOOT, 4) of the group counts c, in float64."""
        return np.vstack([self.W[i:i + 250].astype(np.float64) @ c for i in range(0, NBOOT, 250)])

    def keys(self, arm, size):
        return ["%s|%d" % (arm, size)] if arm in DET else ["%s|%d|%d" % (arm, s, size) for s in SEEDS]

    def pred(self, arm, size):
        out = []
        for k in self.keys(arm, size):
            a = k.rsplit("|", 1)[0]
            out.append(self.z[k].astype(np.float64) > self.rows[(a, size)]["thr"])
        return out

    def counts(self, pred, mask=None):
        y = self.y; c = np.zeros((self.G, 4), dtype=np.float64); m = np.ones(len(y), bool) if mask is None else mask
        for j, sel in enumerate((y & pred, ~y & pred, y & ~pred, ~y & ~pred)):
            np.add.at(c[:, j], self.inv[sel & m], 1.0)
        return c

    def f1(self, arm, size, mask=None):
        return float(np.mean([f1_from_counts(self.counts(p, mask).sum(0)) for p in self.pred(arm, size)]))

    def contrast(self, a, b, size):
        ca = [self.counts(p) for p in self.pred(a, size)]; cb = [self.counts(p) for p in self.pred(b, size)]
        d0 = np.mean([f1_from_counts(c.sum(0)) for c in ca]) - np.mean([f1_from_counts(c.sum(0)) for c in cb])
        db = np.mean([f1_from_counts(self.boot(c)) for c in ca], axis=0) - np.mean([f1_from_counts(self.boot(c)) for c in cb], axis=0)
        # McNemar counts: first fit of each model, one event per fingerprint group (duplicates are not independent)
        pa, pb = self.pred(a, size)[0], self.pred(b, size)[0]; f = self.first
        a_only = int(np.sum((pa == self.y) & (pb != self.y) & f)); b_only = int(np.sum((pb == self.y) & (pa != self.y) & f))
        p = float(binomtest(a_only, a_only + b_only, 0.5).pvalue) if a_only + b_only > 0 else 1.0
        return {"diff": float(d0), "lo": float(np.percentile(db, 2.5)), "hi": float(np.percentile(db, 97.5)),
                "a_only_correct": a_only, "b_only_correct": b_only, "mcnemar_p": p}


def main():
    summary = {"arms": {}, "primary": {}, "secondary": {}, "checks": {}, "exposure": {}, "splits": {}}
    recomputed_mismatch = 0; recomputed_total = 0; max_abs = 0.0; mismatches = []
    lines = []
    for bench in BENCH:
        reals = [Real(bench, r) for r in range(10) if (RES / bench / ("real%02d" % r) / "metrics.json").exists()]
        summary["splits"][bench] = {"n_realisations": len(reals), "pool": reals[0].meta["pool"],
                                     "rows_after_conflict_removal": reals[0].meta["rows_after_conflict_removal"],
                                     "n_test_groups": [R.meta["n_test_groups"] for R in reals],
                                     "attack_fraction_test": [R.meta["attack_fraction_test"] for R in reals],
                                     "angle_overlap_test_rows": [R.meta["angle_overlap_test_rows"] for R in reals],
                                     "wall_seconds": [R.meta["wall_seconds"] for R in reals]}
        # consistency of float32 scores with the recorded float64 metrics
        for R in reals:
            for (arm, size), row in R.rows.items():
                # decisions from the stored float32 scores (promoted to float64) against the recorded value, which the
                # fitting job computed from float64 scores; integer counts, float64 arithmetic, tolerance 1e-12
                k = "%s|%d" % (arm, size); p = R.z[k].astype(np.float64) > row["thr"]
                f = float(f1_from_counts(R.counts(p).sum(0))); recomputed_total += 1
                if abs(f - row["test_macro_f1"]) > 1e-12:
                    recomputed_mismatch += 1; max_abs = max(max_abs, abs(f - row["test_macro_f1"])); mismatches.append([bench, R.meta["realisation"], arm, size, f, row["test_macro_f1"]])
        for arm in DET + SEEDED:
            for size in SIZES:
                per_real = [R.f1(arm, size) for R in reals]
                seed_sd = [float(np.std([f1_from_counts(R.counts(p).sum(0)) for p in R.pred(arm, size)], ddof=1)) for R in reals] if arm in SEEDED else [0.0]
                dedup = [R.f1(arm, size, R.first) for R in reals]
                noov = [R.f1(arm, size, ~R.z["angle_overlap|%d" % size]) for R in reals]
                summary["arms"]["%s|%s|%d" % (bench, arm, size)] = {
                    "mean": float(np.mean(per_real)), "sd_across_realisations": float(np.std(per_real, ddof=1)),
                    "min": float(np.min(per_real)), "max": float(np.max(per_real)), "mean_sd_across_seeds": float(np.mean(seed_sd)),
                    "per_realisation": per_real, "mean_one_row_per_group": float(np.mean(dedup)), "mean_no_angle_overlap": float(np.mean(noov))}
        for (a, b) in [PRIMARY] + SECONDARY:
            block = summary["primary"] if (a, b) == PRIMARY else summary["secondary"]
            for size in SIZES:
                cs = [R.contrast(a, b, size) for R in reals]; d = np.array([c["diff"] for c in cs])
                dd = np.array([R.f1(a, size, R.first) - R.f1(b, size, R.first) for R in reals])
                dn = np.array([R.f1(a, size, ~R.z["angle_overlap|%d" % size]) - R.f1(b, size, ~R.z["angle_overlap|%d" % size]) for R in reals])
                block["%s|%s-%s|%d" % (bench, a, b, size)] = {
                    "mean_diff": float(d.mean()), "median_diff": float(np.median(d)), "min_diff": float(d.min()), "max_diff": float(d.max()),
                    "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()),
                    "n_interval_above_zero": int(sum(c["lo"] > 0 for c in cs)), "n_interval_below_zero": int(sum(c["hi"] < 0 for c in cs)),
                    "per_realisation": cs, "mean_diff_one_row_per_group": float(dd.mean()), "n_positive_one_row_per_group": int((dd > 0).sum()),
                    "mean_diff_no_angle_overlap": float(dn.mean()), "n_positive_no_angle_overlap": int((dn > 0).sum())}
        for arm in ("qcnn_exact_m8", "reup1_exact_m8", "reup2_exact_m8", "reup4_exact_m8", "qcnn_spsa_m8", "reup4_spsa_q0"):
            for size in SIZES:
                inf = [R.rows[("%s|%d" % (arm, s), size)]["info"] for R in reals for s in SEEDS]
                summary["exposure"]["%s|%s|%d" % (bench, arm, size)] = {
                    "steps_mean": float(np.mean([i["steps"] for i in inf])), "steps_min": int(min(i["steps"] for i in inf)), "steps_max": int(max(i["steps"] for i in inf)),
                    "distinct_rows_seen_during_fit_mean": float(np.mean([i["distinct_train_rows"] for i in inf])),
                    "distinct_rows_seen_during_fit_min": int(min(i["distinct_train_rows"] for i in inf))}
        P = summary["primary"]
        for size in SIZES:
            k = "%s|%s-%s|%d" % (bench, PRIMARY[0], PRIMARY[1], size); v = P[k]
            lines.append("%-7s n_train %6d  QCNN(exact, 8 marginals) - Classical-8D: mean %+.4f  range [%+.4f, %+.4f]  +/-: %d/%d  intervals above/below 0: %d/%d" % (
                bench, size, v["mean_diff"], v["min_diff"], v["max_diff"], v["n_positive"], v["n_negative"], v["n_interval_above_zero"], v["n_interval_below_zero"]))
    summary["checks"] = {"recomputed_from_float32": recomputed_total, "macro_f1_differs_from_recorded": recomputed_mismatch, "max_abs_difference": max_abs, "cases": mismatches}
    json.dump(summary, open(OUT / "size_study_summary.json", "w"), indent=1)
    A = summary["arms"]
    with open(OUT / "size_study_table.txt", "w") as f:
        for bench in BENCH:
            f.write("\n%s: test macro-F1, mean over realisations (SD across realisations)\n%-20s" % (bench, "model") + "".join("%16d" % s for s in SIZES) + "\n")
            for arm in DET + SEEDED:
                f.write("%-20s" % arm + "".join("   %.4f (%.4f)" % (A["%s|%s|%d" % (bench, arm, s)]["mean"], A["%s|%s|%d" % (bench, arm, s)]["sd_across_realisations"]) for s in SIZES) + "\n")
        f.write("\n" + "\n".join(lines) + "\n")
        f.write("\nfloat32 recomputation: %d values, %d differ from the recorded value (max %.2e)\n" % (recomputed_total, recomputed_mismatch, max_abs))
    print(open(OUT / "size_study_table.txt").read())


if __name__ == "__main__":
    main()
