"""Analysis of the two post hoc sensitivity checks (run_check.py) and of the CNN/RNN add-on
(run_nn.py) against the main size-study results. No model is fitted here.
Usage: python analyze_check.py <results_dir> <out_dir>"""
import sys, json
from pathlib import Path
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]]
import analyze_size as az
from analyze_size import Real, f1_from_counts, BENCH, SIZES, SEEDS, RES, OUT

EXTRA = {"check": ["qcnn_exact_long_m8", "qcnn_exact_long_joint", "mlp4_matched", "mlp4_matched_refit"], "nn": ["cnn", "rnn"]}


class RealX(Real):
    def __init__(self, bench, r):
        super().__init__(bench, r); d = RES / bench / ("real%02d" % r); self.x = {}; self.xmeta = {}
        for tag in ("check", "nn"):
            f = d / ("predictions_%s.npz" % tag)
            if f.exists():
                self.x[tag] = np.load(f); m = json.load(open(d / ("metrics_%s.json" % tag)))
                self.xmeta[tag] = {(q["arm"], q["size"]): q for q in m["rows"]}

    def tag(self, arm):
        return next((t for t, arms in EXTRA.items() if arm in arms), None)

    def pred(self, arm, size):
        t = self.tag(arm)
        if t is None: return super().pred(arm, size)
        return [self.x[t]["decision|%s|%d|%d" % (arm, s, size)].astype(bool) for s in SEEDS]   # stored decisions are the reference


def main():
    out = {"means": {}, "contrasts": {}, "fits": {}, "decision_check": {}}
    CON = [("qcnn_exact_long_m8", "qcnn_exact_m8"), ("qcnn_exact_long_m8", "c8d"), ("qcnn_exact_long_joint", "mlp4_matched"),
           ("qcnn_exact_long_m8", "mlp4_matched_refit"), ("qcnn_exact_long_m8", "mlp4_matched"), ("mlp4_matched", "mlp4"),
           ("qcnn_exact_long_m8", "hgb_8d"), ("mlp4_matched", "c8d"),
           ("cnn", "c8d"), ("rnn", "c8d"), ("cnn", "qcnn_exact_m8"), ("rnn", "qcnn_exact_m8"), ("cnn", "hgb_all"), ("rnn", "hgb_all")]
    for bench in BENCH:
        reals = [RealX(bench, r) for r in range(10)]
        have = {t: [R for R in reals if t in R.x] for t in EXTRA}
        print("==", bench, {t: len(v) for t, v in have.items()})
        for t, arms in EXTRA.items():
            for arm in arms:
                for n in SIZES:
                    v = [R.f1(arm, n) for R in have[t]]
                    if v: out["means"]["%s|%s|%d" % (bench, arm, n)] = {"mean": float(np.mean(v)), "sd_across_realisations": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n_real": len(v)}
        for a, b in CON:
            ta, tb = reals[0].tag(a), reals[0].tag(b); use = [R for R in reals if (ta is None or ta in R.x) and (tb is None or tb in R.x)]
            if not use: continue
            for n in SIZES:
                cs = [R.contrast(a, b, n) for R in use]; d = np.array([c["diff"] for c in cs])
                out["contrasts"]["%s|%s-%s|%d" % (bench, a, b, n)] = {"mean_diff": float(d.mean()), "min_diff": float(d.min()), "max_diff": float(d.max()),
                    "n_positive": int((d > 0).sum()), "n_negative": int((d < 0).sum()), "n_real": len(use),
                    "n_interval_above_zero": int(sum(c["lo"] > 0 for c in cs)), "n_interval_below_zero": int(sum(c["hi"] < 0 for c in cs))}
        for arm in ("qcnn_exact_long_m8", "mlp4_matched"):
            for n in SIZES:
                inf = [R.xmeta["check"][("%s|%d" % (arm, s), n)]["info"] for R in have["check"] for s in SEEDS]
                if inf:
                    st = np.array([i["steps"] for i in inf]); rt = np.array([i["returned_step"] for i in inf])
                    out["fits"]["%s|%s|%d" % (bench, arm, n)] = {"n_fits": len(inf), "at_limit_40000": int((st >= 40000).sum()), "steps_median": float(np.median(st)),
                        "steps_min": int(st.min()), "steps_max": int(st.max()), "returned_step_median": float(np.median(rt)), "returned_step_min": int(rt.min()), "returned_step_max": int(rt.max()),
                        "returned_after_4000": int((rt > 4000).sum())}
        # stored decisions against decisions recomputed from stored float64 scores
        nd = 0; nt = 0
        for t in EXTRA:
            for R in have[t]:
                for (arm, n), row in R.xmeta[t].items():
                    p = R.x[t]["%s|%d" % (arm, n)] > row["thr"]; nd += int(np.sum(p != R.x[t]["decision|%s|%d" % (arm, n)])); nt += 1
        out["decision_check"][bench] = {"vectors": nt, "decisions_differing": nd}
        M = out["means"]; A = az_summary["arms"]
        def mm(arm, n): return M["%s|%s|%d" % (bench, arm, n)]["mean"] if "%s|%s|%d" % (bench, arm, n) in M else A["%s|%s|%d" % (bench, arm, n)]["mean"]
        for arm in ["c8d", "mlp4", "mlp4_matched", "mlp4_matched_refit", "qcnn_exact_m8", "qcnn_exact_long_m8", "qcnn_exact_long_joint", "hgb_8d", "hgb_all", "cnn", "rnn"]:
            try: print("  %-22s" % arm + "  ".join("%.4f" % mm(arm, n) for n in SIZES))
            except KeyError: print("  %-22s (not available)" % arm)
        C = out["contrasts"]
        for a, b in CON:
            k = "%s|%s-%s|%d" % (bench, a, b, SIZES[0])
            if k in C: print("  %-38s" % (a + " - " + b) + " | ".join("%+.4f (+%d/-%d;>0:%d,<0:%d)" % (C["%s|%s-%s|%d" % (bench, a, b, n)][x] if False else (C["%s|%s-%s|%d" % (bench, a, b, n)]["mean_diff"], C["%s|%s-%s|%d" % (bench, a, b, n)]["n_positive"], C["%s|%s-%s|%d" % (bench, a, b, n)]["n_negative"], C["%s|%s-%s|%d" % (bench, a, b, n)]["n_interval_above_zero"], C["%s|%s-%s|%d" % (bench, a, b, n)]["n_interval_below_zero"])) for n in SIZES for x in [0]))
        for arm in ("qcnn_exact_long_m8", "mlp4_matched"):
            print("  fits %-20s" % arm + " | ".join("n=%d: at limit %d/%d, steps med %.0f, returned med %.0f [%d,%d]" % (n, F["at_limit_40000"], F["n_fits"], F["steps_median"], F["returned_step_median"], F["returned_step_min"], F["returned_step_max"]) for n in SIZES for F in [out["fits"]["%s|%s|%d" % (bench, arm, n)]]))
        print("  decision check:", out["decision_check"][bench])
    json.dump(out, open(OUT / "check_and_nn_summary.json", "w"), indent=1)


if __name__ == "__main__":
    az_summary = json.load(open(OUT / "size_study_summary.json"))
    main()
