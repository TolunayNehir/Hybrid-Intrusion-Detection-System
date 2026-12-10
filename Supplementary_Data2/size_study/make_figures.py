"""Figures of the size study and of the gradient statistics, from the summary files.
Usage: python make_figures.py <analysis_dir> <gradient_statistics.json> <fig_dir>"""
import sys, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AN = Path(sys.argv[1]); GV = sys.argv[2]; FIG = Path(sys.argv[3]); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "mathtext.fontset": "dejavuserif",
                     "font.size": 10.5, "axes.linewidth": 1.1, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
                     "xtick.major.width": 1.0, "ytick.major.width": 1.0, "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
S = json.load(open(AN / "size_study_summary.json")); A = S["arms"]
SIZES = [1311, 3700, 11100, 37000, 74000]
BENCH = [("cicids", "CICIDS2017"), ("nslkdd", "NSL-KDD"), ("unsw", "UNSW-NB15")]
MODELS = [("hgb_8d", "Boosted trees, 8 coordinates", "#1b7837", "s", "-"),
          ("mlp4", "Tanh network, 41 parameters", "#e08214", "D", "-"),
          ("qcnn_exact_m8", "QCNN-style circuit, exact gradients", "#b2182b", "o", "-"),
          ("reup4_exact_m8", "Re-uploading L = 4, exact gradients", "#762a83", "^", "-"),
          ("c8d", "Classical-8D (logistic)", "#2166ac", "v", "-"),
          ("lr_quantile", "Logistic on quantile angles", "#67a9cf", "<", "--"),
          ("qcnn_spsa_m8", "QCNN-style circuit, SPSA budget", "#4d4d4d", "x", "--"),
          ("qcnn_start_m8", "QCNN-style circuit at start values", "#999999", "+", ":")]

fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.9), sharex=True)
for ax, (b, name), letter in zip(axs, BENCH, "abc"):
    for arm, lab, col, mk, ls in MODELS:
        m = np.array([A["%s|%s|%d" % (b, arm, n)]["mean"] for n in SIZES]); sd = np.array([A["%s|%s|%d" % (b, arm, n)]["sd_across_realisations"] for n in SIZES])
        ax.errorbar(SIZES, m, yerr=sd, color=col, marker=mk, ms=5, lw=1.8, ls=ls, capsize=2.5, elinewidth=1.0, label=lab)
    ax.set_xscale("log"); ax.set_xlim(950, 105000); ax.set_xlabel("Training events")
    ax.set_title(name, fontsize=11, fontweight="bold"); ax.set_title(letter, loc="left", fontsize=13, fontweight="bold")
    lo = min(A["%s|%s|%d" % (b, arm, n)]["mean"] - A["%s|%s|%d" % (b, arm, n)]["sd_across_realisations"] for arm, *_ in MODELS for n in SIZES)
    ax.set_ylim(max(0.75, lo - 0.01), 1.004 if b != "unsw" else 0.94)
axs[0].set_ylabel(r"Test macro-$F_1$")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.01), columnspacing=1.4, handlelength=2.6)
fig.tight_layout(rect=(0, 0.13, 1, 1))
for ext in ("pdf", "png"): fig.savefig(FIG / ("size_study_curves." + ext), dpi=300)
plt.close(fig)

P = S["primary"]
fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.3), sharex=True)
for ax, (b, name), letter in zip(axs, BENCH, "abc"):
    for i, n in enumerate(SIZES):
        v = P["%s|qcnn_exact_m8-c8d|%d" % (b, n)]["per_realisation"]
        d = np.array([c["diff"] for c in v]); lo = np.array([c["lo"] for c in v]); hi = np.array([c["hi"] for c in v])
        x = i + np.linspace(-0.3, 0.3, len(d))
        ax.errorbar(x, d, yerr=[d - lo, hi - d], fmt="o", ms=3.8, color="#b2182b", ecolor="#b2182b", elinewidth=1.0, capsize=0)
        ax.plot([i - 0.38, i + 0.38], [d.mean()] * 2, color="k", lw=2.0)
    ax.axhline(0, color="#555555", lw=1.0, ls="--"); ax.set_xticks(range(5)); ax.set_xticklabels(["1,311", "3,700", "11,100", "37,000", "74,000"], fontsize=9)
    ax.set_xlabel("Training events"); ax.set_title(name, fontsize=11, fontweight="bold"); ax.set_title(letter, loc="left", fontsize=13, fontweight="bold")
axs[0].set_ylabel(r"Macro-$F_1$ difference" + "\n(exact-gradient QCNN minus Classical-8D)")
fig.tight_layout()
for ext in ("pdf", "png"): fig.savefig(FIG / ("size_study_primary." + ext), dpi=300)
plt.close(fig)

G = {(r["circuit"], r["n_qubits"], r["init"]): r for r in json.load(open(GV))["results"]}
fig, axs = plt.subplots(1, 3, figsize=(10.6, 3.8))
cols = {1: "#2166ac", 2: "#67a9cf", 4: "#1b7837", 6: "#e08214", 8: "#b2182b"}
ns = [4, 6, 8, 10, 12]
for L in (1, 2, 4, 6, 8):
    axs[0].plot(ns, [G[("reup%d" % L, n, "small")]["bce"]["n_active"] / G[("reup%d" % L, n, "small")]["n_params"] for n in ns], marker="o", ms=5, lw=1.8, color=cols[L], label="L = %d" % L)
axs[0].plot([4, 8, 16], [G[("qcnn", n, "small")]["bce"]["n_active"] / G[("qcnn", n, "small")]["n_params"] for n in (4, 8, 16)], marker="s", ms=5, lw=1.8, color="k", ls="--", label="QCNN-style")
axs[0].set_ylabel("Fraction of parameters with\nnon-zero derivative"); axs[0].set_ylim(0, 1.0)
for ax, init, ttl in ((axs[1], "small", r"start values uniform in $\pm0.2$"), (axs[2], "full", r"parameters uniform in $\pm\pi$")):
    for L in (1, 2, 4, 6, 8):
        ax.plot(ns, [G[("reup%d" % L, n, init)]["bce"]["var_median_active"] for n in ns], marker="o", ms=5, lw=1.8, color=cols[L])
    ax.plot([4, 8, 16], [G[("qcnn", n, init)]["bce"]["var_median_active"] for n in (4, 8, 16)], marker="s", ms=5, lw=1.8, color="k", ls="--")
    ax.set_yscale("log"); ax.set_ylim(1e-6, 2.0); ax.set_title(ttl, fontsize=10)
    ax.set_ylabel("Median variance of\n" + r"$\partial$loss/$\partial\theta$ (active parameters)")
for ax, letter in zip(axs, "abc"):
    ax.set_xlabel("Qubits"); ax.set_xticks([4, 6, 8, 10, 12, 16]); ax.text(0.04, 0.05, letter, transform=ax.transAxes, fontsize=13, fontweight="bold")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, fontsize=9.5, bbox_to_anchor=(0.5, -0.01), columnspacing=1.6, handlelength=2.4)
fig.tight_layout(rect=(0, 0.08, 1, 1))
for ext in ("pdf", "png"): fig.savefig(FIG / ("gradient_statistics." + ext), dpi=300)
print("figures written to", FIG)
