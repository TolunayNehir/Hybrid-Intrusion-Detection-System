"""Readout support, exact pruning, and a frozen-classifier replay for the eight-qubit study.

python joint_readout_audit.py SIZE_STUDY ORIGINAL_SUPPLEMENTARY_DATA2 REPLAY_FOLDER OUTPUT_JSON
REPLAY_FOLDER contains qcnn_seed0.npz through qcnn_seed4.npz from replay_qcnn.py.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import f1_score
from sklearn.preprocessing import QuantileTransformer


def observable_slots(circuit, wires):
    """Conservative support of the Heisenberg-evolved single-wire Z observables.

    Pauli terms are unsigned (X and Z bit masks). Forgetting coefficients can
    overestimate support. Missing slots are certified null; a witnessed
    nonzero derivative establishes that an included slot can affect the loss.
    """
    n = circuit["n"]
    terms = {1 << (n + j) for j in wires}
    active = set()
    for op in reversed(circuit["ops"]):
        if op[0] == "cx":
            _, control, target = op
            terms = {p ^ (((p >> control) & 1) << target)
                       ^ (((p >> (n + target)) & 1) << (n + control)) for p in terms}
            continue
        axis, wire, source, slot = op
        x, z = 1 << wire, 1 << (n + wire)
        if axis == "ry":
            generator = x | z
            affected = [p for p in terms if bool(p & x) != bool(p & z)]
        elif axis == "rz":
            generator = z
            affected = [p for p in terms if p & x]
        else:
            raise ValueError(op)
        if affected and source == "t":
            active.add(slot)
        terms.update(p ^ generator for p in affected)
    return sorted(active)


def compact_for_marginals(circuit):
    """Return a circuit with all-marginal-null trainable rotations removed and the dense indices to retain."""
    keep = observable_slots(circuit, range(circuit["n"]))
    new_slot = {old: new for new, old in enumerate(keep)}
    ops = []
    for op in circuit["ops"]:
        if op[0] == "cx" or op[2] == "x":
            ops.append(op)
        elif op[3] in new_slot:
            ops.append((*op[:3], new_slot[op[3]]))
    return dict(circuit, ops=ops, n_params=len(keep), perm={}), keep


def maxabs(x):
    return float(np.max(np.abs(x), initial=0.0))


def audit(qsim, key, X, y):
    circuit = qsim.make_circuit(key, 8)
    compact, keep = compact_for_marginals(circuit)
    ro, count = circuit["readout"], circuit["n_params"]
    single = observable_slots(circuit, [ro])
    null = sorted(set(range(count)) - set(keep))
    joint_max = np.zeros(count)
    single_max = np.zeros(count)
    max_m = max_g = max_fd = 0.
    for seed in range(12):
        rng = np.random.RandomState(seed)
        theta = rng.uniform(-.2, .2, count)
        weights = rng.randn(8) * .05  # qsim.train_exact initialization
        def joint_derivative(m):
            return ((expit(m @ weights) - y) / len(y))[:, None] * weights
        def single_derivative(m):
            p = m[:, ro]
            assert np.all((p > 1e-8) & (p < 1 - 1e-8))
            d = np.zeros_like(m)
            d[:, ro] = ((1-y) / (1-p) - y / p) / len(y)
            return d
        marginals, g = qsim.marginals_and_grad(circuit, X, theta, joint_derivative)
        _, gs = qsim.marginals_and_grad(circuit, X, theta, single_derivative)
        mc, gc = qsim.marginals_and_grad(compact, X, theta[keep], joint_derivative)
        joint_max = np.maximum(joint_max, np.abs(g))
        single_max = np.maximum(single_max, np.abs(gs))
        max_m = max(max_m, maxabs(marginals - mc))
        max_g = max(max_g, maxabs(g[keep] - gc))
        if seed == 0:
            # Independent parameter-shift derivative of each marginal, then chain rule.
            dloss_dm = joint_derivative(marginals)
            shifted = theta.copy()
            for j in range(count):
                shifted[j] = theta[j] + np.pi/2
                plus = qsim.marginals(circuit, X, shifted)
                shifted[j] = theta[j] - np.pi/2
                minus = qsim.marginals(circuit, X, shifted)
                shifted[j] = theta[j]
                check = np.sum(.5*(plus-minus)*dloss_dm)
                max_fd = max(max_fd, abs(float(check - g[j])))
    assert single == np.flatnonzero(single_max > 1e-10).tolist()
    assert keep == np.flatnonzero(joint_max > 1e-10).tolist()
    assert max(max_m, max_g, max_fd, maxabs(joint_max[null])) < 1e-12
    return dict(angles=count, single_qubit=ro, single_observable=single, joint_observable=keep,
                gained=sorted(set(keep)-set(single)), removable=null,
                weakest_joint_witness=float(min(joint_max[keep])), max_null_derivative=maxabs(joint_max[null]),
                max_marginal_difference=max_m, max_retained_gradient_difference=max_g,
                max_adjoint_vs_parameter_shift_difference=max_fd)


def load_angles(results):
    with np.load(results / "fisher_pca_features.npz") as arrays:
        reducer = QuantileTransformer(n_quantiles=1000, output_distribution="uniform",
                                     subsample=10**9, random_state=0).fit(arrays["R_train"])
        return {p: np.pi * reducer.transform(arrays["R_"+p]) for p in ("train","val","test")}


def replay(qsim, bundle, folder):
    results = bundle / "results"
    X = load_angles(results)
    with np.load(results / "predictions/classical8d_val.npz") as val:
        yval = val["y"]
    circuit = qsim.make_circuit("qcnn", 8)
    compact, keep = compact_for_marginals(circuit)
    gained = sorted(set(keep) - set(observable_slots(circuit, [7])))
    grid = np.arange(.01, 1., .01)
    out = []
    for seed in range(5):
        row = dict(seed=seed)
        with np.load(folder / f"qcnn_seed{seed}.npz") as saved:
            theta = saved["weights"]
            weights = saved["coefficients"].ravel()
            intercept = float(saved["intercept"].item())
            changed = theta.copy()
            changed[gained] += .7  # Demonstration at the same frozen fit, no parameter selection.
            for split in ("val","test"):
                full = qsim.marginals(circuit, X[split], theta)
                reduced = qsim.marginals(compact, X[split], theta[keep])
                pf = expit(full @ weights + intercept)
                pc = expit(reduced @ weights + intercept)
                pr = saved["qcnn_" + split]
                row[split+"_n"] = len(pr)
                row[split+"_max_marginal_difference"] = maxabs(full - reduced)
                row[split+"_max_score_difference"] = maxabs(pf-pc)
                row[split+"_max_saved_score_difference"] = maxabs(pr-pc)
                assert maxabs(full-reduced)<1e-12 and maxabs(pf-pc)<1e-12
                assert maxabs(pr-pc)<2e-6
                if split == "val":
                    threshold = grid[np.argmax([f1_score(yval, pr>t, average="macro") for t in grid])]
                    row["original_validation_threshold"] = float(threshold)
                row[split+"_flips_vs_saved"] = int(np.sum((pr>threshold) != (pc>threshold)))
                row[split+"_flips_vs_full"] = int(np.sum((pf>threshold) != (pc>threshold)))
                assert row[split+"_flips_vs_saved"] == row[split+"_flips_vs_full"] == 0
                if split == "val":
                    perturbed = qsim.marginals(circuit, X[split], changed)
                    row["angle_shift_q7_max_change"] = maxabs(perturbed[:, 7]-full[:, 7])
                    row["angle_shift_all_marginals_max_change"] = maxabs(perturbed-full)
                    row["angle_shift_classifier_score_max_change"] = maxabs(expit(perturbed@weights+intercept)-pf)
                    assert row["angle_shift_q7_max_change"] < 1e-12
                    assert row["angle_shift_classifier_score_max_change"] > 1e-6
        out.append(row)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("size_study","bundle","replays","output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.size_study.resolve()))
    import qsim
    from gradvar import encoded_batch
    X,y = encoded_batch(a.bundle/"results/locked_dataset.csv", 8)
    result = dict(gradient_batch=len(y), initialization_seeds=list(range(12)), observed_cutoff=1e-10)
    result["by_circuit"] = {k: audit(qsim, k, X, y) for k in ("reup1","reup2","reup4","qcnn")}
    result["replay"] = replay(qsim, a.bundle, a.replays)
    files = [a.size_study/f for f in ("qsim.py","gradvar.py","run_size.py")]
    files += [a.bundle/"results"/f for f in ("locked_dataset.csv","fisher_pca_features.npz","predictions/classical8d_val.npz")]
    files += [a.replays/f"qcnn_seed{s}.npz" for s in range(5)]
    result["input_sha256"] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    a.output.write_text(json.dumps(result, indent=2)+"\n")
    for k,r in result["by_circuit"].items():
        print(k,len(r["single_observable"]),len(r["joint_observable"]),r["angles"])
    print("Completed", len(result["replay"]), "frozen fits")


if __name__=="__main__":
    main()
