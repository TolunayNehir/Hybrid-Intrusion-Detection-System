"""Batched exact statevector simulation of the paper's circuits (NumPy only).

The circuits are the ones defined with Qiskit in qarch.py (re-uploading VQC and QCNN-style
pooling circuit), written for any number of qubits n. Qubit 0 is the least significant bit
of the basis index, as in Qiskit. Marginals are the per-qubit probabilities P(q_j = 1) of
the final state; no intermediate measurement and no reset is used.

Gradients of a loss that depends on the final marginals are computed with the adjoint
method (one forward pass, one backward pass), exact to rounding.
"""
import numpy as np


# ----------------------------------------------------------------------------- circuits
def reup_ops(n, L):
    """Re-uploading VQC of qarch.ReupVQC. Returns (ops, n_params, readout_qubit)."""
    ops = []
    for layer in range(L):
        for i in range(n):
            ops.append(("ry", i, "x", i)); ops.append(("rz", i, "x", i))
        if layer % 2 == 0:
            for i in range(0, n - 1, 2): ops.append(("cx", i, i + 1))
        else:
            for i in range(1, n - 1, 2): ops.append(("cx", i, i + 1))
            ops.append(("cx", n - 1, 0))
        for i in range(n):
            ops.append(("ry", i, "t", layer * n + i))
            ops.append(("rz", i, "t", L * n + layer * n + i))
    return ops, 2 * n * L, 0


def qcnn_ops(n):
    """QCNN-style pooling circuit of qarch.QCNNPool (n a power of two)."""
    ops = []
    for i in range(n):
        ops.append(("ry", i, "x", i)); ops.append(("rz", i, "x", i))
    active = list(range(n)); k = 0
    while len(active) > 1:
        pairs = [(active[2 * j], active[2 * j + 1]) for j in range(len(active) // 2)]
        for a, b in pairs:
            ops += [("ry", a, "t", k), ("ry", b, "t", k + 1), ("cx", a, b),
                    ("ry", a, "t", k + 2), ("ry", b, "t", k + 3), ("cx", b, a),
                    ("rz", a, "t", k + 4), ("rz", b, "t", k + 5)]
            k += 6
        for a, b in pairs:
            ops.append(("cx", a, b))
        active = [b for _, b in pairs]
    return ops, k, active[0]


def make_circuit(key, n=8):
    if key == "qcnn":
        ops, npar, ro = qcnn_ops(n)
    elif key.startswith("reup"):
        ops, npar, ro = reup_ops(n, int(key[4:]))
    else:
        raise ValueError(key)
    return {"key": key, "n": n, "ops": ops, "n_params": npar, "readout": ro,
            "bits": np.array([[(b >> j) & 1 for j in range(n)] for b in range(2 ** n)], dtype=np.float64),
            "perm": {}}


# ----------------------------------------------------------------------------- gates
# The state of a batch is stored as an array of shape (2**n, B): basis index first, batch
# last, so that every gate is a few vectorised operations over long contiguous runs.
def _cx_perm(circ, c, t):
    key = (c, t)
    if key not in circ["perm"]:
        b = np.arange(2 ** circ["n"])
        circ["perm"][key] = np.where((b >> c) & 1 == 1, b ^ (1 << t), b)
    return circ["perm"][key]


def _ry(psi, q, n, ang, inverse=False):
    B = psi.shape[1]
    v = psi.reshape(2 ** (n - 1 - q), 2, 2 ** q, B)
    c = np.cos(ang / 2.0); s = np.sin(ang / 2.0)
    if inverse: s = -s
    out = np.empty_like(v)
    a0 = v[:, 0]; a1 = v[:, 1]
    np.multiply(a0, c, out=out[:, 0]); out[:, 0] -= s * a1
    np.multiply(a0, s, out=out[:, 1]); out[:, 1] += c * a1
    return out.reshape(-1, B)


def _rz(psi, q, n, ang, inverse=False):
    B = psi.shape[1]
    v = psi.reshape(2 ** (n - 1 - q), 2, 2 ** q, B)
    ph = np.exp((0.5j if inverse else -0.5j) * ang)
    out = np.empty_like(v)
    np.multiply(v[:, 0], ph, out=out[:, 0]); np.multiply(v[:, 1], np.conj(ph), out=out[:, 1])
    return out.reshape(-1, B)


def _angle(op, X, theta):
    return X[:, op[3]] if op[2] == "x" else theta[op[3]]


def forward_state(circ, X, theta):
    """Final states, shape (2**n, B)."""
    n = circ["n"]; B = X.shape[0]
    psi = np.zeros((2 ** n, B), dtype=np.complex128); psi[0, :] = 1.0
    for op in circ["ops"]:
        if op[0] == "cx":
            psi = psi[_cx_perm(circ, op[1], op[2])]
        elif op[0] == "ry":
            psi = _ry(psi, op[1], n, _angle(op, X, theta))
        else:
            psi = _rz(psi, op[1], n, _angle(op, X, theta))
    return psi


def _probs_to_marginals(circ, psi):
    return circ["bits"].T @ (psi.real ** 2 + psi.imag ** 2)      # (n, B)


def marginals(circ, X, theta, chunk=2048):
    """(len(X), n) array of P(q_j = 1) in the final state."""
    X = np.asarray(X, dtype=np.float64); out = np.empty((len(X), circ["n"]))
    for s in range(0, len(X), chunk):
        out[s:s + chunk] = _probs_to_marginals(circ, forward_state(circ, X[s:s + chunk], theta)).T
    return out


def marginals_and_grad(circ, X, theta, dloss_dm_fn):
    """Marginals m (B, n) and d loss / d theta, where the scalar loss is a function of m.

    dloss_dm_fn(m) must return the (B, n) array d loss / d m.
    """
    n = circ["n"]; X = np.asarray(X, dtype=np.float64); B = X.shape[0]
    psi = forward_state(circ, X, theta)
    m = _probs_to_marginals(circ, psi).T
    g = dloss_dm_fn(m)                                    # (B, n)
    lam = psi * (circ["bits"] @ g.T)                      # (sum_j g_j P_j) psi
    grad = np.zeros(circ["n_params"])
    for op in reversed(circ["ops"]):
        if op[0] == "cx":
            p = _cx_perm(circ, op[1], op[2]); psi = psi[p]; lam = lam[p]; continue
        q = op[1]; ang = _angle(op, X, theta)
        if op[2] == "t":
            vp = psi.reshape(2 ** (n - 1 - q), 2, 2 ** q, B)
            vl = lam.reshape(2 ** (n - 1 - q), 2, 2 ** q, B)
            p0, p1, l0, l1 = vp[:, 0], vp[:, 1], vl[:, 0], vl[:, 1]
            if op[0] == "rz":      # Im <lam| Z |psi>
                z = (np.sum(l0.real * p0.imag - l0.imag * p0.real)
                     - np.sum(l1.real * p1.imag - l1.imag * p1.real))
            else:                  # Im <lam| Y |psi>,  Y|psi> = (-i psi_1, i psi_0)
                z = (-np.sum(l0.real * p1.real + l0.imag * p1.imag)
                     + np.sum(l1.real * p0.real + l1.imag * p0.imag))
            grad[op[3]] += z       # 2 Re <lam| (-i/2) sigma |psi>
        if op[0] == "ry":
            psi = _ry(psi, q, n, ang, inverse=True); lam = _ry(lam, q, n, ang, inverse=True)
        else:
            psi = _rz(psi, q, n, ang, inverse=True); lam = _rz(lam, q, n, ang, inverse=True)
    return m, grad


# ----------------------------------------------------------------------------- training
def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def train_spsa(circ, X, y, seed, max_iter=300, batch_size=5, lr=0.01, beta1=0.9, beta2=0.999,
               perturbation=0.25, patience=40, min_delta=5e-4):
    """Adam-SPSA on the cross-entropy of the single-qubit readout: same update rule, random
    number sequence and stopping rule as qarch._Base.train. Returns (theta, info)."""
    rng0 = np.random.RandomState(seed)
    w = rng0.uniform(-0.2, 0.2, circ["n_params"]).astype(np.float64)
    rng = np.random.RandomState(seed + 10_000)
    m = np.zeros_like(w); v = np.zeros_like(w); t = 0
    yf = y.astype(np.float64); ro = circ["readout"]
    best_loss = float("inf"); best_w = w.copy(); pc = patience; seen = set(); steps = 0
    for step in range(1, max_iter + 1):
        idx = rng.randint(0, len(X), size=min(batch_size, len(X)))
        seen.update(idx.tolist())
        Xb, yb = X[idx], yf[idx]
        delta = (2 * rng.randint(0, 2, circ["n_params"]) - 1).astype(np.float64)
        pp = marginals(circ, Xb, w + perturbation * delta)[:, ro]
        pm = marginals(circ, Xb, w - perturbation * delta)[:, ro]
        eps = 1e-8
        lp = float(-np.mean(yb * np.log(pp + eps) + (1 - yb) * np.log(1 - pp + eps)))
        lm = float(-np.mean(yb * np.log(pm + eps) + (1 - yb) * np.log(1 - pm + eps)))
        loss = 0.5 * (lp + lm)
        g = (lp - lm) / (2.0 * perturbation * delta)
        t += 1
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g ** 2
        w = w - lr * (m / (1 - beta1 ** t)) / (np.sqrt(v / (1 - beta2 ** t)) + 1e-8)
        steps = step
        if loss < best_loss - min_delta:
            best_loss = loss; best_w = w.copy(); pc = patience
        else:
            pc -= 1
            if pc <= 0:
                break
    return best_w, {"steps": steps, "distinct_train_rows": len(seen), "best_batch_loss": best_loss}


def train_exact(circ, Xtr, ytr, Xva, yva, seed, batch_size=256, lr_theta=0.02, lr_head=0.05,
                max_steps=6000, patience=10, min_delta=1e-4):
    """Joint training of the circuit parameters and a logistic head on all n marginals,
    with exact gradients (adjoint method), Adam, mini-batches drawn epoch by epoch over the
    whole training set, and early stopping on the validation cross-entropy.
    Returns (theta, head_w, head_b, info)."""
    n = circ["n"]; rng0 = np.random.RandomState(seed)
    theta = rng0.uniform(-0.2, 0.2, circ["n_params"]).astype(np.float64)
    hw = rng0.randn(n) * 0.05; hb = 0.0
    rng = np.random.RandomState(seed + 20_000)
    ytr = ytr.astype(np.float64); yva = yva.astype(np.float64)
    N = len(Xtr); bs = min(batch_size, N); spe = int(np.ceil(N / bs))
    every = max(50, min(spe, 200))
    par = np.concatenate([theta, hw, [hb]]); lr = np.concatenate([np.full(len(theta), lr_theta),
                                                                  np.full(n + 1, lr_head)])
    m1 = np.zeros_like(par); m2 = np.zeros_like(par); t = 0
    best = (float("inf"), par.copy()); pc = patience; step = 0; seen = np.zeros(N, dtype=bool)
    hist = []
    done = False
    while not done:
        order = rng.permutation(N)
        for s in range(0, N, bs):
            idx = order[s:s + bs]; seen[idx] = True
            Xb, yb = Xtr[idx], ytr[idx]
            th = par[:len(theta)]; w = par[len(theta):-1]; b = par[-1]
            cache = {}

            def dfun(mm, w=w, b=b, yb=yb, cache=cache):
                p = _sig(mm @ w + b); cache["p"] = p
                return ((p - yb) / len(yb))[:, None] * w[None, :]
            mm, gth = marginals_and_grad(circ, Xb, th, dfun)
            err = (cache["p"] - yb) / len(yb)
            g = np.concatenate([gth, mm.T @ err, [err.sum()]])
            t += 1
            m1 = 0.9 * m1 + 0.1 * g; m2 = 0.999 * m2 + 0.001 * g * g
            par = par - lr * (m1 / (1 - 0.9 ** t)) / (np.sqrt(m2 / (1 - 0.999 ** t)) + 1e-8)
            step += 1
            if step % every == 0 or step == max_steps:
                mv = marginals(circ, Xva, par[:len(theta)])
                pv = np.clip(_sig(mv @ par[len(theta):-1] + par[-1]), 1e-9, 1 - 1e-9)
                vl = float(-np.mean(yva * np.log(pv) + (1 - yva) * np.log(1 - pv)))
                hist.append((step, vl))
                if vl < best[0] - min_delta:
                    best = (vl, par.copy()); pc = patience
                else:
                    pc -= 1
                if pc <= 0 or step >= max_steps:
                    done = True; break
    par = best[1]
    info = {"steps": step, "distinct_train_rows": int(seen.sum()), "epochs": step / spe,
            "best_val_loss": best[0], "val_loss_history": hist}
    return par[:len(theta)], par[len(theta):-1], float(par[-1]), info


# ----------------------------------------------------------------------------- self test
if __name__ == "__main__":
    rng = np.random.RandomState(0)
    for key, n in (("qcnn", 8), ("reup1", 8), ("reup4", 8), ("reup3", 5), ("qcnn", 4)):
        c = make_circuit(key, n)
        X = rng.uniform(0, np.pi, (6, n)); th = rng.uniform(-1, 1, c["n_params"]); y = rng.randint(0, 2, 6)
        w = rng.randn(n); b = 0.3

        def loss(theta):
            p = _sig(marginals(c, X, theta) @ w + b)
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

        def dfun(mm):
            p = _sig(mm @ w + b)
            return ((p - y) / len(y))[:, None] * w[None, :]
        _, g = marginals_and_grad(c, X, th, dfun)
        gn = np.zeros_like(g)
        for k in range(len(th)):
            e = np.zeros_like(th); e[k] = 1e-6
            gn[k] = (loss(th + e) - loss(th - e)) / 2e-6
        print(f"{key:6s} n={n} params={c['n_params']:3d} readout=q{c['readout']} "
              f"max|adjoint - finite difference| = {np.abs(g - gn).max():.2e}")
