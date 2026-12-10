"""Source pools for the size study.

Each pool is the full public source file (or files) of one benchmark, reduced to the
same numeric model-facing features as the 1771-event corpus of the main experiment.
Rows whose feature fingerprint occurs in that 1771-event corpus are removed, so the
pool shares no feature vector with any data used before this study.
"""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd

SAMPLE_SEED = 42  # seed of the 1771-event corpora (11_replication.py)

NSL_COLS = ["duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
    "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
    "root_shell","su_attempted","num_root","num_file_creations","num_shells",
    "num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count",
    "srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
    "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count",
    "dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "label","difficulty"]
NSL_FAMILY = {}
for a in ["back","land","neptune","pod","smurf","teardrop"]: NSL_FAMILY[a] = "DoS"
for a in ["ipsweep","nmap","portsweep","satan"]: NSL_FAMILY[a] = "Probe"
for a in ["ftp_write","guess_passwd","imap","multihop","phf","spy","warezclient","warezmaster"]: NSL_FAMILY[a] = "R2L"
for a in ["buffer_overflow","loadmodule","perl","rootkit"]: NSL_FAMILY[a] = "U2R"

CIC_FILES = ["Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
             "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
             "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv"]


def fingerprints(X):
    """Same rule as 01_build_locked_split.py / 11_replication.py: round to 6 decimals, hash."""
    Xr = np.ascontiguousarray(np.round(np.asarray(X, dtype=np.float64), 6))
    return np.array([hashlib.sha256(r.tobytes()).hexdigest() for r in Xr])


def group_ids(X):
    """Integer id per exact-feature fingerprint group (fast path, same grouping rule)."""
    Xr = np.ascontiguousarray(np.round(np.asarray(X, dtype=np.float64), 6))
    Xr = Xr + 0.0  # -0.0 -> 0.0 so that byte views compare like values
    v = Xr.view(np.dtype((np.void, Xr.dtype.itemsize * Xr.shape[1]))).ravel()
    _, inv = np.unique(v, return_inverse=True)
    return inv.astype(np.int64)


def _sample(df, fam_col, quota):
    rng = np.random.RandomState(SAMPLE_SEED); parts = []
    for fam, n in quota.items():
        sub = df[df[fam_col] == fam]
        idx = rng.choice(sub.index.values, size=min(n, len(sub)), replace=False)
        parts.append(df.loc[idx])
    return pd.concat(parts)


def load_pool(name, raw_dir, primary_csv=None):
    """Return X (float64), y (0/1), family (str), feature names, info dict."""
    raw_dir = Path(raw_dir)
    if name == "nslkdd":
        df = pd.read_csv(raw_dir / "KDDTrain+.txt", header=None, names=NSL_COLS)
        df["family"] = df["label"].map(lambda l: "Normal" if l == "normal" else NSL_FAMILY.get(l, "Other"))
        df = df[df["family"] != "Other"]
        fcols = [c for c in NSL_COLS if c not in ("protocol_type", "service", "flag", "label", "difficulty")]
        used = _sample(df, "family", {"Normal": 750, "DoS": 334, "Probe": 333, "R2L": 333, "U2R": 21})
        X = df[fcols].to_numpy(np.float64); y = (df["family"] != "Normal").to_numpy().astype(np.int8)
        fam = df["family"].to_numpy(); Xused = used[fcols].to_numpy(np.float64)
    elif name == "unsw":
        df = pd.read_csv(raw_dir / "UNSW_NB15_training-set.csv")
        df.columns = [c.replace("﻿", "") for c in df.columns]
        drop = ["id", "proto", "service", "state", "attack_cat", "label"]
        fcols = [c for c in df.columns if c not in drop]
        used = _sample(df, "attack_cat", {"Normal": 750, "Exploits": 334, "Fuzzers": 333,
                                          "Reconnaissance": 333, "Worms": 21})
        X = df[fcols].to_numpy(np.float64); y = df["label"].to_numpy().astype(np.int8)
        fam = df["attack_cat"].to_numpy(); Xused = used[fcols].to_numpy(np.float64)
    elif name == "cicids":
        prim = pd.read_csv(primary_csv)
        fcols = [c for c in prim.columns if c not in ("row_id", "partition", "label", "target_binary")]
        parts = []
        for f in CIC_FILES:
            d = pd.read_csv(raw_dir / f, encoding="latin1", low_memory=False)
            d.columns = [c.strip() for c in d.columns]
            parts.append(d)
        df = pd.concat(parts, ignore_index=True)
        Xall = df[fcols].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
        ok = np.isfinite(Xall).all(axis=1)
        df = df[ok]; X = Xall[ok]
        lab = df["Label"].astype(str).str.strip()
        y = (lab != "BENIGN").to_numpy().astype(np.int8)
        fam = np.where(lab.str.contains("Brute"), "Brute Force",
              np.where(lab.str.contains("XSS"), "XSS",
              np.where(lab.str.contains("Sql"), "SQL Injection", lab))).astype(object)
        Xused = prim[fcols].to_numpy(np.float64)
    else:
        raise ValueError(name)
    n_source = len(X)
    # remove every row that shares a fingerprint with the 1771-event corpus
    g_all = group_ids(np.vstack([X, Xused]))
    g_pool, g_used = g_all[:n_source], g_all[n_source:]
    keep = ~np.isin(g_pool, np.unique(g_used))
    info = {"n_source_rows": int(n_source), "n_primary_rows": int(len(Xused)),
            "n_primary_groups_found_in_source": int(np.isin(np.unique(g_used), g_pool).sum()),
            "n_primary_groups": int(len(np.unique(g_used))),
            "n_removed_as_overlapping": int((~keep).sum())}
    X, y, fam = X[keep], y[keep], np.asarray(fam)[keep]
    g = group_ids(X)
    # groups whose members carry both labels cannot be scored consistently; report them
    gmax = np.zeros(g.max() + 1, dtype=np.int8); gmin = np.ones(g.max() + 1, dtype=np.int8)
    np.maximum.at(gmax, g, y); np.minimum.at(gmin, g, y)
    info.update({"n_pool_rows": int(len(X)), "n_pool_groups": int(g.max() + 1),
                 "n_label_conflict_groups": int((gmax != gmin).sum()),
                 "n_rows_in_label_conflict_groups": int((gmax != gmin)[g].sum()),
                 "attack_fraction": float(y.mean()), "n_features": int(X.shape[1])})
    return X, y, fam, g, fcols, info
