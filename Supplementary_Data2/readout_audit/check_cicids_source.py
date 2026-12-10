"""Compare six-decimal, 77-feature records and labels with three source tables."""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("original_csv", type=Path)
parser.add_argument("source_dir", type=Path)
args = parser.parse_args()
original = pd.read_csv(args.original_csv)
features = [key for key in original if key not in {"row_id", "partition", "target_binary", "label"}]

def key_rows(frame):
    data = np.ascontiguousarray(np.round(frame[features].to_numpy(dtype="float64"), 6) + 0.)
    return data.view(np.dtype(("V", data.shape[1] * data.itemsize))).ravel()

def label(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())

wanted = set(zip((bytes(row) for row in key_rows(original)), original.label.map(label)))
found = set()
for source in sorted(args.source_dir.glob("*pcap_ISCX.csv")):
    for frame in pd.read_csv(source, chunksize=25000, encoding="latin1", low_memory=False):
        frame.columns = frame.columns.str.strip()
        keys = key_rows(frame)
        for row, name in zip(keys, frame.Label.map(label)):
            pair = bytes(row), name
            if pair in wanted:
                found.add(pair)
matched_rows = sum((bytes(row), name) in found for row, name in zip(key_rows(original), original.label.map(label)))
print(f"{len(features)} numeric features; {len(set(row for row, _ in found))} matching fingerprints; {len(found)} matching fingerprint-label pairs of {len(wanted)}; {matched_rows} matched rows of {len(original)}.")
