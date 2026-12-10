"""Re-create the original primary-subset QCNN readout on the recorded angle arrays.

Usage: python replay_qcnn.py /path/to/Supplementary_Data2 . --seed 0
The output also includes a logistic control fitted to the same quantile angles.
"""
from pathlib import Path
import argparse
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer

def run(bundle, out, seed):
    sys.path.insert(0, str(bundle))
    from qarch import QCNNPool
    angles_file = bundle / 'results' / 'fisher_pca_features.npz'
    with np.load(angles_file) as arrays:
        angles = {name: arrays[f'R_{name}'] for name in ('train','val','test')}
    labels = {}
    for name in angles:
        with np.load(bundle / 'results' / 'predictions' / f'classical8d_{name}.npz') as f:
            labels[name] = f['y'].astype(int)
    quant = QuantileTransformer(n_quantiles=1000, output_distribution='uniform',
                                subsample=10**9, random_state=0).fit(angles['train'])
    inputs = {name: np.pi * quant.transform(x) for name,x in angles.items()}
    # Use qarch from the supplied evidence as implemented in experiment 12, stage C.
    circuit = QCNNPool()
    circuit.train(inputs['train'], labels['train'], seed=seed)
    marginals = {name: circuit.marginals_batch(x) for name,x in inputs.items()}
    head = LogisticRegression(max_iter=1000, random_state=0).fit(marginals['train'],labels['train'])
    control = LogisticRegression(max_iter=1000, random_state=0).fit(inputs['train'],labels['train'])
    record = {'weights': circuit.weights, 'coefficients': head.coef_, 'intercept': head.intercept_}
    for name in ('val','test'):
        record[f'qcnn_{name}'] = head.predict_proba(marginals[name])[:,1]
        record[f'control_{name}'] = control.predict_proba(inputs[name])[:,1]
    np.savez_compressed(out/f'qcnn_seed{seed}.npz', **record)
    print(f'QCNN seed {seed} complete.',flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('bundle',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--seed',type=int,choices=range(5), required=True)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    run(args.bundle.resolve(),args.output,args.seed)
