"""Paired, conditional test-sample uncertainty on the original CICIDS subset.

Specify the original Data2 directory and a directory containing the five QCNN
replay files produced by replay_qcnn.py. All comparisons are secondary.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

SEEDS = range(5)
GRID = np.arange(.01, 1., .01)
BOOTSTRAP_REPS = 10000
BOOTSTRAP_SEED = 20261210


def decision(yval, pval, ptest):
    scores = [f1_score(yval, pval > t, average='macro') for t in GRID]
    threshold = GRID[np.argmax(scores)]
    return ptest > threshold, float(threshold)


def group_confusions(y, pred, group):
    cells = 2 * y + pred.astype(int)
    counts = np.zeros((group.max() + 1, 4), dtype=np.int32)
    np.add.at(counts, (group, cells), 1)
    return counts


def macro_f1(matrix):
    tn, fp, fn, tp = np.moveaxis(matrix, -1, 0)
    return tn / (2*tn + fp + fn) + tp / (2*tp + fp + fn)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def main(bundle, folder):
    results = bundle/'results'
    events = pd.read_csv(results/'locked_dataset.csv')
    manifest = pd.read_csv(results/'split_manifest.csv')
    assert events.row_id.is_unique and manifest.row_id.is_unique
    merged = events[['row_id','partition','target_binary']].merge(
        manifest[['row_id','partition','target_binary','fingerprint']],
        validate='one_to_one', on=['row_id','partition','target_binary'], sort=False)
    assert np.array_equal(merged.row_id,events.row_id)
    te = merged[merged.partition=='test'].reset_index(drop=True)
    va = merged[merged.partition=='validation'].reset_index(drop=True)
    yt,yv = te.target_binary.to_numpy(), va.target_binary.to_numpy()
    _, group = np.unique(te.fingerprint,return_inverse=True)
    n_group = int(group.max()+1)
    group_draws = np.random.default_rng(BOOTSTRAP_SEED).multinomial(
        n_group,np.full(n_group,1/n_group),size=BOOTSTRAP_REPS)
    folder.mkdir(exist_ok=True, parents=True)
    provenance = {}
    def original(tag, field):
        paths = [results/'predictions'/f'{tag}_{split}.npz' for split in ['val','test']]
        probs = []
        for f,y in zip(paths,[yv,yt]):
            with np.load(f) as arrays:
                assert np.array_equal(arrays['y'],y)
                probs.append(arrays[field])
            provenance[str(f.relative_to(bundle))] = sha(f)
        return decision(yv,*probs)
    def qcnn_fields(seed,tag):
        f = folder/f'qcnn_seed{seed}.npz'
        with np.load(f) as arrays:
            result = decision(yv,arrays[f'{tag}_val'],arrays[f'{tag}_test'])
        provenance[f.name] = sha(f)
        return result
    models = {'Classical-8D':[original('classical8d','prob')]*5,
              'feature head':[original(f'quantumai_seed{i}','p_deploy') for i in SEEDS],
              'VQC L4':[original(f'vqc_seed{i}','prob') for i in SEEDS]}
    expected = json.loads((bundle/'results_quantum_improved'/'quantum_improvements.json').read_text())
    expected_f1 = [r['macro_f1'] for r in expected['stageC']['cicids']['per_seed']]
    models['QCNN pooled marginals'] = [qcnn_fields(i,'qcnn') for i in SEEDS]
    models['quantile-8D logistic'] = [qcnn_fields(i,'control') for i in SEEDS]
    assert all(np.array_equal(p[0], models['quantile-8D logistic'][0][0]) for p in models['quantile-8D logistic'])
    replay_f1 = [float(f1_score(yt,p,average='macro')) for p,_ in models['QCNN pooled marginals']]
    groups = {name:np.stack([group_confusions(yt,p,group) for p,t in seeds])
              for name,seeds in models.items()}
    means = {name:macro_f1(gs.sum(axis=1)).mean().item() for name,gs in groups.items()}
    boot = {name:np.mean([macro_f1(group_draws @ g) for g in gs],axis=0)
            for name,gs in groups.items()}

    contrasts = [('feature head','Classical-8D'),('VQC L4','Classical-8D'),
                 ('QCNN pooled marginals','Classical-8D'),
                 ('QCNN pooled marginals','quantile-8D logistic')]
    summaries,rows = [],[]
    for left,right in contrasts:
        diffs = boot[left]-boot[right]
        lo, hi = np.quantile(diffs,[.025,.975])
        summaries.append({'left':left,'right':right,'left_macro_f1':means[left],
                          'right_macro_f1':means[right],'mean_difference':means[left]-means[right],
                          'bootstrap_low':float(lo),'bootstrap_high':float(hi)})
        for seed, ((lp,lt),(rp,rt)) in enumerate(zip(models[left],models[right])):
            left_correct = int(np.sum((lp==yt)&(rp!=yt)))
            right_correct = int(np.sum((rp==yt)&(lp!=yt)))
            n = left_correct+right_correct
            rows.append({'left':left,'right':right,'seed':seed,'left_threshold':lt,'right_threshold':rt,
                         'left_macro_f1':f1_score(yt,lp,average='macro'),'right_macro_f1':f1_score(yt,rp,average='macro'),
                         'only_left_correct':left_correct,'only_right_correct':right_correct,
                         'mcnemar_rowwise_nominal_p':binomtest(left_correct,n,.5).pvalue if n else 1.})
    pd.DataFrame(rows).to_csv(folder/'per_seed.csv',index=False)
    meta = {'n_test':len(te),'n_test_fingerprint_groups':n_group,'bootstrap_unit':'test fingerprint group',
            'bootstrap_replicates':BOOTSTRAP_REPS,'bootstrap_seed':BOOTSTRAP_SEED,
            'mean_over_fit_seeds':[0,1,2,3,4], 'input_hashes':provenance,
            'original_qcnn_per_seed':expected_f1,'local_qcnn_per_seed':replay_f1,
            'comparisons':summaries}
    (folder/'paired_results.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(pd.DataFrame(summaries).round(5).to_string(index=False))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path)
    p.add_argument('replay_folder',type=Path)
    args = p.parse_args()
    main(args.bundle.resolve(), args.replay_folder.resolve())
