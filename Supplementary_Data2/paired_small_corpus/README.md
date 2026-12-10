# Paired comparisons on the original CICIDS2017 subset

The evaluation uses 228 test records and 227 distinct six-decimal feature fingerprints. It uses the supplied validation and test scores for the prototype head, four-layer re-uploading VQC and Classical-8D. The QCNN and one-layer re-uploading model had the same three validation scores in a different seed order in the original architecture screen. We followed the code's selection of the QCNN.

Experiment 12 saved summary metrics for the combined QCNN and omitted its event-level scores. We trained the same Qiskit circuit again at seeds 0–4, obtained all eight final-state marginals and fitted a separate logistic readout to each seed's training marginals. We also fitted a logistic regression directly to the eight quantile-transformed angles used by the QCNN. All models use the first validation threshold attaining maximum macro-F1 on the 0.01–0.99 grid. Decisions use a strict greater-than comparison.

The five replay files contain circuit weights, logistic readout coefficients and probabilities on validation and test records in the row order of results/locked_dataset.csv for each partition. Each also includes the common deterministic quantile-input control. Mean QCNN macro-F1 was 0.86119 in the submitted results and 0.86204 in this rerun. Seeds 0 and 1 agreed to rounding precision, and the other three differed by at most 0.00448 in macro-F1. The original event-level decisions are unavailable. The paired calculations therefore use the replay for this model.

The difference in paired_results.json is mean macro-F1 for the left-hand model minus the right-hand model over five fixed fits. In each of 10,000 paired percentile-bootstrap replicates we sampled 227 test fingerprint groups with replacement. All members of a group were given its multiplicity. We applied the same draw to both models and all five seeds, recalculating macro-F1 for each fit before averaging differences. The intervals quantify test-group sampling uncertainty conditional on these fits, this split and this corpus. Correlation between flows with different fingerprints can limit coverage. The four intervals are exploratory, nominal 95% intervals without multiplicity adjustment. The separate exact two-sided McNemar results compare classification error for each fixed fit and treat test rows as independent. They do not test macro-F1. The five fits share the same test records.

Set BUNDLE to the absolute path to Supplementary_Data2. In this directory run:

    for seed in 0 1 2 3 4; do OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python replay_qcnn.py "$BUNDLE" . --seed "$seed"; done
    OPENBLAS_NUM_THREADS=1 python paired_comparison.py "$BUNDLE" .

The paired check verifies label and manifest alignment and includes input hashes for the probability files. Software versions were Qiskit 2.5.0, NumPy 2.2.0, scikit-learn 1.7.2, SciPy 1.14.1 and pandas 2.2.2.
