# Size study and gradient statistics: protocol

Fixed on 10 December 2026, 13:57 +03, before any test score of this study was computed. A code-path check with 300 and 600
training rows and 400 test rows (`--smoke`) was run once on NSL-KDD to see that the script completes;
it showed that the small neural network had not finished training with scikit-learn's default step
size, and its step size and iteration limit were raised before the production runs. No other setting
was changed after that check, and its output is not reported.

## Question

Referees 2 and 3 asked whether the relative performance of the circuit-driven classifier and the
matched classical model changes when more training data are used. In the submitted paper the circuit
was trained with 300 SPSA steps on batches of five events, so at most 1,500 events could enter the
circuit parameters whatever the corpus size. Here the circuit is also trained with exact gradients
over the whole training set, so that more data really reach it.

## Data

For each benchmark the pool is the full public source (CICIDS2017: the three capture-day files the
1,771-event corpus was drawn from; NSL-KDD: KDDTrain+; UNSW-NB15: the official training-set file),
restricted to the numeric model-facing features of the paper, minus every row whose feature vector
(rounded to six decimals) occurs in the 1,771-event corpus of that benchmark. Rows with identical
feature vectors form a group. Groups whose rows carry both labels are removed. Groups are kept whole
and never split between partitions; duplicates inside a partition are kept, so class proportions and
duplicate weights are those of the pool.

Ten split realisations per benchmark (RandomState 1000 to 1009). In each: 13,000 test events, 13,000
validation events, 74,000 training events. Training sizes 1,311, 3,700, 11,100, 37,000 and 74,000 are
nested (prefixes of one random order); validation sizes 232, 650, 1,950, 6,500 and 13,000 are nested
in the same way; the test set is the same for all sizes of a realisation. Realisations of one
benchmark draw from the same pool and overlap.

## Fitting

For every size, all fitted steps use the training rows of that size (thresholds: the validation rows
of that size): z-score and clipping at ±5; the prototype's reducer (unit difference of the
standardised class means, then seven principal directions of the residual, min-max to [0, π]);
a quantile map of the eight coordinates to [0, π]. Decision threshold: the paper's rule (grid
0.01 to 0.99, first maximum of validation macro-F1, score > threshold). Each model is scored on the
test set once per size and seed.

## Models

On the eight reduced coordinates:
- `c8d`: Classical-8D of the paper, logistic regression (C = 1) on the min-max coordinates.
- `lr_quantile`: the same on the quantile angles, the input of the circuits.
- `fisher1d`: logistic regression on the first coordinate alone.
- `head_gd300`: the prototype's linear head (coordinates divided by π, 300 full-batch gradient
  steps, step 0.1, no penalty); `gd300_unscaled` (same, coordinates not divided by π);
  `head_converged` (same model, no penalty, solved to convergence); `lr_c1_scaled` (C = 1 on the
  divided coordinates). With `c8d` these separate scaling, optimiser and penalty.
- `mlp4`: one hidden layer of four tanh units (41 parameters) on the quantile angles, Adam,
  early stopping; the classical model of similar size.
- `hgb_8d`: gradient-boosted trees on the eight coordinates; `hgb_all`: on all numeric inputs
  (reference only).
- `qcnn_spsa_m8`: QCNN-style circuit (42 parameters) trained as in the paper (Adam-SPSA, 300
  steps, batch 5, cross-entropy of qubit 7), then logistic regression on the eight final marginals;
  `qcnn_spsa_q7`: the same circuit read from qubit 7 alone.
- `qcnn_exact_m8`: the same circuit and a logistic head on the eight marginals trained together
  with exact gradients (Adam, batch 128, steps 0.02 for the circuit and 0.05 for the head, at most
  4,000 steps, validation cross-entropy checked every max(50, min(steps per epoch, 200)) steps,
  stop after 10 checks without an improvement of 1e-4, best parameters kept), then the head refitted
  by logistic regression on the training marginals as in the paper; `qcnn_exact_joint`: the
  jointly trained head without the refit.
- `qcnn_start_m8`: circuit at its start values (uniform in ±0.2), not trained, logistic head on
  the marginals; `qcnn_random_m8`: circuit parameters uniform in ±π, not trained.
- `reup1_exact_m8`, `reup2_exact_m8`, `reup4_exact_m8`: re-uploading circuits with 1, 2 and 4
  layers, trained like `qcnn_exact_m8`; `reup4_spsa_q0`: the paper's VQC (four layers, SPSA
  budget of the paper, readout qubit 0, min-max coordinates).
Seeds 0, 1, 2 for every model with random start values.

The circuits are simulated exactly (statevector). The NumPy simulator agrees with the Qiskit circuits
of `qarch.py` to 1e-15 in the marginals, its SPSA trainer follows the Qiskit trainer step for step
(same parameters to 1e-15 after 60 steps), and its gradients agree with central finite differences
to 1e-9.

## Analysis

Primary quantity (one, fixed here): test macro-F1 of `qcnn_exact_m8` minus `c8d`, mean over the
three seeds, for each benchmark, training size and realisation. Its interval is a paired bootstrap
over test groups (2,000 resamples, the same resample for both models and all seeds), conditional on
the fitted models. The ten realisations are shown one by one with the number of positive and
negative differences; they are not pooled as independent samples.

Secondary, labelled as such: `qcnn_exact_m8` minus `lr_quantile` (same inputs), minus `mlp4`
and minus `hgb_8d`; `qcnn_exact_m8` minus `qcnn_spsa_m8` and minus `qcnn_start_m8` (does
training the circuit matter); the re-uploading depths; the head ablation; the change of each model's
macro-F1 from 1,311 to 74,000 training events; the spread across seeds against the spread across
realisations. McNemar discordance counts are given for seed 0 and concern per-event correctness, not
macro-F1. Two sensitivity checks: one test row per group, and test rows whose eight quantile angles
also occur in training or validation removed.

No claim about quantum hardware, about entanglement, or about sizes beyond 74,000 follows from this
study.

## Gradient statistics (gradvar.py)

For re-uploading circuits with 4, 6, 8, 10 and 12 qubits and 1, 2, 4, 6 and 8 layers, and the QCNN-style
circuit with 4, 8 and 16 qubits: 200 random draws of the circuit parameters from the paper's start
distribution (uniform in ±0.2) and from uniform in ±π; exact gradient of the single-qubit
cross-entropy and of the mean readout probability on one fixed batch of 32 encoded training events of
the primary corpus. Reported: how many parameters can change the output at all (non-zero derivative),
and the variance of the derivatives of those parameters. These numbers describe the widths and depths
listed and nothing beyond them.
