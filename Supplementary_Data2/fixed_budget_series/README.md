# Repeated-split training-size comparison

This directory reproduces the additional offline NSL-KDD and UNSW-NB15 comparisons using the submitted QCNN and feature reducer in Supplementary Data 2. See protocol.md for the design. Files in results_complete and results_unsw store held-out predictions and split identifiers, model weights, model metrics and per-source manifests. The tables in metrics.csv and paired_tests.csv give individual split results; means_by_size.csv gives arithmetic means across the three splits. The benchmark files may be obtained as described below. No raw source data are bundled here.

## Input data

* NSL-KDD KDDTrain+.txt. The public mirror linked in the paper's data manifest supplies the exact input. https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt . SHA-256 1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95. Original data information: https://www.unb.ca/cic/datasets/nsl.html .
* UNSW_NB15_training-set.csv, the 175,341-record variant, SHA-256 bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa. The LF copy at https://raw.githubusercontent.com/Sambhram-Gaonkar/IDNResearch/main/data/UNSW_NB15_training-set.csv has SHA-256 0ebd9eb06d53ae223fbe7948737985e851e00e9c20140508d653de4b1655fdd6. Replacing LF with CRLF while retaining the UTF-8 BOM and final newline reproduces the original byte checksum. The checked retrieval script handles this conversion. Original data information: https://research.unsw.edu.au/projects/unsw-nb15-dataset .

## Reproduction

Use the versions in the manifest files. Run the following in this directory when installed one level below the top of Supplementary Data 2. The source directory must contain qarch.py, 11_replication.py, and vendored_repo/agents/quantum_ai/quantum_module.py. Optionally pass --bundle /path/to/Supplementary_Data2 instead of relying on the parent directory.

    python3 fetch_inputs.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 experiment.py --dataset nsl --source inputs/KDDTrain+.txt --out results_complete
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 experiment.py --dataset unsw --source inputs/UNSW_NB15_training-set.csv --out results_unsw
    python3 report.py

The source rows in the NPZ files are zero-based indices into the corresponding CSV or TXT data table, excluding the CSV header. The nested training prefixes come from training_order. The probability arrays align with validation and test in the row-ID file. A positive classification uses strict greater-than comparison with the threshold stored in measurements.json. The source-specific manifests list every numeric input and count each exclusion.

## Exact simulation

Each QCNN block combines two active outputs from disjoint subtrees. The incoming reduced two-qubit state therefore factors as a product of their single-qubit density matrices. The code applies the original two-qubit unitary and traces to obtain each outgoing qubit's Bloch coordinates. Once a qubit is retired, unitaries on other qubits preserve its marginal. Recursion computes the eight final marginals without constructing the full state for each event. The test in experiment.py compares all eight probabilities on 36 angle/weight combinations with Qiskit Statevector on the original eight-qubit circuit. This method applies to this gate schedule and readout. It does not simulate hardware noise or generate joint measurement samples.

## Figure

Scale_curves (lowercase filename) shows the mean test macro-F1 across three group-separated split realizations. The thin vertical bars span their observed minimum and maximum. The three plotted models use identical quantile-transformed features. Complete six-model results and confusion counts appear in metrics.csv.

## Scope and interpretation

The two tree models use different predictors and settings. The 8D tree model has at most seven leaves per tree and L2 regularization 1. The full-input reference uses the scikit-learn defaults of at most 31 leaves per tree and L2 regularization 0. Differences between these models therefore combine model capacity and input representation. Both use 100 boosting iterations and disable early stopping. The angular logistic model shares the train-fitted quantile mapping with the circuit. The original-angle logistic model uses the pre-quantile representation. The initialization-only QCNN shares its initial weights with the trained QCNN and fits its own logistic readout on the full training set. The submitted SPSA routine selects weights by mini-batch training loss. With batch size five and at most 300 steps, at most 1,500 sampled positions contribute to circuit-weight updates, with sampling with replacement. All training examples may influence the input transform and readout fits. Only one optimizer seed was used per fit.

All three test sets in each benchmark precede the model runs in the split assignment. They are drawn from one training-file source per benchmark, and separate split realizations can overlap. Exact duplicate exclusion covers the original 38 or 39 numerical columns at six-decimal precision. Clipping, projection and quantile mapping can merge originally distinct inputs. Temporal or session-level independence cannot be inferred. Holding out the feature tuples used in the original 1,771-row experiment avoids direct reuse of its cases. Remaining sampling and dependence limits apply to interval and test interpretation.

The observed ordering depends on the baseline. On NSL-KDD at 100,000 training observations the trained QCNN had lower macro-F1 than the quantile-angle logistic model on all three splits. On UNSW-NB15 at 50,000 training observations the trained QCNN had higher macro-F1 on each split. At 80,000 training observations on UNSW-NB15, each of the three paired intervals includes zero. The identically encoded tree model had higher macro-F1 than the trained QCNN in every evaluated fit.

Run projection_overlap.py with the same --dataset, --source, --bundle and --out flags as the corresponding experiment to check exact matches between training, validation and test inputs at successive preprocessing steps. Its post hoc sensitivity calculation retains the original fitted threshold and reports macro-F1 on test cases with no identical quantile-angle representation in training or validation.

The optimizer_check.py companion replays the SPSA fits, checks saved weights and counts distinct training rows drawn for gradient estimates. At the largest training sizes, 209 to 702 distinct NSL-KDD records and 209 to 976 UNSW-NB15 records entered those updates. The logistic readouts and input transforms each used the full training split. Model interpretation should distinguish the examples available to the pipeline from the subset sampled for circuit optimization.

After removing all test rows that shared a quantile-angle vector with any training or validation row, the sign of the QCNN minus angle-logistic macro-F1 difference was preserved for all 24 configurations. The largest absolute changes in that difference were 0.00153 for NSL-KDD and 0.00069 for UNSW-NB15.
