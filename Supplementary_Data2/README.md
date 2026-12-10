# Supplementary Evidence Bundle

This bundle accompanies the manuscript **“Auditing Quantum Contributions in a Hybrid Intrusion Detection System: A Duplicate-Safe Evaluation Across Three Benchmarks.”** It contains the scripts, immutable split files, predictions, model states, statistical outputs, circuit specifications, and checksums needed to inspect and reproduce the quantitative claims reported in the article.

## 1. Scope and provenance

The raw CICIDS2017, NSL-KDD, and UNSW-NB15 source files are not redistributed. Their source locations, exact filenames, selection rules, and available checksums are documented in `source_data_manifest.md`. The bundle includes the derived locked CICIDS2017 dataset, its split manifest, primary per-seed predictions and model states, and the stored analysis outputs. For NSL-KDD and UNSW-NB15, it includes replication scripts and results; their raw source files must be obtained separately using the access instructions below.

`vendored_repo/` is an anonymized snapshot of the exact reference-implementation modules imported by the primary scripts. Set `HYBRID_IDS_REPO` to this directory to avoid dependence on an external checkout.

## 2. Environment

The reported environment is Python 3.12.2 on CPU. Create an isolated environment with:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
export HYBRID_IDS_REPO="$(pwd)/vendored_repo"
```

The pinned packages include the tabular-baseline dependencies (`xgboost`, `lightgbm`, and `catboost`) used by `16_final_additions.py`.

## 3. Primary locked-test workflow

Run from the root of this bundle:

```bash
python 01_build_locked_split.py      # locked split and zero-overlap assertion
python 02_train_models.py            # all primary agents, five seeds
python 03_evaluate.py                # metrics, fusion, ablations
python 04_latency_benchmark.py       # repeated-session single-event latency
python 05_ssh_case_study.py          # numerical fusion false-positive analysis
python 06_make_figures.py            # principal manuscript figures
python 07_paired_analysis.py         # paired tests and per-seed transparency
```

Outputs are written below `results/`, including `split_manifest.csv`, `split_summary.json`, `locked_dataset.csv`, model checkpoints, per-seed predictions, metrics, fusion ablations, latency samples, and paired-test outputs.

## 4. Additional analyses reported in the manuscript

Before running the replication or other analyses that use the additional benchmarks,
create `replication_data/` in the bundle root and place the following files there:

- `KDDTrain+.txt`: use the checksum-verified NSL-KDD mirror in `source_data_manifest.md`.
- `UNSW_NB15_training-set.csv`: obtain the training-set CSV through the UNSW dataset page.

The required SHA-256 values, sampling rules, and provenance are recorded in
`source_data_manifest.md`. Obtain these external files before executing
`11_replication.py` and the downstream analyses that load them. Run the workflow in
a separate working copy to preserve the supplied results and integrity manifest.

```bash
python 08_train_curves.py                # CNN/RNN train-validation curves
python 09_phaseVI_analysis.py            # calibration, CIs, McNemar analyses
python 10_circuit_spec.py                 # gate counts, logical/transpiled depth
python 11_replication.py                  # NSL-KDD and UNSW-NB15 replication
python 12_quantum_improvements.py         # readout/encoding/architecture study
python 13_quantum_improved_figure.py      # improvement-study figure
python 14_option4_optimization.py         # enhanced optimization protocol
python 15_circuit_figures.py              # circuit diagram exports
python 16_final_additions.py              # tabular, multiclass, shot-noise analyses
python 17_devconfig_locked_check.py       # development-record winner config under the locked protocol
```

Associated outputs are stored in:

- `results_phaseVI/`
- `results_replication/`
- `results_quantum_improved/`
- `results_final_additions/`
- `results_devconfig_check/`
- `figures/`

## 5. Key files and what they verify

| File or directory | Purpose |
|---|---|
| `01_build_locked_split.py`, `results/split_manifest.csv`, `results/split_summary.json` | Group-aware, feature-space-consistent split; 43 duplicate groups and 49 row reassignments; zero cross-partition fingerprint overlap. |
| `02_train_models.py`, `vqc_model.py`, `results/model_states/` | Frozen model definitions and trained states for the reported seeds. |
| `results/predictions/` | Train/validation/test predicted probabilities used by all primary metrics. |
| `03_evaluate.py`, `results/metrics_*.json` | Primary locked-test metrics and fusion results. |
| `cosine_scoring.py` | Single shared implementation of the cosine/k-NN anomaly score. |
| `04_latency_benchmark.py`, `results/latency_benchmark.json`, `results/raw_latency_*.npy` | Repeated-session latency values and raw timing samples. |
| `05_ssh_case_study.py`, `results/ssh_case_study.json` | Numerical analysis of the dashboard fusion-consistency example. |
| `07_paired_analysis.py`, `results/paired_analysis.json` | Paired tests, tie handling, and per-seed transparency. |
| `08_train_curves.py`, `results_phaseVI/train_curves.json` | CNN/RNN training dynamics. |
| `09_phaseVI_analysis.py`, `results_phaseVI/phaseVI_stats.json` | Calibration, confidence intervals, and McNemar tests. |
| `10_circuit_spec.py`, `results_phaseVI/circuit_spec.json` | Circuit resource specification. |
| `11_replication.py`, `results_replication/` | Frozen-protocol replication on NSL-KDD and UNSW-NB15. |
| `12_quantum_improvements.py`, `14_option4_optimization.py`, `results_quantum_improved/` | Readout, encoding, architecture, and optimization improvements. |
| `16_final_additions.py`, `results_final_additions/` | Strong tabular baselines, multiclass delimitation, and shot-noise robustness. |
| `17_devconfig_locked_check.py`, `results_devconfig_check/` | The development record's best auto-tuned quantum hyperparameter setting (4 qubits, 3 hidden layers) transferred to the locked protocol, with a matched Classical-4D baseline. |
| `source_data_manifest.md` | Raw-source provenance and transformation notes. |
| `SHA256SUMS.txt` | Integrity manifest for every file in the final evidence bundle. |

## 6. Verification

After extraction, verify integrity from the bundle root:

```bash
sha256sum -c SHA256SUMS.txt
```

All entries should report `OK`. The manifest is regenerated only after the bundle is frozen.

## 7. Known limitations

- The stochastic models use exactly the five reported seeds (0–4); no additional seeds were run and discarded.
- Classical-8D and cosine/k-NN are deterministic and are therefore evaluated once.
- All quantum circuits are evaluated with exact statevector simulation. The shot-noise analysis samples finite measurement counts, but no physical-QPU or hardware-noise experiment is included.
- The three benchmark corpora are scale-matched subsets rather than full temporal or cross-environment deployments.

## 8. Availability revision (14 October 2026)

This revision updates the manuscript title and documents source-data access for all
three benchmarks, including a checksum-verified NSL-KDD mirror because the original
UNB page no longer serves the dataset. The original `config/settings.py` was restored
from the checksummed copy of the first submission: only the introductory module
docstring differed, and executable settings are unchanged. The SHA-256 manifest was
regenerated after the documentation changes. Reported outputs, numerical results,
model states, and analysis implementations are unchanged.

The complete journal supplement is the supplied `Supplementary_Data2` package.
The supporting analysis data, scripts, and replication outputs are also hosted at:
https://github.com/TolunayNehir/Hybrid-Intrusion-Detection-System/tree/main/Supplementary_Data2/Supplementary_Data2_Evidence_Bundle

## 9. Analyses added in the revision (December 2026)

The numbered scripts above and their outputs are unchanged. The revision adds the items
below. Table and figure numbers refer to the revised manuscript; "S" numbers to
Supplementary Data 1.

| Manuscript item | Script | Output |
| --- | --- | --- |
| Table 3 (linear-head ablation), Table 6 (re-run of the circuit screen), Table 11 (two kinds of interval), Table S4 (out-of-fold stacker) | `18_primary_checks.py` (parts A, B, C, D) | `results_primary_checks/` |
| Paired differences on the primary subset quoted in the text | `paired_small_corpus/replay_qcnn.py`, `paired_small_corpus/paired_comparison.py` | `paired_small_corpus/paired_results.json` |
| Tables 9 and 10, Figures 3 and 4, Tables S8 to S15 (size study) | `size_study/run_size.py` (main run), `run_nn.py` (CNN and RNN), `run_check.py` (two sensitivity checks), `analyze_size.py`, `analyze_check.py`, `make_figures.py` | `size_study/results/`, `size_study/analysis/`, `size_study/figures/` |
| Figure 2, Tables S17 and S18 (gradients) | `size_study/gradvar.py`, `size_study/gradvar_m8.py` | `size_study/results/gradient_statistics*.json` |
| Table S16 (fixed-budget series) | `fixed_budget_series/` (its own protocol, scripts and outputs) | `fixed_budget_series/` |
| Table 8 (angle counts) and Table S19 (paired readout comparison) | `readout_audit/paired_readout_training.py`, `readout_audit/joint_readout_audit.py`, `readout_audit/check_gradient_support.py` | JSON and text files in `readout_audit/` |

### Size study

`size_study/PROTOCOL.md` is a publication copy of the protocol fixed on 10 December 2026 before the
production runs (a passage about internal coordination was removed; the design text is unchanged);
`size_study/CODE_SHA256SUMS.txt` lists the checksums of the code recorded at that time, and every
`metrics*.json` file repeats the checksums of the code that produced it. The runs used
MareNostrum 5 (Python 3.11.7, NumPy 1.26.4, scikit-learn 1.2.2; PyTorch 2.12.0 for `run_nn.py`).
The circuits are simulated with `size_study/qsim.py` (NumPy, adjoint gradients), which agrees
with the Qiskit circuits of `qarch.py` to 1e-15 and reproduces the stored validation scores of
the circuit screen when trained with the same Adam-SPSA procedure (`18_primary_checks.py B`).

Inputs. The raw source files are not shipped. Place the five files listed in
`source_data_manifest.md` (size-study section) in one directory and pass it as `<raw_dir>`:

```bash
cd size_study
python qsim.py                                   # gradient self-test
python run_size.py  nslkdd 0 <raw_dir> ../results/locked_dataset.csv <out_dir> --ncpu 8
python run_nn.py    nslkdd 0 <raw_dir> ../results/locked_dataset.csv <out_dir> --ncpu 8
python run_check.py nslkdd 0 <raw_dir> ../results/locked_dataset.csv <out_dir> --ncpu 8
python analyze_size.py <out_dir> <analysis_dir> && python analyze_check.py <out_dir> <analysis_dir>
```

The three run commands above process one split (NSL-KDD, realisation 0). Benchmarks are `cicids`,
`nslkdd`, `unsw`; realisations are 0 to 9, and the two analysis commands need all thirty
combinations in `<out_dir>`. The job scripts show how the thirty combinations were run.

`18_primary_checks.py` runs parts A, B and C by default; part D (the intervals of Table 11) must be
named: `python 18_primary_checks.py . <output_dir> A B C D`.

Shipped results. `size_study/results/<benchmark>/realNN/` holds the metrics files of the three
runs and `decisions.npz`: test labels, group ids, the row indices of the split (positions in the
pool as built by `pools.py`), and one bit per test event for every model, size and seed.
`python recompute_from_decisions.py` rebuilds the tables of mean macro-F1 and the primary
differences from these decisions and compares them with the summary files. The per-event score
arrays (about 0.5 GB) are in the public repository under `size_study_scores/`. To rerun
`analyze_size.py` and `analyze_check.py`, make a working copy of this bundle and copy the
contents of `size_study_scores/` over `size_study/results/`, keeping every
`<benchmark>/realNN/` path, so that the score files sit next to the metrics files shipped here.

One exception. The main run kept single-precision scores and the metrics of each fit. One score
of a secondary model lies exactly on its threshold (NSL-KDD, realisation 9, 37,000 training
events, `head_gd300`, seed 1, zero-based test index 6272). Its packed decision was reconstructed:
classifying the event as attack reproduces the recorded macro-F1 and the recorded accuracy of
that fit. With it the packed decisions reproduce 434 of 435 table means to 1e-12; the mean of
this one cell differs by 2.5e-6 from the summary computed from the rounded scores.
`recompute_from_decisions.py` stops with an error on any other difference or missing cell.

