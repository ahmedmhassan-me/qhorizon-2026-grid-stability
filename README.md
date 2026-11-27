# Q//Horizon 2026 — Quantum ML for Grid Stability

## Deliverables

| Deliverables | Repository link |
|---|---|
| Full technical research report | [report/REPORT.md](report/REPORT.md) |
| Exported report PDF | **Placeholder:** `report/REPORT.pdf` (copy/export when available) |
| Seven-slide outline, timed script, and judge Q&A | [slides/PITCH_AND_QA.md](slides/PITCH_AND_QA.md) |
| Exported PowerPoint deck | **Placeholder:** `slides/PITCH_AND_QA.pptx` (copy/export when available) |
| Executed reproduction notebook | [notebooks/reproduce_all.ipynb](notebooks/reproduce_all.ipynb) |
| AI assistance and verification log | [AI_USAGE_LOG.md](AI_USAGE_LOG.md) |
| Automated verification suite | [tests/test_verification.py](tests/test_verification.py) |
| Core and ablation metrics | [results/metrics/](results/metrics/) |
| Publication figures and circuit schematics | [figures/](figures/) |

This project compares classical machine-learning models with PennyLane
variational quantum classifiers on the UCI Electrical Grid Stability Simulated
Data, [dataset 471](https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data),
DOI [10.24432/C5PG66](https://doi.org/10.24432/C5PG66).

## Team

Ahmed Hassan, Ziad Adel, Ahmed Seif, and Omar Karim.

## Quantum Model Design Rationale

All circuits use at most ten qubits and train on PennyLane `default.qubit`.
Each uses `StronglyEntanglingLayers` and a trainable affine readout
\(\alpha\langle Z_0\rangle+\beta\) so the bounded quantum expectation is
optimized as a logit.

| VQC | Design |
|---|---|
| `quantum_angle_8q` | Eight qubits, one train-only MI Top-8 feature per wire, encoded by RY rotations. This preserves eight selected scalar inputs without exceeding the qubit budget. |
| `quantum_dense_angle` | Six qubits encode all eleven inputs with six RY rotations and five RZ rotations. |
| `quantum_amplitude` | Four qubits encode the eleven standardized inputs as a normalized state, padded to 16 amplitudes. The Mottonen preparation is included in reported resources. |
| `quantum_reuploading` | Four qubits encode all eleven inputs in every block using RY/RZ/RX groups and trainable per-feature, per-block input scales. |

For transparent resource accounting, circuits are decomposed to RX, RY, RZ,
and CNOT gates. The depth and exact CNOT counts therefore include gate
decomposition and state-preparation overhead.

## Fair Comparison & Top-8 Feature Subset Control

The frozen stratified split is 1,200 train / 300 validation / 500 test. The
target-leaking `stab` field and redundant `p1 = -(p2 + p3 + p4)` are removed.
Scaling and MI ranking are fit on training data only. The selected Top-8
features, in circuit order, are **g3, tau2, tau4, g2, tau1, tau3, g4, p4**.
The eight-qubit model uses these eight inputs because each wire encodes one
feature; all other model/depth selection uses validation Macro F1, never the
test set.

The Top-8 ablation directly measures the feature-count difference:

| Model/control | Inputs | Test Macro F1, mean +/- std |
|---|---:|---:|
| Eleven-feature RBF-SVM | 11 | 0.9155 +/- 0.0013 |
| `rbf_svm_top8` | 8 | 0.8718 +/- 0.0040 |
| Eleven-feature 40-parameter MLP | 11 | 0.7940 +/- 0.0193 |
| `param_matched_mlp_top8` (41 parameters) | 8 | 0.8017 +/- 0.0055 |
| `mlp_capacity_79p` | 11 | 0.8275 +/- 0.0217 |
| `quantum_angle_8q` (L=3, 74 parameters) | 8 | 0.7786 +/- 0.0252 |

The Top-8 SVM still exceeds the eight-qubit angle VQC, while the Top-8 MLP
also modestly exceeds it. The 79-parameter, eleven-feature MLP is a separate
capacity control and also exceeds that VQC. These are architecture-specific
comparisons, but they show that an eight-feature input alone did not create an
apparent quantum advantage. Full values are in
[ablation_top8_control.csv](results/metrics/ablation_top8_control.csv).

## Why Classical Outperforms VQCs Here

The RBF-SVM's flexible nonlinear kernel performs well on this smooth
eleven-dimensional tabular problem without learning a variational circuit.
It reaches Macro F1 0.9155 and ROC-AUC 0.9758. The 79-parameter Tanh MLP
reaches Macro F1 0.8275. VQCs optimize a more structured function family
through circuit parameters and a bounded Pauli expectation, and their
performance is sensitive to encoding and optimization. This is a result for
this dataset and model suite, not a general statement about quantum learning.

In this benchmark the selected eight-qubit angle model (F1 0.7786) outperforms
the dense-angle and amplitude models (F1 0.6625 and 0.6494). Direct angle
mapping avoids amplitude embedding's L2-normalized 16-dimensional state
representation and its state-preparation gate burden. However, the
four-qubit re-uploading model, which repeatedly presents all eleven inputs,
is the strongest VQC (F1 0.8188). Thus the results support architecture- and
encoding-specific conclusions, not a blanket claim that one encoding always
wins.

### NISQ noise finding

The selected angle circuit has 24 CNOTs and the selected amplitude circuit
has 44. On the same deterministic, stratified 150-test-example subset, CNOT
depolarizing noise on both participating wires changes their Macro F1:

| Circuit | CNOTs | p=0 | p=0.005 | p=0.01 | p=0.02 | p=0.05 |
|---|---:|---:|---:|---:|---:|---:|
| `quantum_angle_8q` | 24 | 0.7493 | 0.7380 | 0.7316 | 0.6454 | 0.2647 |
| `quantum_amplitude` | 44 | 0.6606 | 0.6199 | 0.6171 | 0.4498 | 0.2647 |

The experiment replays elementary gates on `default.mixed` and asserts that
p=0 predictions match the saved ideal `default.qubit` predictions within
1e-4. These results demonstrate sensitivity to the specified idealized
depolarizing model and the extra CNOT burden of amplitude state preparation;
they are not hardware-specific noise forecasts. See
[ablation_nisq_noise.csv](results/metrics/ablation_nisq_noise.csv) and
[Figure 5](figures/fig5_nisq_noise_and_ablations.png).

## Aggregated Benchmark Results

Quantum depths are selected by mean validation Macro F1 across seeds 42, 100,
and 2026. Entries below are test mean +/- standard deviation across those
seeds.

| Model | Selected depth | Test accuracy | Test Macro F1 | Test ROC-AUC | Mean train time (s) |
|---|---:|---:|---:|---:|---:|
| logistic_regression | 0 | 0.7800 +/- 0.0000 | 0.7708 +/- 0.0000 | 0.8845 +/- 0.0000 | 0.01 |
| rbf_svm | 0 | 0.9213 +/- 0.0012 | 0.9155 +/- 0.0013 | 0.9758 +/- 0.0000 | 0.17 |
| random_forest | 0 | 0.9173 +/- 0.0092 | 0.9110 +/- 0.0097 | 0.9755 +/- 0.0011 | 0.70 |
| param_matched_mlp | 0 | 0.8033 +/- 0.0180 | 0.7940 +/- 0.0193 | 0.8908 +/- 0.0241 | 1.93 |
| quantum_angle_8q | 3 | 0.7867 +/- 0.0291 | 0.7786 +/- 0.0252 | 0.8869 +/- 0.0189 | 81.67 |
| quantum_dense_angle | 3 | 0.6720 +/- 0.0072 | 0.6625 +/- 0.0042 | 0.7524 +/- 0.0067 | 56.58 |
| quantum_amplitude | 4 | 0.6667 +/- 0.0081 | 0.6494 +/- 0.0068 | 0.7209 +/- 0.0161 | 50.50 |
| quantum_reuploading | 2 | 0.8260 +/- 0.0160 | 0.8188 +/- 0.0145 | 0.9197 +/- 0.0032 | 53.60 |

The 42-row core result table is
[master_results.csv](results/metrics/master_results.csv); the generated
Markdown version is [summary_table.md](results/summary_table.md).

## Setup and Reproduction

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

From the repository root, run the benchmark in order. The existing frozen
`data/processed/data_splits.npz` is preserved by `data_prep.py`.

```powershell
python src/data_prep.py
python src/classical_baselines.py
python src/quantum_angle_8q.py
python src/quantum_dense_angle.py
python src/quantum_amplitude.py
python src/quantum_reuploading.py
python src/evaluate.py
python src/ablations.py
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/reproduce_all.ipynb
python tests/test_verification.py
```

## Running Verification Tests

Run from the repository root:

```bash
python tests/test_verification.py
```

The verification suite requires only Python standard-library modules and
NumPy; it does not import pandas or scikit-learn. It checks the frozen split,
all 42 exact prediction files and their metrics, all 30 quantum checkpoints,
ablation CSVs, notebook outputs, required report/slide files, and source
hygiene.

## Citations and AI use

- UCI Machine Learning Repository, *Electrical Grid Stability Simulated Data*,
  dataset 471, DOI [10.24432/C5PG66](https://doi.org/10.24432/C5PG66).
- PennyLane documentation for
  [`StronglyEntanglingLayers`](https://docs.pennylane.ai/en/stable/code/api/pennylane.StronglyEntanglingLayers.html),
  [`AmplitudeEmbedding`](https://docs.pennylane.ai/en/stable/code/api/pennylane.AmplitudeEmbedding.html),
  [`default.mixed`](https://docs.pennylane.ai/en/stable/code/api/pennylane.devices.default_mixed.html),
  and [`DepolarizingChannel`](https://docs.pennylane.ai/en/stable/code/api/pennylane.DepolarizingChannel.html).
- AI tool usage and output verification are documented in
  [AI_USAGE_LOG.md](AI_USAGE_LOG.md).
