# Q//Horizon 2026 — Quantum ML for Grid Stability

## Deliverables

| Deliverable | Link |
|---|---|
| Four-page technical report PDF | [report/qhorizon_2026_grid_stability_report.pdf](report/qhorizon_2026_grid_stability_report.pdf) |
| Full technical report | [report/REPORT.md](report/REPORT.md) |
| Seven-slide presentation deck | [slides/qhorizon_2026_grid_stability_deck.pptx](slides/qhorizon_2026_grid_stability_deck.pptx) |
| Slide outline, five-minute script, and 10 Q&A | [slides/PITCH_AND_QA.md](slides/PITCH_AND_QA.md) |
| Reproduction notebook | [notebooks/reproduce_all.ipynb](notebooks/reproduce_all.ipynb) |
| AI tool usage and verification | [AI_USAGE_LOG.md](AI_USAGE_LOG.md) |
| NumPy-only verification suite | [tests/test_verification.py](tests/test_verification.py) |

This work benchmarks classical models and quantum learning on the UCI
Electrical Grid Stability Simulated Data, dataset 471,
DOI [10.24432/C5PG66](https://doi.org/10.24432/C5PG66). The frozen split is
untouched. `stab` and the dependent `p1 = -(p2 + p3 + p4)` are excluded.
Scaling and MI ranking are training-only. Selection is validation Macro F1.

## Core benchmark (test mean +/- standard deviation)

| Model | Test Accuracy | Test Macro F1 | Test ROC-AUC | Runtime (s) |
|---|---:|---:|---:|---:|
| logistic_regression | 0.7800 +/- 0.0000 | 0.7708 +/- 0.0000 | 0.8845 +/- 0.0000 | 0.01 |
| rbf_svm | 0.9213 +/- 0.0012 | 0.9155 +/- 0.0013 | 0.9758 +/- 0.0000 | 0.17 |
| random_forest | 0.9173 +/- 0.0092 | 0.9110 +/- 0.0097 | 0.9755 +/- 0.0011 | 0.70 |
| param_matched_mlp | 0.8033 +/- 0.0180 | 0.7940 +/- 0.0193 | 0.8908 +/- 0.0241 | 1.93 |
| quantum_angle_8q (L=3) | 0.7867 +/- 0.0291 | 0.7786 +/- 0.0252 | 0.8869 +/- 0.0189 | 81.67 |
| quantum_dense_angle (L=3) | 0.6720 +/- 0.0072 | 0.6625 +/- 0.0042 | 0.7524 +/- 0.0067 | 56.58 |
| quantum_amplitude (L=4) | 0.6667 +/- 0.0081 | 0.6494 +/- 0.0068 | 0.7209 +/- 0.0161 | 50.50 |
| quantum_reuploading (L=2) | 0.8260 +/- 0.0160 | 0.8188 +/- 0.0145 | 0.9197 +/- 0.0032 | 53.60 |


## Ablation summaries

### Top-8 feature and capacity controls

| Model | Inputs | Support vectors / trainable parameters | Test Macro F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|
| Top-8 RBF-SVM | 8 | 532 | 0.8718 +/- 0.0040 | 0.9507 +/- 0.0000 |
| Top-8 MLP | 8 | 41 | 0.8017 +/- 0.0055 | 0.8955 +/- 0.0045 |
| 79-parameter MLP | 11 | 79 | 0.8275 +/- 0.0217 | 0.9261 +/- 0.0139 |

### Eight-qubit quantum fidelity kernel

| Model | Qubits | Selected C | Feature-map depth | Feature-map CNOTs | Overlap depth / CNOTs | Test Macro F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8q fidelity kernel | 8 | 1 | 34 | 16 | 68 / 32 | 0.7559 +/- 0.0030 | 0.8273 +/- 0.0000 |

### Eight-observable readout

| Model | Qubits | Parameters | Depth | CNOTs | Test Macro F1 | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Eight-Z readout | 8 | 81 | 25 | 24 | 0.7996 +/- 0.0294 | 0.9063 +/- 0.0258 |

### Low-data learning curve (test Macro F1)

| Training size | Top-8 RBF-SVM | Top-8 MLP | Fidelity kernel | Angle VQC |
|---:|---:|---:|---:|---:|
| 100 | 0.8080 +/- 0.0090 | 0.7621 +/- 0.0084 | 0.4231 +/- 0.0438 | 0.6284 +/- 0.0194 |
| 300 | 0.8315 +/- 0.0000 | 0.7708 +/- 0.0038 | 0.6907 +/- 0.0039 | 0.7069 +/- 0.0261 |
| 600 | 0.8644 +/- 0.0023 | 0.7796 +/- 0.0055 | 0.7256 +/- 0.0017 | 0.7577 +/- 0.0222 |
| 1200 | 0.8718 +/- 0.0040 | 0.8017 +/- 0.0055 | 0.7559 +/- 0.0030 | 0.7786 +/- 0.0252 |

### NISQ depolarizing noise

| Circuit | CNOTs | Evaluation n | F1 p=0 | F1 p=0.005 | F1 p=0.01 | F1 p=0.02 | F1 p=0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|
| quantum_reuploading | 8 | 150 | 0.7673 | 0.7673 | 0.7639 | 0.7756 | 0.6730 |
| quantum_angle_8q | 24 | 150 | 0.7493 | 0.7380 | 0.7316 | 0.6454 | 0.2647 |
| quantum_amplitude | 44 | 150 | 0.6606 | 0.6199 | 0.6171 | 0.4498 | 0.2647 |

Exact noise evaluation count from the CSV: **150 samples per circuit and rate**.

### Paired significance and generalization gaps

| Comparison (A - B) | Delta F1 | 95% bootstrap CI | Bootstrap p | McNemar p (exact) |
|---|---:|---:|---:|---:|
| rbf_svm vs. quantum_angle_8q_L3 | +0.1196 | [+0.0824, +0.1580] | 0.0005 | <0.0001 |
| param_matched_mlp vs. quantum_angle_8q_L3 | +0.0067 | [-0.0303, +0.0458] | 0.7241 | 0.7596 |
| rbf_svm_top8 vs. quantum_angle_8q_L3 | +0.0730 | [+0.0431, +0.1046] | 0.0005 | <0.0001 |
| rbf_svm_top8 vs. quantum_kernel_8q | +0.1153 | [+0.0745, +0.1577] | 0.0005 | <0.0001 |
| quantum_angle_8q_L3 vs. quantum_kernel_8q | +0.0423 | [-0.0041, +0.0901] | 0.0775 | 0.3112 |
| quantum_angle_8q_L3 vs. quantum_angle_8q_multi_z_L3 | -0.0488 | [-0.0803, -0.0190] | 0.0020 | 0.0018 |
| quantum_angle_8q_L3 vs. quantum_dense_angle_L3 | +0.1010 | [+0.0592, +0.1441] | 0.0005 | <0.0001 |
| quantum_angle_8q_L3 vs. quantum_amplitude_best_depth | +0.1316 | [+0.0812, +0.1877] | 0.0005 | <0.0001 |
| quantum_angle_8q_L3 vs. quantum_reuploading_best_depth | -0.0459 | [-0.0790, -0.0105] | 0.0085 | 0.0128 |
| rbf_svm vs. quantum_reuploading_best_depth | +0.0736 | [+0.0410, +0.1093] | 0.0005 | <0.0001 |
| param_matched_mlp vs. quantum_reuploading_best_depth | -0.0393 | [-0.0738, -0.0061] | 0.0235 | 0.0474 |

## Quantum Model Design Rationale

- **8-qubit angle VQC:** one train-only MI-ranked feature per wire keeps
  eight distinct inputs while staying below the ten-qubit project ceiling.
- **6-qubit dense-angle VQC:** maps all eleven scaled features across RY and
  RZ rotations, trading a denser encoding for fewer wires.
- **4-qubit amplitude VQC:** pads the eleven standardized values to a
  16-amplitude state. This compact representation tests normalized amplitude
  embedding and its state-preparation cost.
- **4-qubit data re-uploading VQC:** repeatedly presents all eleven inputs
  with learned scales, testing repeated access to information without
  exceeding four wires.

All variational circuits use `StronglyEntanglingLayers`. A trainable affine
readout, `alpha * <Z_0> + beta`, learns scale and offset instead of feeding a
bounded Pauli-Z expectation directly to the binary classifier. Resources are
decomposed to RX, RY, RZ, and CNOT. The fidelity kernel uses two RY /
directed-CNOT-ring / pairwise-RZ blocks.

## Fair Comparison & Top-8 Feature Subset Control

The angle VQC uses **g3, tau2, tau4, g2, tau1, tau3, g4, p4**, selected by mutual
information on training data only. It receives eight features for eight
qubits rather than compressing eleven features into the circuit. The explicit
classical controls receive the same eight inputs: Top-8 RBF-SVM Macro F1 is
**0.8718 +/- 0.0040**, while the 41-parameter Top-8 MLP reaches **0.8017 +/- 0.0055**.
The 79-parameter, eleven-feature MLP capacity control is also reported in the
Top-8 table. The full-feature RBF-SVM scores **0.9155 +/- 0.0013**, compared with
**0.7786 +/- 0.0252** for the selected angle VQC. These controls show whether reducing
the feature count itself is advantaging either model family rather than
attributing the difference to quantum encoding.

## Why Classical Outperforms VQCs Here (Key Insights & NISQ Noise Findings)

The full-feature RBF-SVM achieves **0.9155 +/- 0.0013** on this smooth, low-dimensional
tabular task. Its nonlinear kernel can use all eleven scaled inputs directly,
while compact variational circuits have restricted representations and a
non-convex optimization problem. The Top-8 RBF-SVM (**0.8718 +/- 0.0040**) and
matched MLP (**0.8017 +/- 0.0055**) confirm the result is not explained only by the
eight-feature input choice. The eight-qubit angle VQC (**0.7786 +/- 0.0252**) retains
one selected scalar per wire and outperforms the selected amplitude VQC
(**0.6494 +/- 0.0068**), while the re-uploading VQC is stronger (**0.8188 +/- 0.0145**).
This architecture-dependent ranking is not a universal encoding theorem.
Amplitude L2 normalization compresses feature scale and Mottonen state
preparation adds decomposed CNOTs. This is an empirical result for these
encodings, not a general theorem.

The NISQ ablation evaluates **150** stratified test cases per
circuit and rate across re-uploading (8 CNOTs), angle
(24 CNOTs), and amplitude (44 CNOTs).
At p=0.05, re-uploading Macro F1 changes from
0.7673 to 0.6730,
angle Macro F1 changes from
0.7493 to 0.2647,
and amplitude Macro F1 changes from 0.6606
to 0.2647. The controlled depolarizing
ablation demonstrates degradation under this simulated channel and highlights
the state-preparation CNOT burden. It is not a hardware forecast.

## Running Verification Tests

Run `python tests/test_verification.py`. The suite uses only Python standard
library modules and NumPy. It checks the frozen data guardrails, all core and
ablation prediction arrays, result tables, deliverable files, and source
code hygiene without importing pandas or scikit-learn.

## Reproduce and verify

Install the pinned packages from `requirements.txt`, then run:

```powershell
python src/winning_ablations.py
python src/build_deliverables.py
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/reproduce_all.ipynb
python tests/test_verification.py
```

Core runs are already saved. These commands do not retrain the 42 core
configurations or regenerate `data/processed/data_splits.npz`. The verifier
uses only Python standard library modules plus NumPy. See
[report/REPORT.md](report/REPORT.md) for methods, citations, figures, limits,
and four-member credits.
