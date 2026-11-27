# Quantum Models for Grid Stability

## 1. Question and Dataset

**Question:** can a variational quantum classifier learn a real-world grid stability decision, and does it justify the quantum circuit cost?

We use the UCI Electrical Grid Stability Simulated Data (UCI ID 471). The task is binary: classify stable versus unstable system configurations. The original target field `stab` and the collinear `p1` feature are excluded. The final benchmark uses 11 independent columns.

The 2,000-row frozen benchmark is stratified into 1,200 training, 300 validation, and 500 test rows. All scaling is fit on training data only. Random seeds are 42, 100, and 2026.

**Guardrails:** no missing values, no target leakage, train-only preprocessing, frozen splits, and exact test predictions recorded for independent verification.

## 2. Models and Design

We compare a logistic regression, RBF-SVM, random forest, and 31-parameter MLP with four variational circuits:

- **Dense angle (6 qubits):** RY features, RZ feed-forward terms, and StronglyEntanglingLayers.
- **Amplitude (4 qubits):** normalized eight-value state with Mottonen state preparation and repeated entangling ansatz layers.
- **Re-uploading (4 qubits):** RY/RZ feature uploads at each depth, with StronglyEntanglingLayers.
- **Angle 8-qubit (8 qubits):** one wire per of eight mutual-information features selected strictly on training data.

Validation Macro F1 selects circuit depth. Test Accuracy, Macro F1, and ROC-AUC are reported afterward. Every quantum circuit has trainable affine readout scale and bias parameters. Decomposed resource counts use only RX, RY, RZ, and CNOT gates.

Training uses Adam with learning rate 0.02, binary cross-entropy, fixed seeds, mini-batches, and validation-best checkpoint restoration. Dense angle and re-uploading search L=2–3; amplitude additionally tests L=4. These ranges balance the 10-qubit/NISQ constraint against runtime; deeper or wider search remains future work.
The eight-qubit circuit uses 20 epochs and batch size 32 to keep each of six seed/configuration runs tractable; the remaining quantum scripts use 25–30 epochs and batch size 64. These settings were held constant across depth candidates, and only validation Macro F1 selected the checkpoint/depth.

The optimizer, learning rate, batch size, and epoch limits are fixed before test evaluation. Epoch checkpoints are chosen only from validation Macro F1. Test metrics are computed for every candidate configuration for reproducible descriptive reporting, but test values do not drive hyperparameter or depth selection. Classical runtimes measure model fitting on fixed validation-selected hyperparameters; validation grid-search/tuning cost is reported separately from seed-level fit time.

Validation selection cost (one grid-search pass): logistic regression 0.12 s, RBF-SVM 11.82 s, random forest 9.56 s, MLP 0 s. Seed-level fit time is the table runtime; selection cost is not repeated across seeds.

All quantum architectures now use the same 25 training epochs and batch size 64 for a fairer optimization protocol. Candidate depth test metrics are descriptive artifacts; depth selection is determined only from mean validation Macro F1.

Three-seed uncertainty: random forest Macro F1 is 86.16% +/- 0.59 percentage points; RBF-SVM 85.48% +/- 0.12; 8-qubit angle 75.94% +/- 2.64; dense angle 73.07% +/- 1.62. The remaining models have seed-standard deviations reported in the summary table. These three-sample standard deviations describe repeatability within this setup, not population confidence intervals.

Quantum search cost is the sum of all seed-level training time across every candidate depth: amplitude 306.91 s, dense angle 329.49 s, re-uploading 504.12 s, and 8-qubit angle 539.66 s. This full search cost is reported separately from selected-depth seed-fit time in the results table.

## 3. Fair Comparison and Results

The same frozen train/validation/test partitions, three seeds, and eight training-selected mutual-information features are used throughout. Classical tuning and depth selection use validation F1 only. This direct feature-to-circuit map removes the earlier 11-versus-8-feature mismatch.

| Model | Accuracy | Macro F1 | ROC-AUC | Train time |
|---|---:|---:|---:|---:|
| RBF-SVM | 86.67% +/- 0.12 | 85.48% +/- 0.12 | 94.99% | 0.58 s |
| Random forest | 87.47% +/- 0.50 | 86.16% +/- 0.59 | 94.78% +/- 0.10 | 0.89 s |
| 31-param MLP | 82.33% +/- 1.33 | 80.92% +/- 1.16 | 89.61% +/- 0.41 | 10.95 s |
| 8-qubit angle (L=3) | 77.93% +/- 2.84 | 75.94% +/- 2.64 | 86.08% +/- 3.56 | 109.28 s |
| Logistic regression | 79.00% +/- 0.00 | 77.13% +/- 0.00 | 87.41% | 0.01 s |
| Dense angle (L=3) | 76.27% +/- 1.36 | 73.07% +/- 1.62 | 83.85% +/- 1.37 | 55.75 s |
| Re-uploading (L=2) | 65.40% +/- 0.72 | 57.54% +/- 0.95 | 69.54% +/- 0.39 | 41.97 s |
| Amplitude (L=3) | 65.53% +/- 0.83 | 57.21% +/- 1.58 | 68.21% +/- 0.76 | 31.38 s |

## 4. Insight, Limitations, and Team Use

The random forest is the strongest model on Macro F1 (86.16%). It improves by 10.22 percentage points over the best measured quantum model (8-qubit angle) and requires much less training time.

The quantum results are not random: the 8-qubit angle model reaches 86.08% ROC-AUC, while amplitude and re-uploading are weaker. The 8-qubit result is consistent with direct feature-to-wire encoding, but it does not establish a quantum advantage. Expressive circuits without sufficient fit or useful inductive structure are not enough.

Amplitude encoding has high state-preparation depth (60 or more decomposed layers and 36 or more CNOTs), so that depth is mostly classical data loading rather than trainable expressivity. It also underperforms simpler angle approaches.

**Conclusion:** for this 2,000-row tabular benchmark, classical methods are faster and more accurate. Quantum angles may be useful for a constrained, circuit-level experiment, but this evidence does not justify quantum deployment. Honest next steps are larger feature ablations, parameter-matched ansatz search, and noise-aware simulation.

**AI use:** Gemini and agentic coding assistants drafted scripts, debugging, plots, report language, and verification. All experiments were executed locally and every metric was recomputed from the saved test probabilities. Team credits: Ahmed Hassan (data and classical baselines), Ziad Adel and Ahmed Seif (quantum circuits), Omar Karim and Ahmed Hassan (evaluation, report, slides, and verification).

## Sources

- Dataset: [UCI Electrical Grid Stability Simulated Data](https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data), UCI ID 471.
- Quantum framework: [PennyLane](https://pennylane.ai/) and [PyTorch](https://pytorch.org/).
- Classical models and data tools: [scikit-learn](https://scikit-learn.org/) and [UC Irvine ML Repository](https://archive.ics.uci.edu/).
- Reused code is identified by file and experiment origin above; no third-party implementation was copied as a circuit or model replacement.
