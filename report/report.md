# Quantum Models for Grid Stability

## 1. Question and Dataset

**Question:** can a variational quantum classifier learn a real-world grid stability decision, and does it justify the quantum circuit cost?

We use the UCI Electrical Grid Stability Simulated Data (UCI ID 471). The task is binary: classify stable versus unstable system configurations. The original target field `stab` and the collinear `p1` feature are excluded. The final benchmark uses 11 independent columns.

The 2,000-row frozen benchmark is stratified into 1,200 training, 300 validation, and 500 test rows. All scaling is fit on training data only. Random seeds are 42, 100, and 2026.

**Guardrails:** no missing values, no target leakage, train-only preprocessing, frozen splits, and exact test predictions recorded for independent verification.

## 2. Models and Design

We compare a logistic regression, RBF-SVM, random forest, and 40-parameter MLP with four variational circuits:

- **Dense angle (6 qubits):** RY features, RZ feed-forward terms, and StronglyEntanglingLayers.
- **Amplitude (4 qubits):** normalized 11-value state with Mottonen state preparation and repeated entangling ansatz layers.
- **Re-uploading (4 qubits):** RY/RZ feature uploads at each depth, with StronglyEntanglingLayers.
- **Angle 8-qubit (8 qubits):** one wire per of eight mutual-information features selected strictly on training data.

Validation Macro F1 selects circuit depth. Test Accuracy, Macro F1, and ROC-AUC are reported afterward. Every quantum circuit has trainable affine readout scale and bias parameters. Decomposed resource counts use only RX, RY, RZ, and CNOT gates.

## 3. Fair Comparison and Results

The same frozen train/validation/test partitions and three seeds are used throughout. Classical tuning and depth selection use validation F1 only. The 8-qubit model is restricted to eight training-selected features because it maps one feature to one wire; the four other quantum models and baselines use all 11 cleaned features.

| Model | Accuracy | Macro F1 | ROC-AUC | Train time |
|---|---:|---:|---:|---:|
| RBF-SVM | 91.73% +/- 0.12 | 91.10% +/- 0.13 | 97.76% | 0.20 s |
| Random forest | 89.13% +/- 0.31 | 87.84% +/- 0.29 | 96.77% +/- 0.14 | 0.29 s |
| 40-param MLP | 84.60% +/- 2.12 | 83.22% +/- 2.21 | 91.17% +/- 0.69 | 4.58 s |
| 8-qubit angle (L=3) | 78.67% +/- 1.29 | 76.71% +/- 1.43 | 87.34% +/- 1.99 | 58.54 s |
| Logistic regression | 81.00% +/- 0.00 | 79.31% +/- 0.00 | 88.57% | <0.01 s |
| Dense angle (L=3) | 70.27% +/- 0.90 | 62.41% +/- 3.08 | 75.61% +/- 1.79 | 40.01 s |
| Amplitude (L=4) | 67.87% +/- 0.99 | 60.66% +/- 1.18 | 73.22% +/- 2.15 | 18.70 s |
| Re-uploading (L=3) | 62.97% +/- 1.03 | 50.28% +/- 2.27 | 58.65% +/- 2.72 | 28.05 s |

## 4. Insight, Limitations, and Team Use

The RBF-SVM is the strongest model. It improves Macro F1 by 14.39 percentage points over the best measured quantum model (8-qubit angle) and requires far less training time.

The quantum results are not random: the 8-qubit angle model reaches 87.34% ROC-AUC, while re-uploading is weakest. The 8-qubit result is consistent with the benefit of preserving distinct features as separate wires, but it does not establish a quantum advantage. Expressive circuits without sufficient fit or useful inductive structure are not enough.

Amplitude encoding has high state-preparation depth (60 or more decomposed layers and 36 or more CNOTs), so that depth is mostly classical data loading rather than trainable expressivity. It also underperforms simpler angle approaches.

**Conclusion:** for this 2,000-row tabular benchmark, classical methods are faster and more accurate. Quantum angles may be useful for a constrained, circuit-level experiment, but this evidence does not justify quantum deployment. Honest next steps are larger feature ablations, direct 8-feature classical baselines, stronger ansatz search, and noise-aware simulation.

**AI use:** Gemini and agentic coding assistants drafted scripts, debugging, plots, report language, and verification. All experiments were executed locally and every metric was recomputed from the saved test probabilities. Team credits: Ahmed Hassan (data and classical baselines), Ziad Adel and Ahmed Seif (quantum circuits), Omar Karim and Ahmed Hassan (evaluation, report, slides, and verification).
