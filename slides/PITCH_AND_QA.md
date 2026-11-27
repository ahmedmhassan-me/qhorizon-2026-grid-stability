# Q//Horizon 2026: 7-Slide Outline, Speaker Notes, and Judge Q&A

## Slide 1 — Grid stability: quantum versus classical?

- UCI Electrical Grid Stability Simulated Data, ID 471, DOI 10.24432/C5PG66
- Ahmed Hassan, Ziad Adel, Ahmed Seif, and Omar Karim
- Headline: RBF-SVM F1 0.9155 +/- 0.0013. Best VQC quantum_reuploading F1 0.8188 +/- 0.0145. Top-8 RBF-SVM F1 0.8718 +/- 0.0040.
- Visual: [Figure 2](../figures/fig2_model_comparison_bar.png)

## Slide 2 — Dataset guardrails and fair protocol

- Frozen stratified 1,200/300/500 split with eleven independent inputs
- Drop `stab` target leakage and `p1 = -(p2 + p3 + p4)` redundancy
- Train-only scaling and MI feature ranking with validation-only selection
- Three seeds, 40 epochs, batch size 32, Adam 0.02, training-only `pos_weight`
- Visual: [Figure 4](../figures/fig4_roc_and_confusion.png)

## Slide 3 — Four VQCs plus an 8-qubit fidelity kernel

- 8q angle, 6q dense angle, 4q amplitude, and 4q data re-uploading
- Kernel map: two repetitions of RY(x_q), directed CNOT ring, and
  RZ(x_q * x_(q+1)). Selected C=1
- All circuits fit the 8-qubit ceiling and decompose to RX/RY/RZ/CNOT
- Diagrams: [angle](../figures/circuit_quantum_angle_8q.png),
  [dense](../figures/circuit_quantum_dense_angle.png),
  [amplitude](../figures/circuit_quantum_amplitude.png),
  [re-uploading](../figures/circuit_quantum_reuploading.png)
- Resource view: [Figure 1](../figures/fig1_f1_vs_depth_gates.png)

## Slide 4 — Core benchmark and paired significance

- RBF-SVM F1 0.9155 +/- 0.0013. Best VQC quantum_reuploading F1 0.8188 +/- 0.0145. Top-8 RBF-SVM F1 0.8718 +/- 0.0040.
- Angle VQC: 0.7786 +/- 0.0252. Re-uploading VQC: 0.8188 +/- 0.0145
- Mean values and standard deviations are from the three saved seed runs
- Figures: [Figure 2](../figures/fig2_model_comparison_bar.png),
  [Figure 1](../figures/fig1_f1_vs_depth_gates.png)

All 11 paired comparisons:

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

## Slide 5 — Top-8 controls, readout, and low-data behavior

- Top-8 features: **g3, tau2, tau4, g2, tau1, tau3, g4, p4**
- 8-observable readout: 0.7996 +/- 0.0294. Fidelity kernel: 0.7559 +/- 0.0030
- Low-data sizes: 100, 300, 600, 1200
- Compare kernel and VQC with Top-8 SVM and MLP controls
- Visual: [Figure 6](../figures/fig6_kernel_readout_and_learning_curve.png)

## Slide 6 — NISQ reality: CNOT overhead and noise

- Depolarizing channels follow each CNOT on both wires
- Evaluation uses 150 stratified test cases per circuit and rate
- Re-uploading uses 8 CNOTs, angle uses 24, and amplitude uses 44, including state preparation
- At p=0.05, Macro F1: re-uploading 0.6730, angle 0.2647, amplitude 0.2647
- At p=0.05, `quantum_angle_8q` retains 0.8702 ROC-AUC despite threshold bias drift under depolarizing contraction
- Three-circuit noise table (150 stratified test cases per rate):

| Circuit | CNOTs | Evaluation n | F1 p=0 | F1 p=0.005 | F1 p=0.01 | F1 p=0.02 | F1 p=0.05 |
|---|---:|---:|---:|---:|---:|---:|---:|
| quantum_reuploading | 8 | 150 | 0.7673 | 0.7673 | 0.7639 | 0.7756 | 0.6730 |
| quantum_angle_8q | 24 | 150 | 0.7493 | 0.7380 | 0.7316 | 0.6454 | 0.2647 |
| quantum_amplitude | 44 | 150 | 0.6606 | 0.6199 | 0.6171 | 0.4498 | 0.2647 |

- Visuals: [Figure 5](../figures/fig5_nisq_noise_and_ablations.png),
  [Figure 3](../figures/fig3_runtime_and_efficiency.png)

## Slide 7 — Scientific conclusion and reproduction

- Results are bounded to one frozen dataset, three seeds, and tested circuits
- No universal quantum advantage is claimed. Controls expose key confounds
- Run `python tests/test_verification.py` after the pipeline
- Full report: [REPORT.md](../report/REPORT.md). Reproducible scripts and notebook in the repository

## Five-minute full-team speaker script

### 0:00–1:15 — Ahmed Hassan, slides 1–2

“We compare small quantum classifiers with classical models on UCI Electrical
Grid Stability, dataset 471. The benchmark freezes a stratified
1,200/300/500 train, validation, and test split. We remove `stab`, which leaks
the target, and `p1`, which is determined by the other line powers. Scaling
and Top-8 ranking use training data only, and validation Macro F1 selects the
model and checkpoint. Class weights address the stable/unstable imbalance,
and no preprocessing statistic or MI score uses validation or test values.
The test set remains reserved for final evaluation. This separation matters
because the project compares many circuit families and validation-selected
depths on the same limited dataset.”

### 1:15–2:30 — Ziad Adel, slide 3

“Our four VQCs range from four to eight qubits: angle encoding, dense angle
encoding, amplitude embedding, and data re-uploading. All use
StronglyEntanglingLayers and an affine readout of measured Pauli-Z values.
We add an eight-qubit fidelity kernel with a two-repetition RY, CNOT-ring,
and pairwise RZ feature map. For each data point we compute the state once,
then form exact fidelity Gram matrices. Resource accounting uses only RX,
RY, RZ, and CNOT gates. The angle circuit assigns one selected feature to
each of eight wires. Dense angle encoding distributes eleven values over six
wires, amplitude embedding prepares a 16-entry state on four wires, and
re-uploading presents all eleven inputs in each four-wire block. We use a
trainable affine Pauli-Z readout so the model can learn a useful scale and
offset for bounded expectation values.”

### 2:30–3:45 — Ahmed Seif, slides 4–5

“The core RBF-SVM reaches Macro F1 0.9155 +/- 0.0013, while the strongest VQC,
quantum_reuploading, reaches 0.8188 +/- 0.0145. Our Top-8 controls use the exact same
training-ranked features as the angle VQC. We also compare the quantum kernel
with a classical RBF kernel, and replace the single Z0 readout with eight
simultaneous Pauli-Z observables and a learned linear layer.

On the core test set, the Top-8 RBF-SVM reaches 0.8718 +/- 0.0040, compared with
0.7786 +/- 0.0252 for the angle VQC. Its feature-count-matched MLP reaches
0.8017 +/- 0.0055, and the fidelity kernel reaches 0.7559 +/- 0.0030. These controls
show that the Top-8 restriction is not a hidden boost for the quantum model.
The eight-observable model reaches 0.7996 +/- 0.0294, testing whether a richer
readout changes the result without changing the L=3 circuit.

The low-data curve uses deterministic stratified training subsets from
N=100 through N=1200. It compares the Top-8 RBF-SVM, Top-8 MLP,
fidelity kernel, and angle VQC on the same frozen test cases. The curves are
diagnostic and do not establish a universal low-data advantage. At every size,
we report the three-seed mean and standard deviation rather than selecting
the best seed.”

### 3:45–5:00 — Omar Karim, slides 6–7

“Finally, we test an idealized CNOT depolarizing channel on the selected
re-uploading, angle, and amplitude circuits. The exact evaluation count is
150 samples per circuit and rate, as recorded in the CSV. Re-uploading
uses 8 CNOTs, angle uses 24, and amplitude
uses 44, including Mottonen preparation. On the
150-case diagnostic, re-uploading Macro F1 changes from
0.7673 to
0.6730, angle changes from
0.7493 to
0.2647, and amplitude changes from
0.6606 to
0.2647 at the largest tested rate. This
measures one specified channel, not hardware characterization.

We add paired bootstrap confidence intervals and exact McNemar tests on
saved per-seed predictions, plus validation-to-test generalization-gap
checks. Those p-values are exploratory because all comparisons share the same
held-out split. Our conclusion remains bounded to this dataset, split, and
simulator:
the classical RBF-SVM is strongest in the core benchmark, and no general
quantum advantage is claimed. The report, seven-slide deck, metrics, notebook,
and NumPy-only verification suite are in the repository. Thank you.”

## 10 Q&A: judge questions and answers

1. **Why use a quantum fidelity kernel?**
   It turns the same 8-qubit feature map into pairwise state fidelities and
   enables a direct SVM comparison with the Top-8 classical RBF-SVM.

2. **How did you choose the quantum-kernel C value?**
   The listed candidate values are scored by mean validation Macro F1 across
   all three seeds. Test labels are not used in C selection.

3. **Does a quantum kernel beat the classical RBF kernel?**
   The saved Top-8 control and quantum-kernel rows give the direct result:
   0.8718 +/- 0.0040 versus 0.7559 +/- 0.0030. It is specific to this map and data.

4. **Why use an affine readout, and does measuring only Z0 limit the VQC?**
   `alpha * <Z_0> + beta` learns scale and offset for the bounded expectation.
   The multi-Z test adds eight expectations and a learned 8-to-1 layer for 81
   total circuit-plus-readout parameters. Its test F1 is 0.7996 +/- 0.0294, versus
   0.7786 +/- 0.0252 for the original VQC.

5. **Does a quantum model generalize better with little data?**
   The learning-curve CSV reports mean and standard deviation at N =
   100, 300, 600, 1200.
   It is a controlled diagnostic on one frozen split, not a general law.

6. **How do the Top-8 features avoid unfairly handicapping the classical model?**
   The Top-8 RBF-SVM and MLP consume the same MI-ranked features as the
   eight-qubit angle circuit. The RBF control reaches 0.8718 +/- 0.0040.

7. **What does the bootstrap test measure?**
   It resamples paired test indices 2,000 times and estimates a 95% interval
   and two-sided p-value for the ensemble Macro F1 difference.

8. **Why also run McNemar's test?**
   McNemar compares paired correctness disagreements rather than probability
   magnitude and reports continuity-corrected chi-square plus exact binomial p.

9. **What does NISQ noise reveal about amplitude state preparation?**
   Each rate uses exactly n_eval_samples=150 cases. Depolarizing noise
   follows decomposed CNOTs on both wires. Re-uploading, angle, and amplitude
   use 8, 24, and 44
   CNOTs respectively. Mottonen preparation adds CNOT overhead, and all three
   models are compared across the measured rates. This is a simulator result,
   not hardware characterization.

10. **Can these results prove a model is universally better?**
    The Top-8 controls, kernel comparison, multi-Z readout, learning curve,
    and paired tests expose feature, readout, and sample-size effects. All
    inference reuses one held-out split. There is no evidence here of a
    hardware speedup or universal quantum advantage.
