# Q//Horizon 2026: Pitch, Speaker Notes, and Q&A

## Seven-slide outline

### Slide 1 — Can a small quantum model classify grid stability?

- UCI Electrical Grid Stability Simulated Data, dataset 471, DOI 10.24432/C5PG66
- Four VQCs versus four classical baselines on one frozen split
- Team: Ahmed Hassan, Ziad Adel, Ahmed Seif, Omar Karim
- Visual: [Figure 2 — model comparison](../figures/fig2_model_comparison_bar.png)

### Slide 2 — Dataset and leakage-safe protocol

- Stratified 1,200 train / 300 validation / 500 test
- Drop `stab` (target leakage) and `p1 = -(p2 + p3 + p4)` (redundant input)
- Train-only scaling and train-only MI ranking; validation-only selection
- Three fixed seeds: 42, 100, and 2026; class imbalance handled with balanced class weights / training-only `pos_weight`
- Visual: [Figure 4 — ROC curves and confusion matrices](../figures/fig4_roc_and_confusion.png)

### Slide 3 — Four quantum encodings under ten qubits

- 8q angle: one Top-8 MI feature per qubit; 6q dense angle: all 11 features
- 4q amplitude: 11 standardized values padded to 16 amplitudes
- 4q re-uploading: all 11 inputs presented in every block
- `StronglyEntanglingLayers`, affine Pauli-Z readout, elementary RX/RY/RZ/CNOT decomposition
- Circuits: [angle 8q](../figures/circuit_quantum_angle_8q.png), [dense angle](../figures/circuit_quantum_dense_angle.png), [amplitude](../figures/circuit_quantum_amplitude.png), [re-uploading](../figures/circuit_quantum_reuploading.png)
- Resource/performance view: [Figure 1 — Macro F1 and circuit resources](../figures/fig1_f1_vs_depth_gates.png)

### Slide 4 — Selected-depth benchmark results

- RBF-SVM: Macro F1 0.9155 +/- 0.0013; ROC-AUC 0.9758
- Best VQC, re-uploading L=2: Macro F1 0.8188 +/- 0.0145; ROC-AUC 0.9197
- Angle 8q L=3: 0.7786 +/- 0.0252; dense angle L=3: 0.6625 +/- 0.0042; amplitude L=4: 0.6494 +/- 0.0068
- Times are CPU/simulator workflow measurements, not hardware timings: RBF-SVM 0.17 s, VQCs approximately 50.50–81.67 s
- Visuals: [Figure 2 — model comparison](../figures/fig2_model_comparison_bar.png), [Figure 3 — runtime and efficiency](../figures/fig3_runtime_and_efficiency.png)

### Slide 5 — Top-8 feature and capacity controls

- Angle VQC uses train-only MI features: `g3, tau2, tau4, g2, tau1, tau3, g4, p4`
- Matched Top-8 controls: RBF-SVM F1 0.8718 +/- 0.0040; 41-parameter MLP F1 0.8017 +/- 0.0055
- Eleven-feature controls: RBF-SVM 0.9155 +/- 0.0013; 40-parameter MLP 0.7940 +/- 0.0193; 79-parameter MLP 0.8275 +/- 0.0217
- Angle VQC: 8 inputs, 74 parameters, F1 0.7786 +/- 0.0252
- Visual: [Figure 5 — Top-8 controls and NISQ noise](../figures/fig5_nisq_noise_and_ablations.png)

### Slide 6 — NISQ depolarizing-noise stress test

- Replay decomposed elementary gates on `default.mixed`; depolarizing channel follows each CNOT on both wires
- Angle circuit: 24 CNOTs, F1 0.7493 at p=0 to 0.2647 at p=0.05
- Amplitude circuit: 44 CNOTs, F1 0.6606 at p=0 to 0.2647 at p=0.05
- Same deterministic stratified subset of 150 test cases; p=0 predictions checked against ideal predictions within 1e-4
- Visual: [Figure 5 — NISQ noise curves](../figures/fig5_nisq_noise_and_ablations.png)

### Slide 7 — Conclusion and reproducibility

- The RBF-SVM is strongest in this benchmark; no universal quantum-advantage claim
- Top-8 controls address feature-count differences; noise experiment shows fragility under the specified idealized channel
- Code, 42 core predictions, metrics, notebook, report, and tests are in the repository
- Start with [README.md](../README.md); see full results and limitations in [REPORT.md](../report/REPORT.md)

## Five-minute full-team speaker script

### 0:00–1:15 — Ahmed Hassan — Slides 1–2

“We asked a focused question: how do small variational quantum classifiers
compare with classical models on simulated electrical grid stability? This is
the UCI Electrical Grid Stability dataset, dataset 471. We use a stratified
split of 1,200 training, 300 validation, and 500 test examples, repeated
across three fixed seeds.

“We explicitly remove `stab`, which leaks the target, and `p1`, which is
determined by the other three line powers. Scaling and mutual-information
ranking are fit only on training data. Validation Macro F1 selects the models
and quantum depths; the test set is reserved for final evaluation. Balanced
class weights, or a training-only positive-class weight for neural models,
address the class imbalance.”

### 1:15–2:30 — Ziad Adel — Slide 3 and quantum design

“We compare four encodings under a ten-qubit ceiling. The eight-qubit angle
model has one feature on each wire, selected by training-only mutual
information. The six-qubit dense-angle model maps all eleven features to RY
and RZ rotations. The four-qubit amplitude model represents the standardized
inputs in a padded 16-amplitude state. Finally, the four-qubit re-uploading
model presents all eleven inputs in every block.

“Each model uses StronglyEntanglingLayers and an affine readout,
alpha times the measured Z expectation plus beta. This gives the optimizer a
trainable logit scale and offset. We decompose resource counts into RX, RY,
RZ, and CNOT gates, so state-preparation overhead is visible rather than
hidden inside a high-level operation.”

### 2:30–3:45 — Ahmed Seif — Slides 4–5

“The strongest classical result is the RBF-SVM, with mean test Macro F1
0.9155 and ROC-AUC 0.9758. The strongest VQC is data re-uploading at depth
two, with Macro F1 0.8188. The selected eight-qubit angle model reaches
0.7786; dense-angle and amplitude models reach 0.6625 and 0.6494.

“Because the angle VQC uses eight inputs while most models use eleven, we
added direct Top-8 controls using the same training-ranked features. The
Top-8 RBF-SVM scores 0.8718, and a 41-parameter Top-8 MLP scores 0.8017.
Both exceed the angle VQC, while the 79-parameter eleven-feature MLP scores
0.8275. The feature restriction therefore does not explain away or create a
quantum advantage in this comparison. Model families remain different, so
these controls are evidence about the confound, not proof of equivalence.”

### 3:45–5:00 — Omar Karim — Slides 6–7

“We also replayed the decomposed selected circuits with CNOT depolarizing
noise on PennyLane's mixed-state simulator. The angle circuit has 24 CNOTs;
the amplitude circuit has 44, including state-preparation overhead. On the
same stratified 150-example test subset, angle Macro F1 falls from 0.7493
at zero noise to 0.2647 at probability 0.05. Amplitude falls from 0.6606
to 0.2647. At zero noise, replayed predictions are checked against the
ideal saved predictions.

“This is an idealized stress test, not a forecast for a particular quantum
device. Our bounded conclusion is that classical models win on this dataset
and split, and that the tested VQCs are sensitive to encoding and noise. We
make no universal claim for or against quantum learning. The repository
contains the scripts, generated metrics, prediction arrays, figures,
notebook, report, and verification suite. Thank you.”

## 10 Q&A — anticipated judge questions and concise answers

1. **Why remove `stab`?**  
   It directly leaks the target. Keeping it would make the evaluation invalid.

2. **Why remove `p1`?**  
   The line powers obey \(p_1=-(p_2+p_3+p_4)\), so it is exactly redundant.

3. **How do you prevent test leakage?**  
   Preprocessing and MI ranking are training-only; validation Macro F1 selects
   configurations. Test data is used only for final evaluation and the
   explicitly reported noise subset.

4. **Why choose Top-8 MI features for `quantum_angle_8q`?**  
   The design uses one distinct scalar angle per qubit. Training-only MI
   chooses eight relevant inputs while respecting the qubit limit; Top-8
   classical controls measure the feature-count effect directly.

5. **Do the controls show the feature subset artificially favored the VQC?**  
   No. The Top-8 RBF-SVM reaches F1 0.8718 and the 41-parameter Top-8 MLP
   reaches 0.8017, both above the angle VQC's 0.7786. These results address
   feature count, while not making different architectures identical.

6. **Why does the RBF-SVM outperform the VQCs?**  
   An RBF kernel is a flexible fit for smooth nonlinear tabular data. The
   tested VQCs have encoding-, depth-, and optimization-constrained function
   families; this dataset does not establish a general quantum limitation.

7. **What does the amplitude CNOT count tell you?**  
   Its decomposed selected circuit has 44 CNOTs versus 24 for angle encoding.
   The difference exposes the extra state-preparation overhead and greater
   opportunities for the modeled two-qubit noise to act.

8. **What does the NISQ noise experiment establish?**  
   Under the specified channel, both selected circuits degrade sharply:
   angle and amplitude F1 both reach 0.2647 at p=0.05. It is an idealized
   simulator stress test, not hardware characterization.

9. **Why use an affine readout \(\alpha\langle Z_0\rangle+\beta\)?**  
   A Pauli expectation is bounded in [-1, 1], while the loss expects logits.
   Trainable scale and bias let optimization calibrate the measurement as a
   logit without changing the quantum circuit.

10. **Why show only 150 samples for noise?**  
    Mixed-state circuit replay is computationally expensive. A single
    deterministic stratified subset is used for both circuits and every noise
    rate, and the zero-noise predictions are checked against ideal outputs.
