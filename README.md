# Q//Horizon 2026 Grid Stability Quantum ML Benchmark

This repository benchmarks classical and PennyLane quantum machine-learning models on the [UCI Electrical Grid Stability Simulated Data](https://archive.ics.uci.edu/dataset/471/electrical+grid+stability+simulated+data) (UCI ID 471). The research question is whether variational quantum classifiers with 4, 6, or 8 qubits can compete with reproducible classical baselines under strict frozen-split, leakage, preprocessing, and circuit-budget constraints.

## Installation

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Reproduce

```powershell
.\.venv\Scripts\python.exe src\data_prep.py
.\.venv\Scripts\python.exe src\classical_baselines.py
.\.venv\Scripts\python.exe src\quantum_dense_angle.py
.\.venv\Scripts\python.exe src\quantum_amplitude.py
.\.venv\Scripts\python.exe src\quantum_reuploading.py
.\.venv\Scripts\python.exe src\quantum_angle_8q.py
.\.venv\Scripts\python.exe src\evaluate.py
```

## Repository Map

- `src/data_prep.py`: fetches UCI 471, removes target leakage and collinearity, creates frozen splits and train-selected features.
- `src/classical_baselines.py`: logistic regression, RBF-SVM, random forest, and parameter-matched MLP.
- `src/quantum_*.py`: four quantum encoding architectures across 10 depth configurations.
- `results/metrics/`: seed-level metrics and `master_results.csv`.
- `results/predictions/`: test-set probability arrays.
- `figures/`: circuit diagrams and publication figures.
- `notebooks/reproduce_all.ipynb`: lightweight visual reproduction walkthrough.

## Research Question

Can a variational quantum classifier learn to distinguish stable from unstable grid configurations, and is a quantum model competitive with conventional baselines?

## Experimental Protocol

- Source: UCI Electrical Grid Stability Simulated Data, UCI ID 471.
- Frozen subset: 2,000 stratified rows split 1,200 train / 300 validation / 500 test.
- Leakage guardrails: `stab` is removed as a direct target and `p1` is removed for collinearity.
- `StandardScaler` and `[0, pi]` angle scaling are fit on training data only.
- Hyperparameters and circuit depth are selected using validation Macro F1.
- Test accuracy, Macro F1, and ROC-AUC are reported only after model selection.
- All seeds are fixed to 42, 100, and 2026.
- Quantum circuits are verified in `{RX, RY, RZ, CNOT}` decomposition with no more than 10 qubits.

The 8-qubit angle model uses an 8-feature mutual-information subset selected on training data only. The other quantum and classical models use the full 11-feature cleaned input. This is an explicit circuit-budget constraint, not a hidden test-set selection.

## Key Design Choices

- **Dense angle:** RY encoding plus RZ feed-forward at 6 qubits keeps a direct, low-complexity angle representation.
- **Amplitude:** Mottonen state preparation encodes normalized feature vectors in 4 qubits, trading exponential state capacity for substantial decomposed state-preparation depth.
- **Re-uploading:** RY/RZ feature uploads recur before strongly entangling blocks, testing whether repeated data access improves the 4-qubit ansatz.
- **8-qubit angle:** Eight qubits provide one rotation wire per train-selected feature, using 8-qubit-wide angle encoding.
- **Classical baselines:** Logistic regression, RBF-SVM, random forest, and a 40-parameter MLP provide linear, kernel, nonlinear tree, and parameter-matched comparisons.
- **Readout:** Each variational circuit uses trainable scale and bias parameters after the Pauli-Z expectation to avoid Pauli-logit saturation.

## Reproducing the Results

The repository includes saved outputs so all integrity checks run without retraining. Install dependencies and rerun the model scripts when the environment is available:

```powershell
python -m pip install -r requirements.txt
python src\data_prep.py
python src\classical_baselines.py
python src\quantum_dense_angle.py
python src\quantum_amplitude.py
python src\quantum_reuploading.py
python src\quantum_angle_8q.py
python src\evaluate.py
python -m pytest tests/test_verification.py -v
```

## Submission Artifacts

- `report/report.md` and `report/report.pdf`: 4-page technical report.
- `slides/presentation.html` and `slides/presentation.pptx`: 5-minute talk deck.
- `AI_USAGE_LOG.md`: AI use and team contributions.

## Aggregated Results

| Model | Test Accuracy | Test Macro F1 | Test ROC-AUC | Runtime (s) |
|---|---:|---:|---:|---:|
| logistic_regression | 0.8100 +/- 0.0000 | 0.7931 +/- 0.0000 | 0.8857 +/- 0.0000 | 0.00 |
| rbf_svm | 0.9173 +/- 0.0012 | 0.9110 +/- 0.0013 | 0.9776 +/- 0.0000 | 0.20 |
| random_forest | 0.8913 +/- 0.0031 | 0.8784 +/- 0.0029 | 0.9677 +/- 0.0014 | 0.29 |
| param_matched_mlp | 0.8460 +/- 0.0212 | 0.8322 +/- 0.0221 | 0.9117 +/- 0.0069 | 4.58 |
| quantum_amplitude (L=4) | 0.6787 +/- 0.0099 | 0.6066 +/- 0.0118 | 0.7322 +/- 0.0215 | 18.70 |
| quantum_angle_8q (L=3) | 0.7867 +/- 0.0129 | 0.7671 +/- 0.0143 | 0.8734 +/- 0.0199 | 58.54 |
| quantum_dense_angle (L=3) | 0.7027 +/- 0.0090 | 0.6243 +/- 0.0308 | 0.7561 +/- 0.0179 | 40.01 |
| quantum_reuploading (L=3) | 0.6293 +/- 0.0103 | 0.5028 +/- 0.0272 | 0.5865 +/- 0.0183 | 28.05 |
