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

Every model uses the same eight-feature mutual-information subset selected on training data only. This makes the classical and quantum comparisons equivalent while preserving the 8-qubit circuit as a direct feature-to-wire map.

## Key Design Choices

- **Dense angle:** RY encoding plus RZ feed-forward at 6 qubits keeps a direct, low-complexity angle representation.
- **Amplitude:** Mottonen state preparation encodes normalized feature vectors in 4 qubits, trading exponential state capacity for substantial decomposed state-preparation depth.
- **Re-uploading:** RY/RZ feature uploads recur before strongly entangling blocks, testing whether repeated data access improves the 4-qubit ansatz.
- **8-qubit angle:** Eight qubits provide one rotation wire per train-selected feature, using 8-qubit-wide angle encoding.
- **Classical baselines:** Logistic regression, RBF-SVM, random forest, and a 31-parameter MLP provide linear, kernel, nonlinear tree, and compact nonlinear comparisons.
- **Readout:** Each variational circuit uses trainable scale and bias parameters after the Pauli-Z expectation to avoid Pauli-logit saturation.

## Reproducing the Results

The repository includes saved outputs so all integrity checks run without retraining. Install dependencies and rerun the model scripts when the environment is available:

```powershell
python -m pip install -r requirements.txt
python run_all.py
```

The default runner performs cache-first verification of saved splits, predictions, metrics, notebook outputs, and deliverables. Use `python run_all.py --retrain` to execute the full data and model pipeline.

See `FRESH_ENVIRONMENT_CHECK.md` for a clean-Python-environment reproduction check. The pinned environment passes `pip check` and all seven verification tests.

For a step-by-step rerun without the wrapper:

```powershell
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
| logistic_regression | 0.7900 +/- 0.0000 | 0.7713 +/- 0.0000 | 0.8741 +/- 0.0000 | 0.01 |
| rbf_svm | 0.8667 +/- 0.0012 | 0.8548 +/- 0.0012 | 0.9499 +/- 0.0000 | 0.58 |
| random_forest | 0.8747 +/- 0.0050 | 0.8616 +/- 0.0059 | 0.9478 +/- 0.0010 | 0.89 |
| param_matched_mlp | 0.8233 +/- 0.0133 | 0.8092 +/- 0.0116 | 0.8961 +/- 0.0041 | 10.95 |
| quantum_amplitude (L=3) | 0.6553 +/- 0.0083 | 0.5721 +/- 0.0158 | 0.6821 +/- 0.0076 | 31.38 |
| quantum_angle_8q (L=3) | 0.7793 +/- 0.0284 | 0.7594 +/- 0.0264 | 0.8608 +/- 0.0356 | 109.28 |
| quantum_dense_angle (L=3) | 0.7627 +/- 0.0136 | 0.7307 +/- 0.0162 | 0.8385 +/- 0.0137 | 55.75 |
| quantum_reuploading (L=2) | 0.6540 +/- 0.0072 | 0.5754 +/- 0.0095 | 0.6954 +/- 0.0039 | 41.97 |
