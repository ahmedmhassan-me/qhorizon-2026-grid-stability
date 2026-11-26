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
