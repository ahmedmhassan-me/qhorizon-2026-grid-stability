"""Four-qubit amplitude-embedding VQC benchmark."""

import os

import numpy as np
import pandas as pd
import pennylane as qml
import torch

try:
    from src.quantum_utils import (
        METRIC_COLUMNS,
        SEEDS,
        extract_decomposed_specs,
        set_seed,
        train_vqc_seed,
    )
except ModuleNotFoundError:
    from quantum_utils import (
        METRIC_COLUMNS,
        SEEDS,
        extract_decomposed_specs,
        set_seed,
        train_vqc_seed,
    )


LAYERS = [2, 3, 4]
METRICS_PATH = "results/metrics/quantum_amplitude.csv"
MODEL_NAME = "quantum_amplitude"


def train_one(
    seed: int,
    layers: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    set_seed(seed)
    device = qml.device("default.qubit", wires=4)
    weights = torch.nn.Parameter(
        torch.randn((layers, 4, 3), dtype=torch.float32) * 0.1
    )

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(features, circuit_weights):
        qml.AmplitudeEmbedding(
            features=features,
            wires=range(4),
            pad_with=0.0,
            normalize=True,
        )
        qml.StronglyEntanglingLayers(circuit_weights, wires=range(4))
        return qml.expval(qml.PauliZ(0))

    result = train_vqc_seed(
        MODEL_NAME,
        layers,
        seed,
        circuit,
        [weights],
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
    )
    sample = torch.tensor(X_val[:1], dtype=torch.float32)
    depth, two_qubit_gates, gate_inventory = extract_decomposed_specs(
        circuit,
        sample,
        weights,
    )
    if depth < 60 or two_qubit_gates < 36:
        raise AssertionError(
            f"Amplitude decomposition too small: depth={depth}, CNOT={two_qubit_gates}"
        )
    print(
        f"[Amplitude] decomposed L={layers}: depth={depth}, "
        f"two_qubit_gates={two_qubit_gates}, gates={gate_inventory}"
    )
    return {
        "model_name": MODEL_NAME,
        "model_type": "quantum",
        "encoding": "amplitude",
        "qubits": 4,
        "num_features": 11,
        "layers": layers,
        "trainable_params": weights.numel() + 2,
        "circuit_depth": depth,
        "two_qubit_gates": two_qubit_gates,
        "train_time_sec": round(result["train_time_sec"], 4),
        "seed": seed,
        "val_f1": round(result["val_f1"], 4),
        "test_acc": round(result["test_acc"], 4),
        "test_f1": round(result["test_f1"], 4),
        "test_roc_auc": round(result["test_roc_auc"], 4),
    }


def main() -> None:
    os.makedirs("results/metrics", exist_ok=True)
    data = np.load("data/processed/data_splits.npz", allow_pickle=True)
    X_train = data["X_train_std"]
    X_val = data["X_val_std"]
    X_test = data["X_test_std"]
    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    rows = []
    for layers in LAYERS:
        for seed in SEEDS:
            row = train_one(seed, layers, X_train, y_train, X_val, y_val, X_test, y_test)
            rows.append(row)
            print(
                f"[Amplitude] L={layers} seed={seed}: "
                f"val_f1={row['val_f1']:.4f}, test_f1={row['test_f1']:.4f}"
            )
    pd.DataFrame(rows, columns=METRIC_COLUMNS).to_csv(METRICS_PATH, index=False)
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
