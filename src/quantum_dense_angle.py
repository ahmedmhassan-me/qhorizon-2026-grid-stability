import copy
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


SEEDS = [42, 100, 2026]
LAYERS = [2, 3]
METRICS_PATH = "results/metrics/quantum_dense_angle.csv"
PRED_DIR = "results/predictions"
FIG_DIR = "figures"
METRIC_COLUMNS = [
    "model_name", "model_type", "encoding", "qubits", "num_features",
    "layers", "trainable_params", "circuit_depth", "two_qubit_gates",
    "train_time_sec", "seed", "val_f1", "test_acc", "test_f1", "test_roc_auc",
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_specs(spec):
    if isinstance(spec, list):
        spec = spec[0]
    resources = spec.get("resources") if isinstance(spec, dict) else getattr(spec, "resources", None)
    if resources is None:
        return 0, 0
    depth = getattr(resources, "depth", 0)
    gate_sizes = getattr(resources, "gate_sizes", None)
    if gate_sizes is not None:
        try:
            gate_count = sum(int(count) for size, count in gate_sizes.items() if int(size) == 2)
        except (TypeError, ValueError):
            gate_count = 0
    else:
        gate_count = 0
    ops = getattr(resources, "operations", {})
    if gate_count == 0 and isinstance(ops, dict):
        for op, count in ops.items():
            num_wires = getattr(op, "num_wires", None)
            name = getattr(op, "name", str(op))
            if num_wires == 2 or name in {"CNOT", "CZ", "SWAP", "Toffoli"}:
                gate_count += int(count)
    return int(depth), int(gate_count)


def train_one(seed, X_train, y_train, X_val, y_val, X_test, y_test, layers, epochs=30, batch_size=64, lr=0.02):
    set_seed(seed)
    dev = qml.device("default.qubit", wires=6)
    weight_shape = qml.StronglyEntanglingLayers.shape(n_layers=layers, n_wires=6)
    weights = torch.nn.Parameter(torch.randn(weight_shape, dtype=torch.float32) * 0.1)
    scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
    bias = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(features, weights):
        for wire in range(6):
            qml.RY(features[..., wire], wires=wire)
        for wire in range(5):
            qml.RZ(features[..., (6 + wire) % 8], wires=wire)
        qml.StronglyEntanglingLayers(weights, wires=range(6))
        return qml.expval(qml.PauliZ(0))

    optimizer = torch.optim.Adam([weights, scale, bias], lr=lr)
    criterion = torch.nn.BCEWithLogitsLoss()
    Xtr = torch.tensor(X_train, dtype=torch.float32)
    ytr = torch.tensor(y_train, dtype=torch.float32)
    Xva = torch.tensor(X_val, dtype=torch.float32)
    Xte = torch.tensor(X_test, dtype=torch.float32)

    best_f1, best_checkpoint = -1.0, None
    t0 = time.perf_counter()
    for _ in range(epochs):
        permutation = torch.randperm(len(Xtr))
        for start in range(0, len(Xtr), batch_size):
            idx = permutation[start:start + batch_size]
            optimizer.zero_grad()
            logits = scale * circuit(Xtr[idx], weights) + bias
            loss = criterion(logits, ytr[idx])
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            val_probs = torch.sigmoid(scale * circuit(Xva, weights) + bias).cpu().numpy()
        val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_checkpoint = (
                copy.deepcopy(weights.detach()),
                copy.deepcopy(scale.detach()),
                copy.deepcopy(bias.detach()),
            )

    train_time = time.perf_counter() - t0
    assert best_checkpoint is not None
    best_weights, best_scale, best_bias = best_checkpoint
    with torch.no_grad():
        test_probs = torch.sigmoid(best_scale * circuit(Xte, best_weights) + best_bias).cpu().numpy()
    test_preds = (test_probs >= 0.5).astype(int)

    model_name = "quantum_dense_angle"
    np.save(os.path.join(PRED_DIR, f"{model_name}_L{layers}_seed{seed}.npy"), test_probs.astype(np.float64))

    dummy = torch.zeros(1, 11, dtype=torch.float32)
    decomposed_circuit = qml.transforms.decompose(
        circuit,
        gate_set={"RX", "RY", "RZ", "CNOT"},
    )
    spec = qml.specs(decomposed_circuit, level="device")(dummy, weights)
    depth, two_qubit_gates = extract_specs(spec)
    print(f"[DenseAngle] decomposed L={layers}: depth={depth}, two_qubit_gates={two_qubit_gates}")

    fig_path = os.path.join(FIG_DIR, f"circuit_{model_name}.png")
    fig, _ = qml.draw_mpl(circuit)(torch.zeros(11, dtype=torch.float32), weights)
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {
        "model_name": model_name,
        "model_type": "quantum",
        "encoding": "dense_angle",
        "qubits": 6,
        "num_features": 8,
        "layers": layers,
        "trainable_params": int(weights.numel()) + 2,
        "circuit_depth": depth,
        "two_qubit_gates": two_qubit_gates,
        "train_time_sec": round(train_time, 4),
        "seed": seed,
        "val_f1": round(best_f1, 4),
        "test_acc": round(accuracy_score(y_test, test_preds), 4),
        "test_f1": round(f1_score(y_test, test_preds, average="macro"), 4),
        "test_roc_auc": round(roc_auc_score(y_test, test_probs), 4),
    }


def main():
    os.makedirs(PRED_DIR, exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    data = np.load("data/processed/data_splits.npz", allow_pickle=True)
    top8_idx = data["top8_idx"]
    X_train = data["X_train_ang"][:, top8_idx]
    X_val = data["X_val_ang"][:, top8_idx]
    X_test = data["X_test_ang"][:, top8_idx]
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]

    rows = []
    for layers in LAYERS:
        for seed in SEEDS:
            row = train_one(seed, X_train, y_train, X_val, y_val, X_test, y_test, layers)
            rows.append(row)
            print(f"[DenseAngle] L={layers} seed={seed}: val_f1={row['val_f1']:.4f}, test_f1={row['test_f1']:.4f}")

    pd.DataFrame(rows, columns=METRIC_COLUMNS).to_csv(METRICS_PATH, index=False)
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
