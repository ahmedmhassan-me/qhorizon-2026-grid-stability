"""Shared utilities for reproducible quantum and classical benchmarks."""

import copy
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


SEEDS = [42, 100, 2026]
COMMON_EPOCHS = 40
COMMON_BATCH_SIZE = 32
COMMON_LR = 0.02
ELEMENTARY_GATES = {"RX", "RY", "RZ", "CNOT"}
METRIC_COLUMNS = [
    "model_name",
    "model_type",
    "encoding",
    "qubits",
    "num_features",
    "layers",
    "trainable_params",
    "circuit_depth",
    "two_qubit_gates",
    "train_time_sec",
    "seed",
    "val_f1",
    "test_acc",
    "test_f1",
    "test_roc_auc",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    y_train = np.asarray(y_train)
    negative = int(np.sum(y_train == 0))
    positive = int(np.sum(y_train == 1))
    if positive == 0:
        raise ValueError("y_train contains no positive samples")
    return torch.tensor(negative / positive, dtype=torch.float32)


def extract_decomposed_specs(
    circuit,
    sample_x,
    *sample_params,
) -> tuple[int, int, dict[str, int]]:
    decomposed = qml.transforms.decompose(circuit, gate_set=ELEMENTARY_GATES)
    spec = qml.specs(decomposed, level="device")(sample_x, *sample_params)
    if isinstance(spec, list):
        spec = spec[0]
    resources = spec.get("resources") if isinstance(spec, dict) else getattr(spec, "resources", None)
    if resources is None:
        raise RuntimeError("PennyLane specs did not contain circuit resources")

    gate_inventory = {}
    operations = getattr(resources, "gate_counts", {})
    if isinstance(operations, dict):
        gate_inventory = {
            str(name): int(count)
            for name, count in operations.items()
        }
    gate_sizes = getattr(resources, "gate_sizes", {})
    two_qubit_gates = 0
    if isinstance(gate_sizes, dict):
        for size, count in gate_sizes.items():
            if int(size) == 2:
                two_qubit_gates += int(count)
    if two_qubit_gates > 0 and "CNOT" not in gate_inventory:
        gate_inventory["CNOT"] = two_qubit_gates
    for high_level_name in gate_inventory:
        if high_level_name not in ELEMENTARY_GATES:
            raise AssertionError(
                f"Decomposition left high-level gate {high_level_name!r} in the circuit"
            )

    depth = int(getattr(resources, "depth", 0))
    if "CNOT" in gate_inventory:
        two_qubit_gates = gate_inventory["CNOT"]
    return depth, two_qubit_gates, gate_inventory


def train_vqc_seed(
    model_name: str,
    layers: int,
    seed: int,
    circuit,
    circuit_params: list[torch.nn.Parameter],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    save_artifacts: bool = True,
) -> dict:
    set_seed(seed)
    pos_weight = compute_pos_weight(y_train)
    scale = torch.nn.Parameter(torch.tensor(2.0, dtype=torch.float32))
    bias = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    trainable_parameters = list(circuit_params) + [scale, bias]

    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    optimizer = torch.optim.Adam(trainable_parameters, lr=COMMON_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-4,
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    best_val_f1 = -1.0
    best_state = None
    start_time = time.perf_counter()
    generator = torch.Generator().manual_seed(seed)
    for _ in range(COMMON_EPOCHS):
        permutation = torch.randperm(len(X_train_tensor), generator=generator)
        for start in range(0, len(X_train_tensor), COMMON_BATCH_SIZE):
            indices = permutation[start:start + COMMON_BATCH_SIZE]
            optimizer.zero_grad()
            circuit_output = circuit(X_train_tensor[indices], *circuit_params)
            logits = scale * circuit_output + bias
            loss = criterion(logits, y_train_tensor[indices])
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            val_probs = torch.sigmoid(
                scale * circuit(X_val_tensor, *circuit_params) + bias
            ).detach().cpu().numpy().astype(np.float64)
        val_predictions = (val_probs >= 0.5).astype(int)
        val_f1 = f1_score(y_val, val_predictions, average="macro")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(
                {
                    "weights": circuit_params[0].detach().clone(),
                    "scale": scale.detach().clone(),
                    "bias": bias.detach().clone(),
                    **(
                        {"input_scale": circuit_params[1].detach().clone()}
                        if len(circuit_params) > 1
                        else {}
                    ),
                    "metadata": {
                        "model_name": model_name,
                        "layers": layers,
                        "seed": seed,
                        "best_val_f1": float(best_val_f1),
                    },
                }
            )
        scheduler.step(val_f1)

    if best_state is None:
        raise RuntimeError("Training did not create a validation checkpoint")
    elapsed = time.perf_counter() - start_time

    with torch.no_grad():
        circuit_params[0].copy_(best_state["weights"])
        if "input_scale" in best_state and len(circuit_params) > 1:
            circuit_params[1].copy_(best_state["input_scale"])
        scale.copy_(best_state["scale"])
        bias.copy_(best_state["bias"])

    with torch.no_grad():
        test_probs = torch.sigmoid(
            scale * circuit(X_test_tensor, *circuit_params) + bias
        ).detach().cpu().numpy().astype(np.float64)

    if save_artifacts:
        os.makedirs("results/predictions", exist_ok=True)
        os.makedirs("results/models", exist_ok=True)
        prediction_path = os.path.join(
            "results/predictions",
            f"{model_name}_L{layers}_seed{seed}.npy",
        )
        model_path = os.path.join(
            "results/models",
            f"{model_name}_L{layers}_seed{seed}.pt",
        )
        np.save(prediction_path, test_probs)
        torch.save(best_state, model_path)

    test_predictions = (test_probs >= 0.5).astype(int)
    return {
        "val_f1": float(best_val_f1),
        "test_probs": test_probs,
        "test_acc": float(accuracy_score(y_test, test_predictions)),
        "test_f1": float(f1_score(y_test, test_predictions, average="macro")),
        "test_roc_auc": float(roc_auc_score(y_test, test_probs)),
        "train_time_sec": float(elapsed),
    }


def save_circuit_diagram(
    circuit,
    sample_x,
    *sample_params,
    out_path: str,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, _ = qml.draw_mpl(circuit)(sample_x, *sample_params)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
