"""Targeted quantum-kernel, readout, learning-curve, and significance studies."""

import json
import os
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
from scipy.stats import binomtest, chi2
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

try:
    from src.ablations import AblationMLP
    from src.quantum_utils import (
        COMMON_BATCH_SIZE,
        COMMON_EPOCHS,
        COMMON_LR,
        ELEMENTARY_GATES,
        compute_pos_weight,
        extract_decomposed_specs,
        set_seed,
        train_vqc_seed,
    )
except ModuleNotFoundError:
    from ablations import AblationMLP
    from quantum_utils import (
        COMMON_BATCH_SIZE,
        COMMON_EPOCHS,
        COMMON_LR,
        ELEMENTARY_GATES,
        compute_pos_weight,
        extract_decomposed_specs,
        set_seed,
        train_vqc_seed,
    )


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
PREDICTIONS = ROOT / "results" / "predictions"
SEED_VALUES = [42, 100, 2026]
KERNEL_C_VALUES = [0.1, 1.0, 10.0, 50.0]
RBF_C_VALUES = [0.1, 1.0, 10.0, 50.0]
RBF_GAMMA_VALUES = ["scale", 0.01, 0.05, 0.1, 0.5]
LEARNING_SIZES = [100, 300, 600, 1200]


def _load_existing_frame(path, expected_rows, expected_models):
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    if (
        len(frame) != expected_rows
        or not {"model_name", "seed"}.issubset(frame.columns)
        or set(frame["model_name"]) != set(expected_models)
        or set(frame["seed"]) != set(SEED_VALUES)
    ):
        return None
    return frame


def _metric_values(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(np.int64)
    return {
        "test_acc": float(accuracy_score(y_true, predictions)),
        "test_f1": float(f1_score(y_true, predictions, average="macro")),
        "test_roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def _score_probabilities(model, matrix):
    return model.predict_proba(matrix)[:, 1].astype(np.float64)


def _fidelity_feature_map():
    device = qml.device("default.qubit", wires=8)

    @qml.qnode(device, interface=None, diff_method=None)
    def circuit(features):
        for _ in range(2):
            for wire in range(8):
                qml.RY(features[wire], wires=wire)
            for wire in range(8):
                next_wire = (wire + 1) % 8
                qml.CNOT(wires=[wire, next_wire])
                qml.RZ(
                    features[wire] * features[next_wire],
                    wires=next_wire,
                )
        return qml.state()

    return circuit


def _statevectors(circuit, inputs, label):
    start = time.perf_counter()
    states = np.stack(
        [
            np.asarray(circuit(np.asarray(sample, dtype=np.float64)), dtype=np.complex128)
            for sample in inputs
        ],
        axis=0,
    )
    elapsed = time.perf_counter() - start
    if states.shape != (len(inputs), 256):
        raise RuntimeError(f"{label} statevectors have unexpected shape {states.shape}")
    if not np.isfinite(states).all():
        raise RuntimeError(f"{label} statevectors contain non-finite values")
    print(f"Computed {label} statevectors: {states.shape} in {elapsed:.2f}s")
    return states


def _fidelity_matrices(train_states, val_states, test_states):
    train_kernel = np.abs(train_states @ train_states.conj().T) ** 2
    val_kernel = np.abs(val_states @ train_states.conj().T) ** 2
    test_kernel = np.abs(test_states @ train_states.conj().T) ** 2
    train_kernel = np.asarray((train_kernel + train_kernel.T) * 0.5, dtype=np.float64)
    return train_kernel, np.asarray(val_kernel, dtype=np.float64), np.asarray(
        test_kernel,
        dtype=np.float64,
    )


def _tune_kernel_c(train_kernel, val_kernel, y_train, y_val, seeds=SEED_VALUES):
    scores = {}
    for c_value in KERNEL_C_VALUES:
        seed_scores = []
        for seed in seeds:
            classifier = SVC(
                kernel="precomputed",
                C=c_value,
                probability=True,
                class_weight="balanced",
                random_state=seed,
            )
            classifier.fit(train_kernel, y_train)
            val_probs = _score_probabilities(classifier, val_kernel)
            seed_scores.append(
                f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
            )
        scores[c_value] = float(np.mean(seed_scores))
    best_c = max(scores, key=scores.get)
    return best_c, scores


def run_quantum_kernel(data, train_states, val_states, test_states):
    train_kernel, val_kernel, test_kernel = _fidelity_matrices(
        train_states,
        val_states,
        test_states,
    )
    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]
    best_c, tuning_scores = _tune_kernel_c(
        train_kernel,
        val_kernel,
        y_train,
        y_val,
    )
    circuit = _fidelity_feature_map()
    depth, cnot_count, gate_inventory = extract_decomposed_specs(
        circuit,
        np.zeros(8, dtype=np.float64),
    )
    if set(gate_inventory).difference(ELEMENTARY_GATES):
        raise AssertionError(f"Unexpected kernel feature-map gates: {gate_inventory}")

    rows = []
    probabilities_by_seed = {}
    for seed in SEED_VALUES:
        set_seed(seed)
        start = time.perf_counter()
        classifier = SVC(
            kernel="precomputed",
            C=best_c,
            probability=True,
            class_weight="balanced",
            random_state=seed,
        )
        classifier.fit(train_kernel, y_train)
        train_time = time.perf_counter() - start
        val_probs = _score_probabilities(classifier, val_kernel)
        test_probs = _score_probabilities(classifier, test_kernel)
        probabilities_by_seed[seed] = test_probs
        np.save(
            PREDICTIONS / f"ablation_quantum_kernel_8q_seed{seed}.npy",
            test_probs,
        )
        metrics = _metric_values(y_test, test_probs)
        rows.append(
            {
                "model_name": "quantum_kernel_8q",
                "encoding": "two_repetition_iqp_inspired_fidelity",
                "qubits": 8,
                "num_features": 8,
                "C": best_c,
                "seed": seed,
                "val_f1": f1_score(
                    y_val,
                    (val_probs >= 0.5).astype(int),
                    average="macro",
                ),
                **metrics,
                "train_time_sec": train_time,
                "feature_map_depth": depth,
                "feature_map_cnots": cnot_count,
                "overlap_depth": 2 * depth,
                "overlap_cnots": 2 * cnot_count,
                "selected_C_mean_val_f1": tuning_scores[best_c],
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(METRICS / "ablation_quantum_kernel.csv", index=False)
    print(
        f"Quantum fidelity kernel: selected C={best_c}, depth={depth}, "
        f"CNOTs={cnot_count} (overlap estimate {2 * cnot_count})"
    )
    return {
        "frame": frame,
        "probabilities": probabilities_by_seed,
        "train_kernel": train_kernel,
        "val_kernel": val_kernel,
        "test_kernel": test_kernel,
        "best_c": best_c,
    }


def _tune_rbf_top8(X_train, y_train, X_val, y_val, seeds=SEED_VALUES):
    best_params = None
    best_score = -1.0
    for c_value in RBF_C_VALUES:
        for gamma in RBF_GAMMA_VALUES:
            scores = []
            for seed in seeds:
                classifier = SVC(
                    C=c_value,
                    gamma=gamma,
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=seed,
                )
                classifier.fit(X_train, y_train)
                val_probs = _score_probabilities(classifier, X_val)
                scores.append(
                    f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
                )
            mean_score = float(np.mean(scores))
            if mean_score > best_score:
                best_score = mean_score
                best_params = (c_value, gamma)
    if best_params is None:
        raise RuntimeError("Top-8 RBF-SVM validation tuning produced no candidate")
    return best_params, best_score


def save_top8_svm_predictions(data):
    top8 = data["top8_idx"]
    X_train = data["X_train_ang"][:, top8]
    X_val = data["X_val_ang"][:, top8]
    X_test = data["X_test_ang"][:, top8]
    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]
    params, mean_val_f1 = _tune_rbf_top8(X_train, y_train, X_val, y_val)
    expected_rows = pd.read_csv(METRICS / "ablation_top8_control.csv")
    expected_rows = expected_rows[expected_rows["model_name"] == "rbf_svm_top8"]
    if len(expected_rows) != len(SEED_VALUES):
        raise ValueError("Top-8 RBF-SVM control rows do not match the three seeds")

    rows = []
    probabilities = {}
    for seed in SEED_VALUES:
        classifier = SVC(
            C=params[0],
            gamma=params[1],
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=seed,
        )
        classifier.fit(X_train, y_train)
        val_probs = _score_probabilities(classifier, X_val)
        test_probs = _score_probabilities(classifier, X_test)
        probabilities[seed] = test_probs
        np.save(PREDICTIONS / f"ablation_rbf_svm_top8_seed{seed}.npy", test_probs)
        metrics = _metric_values(y_test, test_probs)
        expected = expected_rows[expected_rows["seed"] == seed].iloc[0]
        if abs(metrics["test_f1"] - float(expected["test_f1"])) > 0.00015:
            raise AssertionError(
                f"Recreated Top-8 RBF-SVM seed {seed} does not match the saved control"
            )
        rows.append(
            {
                "model_name": "rbf_svm_top8",
                "seed": seed,
                "val_f1": f1_score(
                    y_val,
                    (val_probs >= 0.5).astype(int),
                    average="macro",
                ),
                **metrics,
            }
        )
    print(
        f"Recreated exact Top-8 RBF-SVM predictions with C={params[0]}, "
        f"gamma={params[1]}, mean validation Macro F1={mean_val_f1:.4f}"
    )
    return pd.DataFrame(rows), probabilities


def _train_mlp_learning_curve(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    seed,
):
    set_seed(seed)
    model = AblationMLP(input_features=8, hidden_features=4)
    optimizer = torch.optim.Adam(model.parameters(), lr=COMMON_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-4,
    )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=compute_pos_weight(y_train))
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    loader = DataLoader(
        TensorDataset(X_train_tensor, y_train_tensor),
        batch_size=COMMON_BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best_val_f1 = -1.0
    best_state = None
    start = time.perf_counter()
    for _ in range(COMMON_EPOCHS):
        model.train()
        for features, targets in loader:
            optimizer.zero_grad()
            loss = criterion(model(features), targets)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(X_val_tensor)).cpu().numpy()
        val_f1 = f1_score(
            y_val,
            (val_probs >= 0.5).astype(int),
            average="macro",
        )
        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
        scheduler.step(val_f1)
    elapsed = time.perf_counter() - start
    if best_state is None:
        raise RuntimeError("Top-8 MLP training produced no validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_probs = torch.sigmoid(model(X_test_tensor)).cpu().numpy().astype(np.float64)
    return (
        float(best_val_f1),
        test_probs,
        float(elapsed),
        sum(parameter.numel() for parameter in model.parameters()),
    )


def _train_multi_readout_seed(data, seed):
    set_seed(seed)
    layers = 3
    weights = torch.nn.Parameter(
        torch.randn((layers, 8, 3), dtype=torch.float32) * 0.1
    )
    readout = torch.nn.Linear(8, 1)
    device = qml.device("default.qubit", wires=8)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(features, circuit_weights):
        for wire in range(8):
            qml.RY(features[..., wire], wires=wire)
        qml.StronglyEntanglingLayers(circuit_weights, wires=range(8))
        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(8))

    def logits(features):
        expectations = torch.stack(circuit(features, weights), dim=-1).to(
            dtype=weights.dtype
        )
        return readout(expectations).squeeze(-1)

    top8 = data["top8_idx"]
    X_train = torch.tensor(data["X_train_ang"][:, top8], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.float32)
    X_val = torch.tensor(data["X_val_ang"][:, top8], dtype=torch.float32)
    X_test = torch.tensor(data["X_test_ang"][:, top8], dtype=torch.float32)
    y_val = data["y_val"]
    y_test = data["y_test"]
    pos_weight = compute_pos_weight(data["y_train"])
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    parameters = [weights, *readout.parameters()]
    optimizer = torch.optim.Adam(parameters, lr=COMMON_LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-4,
    )
    loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=COMMON_BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    best_val_f1 = -1.0
    best_weights = None
    best_readout = None
    start = time.perf_counter()
    for _ in range(COMMON_EPOCHS):
        for features, targets in loader:
            optimizer.zero_grad()
            loss = criterion(logits(features), targets)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            val_probs = torch.sigmoid(logits(X_val)).cpu().numpy()
        val_f1 = f1_score(
            y_val,
            (val_probs >= 0.5).astype(int),
            average="macro",
        )
        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_weights = weights.detach().clone()
            best_readout = {
                name: value.detach().clone()
                for name, value in readout.state_dict().items()
            }
        scheduler.step(val_f1)
    train_time = time.perf_counter() - start
    if best_weights is None or best_readout is None:
        raise RuntimeError("Multi-observable VQC produced no validation checkpoint")
    with torch.no_grad():
        weights.copy_(best_weights)
        readout.load_state_dict(best_readout)
        test_probs = torch.sigmoid(logits(X_test)).cpu().numpy().astype(np.float64)

    np.save(
        PREDICTIONS / f"ablation_angle_8q_multi_z_L3_seed{seed}.npy",
        test_probs,
    )
    metrics = _metric_values(y_test, test_probs)
    depth, cnot_count, gate_inventory = extract_decomposed_specs(
        circuit,
        torch.zeros(1, 8, dtype=torch.float32),
        weights,
    )
    if set(gate_inventory).difference(ELEMENTARY_GATES):
        raise AssertionError(f"Unexpected multi-readout circuit gates: {gate_inventory}")
    return {
        "model_name": "quantum_angle_8q_multi_z",
        "encoding": "angle_8q_multi_z",
        "qubits": 8,
        "num_features": 8,
        "layers": layers,
        "trainable_params": weights.numel() + sum(
            parameter.numel() for parameter in readout.parameters()
        ),
        "circuit_depth": depth,
        "two_qubit_gates": cnot_count,
        "train_time_sec": train_time,
        "seed": seed,
        "val_f1": best_val_f1,
        **metrics,
    }


def run_multi_readout(data):
    rows = [_train_multi_readout_seed(data, seed) for seed in SEED_VALUES]
    frame = pd.DataFrame(rows)
    if set(frame["trainable_params"]) != {81}:
        raise AssertionError("Multi-Z readout must have exactly 81 trainable parameters")
    frame.to_csv(METRICS / "ablation_multi_readout.csv", index=False)
    print("Saved multi-qubit observable readout ablation")
    return frame


def _vqc_for_learning_curve(seed, n_train, X_train, y_train, data):
    set_seed(seed)
    top8 = data["top8_idx"]
    circuit_device = qml.device("default.qubit", wires=8)
    weights = torch.nn.Parameter(
        torch.randn((3, 8, 3), dtype=torch.float32) * 0.1
    )

    @qml.qnode(circuit_device, interface="torch", diff_method="backprop")
    def circuit(features, circuit_weights):
        for wire in range(8):
            qml.RY(features[..., wire], wires=wire)
        qml.StronglyEntanglingLayers(circuit_weights, wires=range(8))
        return qml.expval(qml.PauliZ(0))

    result = train_vqc_seed(
        model_name=f"learning_curve_angle8_n{n_train}",
        layers=3,
        seed=seed,
        circuit=circuit,
        circuit_params=[weights],
        X_train=X_train,
        y_train=y_train,
        X_val=data["X_val_ang"][:, top8],
        y_val=data["y_val"],
        X_test=data["X_test_ang"][:, top8],
        y_test=data["y_test"],
        save_artifacts=False,
    )
    return result


def _learning_row(model_name, n_train, seed, result, num_features=8, qubits=0):
    if model_name == "quantum_angle_8q":
        qubits = 8
        parameters = 74
    elif model_name == "quantum_kernel_8q":
        qubits = 8
        parameters = 0
    elif model_name == "rbf_svm_top8":
        parameters = 0
    else:
        parameters = 41
    return {
        "model_name": model_name,
        "training_size": n_train,
        "seed": seed,
        "num_features": num_features,
        "qubits": qubits,
        "trainable_params": parameters,
        "val_f1": float(result["val_f1"]),
        "test_acc": float(result["test_acc"]),
        "test_f1": float(result["test_f1"]),
        "test_roc_auc": float(result["test_roc_auc"]),
        "train_time_sec": float(result["train_time_sec"]),
    }


def run_learning_curve(data, kernel_result):
    master = pd.read_csv(METRICS / "master_results.csv")
    top8_metrics = pd.read_csv(METRICS / "ablation_top8_control.csv")
    kernel_metrics = kernel_result["frame"]
    top8 = data["top8_idx"]
    rows = []

    for n_train in LEARNING_SIZES:
        if n_train == 1200:
            saved_sources = [
                ("rbf_svm_top8", top8_metrics, None),
                ("param_matched_mlp_top8", top8_metrics, None),
                ("quantum_kernel_8q", kernel_metrics, None),
            ]
            for model_name, frame, _ in saved_sources:
                for seed in SEED_VALUES:
                    metric_row = frame[
                        (frame["model_name"] == model_name)
                        & (frame["seed"] == seed)
                    ].iloc[0]
                    rows.append(
                        _learning_row(
                            model_name,
                            n_train,
                            seed,
                            {
                                "val_f1": metric_row["val_f1"],
                                "test_acc": metric_row["test_acc"],
                                "test_f1": metric_row["test_f1"],
                                "test_roc_auc": metric_row["test_roc_auc"],
                                "train_time_sec": metric_row.get("train_time_sec", 0.0),
                            },
                            num_features=8,
                            qubits=8 if model_name == "quantum_kernel_8q" else 0,
                        )
                    )
            angle_rows = master[
                (master["model_name"] == "quantum_angle_8q")
                & (master["layers"] == 3)
            ]
            for _, metric_row in angle_rows.iterrows():
                rows.append(
                    _learning_row(
                        "quantum_angle_8q",
                        n_train,
                        int(metric_row["seed"]),
                        {
                            "val_f1": metric_row["val_f1"],
                            "test_acc": metric_row["test_acc"],
                            "test_f1": metric_row["test_f1"],
                            "test_roc_auc": metric_row["test_roc_auc"],
                            "train_time_sec": metric_row["train_time_sec"],
                        },
                        num_features=8,
                        qubits=8,
                    )
                )
            continue

        subset_indices, _ = train_test_split(
            np.arange(len(data["y_train"])),
            train_size=n_train,
            stratify=data["y_train"],
            random_state=42,
        )
        subset_indices = np.sort(subset_indices)
        y_train = data["y_train"][subset_indices]
        X_angle = data["X_train_ang"][subset_indices][:, top8]
        X_standard = data["X_train_std"][subset_indices][:, top8]
        X_val_angle = data["X_val_ang"][:, top8]
        X_test_angle = data["X_test_ang"][:, top8]
        X_val_standard = data["X_val_std"][:, top8]
        X_test_standard = data["X_test_std"][:, top8]

        rbf_params, _ = _tune_rbf_top8(
            X_angle,
            y_train,
            X_val_angle,
            data["y_val"],
        )
        for seed in SEED_VALUES:
            classifier = SVC(
                C=rbf_params[0],
                gamma=rbf_params[1],
                kernel="rbf",
                probability=True,
                class_weight="balanced",
                random_state=seed,
            )
            start = time.perf_counter()
            classifier.fit(X_angle, y_train)
            elapsed = time.perf_counter() - start
            val_probs = _score_probabilities(classifier, X_val_angle)
            test_probs = _score_probabilities(classifier, X_test_angle)
            rows.append(
                _learning_row(
                    "rbf_svm_top8",
                    n_train,
                    seed,
                    {
                        "val_f1": f1_score(
                            data["y_val"],
                            (val_probs >= 0.5).astype(int),
                            average="macro",
                        ),
                        **_metric_values(data["y_test"], test_probs),
                        "train_time_sec": elapsed,
                    },
                )
            )

            val_f1, test_probs, elapsed, _ = _train_mlp_learning_curve(
                X_standard,
                y_train,
                X_val_standard,
                data["y_val"],
                X_test_standard,
                data["y_test"],
                seed,
            )
            rows.append(
                _learning_row(
                    "param_matched_mlp_top8",
                    n_train,
                    seed,
                    {
                        "val_f1": val_f1,
                        **_metric_values(data["y_test"], test_probs),
                        "train_time_sec": elapsed,
                    },
                )
            )

        train_kernel = kernel_result["train_kernel"][
            np.ix_(subset_indices, subset_indices)
        ]
        val_kernel = kernel_result["val_kernel"][:, subset_indices]
        test_kernel = kernel_result["test_kernel"][:, subset_indices]
        kernel_c, _ = _tune_kernel_c(
            train_kernel,
            val_kernel,
            y_train,
            data["y_val"],
        )
        for seed in SEED_VALUES:
            classifier = SVC(
                kernel="precomputed",
                C=kernel_c,
                probability=True,
                class_weight="balanced",
                random_state=seed,
            )
            start = time.perf_counter()
            classifier.fit(train_kernel, y_train)
            elapsed = time.perf_counter() - start
            val_probs = _score_probabilities(classifier, val_kernel)
            test_probs = _score_probabilities(classifier, test_kernel)
            rows.append(
                _learning_row(
                    "quantum_kernel_8q",
                    n_train,
                    seed,
                    {
                        "val_f1": f1_score(
                            data["y_val"],
                            (val_probs >= 0.5).astype(int),
                            average="macro",
                        ),
                        **_metric_values(data["y_test"], test_probs),
                        "train_time_sec": elapsed,
                    },
                    qubits=8,
                )
            )

            result = _vqc_for_learning_curve(
                seed,
                n_train,
                X_angle,
                y_train,
                data,
            )
            rows.append(
                _learning_row(
                    "quantum_angle_8q",
                    n_train,
                    seed,
                    result,
                    qubits=8,
                )
            )
        print(f"Completed learning-curve training size N={n_train}")

    frame = pd.DataFrame(rows)
    frame.sort_values(["model_name", "training_size", "seed"], inplace=True)
    frame.to_csv(METRICS / "ablation_learning_curve.csv", index=False)
    return frame


def _prediction_path(model_name, seed, depth=None):
    if model_name == "quantum_kernel_8q":
        filename = f"ablation_quantum_kernel_8q_seed{seed}.npy"
    elif model_name == "quantum_angle_8q_multi_z":
        filename = f"ablation_angle_8q_multi_z_L3_seed{seed}.npy"
    elif model_name == "rbf_svm_top8":
        filename = f"ablation_rbf_svm_top8_seed{seed}.npy"
    else:
        filename = f"{model_name}_L{depth}_seed{seed}.npy"
    return PREDICTIONS / filename


def _model_validation_rows(model_name, master, kernel_frame, multi_frame, top8_frame):
    if model_name in {"quantum_kernel_8q"}:
        frame = kernel_frame
    elif model_name == "quantum_angle_8q_multi_z":
        frame = multi_frame
    elif model_name == "rbf_svm_top8":
        frame = top8_frame[top8_frame["model_name"] == "rbf_svm_top8"]
    else:
        frame = master[master["model_name"] == model_name]
        if model_name.startswith("quantum_"):
            depth = int(
                frame.groupby("layers")["val_f1"].mean().idxmax()
            )
            frame = frame[frame["layers"] == depth]
    return frame


def run_significance(data, kernel_frame, multi_frame, top8_frame):
    master = pd.read_csv(METRICS / "master_results.csv")
    y_test = data["y_test"].astype(np.int64)
    comparisons = [
        ("rbf_svm", "quantum_angle_8q"),
        ("param_matched_mlp", "quantum_angle_8q"),
        ("rbf_svm_top8", "quantum_angle_8q"),
        ("rbf_svm_top8", "quantum_kernel_8q"),
        ("quantum_angle_8q", "quantum_kernel_8q"),
        ("quantum_angle_8q", "quantum_angle_8q_multi_z"),
        ("quantum_angle_8q", "quantum_dense_angle"),
        ("quantum_angle_8q", "quantum_amplitude"),
        ("quantum_angle_8q", "quantum_reuploading"),
        ("rbf_svm", "quantum_reuploading"),
        ("param_matched_mlp", "quantum_reuploading"),
    ]
    display_names = {
        "quantum_angle_8q": "quantum_angle_8q_L3",
        "quantum_angle_8q_multi_z": "quantum_angle_8q_multi_z_L3",
        "quantum_dense_angle": "quantum_dense_angle_L3",
        "quantum_amplitude": "quantum_amplitude_best_depth",
        "quantum_reuploading": "quantum_reuploading_best_depth",
    }
    rng = np.random.default_rng(42)
    n_resamples = 2000
    rows = []
    probability_cache = {}
    metrics_cache = {}

    def model_data(model_name):
        if model_name in probability_cache:
            return probability_cache[model_name], metrics_cache[model_name]
        if model_name in {"quantum_kernel_8q", "quantum_angle_8q_multi_z", "rbf_svm_top8"}:
            frame = _model_validation_rows(
                model_name,
                master,
                kernel_frame,
                multi_frame,
                top8_frame,
            )
            depth = None
        else:
            frame = _model_validation_rows(
                model_name,
                master,
                kernel_frame,
                multi_frame,
                top8_frame,
            )
            if model_name.startswith("quantum_"):
                depth = int(frame["layers"].iloc[0])
            else:
                depth = 0
        frame = frame.sort_values("seed")
        seed_probabilities = []
        seed_test_f1 = []
        for seed in SEED_VALUES:
            path = _prediction_path(model_name, seed, depth)
            probs = np.load(path).astype(np.float64)
            if probs.shape != y_test.shape or not np.isfinite(probs).all():
                raise ValueError(f"Invalid saved predictions for {model_name}, seed {seed}")
            seed_probabilities.append(probs)
            seed_test_f1.append(
                f1_score(
                    y_test,
                    (probs >= 0.5).astype(int),
                    average="macro",
                )
            )
        probabilities = np.stack(seed_probabilities, axis=0)
        ensemble = probabilities.mean(axis=0)
        val_values = frame["val_f1"].to_numpy(dtype=float)
        record = {
            "ensemble_probabilities": ensemble,
            "val_f1_mean": float(np.mean(val_values)),
            "seed_test_f1_mean": float(np.mean(seed_test_f1)),
            "seed_test_f1s": seed_test_f1,
            "ensemble_f1": float(
                f1_score(y_test, (ensemble >= 0.5).astype(int), average="macro")
            ),
        }
        probability_cache[model_name] = ensemble
        metrics_cache[model_name] = record
        return ensemble, record

    for model_a, model_b in comparisons:
        probs_a, metrics_a = model_data(model_a)
        probs_b, metrics_b = model_data(model_b)
        ensemble_pred_a = (probs_a >= 0.5).astype(np.int64)
        ensemble_pred_b = (probs_b >= 0.5).astype(np.int64)
        observed_delta = metrics_a["ensemble_f1"] - metrics_b["ensemble_f1"]
        bootstrap_deltas = np.empty(n_resamples, dtype=np.float64)
        for index in range(n_resamples):
            sampled = rng.integers(0, len(y_test), size=len(y_test))
            bootstrap_deltas[index] = f1_score(
                y_test[sampled],
                ensemble_pred_a[sampled],
                average="macro",
            ) - f1_score(
                y_test[sampled],
                ensemble_pred_b[sampled],
                average="macro",
            )
        ci_low, ci_high = np.percentile(bootstrap_deltas, [2.5, 97.5])
        p_bootstrap = (
            1.0
            + np.sum(np.abs(bootstrap_deltas - observed_delta) >= abs(observed_delta))
        ) / (n_resamples + 1.0)

        a_correct = ensemble_pred_a == y_test
        b_correct = ensemble_pred_b == y_test
        discordant_a = int(np.sum(a_correct & ~b_correct))
        discordant_b = int(np.sum(~a_correct & b_correct))
        discordant_total = discordant_a + discordant_b
        if discordant_total:
            chi_square = (
                max(abs(discordant_a - discordant_b) - 1, 0) ** 2
                / discordant_total
            )
            p_chi_square = float(chi2.sf(chi_square, 1))
            p_exact = float(
                binomtest(
                    discordant_a,
                    n=discordant_total,
                    p=0.5,
                    alternative="two-sided",
                ).pvalue
            )
        else:
            chi_square = 0.0
            p_chi_square = 1.0
            p_exact = 1.0

        rows.append(
            {
                "comparison": f"{model_a}_vs_{model_b}",
                "model_a": display_names.get(model_a, model_a),
                "model_b": display_names.get(model_b, model_b),
                "n_test": len(y_test),
                "bootstrap_resamples": n_resamples,
                "delta_f1_a_minus_b": observed_delta,
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "p_two_sided_bootstrap": float(p_bootstrap),
                "mcnemar_a_only_correct": discordant_a,
                "mcnemar_b_only_correct": discordant_b,
                "mcnemar_chi2_cc": float(chi_square),
                "mcnemar_p_chi2_cc": p_chi_square,
                "mcnemar_p_exact_binomial": p_exact,
                "val_f1_a_mean": metrics_a["val_f1_mean"],
                "val_f1_b_mean": metrics_b["val_f1_mean"],
                "seed_test_f1_a_mean": metrics_a["seed_test_f1_mean"],
                "seed_test_f1_b_mean": metrics_b["seed_test_f1_mean"],
                "ensemble_test_f1_a": metrics_a["ensemble_f1"],
                "ensemble_test_f1_b": metrics_b["ensemble_f1"],
                "generalization_gap_a": (
                    metrics_a["val_f1_mean"] - metrics_a["seed_test_f1_mean"]
                ),
                "generalization_gap_b": (
                    metrics_b["val_f1_mean"] - metrics_b["seed_test_f1_mean"]
                ),
                "per_seed_test_f1_a": json.dumps(metrics_a["seed_test_f1s"]),
                "per_seed_test_f1_b": json.dumps(metrics_b["seed_test_f1s"]),
            }
        )

    frame = pd.DataFrame(rows)
    frame.to_csv(METRICS / "ablation_significance.csv", index=False)
    print(f"Saved paired-bootstrap and McNemar results ({len(frame)} comparisons)")
    return frame


def _mean_std(frame, group_keys, metric):
    grouped = frame.groupby(group_keys)[metric].agg(["mean", "std"]).reset_index()
    grouped["std"] = grouped["std"].fillna(0.0)
    return grouped


def save_figure6(top8_frame, multi_frame, kernel_frame, learning_frame):
    master = pd.read_csv(METRICS / "master_results.csv")
    top8_frame = pd.read_csv(METRICS / "ablation_top8_control.csv")
    selected_core = {}
    for model_name in ("quantum_angle_8q",):
        family = master[master["model_name"] == model_name]
        selected_depth = int(family.groupby("layers")["val_f1"].mean().idxmax())
        selected_core[model_name] = family[family["layers"] == selected_depth]

    metric_frames = [
        (
            "Top-8 RBF-SVM",
            top8_frame[top8_frame["model_name"] == "rbf_svm_top8"],
        ),
        (
            "Top-8 MLP",
            top8_frame[top8_frame["model_name"] == "param_matched_mlp_top8"],
        ),
        ("8q VQC, Z0", selected_core["quantum_angle_8q"]),
        ("8q VQC, 8 x Z", multi_frame),
        ("8q fidelity kernel", kernel_frame),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    positions = np.arange(len(metric_frames))
    width = 0.36
    f1_means = []
    f1_stds = []
    auc_means = []
    auc_stds = []
    labels = []
    for label, frame in metric_frames:
        labels.append(label)
        f1_means.append(float(frame["test_f1"].mean()))
        f1_stds.append(float(frame["test_f1"].std(ddof=1)) if len(frame) > 1 else 0.0)
        auc_means.append(float(frame["test_roc_auc"].mean()))
        auc_stds.append(
            float(frame["test_roc_auc"].std(ddof=1)) if len(frame) > 1 else 0.0
        )
    axes[0].bar(
        positions - width / 2,
        f1_means,
        width,
        yerr=f1_stds,
        capsize=3,
        label="Macro F1",
        color="#2367A8",
    )
    axes[0].bar(
        positions + width / 2,
        auc_means,
        width,
        yerr=auc_stds,
        capsize=3,
        label="ROC-AUC",
        color="#E18727",
    )
    axes[0].set_xticks(positions, labels, rotation=18, ha="right")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Test score (mean +/- standard deviation)")
    axes[0].set_title("Kernel, Readout, and Top-8 Controls")
    axes[0].legend(frameon=False)
    axes[0].grid(axis="y", alpha=0.2)

    colors = {
        "rbf_svm_top8": "#2367A8",
        "param_matched_mlp_top8": "#E18727",
        "quantum_kernel_8q": "#3A8C67",
        "quantum_angle_8q": "#9B4F96",
    }
    display = {
        "rbf_svm_top8": "Top-8 RBF-SVM",
        "param_matched_mlp_top8": "Top-8 MLP",
        "quantum_kernel_8q": "Quantum fidelity kernel",
        "quantum_angle_8q": "8q angle VQC",
    }
    for model_name, family in learning_frame.groupby("model_name"):
        summary = _mean_std(family, ["training_size"], "test_f1")
        axes[1].plot(
            summary["training_size"],
            summary["mean"],
            marker="o",
            linewidth=2,
            color=colors[model_name],
            label=display[model_name],
        )
        axes[1].fill_between(
            summary["training_size"].to_numpy(dtype=float),
            (summary["mean"] - summary["std"]).to_numpy(dtype=float),
            (summary["mean"] + summary["std"]).to_numpy(dtype=float),
            color=colors[model_name],
            alpha=0.12,
        )
    axes[1].set_xticks(LEARNING_SIZES)
    axes[1].set_xlabel("Training set size N")
    axes[1].set_ylabel("Test Macro F1")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].set_title("Low-Data Learning Curve")
    axes[1].legend(frameon=False, fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.suptitle("Q//Horizon: Quantum and Classical Diagnostic Ablations", fontsize=15)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(
        ROOT / "figures" / "fig6_kernel_readout_and_learning_curve.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main():
    os.chdir(ROOT)
    METRICS.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    (ROOT / "figures").mkdir(parents=True, exist_ok=True)
    with np.load(ROOT / "data" / "processed" / "data_splits.npz", allow_pickle=True) as split:
        data = {key: split[key].copy() for key in split.files}
    kernel_path = METRICS / "ablation_quantum_kernel.csv"
    multi_path = METRICS / "ablation_multi_readout.csv"
    learning_path = METRICS / "ablation_learning_curve.csv"
    kernel_frame = _load_existing_frame(
        kernel_path,
        3,
        {"quantum_kernel_8q"},
    )
    multi_frame = _load_existing_frame(
        multi_path,
        3,
        {"quantum_angle_8q_multi_z"},
    )
    learning_frame = _load_existing_frame(
        learning_path,
        48,
        {
            "rbf_svm_top8",
            "param_matched_mlp_top8",
            "quantum_kernel_8q",
            "quantum_angle_8q",
        },
    )
    top8_frame = pd.read_csv(METRICS / "ablation_top8_control.csv")

    top8_predictions_exist = all(
        _prediction_path("rbf_svm_top8", seed).is_file()
        for seed in SEED_VALUES
    )
    if not top8_predictions_exist:
        top8_frame, _ = save_top8_svm_predictions(data)

    kernel_result = None
    if kernel_frame is None or learning_frame is None:
        top8 = data["top8_idx"]
        train_states = _statevectors(
            _fidelity_feature_map(),
            data["X_train_ang"][:, top8],
            "training",
        )
        val_states = _statevectors(
            _fidelity_feature_map(),
            data["X_val_ang"][:, top8],
            "validation",
        )
        test_states = _statevectors(
            _fidelity_feature_map(),
            data["X_test_ang"][:, top8],
            "test",
        )
        if kernel_frame is None:
            kernel_result = run_quantum_kernel(
                data,
                train_states,
                val_states,
                test_states,
            )
            kernel_frame = kernel_result["frame"]
        else:
            train_kernel, val_kernel, test_kernel = _fidelity_matrices(
                train_states,
                val_states,
                test_states,
            )
            kernel_result = {
                "frame": kernel_frame,
                "train_kernel": train_kernel,
                "val_kernel": val_kernel,
                "test_kernel": test_kernel,
            }
    if kernel_result is None:
        kernel_result = {"frame": kernel_frame}

    if multi_frame is None:
        multi_frame = run_multi_readout(data)
    if learning_frame is None:
        learning_frame = run_learning_curve(data, kernel_result)

    run_significance(data, kernel_frame, multi_frame, top8_frame)
    save_figure6(top8_frame, multi_frame, kernel_frame, learning_frame)
    print("Saved all four winning ablations and figures/fig6_kernel_readout_and_learning_curve.png")


if __name__ == "__main__":
    main()
