"""Gold-tier classical and NISQ ablation suite."""

import copy
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

try:
    from src.quantum_utils import (
        COMMON_BATCH_SIZE,
        COMMON_EPOCHS,
        COMMON_LR,
        ELEMENTARY_GATES,
        SEEDS,
        compute_pos_weight,
        set_seed,
    )
except ModuleNotFoundError:
    from quantum_utils import (
        COMMON_BATCH_SIZE,
        COMMON_EPOCHS,
        COMMON_LR,
        ELEMENTARY_GATES,
        SEEDS,
        compute_pos_weight,
        set_seed,
    )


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


class AblationMLP(torch.nn.Module):
    def __init__(self, input_features: int, hidden_features: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_features, hidden_features),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_features, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def train_mlp(
    name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hidden_features: int,
    seed: int,
) -> dict:
    set_seed(seed)
    model = AblationMLP(X_train.shape[1], hidden_features)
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
        val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = copy.deepcopy(model.state_dict())
        scheduler.step(val_f1)
    elapsed = time.perf_counter() - start
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        test_probs = torch.sigmoid(model(X_test_tensor)).cpu().numpy().astype(np.float64)
    predictions = (test_probs >= 0.5).astype(int)
    return {
        "model_name": name,
        "model_type": "ablation",
        "encoding": "top8_mi" if X_train.shape[1] == 8 else "standard",
        "qubits": 0,
        "num_features": X_train.shape[1],
        "layers": 0,
        "trainable_params": sum(parameter.numel() for parameter in model.parameters()),
        "circuit_depth": 0,
        "two_qubit_gates": 0,
        "train_time_sec": round(elapsed, 4),
        "seed": seed,
        "val_f1": round(best_val_f1, 4),
        "test_acc": round(accuracy_score(y_test, predictions), 4),
        "test_f1": round(f1_score(y_test, predictions, average="macro"), 4),
        "test_roc_auc": round(roc_auc_score(y_test, test_probs), 4),
    }


def run_top8_controls() -> pd.DataFrame:
    output_path = "results/metrics/ablation_top8_control.csv"
    if os.path.exists(output_path):
        return pd.read_csv(output_path)

    data = np.load("data/processed/data_splits.npz", allow_pickle=True)
    top8 = data["top8_idx"]
    X_train_full = data["X_train_std"]
    X_val_full = data["X_val_std"]
    X_test_full = data["X_test_std"]
    X_train_ang = data["X_train_ang"][:, top8]
    X_val_ang = data["X_val_ang"][:, top8]
    X_test_ang = data["X_test_ang"][:, top8]
    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    rows = []
    best_params = None
    best_val = -1.0
    for c_value in [0.1, 1.0, 10.0, 50.0]:
        for gamma in ["scale", 0.01, 0.05, 0.1, 0.5]:
            scores = []
            for seed in SEEDS:
                set_seed(seed)
                clf = SVC(
                    C=c_value,
                    gamma=gamma,
                    kernel="rbf",
                    probability=True,
                    class_weight="balanced",
                    random_state=seed,
                )
                clf.fit(X_train_ang, y_train)
                probs = clf.predict_proba(X_val_ang)[:, 1]
                scores.append(f1_score(y_val, (probs >= 0.5).astype(int), average="macro"))
            mean_score = float(np.mean(scores))
            if mean_score > best_val:
                best_val = mean_score
                best_params = (c_value, gamma)

    for seed in SEEDS:
        set_seed(seed)
        start = time.perf_counter()
        clf = SVC(
            C=best_params[0],
            gamma=best_params[1],
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_train_ang, y_train)
        elapsed = time.perf_counter() - start
        val_probs = clf.predict_proba(X_val_ang)[:, 1]
        val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
        test_probs = clf.predict_proba(X_test_ang)[:, 1].astype(np.float64)
        predictions = (test_probs >= 0.5).astype(int)
        rows.append({
            "model_name": "rbf_svm_top8",
            "model_type": "ablation",
            "encoding": "top8_mi",
            "qubits": 0,
            "num_features": 8,
            "layers": 0,
            "trainable_params": int(clf.support_vectors_.shape[0]),
            "circuit_depth": 0,
            "two_qubit_gates": 0,
            "train_time_sec": round(elapsed, 4),
            "seed": seed,
            "val_f1": round(val_f1, 4),
            "test_acc": round(accuracy_score(y_test, predictions), 4),
            "test_f1": round(f1_score(y_test, predictions, average="macro"), 4),
            "test_roc_auc": round(roc_auc_score(y_test, test_probs), 4),
        })

    for seed in SEEDS:
        rows.append(
            train_mlp(
                "param_matched_mlp_top8",
                X_train_full[:, top8],
                y_train,
                X_val_full[:, top8],
                y_val,
                X_test_full[:, top8],
                y_test,
                4,
                seed,
            )
        )
        rows.append(
            train_mlp(
                "mlp_capacity_79p",
                X_train_full,
                y_train,
                X_val_full,
                y_val,
                X_test_full,
                y_test,
                6,
                seed,
            )
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(output_path, index=False)
    return frame


def decomposed_operations(circuit, sample_x, *parameters):
    tape = qml.tape.make_qscript(circuit.func)(sample_x, *parameters)
    tapes, _ = qml.transforms.decompose(
        tape,
        gate_set=ELEMENTARY_GATES,
    )
    tape = tapes[0]
    operations = []
    for operation in tape.operations:
        if operation.name not in ELEMENTARY_GATES:
            raise AssertionError(f"High-level operation remains: {operation.name}")
        operations.append(operation)
    return operations


def execute_noisy_operations(
    operations,
    device,
    p: float,
    scale: torch.Tensor,
    bias: torch.Tensor,
) -> float:
    noisy_operations = []
    for operation in operations:
        noisy_operations.append(operation)
        if operation.name == "CNOT" and p > 0.0:
            wires = operation.wires.tolist()
            noisy_operations.append(qml.DepolarizingChannel(p, wires=wires[0]))
            noisy_operations.append(qml.DepolarizingChannel(p, wires=wires[1]))
    tape = qml.tape.QuantumScript(
        noisy_operations,
        [qml.expval(qml.PauliZ(0))],
    )
    expectation = device.execute(tape)
    logit = float(scale.detach().cpu().item()) * float(expectation) + float(
        bias.detach().cpu().item()
    )
    return float(1.0 / (1.0 + np.exp(-logit)))


def run_noise_ablation() -> pd.DataFrame:
    data = np.load("data/processed/data_splits.npz", allow_pickle=True)
    y_test = data["y_test"]
    indices, _ = train_test_split(
        np.arange(len(y_test)),
        train_size=150,
        stratify=y_test,
        random_state=42,
    )
    indices = np.sort(indices)
    master = pd.read_csv("results/metrics/master_results.csv")
    quantum = master[master["model_type"] == "quantum"]
    depths = (
        quantum.groupby(["model_name", "layers"], as_index=False)["val_f1"].mean()
        .loc[
            lambda frame: frame.groupby("model_name")["val_f1"].idxmax()
        ]
        .set_index("model_name")["layers"]
        .astype(int)
        .to_dict()
    )
    rows = []
    selected_models = [
        ("quantum_angle_8q", 8, None, None),
        ("quantum_amplitude", 4, None, None),
        ("quantum_reuploading", 4, 2, 100),
    ]
    for name, qubits, selected_layers, selected_seed in selected_models:
        layers = selected_layers if selected_layers is not None else depths[name]
        family = master[
            (master["model_name"] == name)
            & (master["layers"] == layers)
        ]
        if selected_seed is None:
            best_row = family.loc[family["val_f1"].idxmax()]
        else:
            best_row = family[family["seed"] == selected_seed].iloc[0]
        checkpoint_path = (
            f"results/models/{name}_L{layers}_seed{int(best_row['seed'])}.pt"
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        weights = checkpoint["weights"]

        if name == "quantum_angle_8q":
            top8 = data["top8_idx"]
            X_test = data["X_test_ang"][:, top8]
            device = qml.device("default.qubit", wires=8)
            @qml.qnode(device, interface="torch", diff_method="backprop")
            def circuit(features, circuit_weights):
                for wire in range(8):
                    qml.RY(features[..., wire], wires=wire)
                qml.StronglyEntanglingLayers(circuit_weights, wires=range(8))
                return qml.expval(qml.PauliZ(0))
        elif name == "quantum_dense_angle":
            X_test = data["X_test_ang"]
            device = qml.device("default.qubit", wires=6)
            @qml.qnode(device, interface="torch", diff_method="backprop")
            def circuit(features, circuit_weights):
                for wire in range(6):
                    qml.RY(features[..., wire], wires=wire)
                for wire in range(5):
                    qml.RZ(features[..., 6 + wire], wires=wire)
                qml.StronglyEntanglingLayers(circuit_weights, wires=range(6))
                return qml.expval(qml.PauliZ(0))
        elif name == "quantum_reuploading":
            X_test = data["X_test_ang"]
            input_scale = checkpoint["input_scale"]
            device = qml.device("default.qubit", wires=4)
            @qml.qnode(device, interface="torch", diff_method="backprop")
            def circuit(features, circuit_weights, circuit_input_scale):
                for block in range(layers):
                    for wire in range(4):
                        qml.RY(
                            circuit_input_scale[block, wire] * features[..., wire],
                            wires=wire,
                        )
                    for wire in range(4):
                        qml.RZ(
                            circuit_input_scale[block, 4 + wire] * features[..., 4 + wire],
                            wires=wire,
                        )
                    for wire in range(3):
                        qml.RX(
                            circuit_input_scale[block, 8 + wire] * features[..., 8 + wire],
                            wires=wire,
                        )
                    qml.StronglyEntanglingLayers(
                        circuit_weights[block:block + 1],
                        wires=range(4),
                    )
                return qml.expval(qml.PauliZ(0))
        else:
            X_test = data["X_test_std"]
            device = qml.device("default.qubit", wires=4)
            @qml.qnode(device, interface="torch", diff_method="backprop")
            def circuit(features, circuit_weights):
                qml.AmplitudeEmbedding(
                    features,
                    wires=range(4),
                    pad_with=0.0,
                    normalize=True,
                )
                qml.StronglyEntanglingLayers(circuit_weights, wires=range(4))
                return qml.expval(qml.PauliZ(0))

        mixed_device = qml.device("default.mixed", wires=qubits)
        cnot_count = int(family.iloc[0]["two_qubit_gates"])
        operation_sequences = []
        for sample_index in indices:
            sample = torch.tensor(X_test[sample_index], dtype=torch.float32)
            if name == "quantum_reuploading":
                operation_sequences.append(
                    decomposed_operations(circuit, sample, weights, input_scale)
                )
            else:
                operation_sequences.append(decomposed_operations(circuit, sample, weights))

        for p in [0.0, 0.005, 0.01, 0.02, 0.05]:
            probs = []
            for operations in operation_sequences:
                probs.append(
                    execute_noisy_operations(
                        operations,
                        mixed_device,
                        p,
                        checkpoint["scale"],
                        checkpoint["bias"],
                    )
                )
            probs = np.asarray(probs, dtype=np.float64)
            predictions = (probs >= 0.5).astype(int)
            y_subset = y_test[indices]
            row = {
                "model_name": name,
                "layers": layers,
                "seed": int(best_row["seed"]),
                "p": p,
                "n_eval_samples": len(indices),
                "two_qubit_gates": cnot_count,
                "test_acc": accuracy_score(y_subset, predictions),
                "test_f1": f1_score(y_subset, predictions, average="macro"),
                "test_roc_auc": roc_auc_score(y_subset, probs),
            }
            rows.append(row)

            if p == 0.0:
                saved_probs = np.load(
                    f"results/predictions/{name}_L{layers}_seed{int(best_row['seed'])}.npy"
                )
                np.testing.assert_allclose(
                    probs,
                    saved_probs[indices],
                    atol=1e-4,
                    rtol=0.0,
                    err_msg=f"p=0 decomposition mismatch for {name}",
                )

    frame = pd.DataFrame(rows)
    frame.to_csv("results/metrics/ablation_nisq_noise.csv", index=False)
    return frame


def save_ablation_figure(
    top8_frame: pd.DataFrame,
    noise_frame: pd.DataFrame,
    master: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in ["quantum_angle_8q", "quantum_amplitude", "quantum_reuploading"]:
        frame = noise_frame[noise_frame["model_name"] == name]
        cnot_count = int(frame["two_qubit_gates"].iloc[0])
        axes[0].plot(
            frame["p"],
            frame["test_f1"],
            marker="o",
            label=f"{name} ({cnot_count} CNOTs)",
        )
    axes[0].set_xlabel("Two-Qubit CNOT Depolarizing Error Rate p")
    axes[0].set_ylabel("Test Macro F1")
    axes[0].set_title("NISQ Noise Stress Test")
    axes[0].legend()

    paired_metrics = [
        ("rbf_svm", "rbf_svm_top8"),
        ("param_matched_mlp", "param_matched_mlp_top8"),
        ("mlp_capacity_79p", None),
    ]
    x_positions = np.arange(len(paired_metrics) + 1)
    width = 0.34
    for index, (full_name, top8_name) in enumerate(paired_metrics):
        if full_name == "mlp_capacity_79p":
            full_rows = top8_frame[top8_frame["model_name"] == full_name]
        else:
            full_rows = master[master["model_name"] == full_name]
        full_mean = full_rows["test_f1"].mean()
        if top8_name is None:
            axes[1].bar(
                x_positions[index],
                full_mean,
                width,
                color="steelblue",
            )
        else:
            axes[1].bar(
                x_positions[index] - width / 2,
                full_mean,
                width,
                label="11 features" if index == 0 else None,
                color="steelblue",
            )
            top8_rows = top8_frame[top8_frame["model_name"] == top8_name]
            axes[1].bar(
                x_positions[index] + width / 2,
                top8_rows["test_f1"].mean(),
                width,
                label="Top-8 MI" if index == 0 else None,
                color="darkorange",
            )
    quantum = master[
        (master["model_name"] == "quantum_angle_8q")
        & (master["layers"] == 3)
    ]
    axes[1].bar(
        x_positions[-1],
        quantum["test_f1"].mean(),
        width,
        label="Quantum top-8",
        color="seagreen",
    )
    axes[1].set_xticks(x_positions, ["RBF-SVM", "40-param MLP", "79-param MLP", "8q VQC"])
    axes[1].set_ylabel("Test Macro F1")
    axes[1].set_title("Top-8 MI Classical and Capacity Controls")
    axes[1].legend(fontsize=8)
    axes[0].set_title("CNOT Depolarizing Noise (n=150 stratified)")
    fig.tight_layout()
    fig.savefig(
        "figures/fig5_nisq_noise_and_ablations.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def main() -> None:
    os.makedirs("results/predictions", exist_ok=True)
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("figures", exist_ok=True)
    top8_frame = run_top8_controls()
    noise_frame = run_noise_ablation()
    master = pd.read_csv("results/metrics/master_results.csv")
    save_ablation_figure(top8_frame, noise_frame, master)
    print("Saved ablation_top8_control.csv")
    print("Saved ablation_nisq_noise.csv")
    print("Saved fig5_nisq_noise_and_ablations.png")


if __name__ == "__main__":
    main()
