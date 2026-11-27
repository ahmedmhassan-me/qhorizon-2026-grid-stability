"""Aggregate metrics and generate publication figures."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pennylane as qml
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve

try:
    from src.quantum_utils import METRIC_COLUMNS, save_circuit_diagram
except ModuleNotFoundError:
    from quantum_utils import METRIC_COLUMNS, save_circuit_diagram


CORE_CSVS = [
    "results/metrics/classical_baselines.csv",
    "results/metrics/quantum_angle_8q.csv",
    "results/metrics/quantum_dense_angle.csv",
    "results/metrics/quantum_amplitude.csv",
    "results/metrics/quantum_reuploading.csv",
]


def best_quantum_depth(quantum: pd.DataFrame) -> dict[str, int]:
    means = quantum.groupby(["model_name", "layers"], as_index=False)["val_f1"].mean()
    indices = means.groupby("model_name")["val_f1"].idxmax()
    return means.loc[indices].set_index("model_name")["layers"].astype(int).to_dict()


def exact_prediction_path(row: pd.Series) -> str:
    path = (
        "results/predictions/"
        f"{row['model_name']}_L{int(row['layers'])}_seed{int(row['seed'])}.npy"
    )
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def save_selected_circuits(depths: dict[str, int]) -> None:
    data = np.load("data/processed/data_splits.npz", allow_pickle=True)
    top8 = data["top8_idx"]
    configurations = [
        ("quantum_angle_8q", 8, depths["quantum_angle_8q"], 8, top8),
        ("quantum_dense_angle", 6, depths["quantum_dense_angle"], 11, None),
        ("quantum_amplitude", 4, depths["quantum_amplitude"], 11, None),
        ("quantum_reuploading", 4, depths["quantum_reuploading"], 11, None),
    ]
    for name, qubits, layers, num_features, selected in configurations:
        family = depths.keys()
        if name not in family:
            continue
        device = qml.device("default.qubit", wires=qubits)
        if name == "quantum_angle_8q":
            weights = torch.nn.Parameter(torch.zeros((layers, 8, 3), dtype=torch.float32))
            @qml.qnode(device, interface="torch", diff_method="backprop")
            def circuit(features, circuit_weights):
                for wire in range(8):
                    qml.RY(features[..., wire], wires=wire)
                qml.StronglyEntanglingLayers(circuit_weights, wires=range(8))
                return qml.expval(qml.PauliZ(0))
            sample = torch.zeros(8, dtype=torch.float32)
        elif name == "quantum_dense_angle":
            weights = torch.nn.Parameter(torch.zeros((layers, 6, 3), dtype=torch.float32))
            @qml.qnode(device, interface="torch", diff_method="backprop")
            def circuit(features, circuit_weights):
                for wire in range(6):
                    qml.RY(features[..., wire], wires=wire)
                for wire in range(5):
                    qml.RZ(features[..., 6 + wire], wires=wire)
                qml.StronglyEntanglingLayers(circuit_weights, wires=range(6))
                return qml.expval(qml.PauliZ(0))
            sample = torch.zeros(11, dtype=torch.float32)
        elif name == "quantum_amplitude":
            weights = torch.nn.Parameter(torch.zeros((layers, 4, 3), dtype=torch.float32))
            @qml.qnode(device, interface="torch", diff_method="backprop")
            def circuit(features, circuit_weights):
                qml.AmplitudeEmbedding(features, wires=range(4), pad_with=0.0, normalize=True)
                qml.StronglyEntanglingLayers(circuit_weights, wires=range(4))
                return qml.expval(qml.PauliZ(0))
            sample = torch.zeros(11, dtype=torch.float32)
        else:
            weights = torch.nn.Parameter(torch.zeros((layers, 4, 3), dtype=torch.float32))
            input_scale = torch.nn.Parameter(torch.ones((layers, 11), dtype=torch.float32))
            @qml.qnode(device, interface="torch", diff_method="backprop")
            def circuit(features, circuit_weights, circuit_input_scale):
                for block in range(layers):
                    for wire in range(4):
                        qml.RY(circuit_input_scale[block, wire] * features[..., wire], wires=wire)
                    for wire in range(4):
                        qml.RZ(circuit_input_scale[block, 4 + wire] * features[..., 4 + wire], wires=wire)
                    for wire in range(3):
                        qml.RX(circuit_input_scale[block, 8 + wire] * features[..., 8 + wire], wires=wire)
                    qml.StronglyEntanglingLayers(circuit_weights[block:block + 1], wires=range(4))
                return qml.expval(qml.PauliZ(0))
            sample = torch.zeros(11, dtype=torch.float32)
            save_circuit_diagram(
                circuit,
                sample,
                weights,
                input_scale,
                out_path=f"figures/circuit_{name}.png",
            )
            continue
        save_circuit_diagram(
            circuit,
            sample,
            weights,
            out_path=f"figures/circuit_{name}.png",
        )


def main() -> None:
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    frames = [pd.read_csv(path) for path in CORE_CSVS]
    master = pd.concat(frames, ignore_index=True)
    master = master[METRIC_COLUMNS]
    if len(master) != 42:
        raise AssertionError(f"master_results.csv requires 42 rows, got {len(master)}")
    master.to_csv("results/metrics/master_results.csv", index=False)

    quantum = master[master["model_type"] == "quantum"].copy()
    classical = master[master["model_type"] == "classical"].copy()
    quantum_depths = best_quantum_depth(quantum)
    save_selected_circuits(quantum_depths)

    plt.style.use("ggplot")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, group in quantum.groupby("model_name"):
        grouped = group.groupby("layers")[["test_f1", "circuit_depth", "two_qubit_gates"]].mean()
        axes[0].plot(grouped["circuit_depth"], grouped["test_f1"], marker="o", label=name)
        axes[1].plot(grouped["two_qubit_gates"], grouped["test_f1"], marker="o", label=name)
    axes[0].set_title("Test Macro F1 vs. Decomposed Depth")
    axes[1].set_title("Test Macro F1 vs. Decomposed 2-Qubit Gates")
    axes[0].set_xlabel("Decomposed Circuit Depth")
    axes[1].set_xlabel("Decomposed 2-Qubit Gates")
    axes[0].set_ylabel("Test Macro F1")
    axes[1].set_ylabel("Test Macro F1")
    reference_scores = [
        ("rbf_svm", 0.9155, "#1f77b4"),
        ("param_matched_mlp", 0.7940, "#2ca02c"),
        ("logistic_regression", 0.7708, "#333333"),
    ]
    for axis in axes:
        for name, score, color in reference_scores:
            axis.axhline(
                score,
                linestyle="--",
                linewidth=1,
                color=color,
                label=f"{name} ({score:.4f})",
            )
        axis.set_ylim(0.50, 0.96)
        axis.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/fig1_f1_vs_depth_gates.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    selected = []
    for name in ["logistic_regression", "rbf_svm", "random_forest", "param_matched_mlp"]:
        rows = classical[classical["model_name"] == name]
        selected.append((name, rows))
    for name in quantum["model_name"].drop_duplicates():
        layer = quantum_depths[name]
        selected.append(
            (
                f"{name} (L={int(layer)})",
                quantum[
                    (quantum["model_name"] == name)
                    & (quantum["layers"] == layer)
                ],
            )
        )

    labels = [item[0] for item in selected]
    f1_values = [item[1]["test_f1"].mean() for item in selected]
    f1_std = [item[1]["test_f1"].std() for item in selected]
    auc_values = [item[1]["test_roc_auc"].mean() for item in selected]
    auc_std = [item[1]["test_roc_auc"].std() for item in selected]
    x = np.arange(len(labels))
    width = 0.36
    fig, axis = plt.subplots(figsize=(13, 6))
    axis.bar(
        x - width / 2,
        f1_values,
        width,
        yerr=f1_std,
        capsize=3,
        label="Test Macro F1",
    )
    axis.bar(
        x + width / 2,
        auc_values,
        width,
        yerr=auc_std,
        capsize=3,
        label="Test ROC-AUC",
    )
    axis.set_xticks(x, labels, rotation=35, ha="right")
    axis.set_ylabel("Score")
    axis.set_title("3-Seed Model Comparison")
    axis.set_ylim(0, 1.05)
    axis.legend()
    fig.tight_layout()
    fig.savefig("figures/fig2_model_comparison_bar.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    runtime_rows = []
    for name, rows in selected:
        runtime_rows.append((name, rows["train_time_sec"].mean(), rows["test_f1"].mean()))
    fig, axis = plt.subplots(figsize=(9, 6))
    for label, runtime, f1_value in runtime_rows:
        axis.scatter(runtime, f1_value)
        annotation = (
            {"xytext": (8, -2), "ha": "left"}
            if label == "random_forest"
            else {"xytext": (-8, 4), "ha": "right"}
        )
        axis.annotate(
            label,
            (runtime, f1_value),
            xytext=annotation["xytext"],
            textcoords="offset points",
            fontsize=7,
            ha=annotation["ha"],
        )
    axis.set_xscale("log")
    x_min = max(min(row[1] for row in runtime_rows) / 4.5, 1e-4)
    x_max = max(row[1] for row in runtime_rows) * 4.5
    axis.set_xlim(x_min, x_max)
    axis.set_xlabel("Wall-clock Training Time (seconds, log)")
    axis.set_ylabel("Test Macro F1")
    axis.set_title("Runtime and Efficiency")
    fig.tight_layout()
    fig.savefig("figures/fig3_runtime_and_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    data = np.load("data/processed/data_splits.npz", allow_pickle=True)
    y_test = data["y_test"]
    family_names = [
        "logistic_regression",
        "random_forest",
        "rbf_svm",
        "param_matched_mlp",
        "quantum_dense_angle",
        "quantum_amplitude",
        "quantum_reuploading",
        "quantum_angle_8q",
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    common_fpr = np.linspace(0, 1, 200)
    roc_colors = plt.cm.tab10(np.linspace(0, 0.85, 8))
    for color, name in zip(roc_colors, family_names):
        rows = master[master["model_name"] == name].copy()
        if name in quantum["model_name"].unique():
            rows = rows[rows["layers"] == quantum_depths[name]]
        true_positive_arrays = []
        auc_values = []
        for _, row in rows.iterrows():
            probs = np.load(exact_prediction_path(row)).astype(np.float64)
            fpr, tpr, _ = roc_curve(y_test, probs)
            true_positive_arrays.append(np.interp(common_fpr, fpr, tpr))
            auc_values.append(roc_auc_score(y_test, probs))
        mean_tpr = np.mean(true_positive_arrays, axis=0)
        mean_tpr[0] = 0.0
        mean_tpr[-1] = 1.0
        mean_auc = float(np.mean(auc_values))
        axes[0].plot(
            common_fpr,
            mean_tpr,
            color=color,
            label=f"{name} ({mean_auc:.3f})",
        )
    axes[0].plot([0, 1], [0, 1], "k--")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("Test ROC Curves (3-Seed Mean)")
    axes[0].legend(fontsize=6)

    confusion_frames = [
        ("quantum", quantum),
        ("param_matched_mlp", classical[classical["model_name"] == "param_matched_mlp"]),
        ("rbf_svm", classical[classical["model_name"] == "rbf_svm"]),
    ]
    for axis, (label, frame) in zip(axes[1:], confusion_frames):
        if label == "quantum":
            group_means = quantum.groupby(["model_name", "layers"])["val_f1"].mean()
            best_model, best_layer = group_means.idxmax()
            frame = quantum[
                (quantum["model_name"] == best_model)
                & (quantum["layers"] == best_layer)
            ]
            best = frame.loc[frame["val_f1"].idxmax()]
            title_name = best["model_name"]
            title = f"Best Quantum\n{title_name} (L={int(best['layers'])}, seed={int(best['seed'])})"
        else:
            best = frame.loc[frame["val_f1"].idxmax()]
            title = f"Best {label}\n(seed={int(best['seed'])})"
        probs = np.load(exact_prediction_path(best))
        matrix = confusion_matrix(y_test, (probs >= 0.5).astype(int))
        ConfusionMatrixDisplay(
            matrix,
            display_labels=["Unstable", "Stable"],
        ).plot(ax=axis, cmap="Blues", colorbar=False)
        axis.grid(False)
        axis.set_title(title)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig("figures/fig4_roc_and_confusion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "| Model | Test Accuracy | Test Macro F1 | Test ROC-AUC | Runtime (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    summary_rows = []
    for name in ["logistic_regression", "rbf_svm", "random_forest", "param_matched_mlp"]:
        rows = classical[classical["model_name"] == name]
        if not rows.empty:
            summary_rows.append((name, rows))
    for name in quantum["model_name"].drop_duplicates():
        layer = quantum_depths[name]
        rows = quantum[
            (quantum["model_name"] == name)
            & (quantum["layers"] == layer)
        ]
        summary_rows.append((f"{name} (L={int(layer)})", rows))

    for name, rows in summary_rows:
        lines.append(
            f"| {name} | {rows['test_acc'].mean():.4f} +/- {rows['test_acc'].std():.4f}"
            f" | {rows['test_f1'].mean():.4f} +/- {rows['test_f1'].std():.4f}"
            f" | {rows['test_roc_auc'].mean():.4f} +/- {rows['test_roc_auc'].std():.4f}"
            f" | {rows['train_time_sec'].mean():.2f} |"
        )
    with open("results/summary_table.md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    print("Saved master_results.csv and results/summary_table.md")


if __name__ == "__main__":
    main()
