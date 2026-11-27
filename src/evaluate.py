import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_curve, auc


METRIC_COLUMNS = [
    "model_name", "model_type", "encoding", "qubits", "num_features",
    "layers", "trainable_params", "circuit_depth", "two_qubit_gates",
    "train_time_sec", "selection_time_sec", "seed", "val_f1", "test_acc", "test_f1", "test_roc_auc",
]


def best_quantum_depth(quantum):
    means = quantum.groupby(["model_name", "layers"], as_index=False)["val_f1"].mean()
    return (
        means.loc[means.groupby("model_name")["val_f1"].idxmax()]
        .set_index("model_name")["layers"]
        .to_dict()
    )


def prediction_path(row):
    name = row["model_name"]
    layer = int(row["layers"])
    seed = int(row["seed"])
    path = f"results/predictions/{name}_L{layer}_seed{seed}.npy"
    if not os.path.exists(path):
        path = f"results/predictions/{name}_L0_seed{seed}.npy"
    return path


def main():
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    frames = []
    for path in sorted(glob.glob("results/metrics/*.csv")):
        if path.endswith("master_results.csv"):
            continue
        frame = pd.read_csv(path)
        if "selection_time_sec" not in frame.columns:
            frame["selection_time_sec"] = 0.0
        if set(METRIC_COLUMNS).issubset(frame.columns):
            frames.append(frame)
    if not frames:
        raise RuntimeError("No model metric CSVs found.")

    master = pd.concat(frames, ignore_index=True)
    if "selection_time_sec" not in master.columns:
        master["selection_time_sec"] = 0.0
    master = master[METRIC_COLUMNS]
    quantum = master[master["model_type"] == "quantum"].copy()
    quantum_depths = best_quantum_depth(quantum)
    for model_name, selected_depth in quantum_depths.items():
        model_rows = quantum[quantum["model_name"] == model_name]
        candidate_cost = (
            model_rows.groupby("layers", as_index=False)["train_time_sec"].mean()
            .query("layers != @selected_depth")["train_time_sec"].sum()
        )
        master.loc[
            (master["model_type"] == "quantum") & (master["model_name"] == model_name),
            "selection_time_sec",
        ] = float(candidate_cost)
    master.to_csv("results/metrics/master_results.csv", index=False)

    quantum = master[master["model_type"] == "quantum"].copy()
    classical = master[master["model_type"] == "classical"].copy()
    quantum_depths = best_quantum_depth(quantum)

    print("\n--- Aggregated Results (mean +/- std across 3 seeds) ---")
    agg_cols = [
        "test_acc", "test_f1", "test_roc_auc", "train_time_sec",
        "qubits", "trainable_params", "circuit_depth", "two_qubit_gates",
    ]
    summary = master.groupby(["model_name", "model_type", "layers"], as_index=False)[agg_cols].agg(["mean", "std"])
    summary.columns = ["_".join(col).rstrip("_") for col in summary.columns]
    print(summary.to_string(index=False))

    plt.style.use("seaborn-v0_8-whitegrid")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for name, group in quantum.groupby("model_name"):
        grouped = group.groupby("layers")[["test_f1", "circuit_depth", "two_qubit_gates"]].mean()
        ax[0].plot(grouped["circuit_depth"], grouped["test_f1"], marker="o", label=name)
        ax[1].plot(grouped["two_qubit_gates"], grouped["test_f1"], marker="o", label=name)
    baselines = {
        "rbf_svm": ("#2ca02c", "--"),
        "param_matched_mlp": ("#9467bd", "-."),
        "logistic_regression": ("#7f7f7f", ":"),
    }
    for name, (color, linestyle) in baselines.items():
        rows = classical[classical["model_name"] == name]
        if not rows.empty:
            value = rows["test_f1"].mean()
            ax[0].axhline(value, color=color, linestyle=linestyle, linewidth=1.5, label=name)
            ax[1].axhline(value, color=color, linestyle=linestyle, linewidth=1.5, label=name)
    ax[0].set(xlabel="Decomposed Circuit Depth", ylabel="Test Macro F1")
    ax[1].set(xlabel="Decomposed 2-Qubit Gates", ylabel="Test Macro F1")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("figures/fig1_f1_vs_depth_gates.png", dpi=300)
    plt.close(fig)

    selected = []
    classical_names = ["logistic_regression", "rbf_svm", "random_forest", "param_matched_mlp"]
    for name in classical_names:
        rows = classical[classical["model_name"] == name]
        if not rows.empty:
            selected.append((name, rows))
    for name in quantum["model_name"].drop_duplicates():
        layer = quantum_depths[name]
        selected.append((f"{name} (L={int(layer)})", quantum[(quantum["model_name"] == name) & (quantum["layers"] == layer)]))

    comp_df = pd.DataFrame([
        {
            "model": label,
            "f1": rows["test_f1"].mean(),
            "f1_std": rows["test_f1"].std(),
            "auc": rows["test_roc_auc"].mean(),
            "auc_std": rows["test_roc_auc"].std(),
        }
        for label, rows in selected
    ])

    x = np.arange(len(comp_df))
    width = 0.36
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - width / 2, comp_df["f1"], width, yerr=comp_df["f1_std"], capsize=3, label="Test Macro F1")
    ax.bar(x + width / 2, comp_df["auc"], width, yerr=comp_df["auc_std"], capsize=3, label="Test ROC-AUC")
    ax.set_xticks(x, comp_df["model"], rotation=35, ha="right")
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figures/fig2_model_comparison_bar.png", dpi=300)
    plt.close(fig)

    runtime_rows = []
    for name in classical["model_name"].drop_duplicates():
        rows = classical[classical["model_name"] == name]
        runtime_rows.append((name, rows["train_time_sec"].mean(), rows["test_f1"].mean()))
    for name in quantum["model_name"].drop_duplicates():
        layer = quantum_depths[name]
        rows = quantum[(quantum["model_name"] == name) & (quantum["layers"] == layer)]
        runtime_rows.append((f"{name} (L={int(layer)})", rows["train_time_sec"].mean(), rows["test_f1"].mean()))

    fig, ax = plt.subplots(figsize=(8, 6))
    for label, runtime, f1 in runtime_rows:
        ax.scatter(runtime, f1)
        ax.annotate(label, (runtime, f1), xytext=(6, 4), textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_xlabel("Wall-clock Training Time (seconds, log)")
    ax.set_ylabel("Test Macro F1")
    fig.tight_layout()
    fig.savefig("figures/fig3_runtime_and_efficiency.png", dpi=300)
    plt.close(fig)

    data = np.load("data/processed/data_splits.npz", allow_pickle=True)
    y_test = data["y_test"]
    family_names = [
        "logistic_regression", "random_forest", "rbf_svm", "param_matched_mlp",
        "quantum_dense_angle", "quantum_amplitude", "quantum_reuploading", "quantum_angle_8q",
    ]
    fig, ax = plt.subplots(1, 4, figsize=(16, 4))
    for name in family_names:
        rows = master[master["model_name"] == name]
        if rows.empty:
            continue
        best = rows.loc[rows["val_f1"].idxmax()]
        path = prediction_path(best)
        if os.path.exists(path):
            probs = np.load(path)
            fpr, tpr, _ = roc_curve(y_test, probs)
            ax[0].plot(fpr, tpr, label=f"{name} ({auc(fpr, tpr):.3f})")
    ax[0].plot([0, 1], [0, 1], "k--")
    ax[0].set_title("Test ROC Curves")
    ax[0].legend(fontsize=6)

    conf_names = [
        ("best_quantum", quantum),
        ("param_matched_mlp", classical[classical["model_name"] == "param_matched_mlp"]),
        ("best_classical", classical),
    ]
    for axis, (label, frame) in zip(ax[1:], conf_names):
        if frame.empty:
            continue
        best = frame.loc[frame["val_f1"].idxmax()]
        path = prediction_path(best)
        if os.path.exists(path):
            probs = np.load(path)
            cm = confusion_matrix(y_test, (probs >= 0.5).astype(int))
            ConfusionMatrixDisplay(cm).plot(ax=axis, colorbar=False)
            axis.set_title(label)
    fig.tight_layout()
    fig.savefig("figures/fig4_roc_and_confusion.png", dpi=300)
    plt.close(fig)

    lines = [
        "| Model | Test Accuracy | Test Macro F1 | Test ROC-AUC | Runtime (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    summary_rows = []
    for name in classical_names:
        rows = classical[classical["model_name"] == name]
        if not rows.empty:
            summary_rows.append((name, rows))
    for name in quantum["model_name"].drop_duplicates():
        layer = quantum_depths[name]
        rows = quantum[(quantum["model_name"] == name) & (quantum["layers"] == layer)]
        summary_rows.append((f"{name} (L={int(layer)})", rows))

    for name, rows in summary_rows:
        acc = rows["test_acc"]
        f1 = rows["test_f1"]
        auc_values = rows["test_roc_auc"]
        runtime = rows["train_time_sec"]
        lines.append(
            f"| {name} | {acc.mean():.4f} +/- {acc.std():.4f}"
            f" | {f1.mean():.4f} +/- {f1.std():.4f}"
            f" | {auc_values.mean():.4f} +/- {auc_values.std():.4f}"
            f" | {runtime.mean():.2f} |"
        )

    with open("results/summary_table.md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))

    print("\nSaved summary table to results/summary_table.md")
    print("Generated 300-dpi publication figures in figures/")


if __name__ == "__main__":
    main()
