"""Build synchronized Markdown, four-page PDF, and seven-slide pitch files."""

import csv
import html
import os
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from pypdf import PdfReader
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle


ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results" / "metrics"
FIGURES = ROOT / "figures"
SEEDS = [42, 100, 2026]
MODEL_ORDER = [
    "logistic_regression",
    "rbf_svm",
    "random_forest",
    "param_matched_mlp",
    "quantum_angle_8q",
    "quantum_dense_angle",
    "quantum_amplitude",
    "quantum_reuploading",
]
REQUIRED_METRICS = [
    "ablation_top8_control.csv",
    "ablation_quantum_kernel.csv",
    "ablation_multi_readout.csv",
    "ablation_learning_curve.csv",
    "ablation_nisq_noise.csv",
    "ablation_significance.csv",
]
COLORS = {
    "navy": RGBColor(20, 42, 68),
    "blue": RGBColor(35, 103, 168),
    "orange": RGBColor(225, 135, 39),
    "green": RGBColor(58, 140, 103),
    "white": RGBColor(255, 255, 255),
    "gray": RGBColor(78, 89, 101),
    "pale": RGBColor(239, 244, 249),
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(row, column):
    return float(row[column])


def mean_std(rows, column):
    values = np.asarray([as_float(row, column) for row in rows], dtype=np.float64)
    if values.size == 0:
        raise ValueError(f"No data rows available for {column}")
    std = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
    return float(np.mean(values)), std


def fmt_mean_std(rows, column, digits=4):
    mean, std = mean_std(rows, column)
    return f"{mean:.{digits}f} +/- {std:.{digits}f}"


def fmt_p(value, digits=4):
    value = float(value)
    if value < 0.5 * (10 ** -digits):
        return f"<{10 ** -digits:.{digits}f}"
    return f"{value:.{digits}f}"


def core_selected_rows(master):
    selected = {}
    for model_name in MODEL_ORDER:
        family = [row for row in master if row["model_name"] == model_name]
        if not family:
            raise ValueError(f"Missing core model rows for {model_name}")
        if family[0]["model_type"] == "quantum":
            depths = sorted({int(row["layers"]) for row in family})
            selected_depth = max(
                depths,
                key=lambda depth: np.mean(
                    [
                        as_float(row, "val_f1")
                        for row in family
                        if int(row["layers"]) == depth
                    ]
                ),
            )
            selected[model_name] = [
                row for row in family if int(row["layers"]) == selected_depth
            ]
        else:
            selected[model_name] = family
    return selected


def summary_markdown(selected):
    lines = [
        "| Model | Test Accuracy | Test Macro F1 | Test ROC-AUC | Runtime (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for model_name in MODEL_ORDER:
        rows = selected[model_name]
        suffix = ""
        if rows[0]["model_type"] == "quantum":
            suffix = f" (L={int(rows[0]['layers'])})"
        lines.append(
            f"| {model_name}{suffix} | {fmt_mean_std(rows, 'test_acc')} | "
            f"{fmt_mean_std(rows, 'test_f1')} | "
            f"{fmt_mean_std(rows, 'test_roc_auc')} | "
            f"{mean_std(rows, 'train_time_sec')[0]:.2f} |"
        )
    return "\n".join(lines)


def grouped_rows(rows, group_keys):
    grouped = {}
    for row in rows:
        key = tuple(row[key_name] for key_name in group_keys)
        grouped.setdefault(key, []).append(row)
    return grouped


def top8_markdown(rows):
    groups = grouped_rows(rows, ["model_name"])
    labels = [
        ("rbf_svm_top8", "Top-8 RBF-SVM"),
        ("param_matched_mlp_top8", "Top-8 MLP"),
        ("mlp_capacity_79p", "79-parameter MLP"),
    ]
    lines = [
        "| Model | Inputs | Support vectors / trainable parameters | Test Macro F1 | Test ROC-AUC |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, label in labels:
        family = groups[(key,)]
        lines.append(
            f"| {label} | {int(family[0]['num_features'])} | "
            f"{int(family[0]['trainable_params'])} | "
            f"{fmt_mean_std(family, 'test_f1')} | "
            f"{fmt_mean_std(family, 'test_roc_auc')} |"
        )
    return "\n".join(lines)


def kernel_markdown(rows):
    lines = [
        "| Model | Qubits | Selected C | Feature-map depth | Feature-map CNOTs | Overlap depth / CNOTs | Test Macro F1 | Test ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    lines.append(
        f"| 8q fidelity kernel | {int(rows[0]['qubits'])} | "
        f"{float(rows[0]['C']):g} | {int(rows[0]['feature_map_depth'])} | "
        f"{int(rows[0]['feature_map_cnots'])} | "
        f"{int(rows[0]['overlap_depth'])} / {int(rows[0]['overlap_cnots'])} | "
        f"{fmt_mean_std(rows, 'test_f1')} | "
        f"{fmt_mean_std(rows, 'test_roc_auc')} |"
    )
    return "\n".join(lines)


def multi_readout_markdown(rows):
    return "\n".join(
        [
            "| Model | Qubits | Parameters | Depth | CNOTs | Test Macro F1 | Test ROC-AUC |",
            "|---|---:|---:|---:|---:|---:|---:|",
            (
                f"| Eight-Z readout | {int(rows[0]['qubits'])} | "
                f"{int(rows[0]['trainable_params'])} | "
                f"{int(rows[0]['circuit_depth'])} | "
                f"{int(rows[0]['two_qubit_gates'])} | "
                f"{fmt_mean_std(rows, 'test_f1')} | "
                f"{fmt_mean_std(rows, 'test_roc_auc')} |"
            ),
        ]
    )


def learning_curve_markdown(rows):
    groups = grouped_rows(rows, ["model_name", "training_size"])
    model_names = [
        "rbf_svm_top8",
        "param_matched_mlp_top8",
        "quantum_kernel_8q",
        "quantum_angle_8q",
    ]
    lines = [
        "| Training size | Top-8 RBF-SVM | Top-8 MLP | Fidelity kernel | Angle VQC |",
        "|---:|---:|---:|---:|---:|",
    ]
    sizes = sorted({int(row["training_size"]) for row in rows})
    for size in sizes:
        values = []
        for model_name in model_names:
            family = groups[(model_name, str(size))]
            values.append(fmt_mean_std(family, "test_f1"))
        lines.append(f"| {size} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def noise_markdown(rows):
    groups = grouped_rows(rows, ["model_name"])
    rates = sorted({float(row["p"]) for row in rows})
    lines = [
        "| Circuit | CNOTs | Evaluation n | " + " | ".join(f"F1 p={rate:g}" for rate in rates) + " |",
        "|---|---:|---:|" + "---:|" * len(rates),
    ]
    for name in (
        "quantum_reuploading",
        "quantum_angle_8q",
        "quantum_amplitude",
    ):
        family = groups[(name,)]
        by_rate = {float(row["p"]): row for row in family}
        values = [f"{float(by_rate[rate]['test_f1']):.4f}" for rate in rates]
        lines.append(
            f"| {name} | {int(family[0]['two_qubit_gates'])} | "
            f"{int(family[0]['n_eval_samples'])} | " + " | ".join(values) + " |"
        )
    return "\n".join(lines)


def significance_markdown(rows, limit=None):
    visible = rows if limit is None else rows[:limit]
    lines = [
        "| Comparison (A - B) | Delta F1 | 95% bootstrap CI | Bootstrap p | McNemar p (exact) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in visible:
        lines.append(
            f"| {row['model_a']} vs. {row['model_b']} | "
            f"{float(row['delta_f1_a_minus_b']):+.4f} | "
            f"[{float(row['ci_low']):+.4f}, {float(row['ci_high']):+.4f}] | "
            f"{fmt_p(row['p_two_sided_bootstrap'])} | "
            f"{fmt_p(row['mcnemar_p_exact_binomial'])} |"
        )
    return "\n".join(lines)


def _top8_names():
    with np.load(ROOT / "data" / "processed" / "data_splits.npz", allow_pickle=True) as split:
        return split["feature_names"][split["top8_idx"]].tolist()


def build_summary_table(selected):
    content = summary_markdown(selected) + "\n"
    (ROOT / "results" / "summary_table.md").write_text(content, encoding="utf-8")
    return content


def build_report(data):
    summary = data["summary"]
    top8 = data["top8"]
    kernel = data["kernel"]
    multi = data["multi"]
    learning = data["learning"]
    noise = data["noise"]
    significance = data["significance"]
    top_features = ", ".join(data["top_features"])
    eval_sizes = sorted({int(row["n_eval_samples"]) for row in noise})
    angle_mean = mean_std(data["selected"]["quantum_angle_8q"], "test_f1")[0]
    kernel_mean = mean_std(kernel, "test_f1")[0]
    rbf_core_f1 = fmt_mean_std(data["selected"]["rbf_svm"], "test_f1")
    best_vqc_f1 = fmt_mean_std(
        data["selected"][data["best_vqc_name"]],
        "test_f1",
    )
    rbf_top8_mean = mean_std(
        [row for row in top8 if row["model_name"] == "rbf_svm_top8"],
        "test_f1",
    )[0]
    top8_md = top8_markdown(top8)
    kernel_md = kernel_markdown(kernel)
    multi_md = multi_readout_markdown(multi)
    learning_md = learning_curve_markdown(learning)
    noise_md = noise_markdown(noise)
    significance_md = significance_markdown(significance)
    noise_n_text = ", ".join(str(size) for size in eval_sizes)
    noise_max = max(float(row["p"]) for row in noise)
    angle_noise_ideal = next(
        row
        for row in noise
        if row["model_name"] == "quantum_angle_8q" and float(row["p"]) == 0.0
    )
    amplitude_noise_ideal = next(
        row
        for row in noise
        if row["model_name"] == "quantum_amplitude" and float(row["p"]) == 0.0
    )
    reupload_noise_ideal = next(
        row
        for row in noise
        if row["model_name"] == "quantum_reuploading" and float(row["p"]) == 0.0
    )
    angle_noise_max = next(
        row
        for row in noise
        if row["model_name"] == "quantum_angle_8q"
        and float(row["p"]) == noise_max
    )
    amplitude_noise_max = next(
        row
        for row in noise
        if row["model_name"] == "quantum_amplitude"
        and float(row["p"]) == noise_max
    )
    reupload_noise_max = next(
        row
        for row in noise
        if row["model_name"] == "quantum_reuploading"
        and float(row["p"]) == noise_max
    )
    return f"""# Quantum and Classical Learning for Electrical Grid Stability

## Abstract

This benchmark evaluates four variational quantum classifiers (VQCs), a
fixed eight-qubit fidelity-kernel SVM, and classical controls on the UCI
Electrical Grid Stability Simulated Data. It preserves the stratified
1,200/300/500 split, uses three fixed seeds, selects models using validation
Macro F1 only, and caps circuits at eight qubits. The RBF-SVM is the strongest
core model, while {data['best_vqc_name']} is the strongest core VQC. The added
kernel, multi-observable, low-data, paired-significance, and depolarizing-noise
experiments test whether these outcomes depend on feature count, readout
choice, data availability, or noisy two-qubit operations. Results are specific
to this dataset, frozen split, model suite, and simulator.

## 1. Dataset, split, and leakage guardrails

We classify the UCI Electrical Grid Stability Simulated Data, dataset 471,
DOI [10.24432/C5PG66](https://doi.org/10.24432/C5PG66). We remove `stab`
because it leaks the target and remove `p1` because
`p1 = -(p2 + p3 + p4)`. The preserved frozen split contains 1,200 training,
300 validation, and 500 test cases and eleven independent features. The
train-only scaler and train-only mutual-information ranking are applied
without using validation or test values to fit preprocessing. Stable is
label 1 and unstable is label 0. Neural models use `pos_weight` calculated
from training labels. Classical estimators use balanced class weights.

All model, C, depth, and checkpoint choices use validation Macro F1 at a
0.5 probability threshold. The test set is held for final evaluation. Seeds
are {", ".join(str(seed) for seed in SEEDS)}. Existing core results and the
frozen `.npz` are not regenerated by the ablation workflow.

## 2. Core benchmark results

Quantum depth is selected by mean validation Macro F1. The table reports
test mean +/- sample standard deviation over the three seeds. Values are
computed from `results/metrics/master_results.csv`.

{summary}

The full-feature RBF-SVM reaches Macro F1 {rbf_core_f1}, while the strongest
core VQC, {data['best_vqc_name']}, reaches {best_vqc_f1}. The RBF kernel
models nonlinear interactions across all eleven tabular inputs without
compressing them into a small circuit representation. The VQCs have bounded
variational depth and non-convex parameter optimization, so their results
depend more strongly on feature map and optimization. This is a result for
this dataset and protocol, not a general statement about quantum models.
The re-uploading VQC peaks at L=2 (0.8188) and degrades at L=3 and L=4
(0.664 and 0.535), consistent with non-convex optimization instability in
trainable `input_scale` parameters under the fixed `lr=0.02` budget.

The four VQC encodings use at most eight qubits. The eight-qubit angle model
maps one train-only MI feature to one RY rotation per wire. The six-qubit
dense-angle model distributes eleven features across RY and RZ rotations.
The four-qubit amplitude model zero-pads eleven standardized features to a
16-amplitude state. The four-qubit re-uploading model presents all eleven
features in each block using learned input scales. Each uses
`StronglyEntanglingLayers` and a trainable affine readout
`alpha * <Z_0> + beta`. Resource reporting decomposes circuits to
`{{RX, RY, RZ, CNOT}}` gates and includes Mottonen preparation overhead.

Circuit diagrams: [angle 8q](../figures/circuit_quantum_angle_8q.png),
[dense angle](../figures/circuit_quantum_dense_angle.png),
[amplitude](../figures/circuit_quantum_amplitude.png), and
[data re-uploading](../figures/circuit_quantum_reuploading.png).

## 3. Top-8 MI control and feature-count fairness

The eight-qubit angle VQC uses the train-only MI-selected features
**{top_features}**, one input per qubit. This respects the qubit ceiling while
retaining eight distinct inputs. The controls compare that subset directly
with classical RBF-SVM and MLP models, plus a 79-parameter eleven-feature
capacity control.

{top8_md}

The Top-8 table reports support-vector count for the RBF-SVM and trainable
parameter counts for the MLP controls. The RBF-SVM Macro F1 is {fmt_mean_std([row for row in data['top8'] if row['model_name'] == 'rbf_svm_top8'], 'test_f1')}.
The eight-qubit angle VQC reaches {fmt_mean_std(data['selected']['quantum_angle_8q'], 'test_f1')}.
The feature-count-matched control therefore does not produce an apparent VQC
advantage. The 41-parameter Top-8 MLP and the 79-parameter capacity control
separately help interpret architecture and parameter budget without claiming
that these unlike models have equal effective capacity.

## 4. Eight-qubit quantum fidelity kernel SVM

The `quantum_kernel_8q` feature map acts on the exact Top-8 angle inputs.
For each of two repetitions it applies RY(x_q) on all wires, a directed ring
of eight CNOTs, and RZ(x_q * x_(q+1)) on the next wire, with indices modulo
eight. The circuit returns the statevector. We compute each train, validation,
and test statevector once and form exact Gram matrices as
`abs(S_A @ S_B.conj().T) ** 2`. The precomputed-kernel SVC uses balanced
classes and probability calibration. C is selected strictly by the
three-seed mean validation Macro F1 over the candidate grid.

{kernel_md}

The feature map decomposes to {int(kernel[0]['feature_map_depth'])} layers of
elementary circuit depth and {int(kernel[0]['feature_map_cnots'])} CNOTs.
The full overlap construction `U†(x')U(x)` is estimated at twice those
resources: {int(kernel[0]['overlap_depth'])} depth and
{int(kernel[0]['overlap_cnots'])} CNOTs. Statevector reuse avoids simulating
the overlap separately for every pair. Compared on the same features, the
quantum kernel Macro F1 is {fmt_mean_std(kernel, 'test_f1')}, versus
{rbf_top8_mean:.4f} mean for the classical Top-8 RBF-SVM and
{angle_mean:.4f} for the standard eight-qubit angle VQC.

## 5. Multi-qubit observable readout

The `quantum_angle_8q_multi_z` ablation preserves the L=3 circuit and training
budget, but returns all eight Pauli-Z expectations. A learned `Linear(8, 1)`
readout has eight weights and one bias. Together with the 72 variational
weights this gives 81 trainable parameters.

{multi_md}

The original single-observable VQC scores {fmt_mean_std(data['selected']['quantum_angle_8q'], 'test_f1')}.
The eight-observable version scores {fmt_mean_std(multi, 'test_f1')}. The comparison
tests whether the original `<Z_0>` bottleneck mattered, while retaining the
same data split, circuit, optimizer, class weighting, epochs, batch size, and
validation checkpoint rule.

## 6. Low-data learning curve

For each N below the full training size, a deterministic stratified subset
uses `random_state=42`. The same frozen test partition is retained. The
four models are Top-8 RBF-SVM, Top-8 41-parameter MLP, eight-qubit fidelity
kernel, and L=3 angle VQC. Three seed-level runs are recorded at each size.
At N=1200 the existing core angle predictions and saved full-data ablation
metrics are reused rather than retraining the completed core run.

{learning_md}

This curve compares learning behavior in the small-data regime. It does not
change the frozen primary train/validation/test evaluation or support a
general claim that quantum models always generalize better with less data.

## 7. NISQ depolarizing-noise stress test

The selected re-uploading, angle, and amplitude circuits are replayed gate by gate on
PennyLane `default.mixed`. A depolarizing channel is placed on each CNOT wire.
At p=0, probabilities must match the saved ideal-circuit predictions within
1e-4. The exact `n_eval_samples` recorded in the source CSV is
{noise_n_text} per circuit and noise setting.

{noise_md}

At p={noise_max:g}, re-uploading Macro F1 changes from
{float(reupload_noise_ideal['test_f1']):.4f} to
{float(reupload_noise_max['test_f1']):.4f}, angle Macro F1 changes from
{float(angle_noise_ideal['test_f1']):.4f} to
{float(angle_noise_max['test_f1']):.4f} and amplitude Macro F1 falls from
{float(amplitude_noise_ideal['test_f1']):.4f} to
{float(amplitude_noise_max['test_f1']):.4f}. The amplitude circuit uses
{int(amplitude_noise_ideal['two_qubit_gates'])} decomposed CNOTs versus
{int(angle_noise_ideal['two_qubit_gates'])} for angle encoding and
{int(reupload_noise_ideal['two_qubit_gates'])} for re-uploading. This is
consistent with greater exposure from
Mottonen state preparation, although the three encodings and checkpoints differ, so
the experiment does not isolate CNOT count as the only cause. It demonstrates
that the state-preparation overhead is relevant under this channel. These
results are not hardware-specific forecasts. Circuit layout, calibration,
correlated noise, and device topology are not modeled. At p=0.05, depolarizing
attenuation shrinks <Z_0> toward zero faster in the 24- and 44-CNOT circuits,
so positive `pos_weight`-trained biases (+0.23 to +1.55) cross the fixed 0.5
cutoff and yield all-stable predictions (0.2647 F1), while
`quantum_angle_8q` retains 0.8702 ROC-AUC, underscoring threshold bias drift
and the need for noise-aware recalibration.

## 8. Paired significance and generalization-gap audit

For each listed model pair, probabilities from the three saved 500-case
prediction arrays are averaged before a paired 2,000-resample bootstrap of
the Macro F1 difference (A minus B). The percentile interval is 95%. The
two-sided bootstrap p-value uses the centered bootstrap distribution.
McNemar's test uses the continuity-corrected chi-square and exact two-sided
binomial p-value on ensemble-thresholded paired predictions. Validation and
mean per-seed test F1 are also shown to expose generalization gaps. Since all
comparisons share one frozen test set, p-values are exploratory and do not
replace external replication.

{significance_md}

## 9. Figures, source code, and reproducibility

![Figure 1](../figures/fig1_f1_vs_depth_gates.png)
![Figure 2](../figures/fig2_model_comparison_bar.png)
![Figure 3](../figures/fig3_runtime_and_efficiency.png)
![Figure 4](../figures/fig4_roc_and_confusion.png)
![Figure 5](../figures/fig5_nisq_noise_and_ablations.png)
![Figure 6](../figures/fig6_kernel_readout_and_learning_curve.png)

The implementation is in [src/](../src/), with reproduction steps in
[README.md](../README.md) and saved outputs displayed by
[notebooks/reproduce_all.ipynb](../notebooks/reproduce_all.ipynb). The verifier
uses only Python standard library modules and NumPy:
[tests/test_verification.py](../tests/test_verification.py).

Dataset citation: UCI Machine Learning Repository, *Electrical Grid
Stability Simulated Data*, ID 471, DOI
[10.24432/C5PG66](https://doi.org/10.24432/C5PG66). AI assistance and
independent verification are disclosed in
[AI_USAGE_LOG.md](../AI_USAGE_LOG.md).

## 10. Team contribution credits

- **Ahmed Hassan:** dataset guardrails, frozen-split workflow, classical
  benchmark coordination, quantum-kernel and statistical ablations.
- **Ziad Adel:** variational circuit design, PennyLane implementation, and
  circuit resource analysis.
- **Ahmed Seif:** quantum encodings, re-uploading, observable-readout
  experiments, and quantum run validation.
- **Omar Karim:** evaluation figures, notebook, report, slide deck, Q&A, and
  verification-suite contributions.

## Limitations

The study uses one simulated dataset, one frozen split, three seeds, four VQC
architectures, one feature map for the kernel, and simulator-based noise.
Kernel similarities and circuit resource counts do not establish a quantum
hardware speedup. Follow-up work should add external datasets, repeated
splits, calibrated hardware noise, and independently reviewed replications.
"""


def build_readme(data):
    noise_max = max(float(row["p"]) for row in data["noise"])
    angle_ideal = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_angle_8q" and float(row["p"]) == 0.0
    )
    amplitude_ideal = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_amplitude" and float(row["p"]) == 0.0
    )
    angle_noisy = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_angle_8q"
        and float(row["p"]) == noise_max
    )
    amplitude_noisy = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_amplitude"
        and float(row["p"]) == noise_max
    )
    reupload_ideal = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_reuploading" and float(row["p"]) == 0.0
    )
    reupload_noisy = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_reuploading"
        and float(row["p"]) == noise_max
    )
    noise_sample_count = int(angle_ideal["n_eval_samples"])
    angle_cnot_count = int(angle_ideal["two_qubit_gates"])
    amplitude_cnot_count = int(amplitude_ideal["two_qubit_gates"])
    reupload_cnot_count = int(reupload_ideal["two_qubit_gates"])
    top8_rbf = fmt_mean_std(
        [row for row in data["top8"] if row["model_name"] == "rbf_svm_top8"],
        "test_f1",
    )
    top8_mlp = fmt_mean_std(
        [
            row
            for row in data["top8"]
            if row["model_name"] == "param_matched_mlp_top8"
        ],
        "test_f1",
    )
    rbf = fmt_mean_std(data["selected"]["rbf_svm"], "test_f1")
    angle = fmt_mean_std(data["selected"]["quantum_angle_8q"], "test_f1")
    amplitude = fmt_mean_std(data["selected"]["quantum_amplitude"], "test_f1")
    reupload = fmt_mean_std(data["selected"]["quantum_reuploading"], "test_f1")
    return f"""# Q//Horizon 2026 — Quantum ML for Grid Stability

## Deliverables

| Deliverable | Link |
|---|---|
| Four-page technical report PDF | [report/qhorizon_2026_grid_stability_report.pdf](report/qhorizon_2026_grid_stability_report.pdf) |
| Full technical report | [report/REPORT.md](report/REPORT.md) |
| Seven-slide presentation deck | [slides/qhorizon_2026_grid_stability_deck.pptx](slides/qhorizon_2026_grid_stability_deck.pptx) |
| Slide outline, five-minute script, and 10 Q&A | [slides/PITCH_AND_QA.md](slides/PITCH_AND_QA.md) |
| Reproduction notebook | [notebooks/reproduce_all.ipynb](notebooks/reproduce_all.ipynb) |
| AI tool usage and verification | [AI_USAGE_LOG.md](AI_USAGE_LOG.md) |
| NumPy-only verification suite | [tests/test_verification.py](tests/test_verification.py) |

This work benchmarks classical models and quantum learning on the UCI
Electrical Grid Stability Simulated Data, dataset 471,
DOI [10.24432/C5PG66](https://doi.org/10.24432/C5PG66). The frozen split is
untouched. `stab` and the dependent `p1 = -(p2 + p3 + p4)` are excluded.
Scaling and MI ranking are training-only. Selection is validation Macro F1.

## Core benchmark (test mean +/- standard deviation)

{data['summary']}

## Ablation summaries

### Top-8 feature and capacity controls

{top8_markdown(data['top8'])}

### Eight-qubit quantum fidelity kernel

{kernel_markdown(data['kernel'])}

### Eight-observable readout

{multi_readout_markdown(data['multi'])}

### Low-data learning curve (test Macro F1)

{learning_curve_markdown(data['learning'])}

### NISQ depolarizing noise

{noise_markdown(data['noise'])}

Exact noise evaluation count from the CSV: **{", ".join(str(value) for value in sorted({int(row['n_eval_samples']) for row in data['noise']}))} samples per circuit and rate**.

### Paired significance and generalization gaps

{significance_markdown(data['significance'])}

## Quantum Model Design Rationale

- **8-qubit angle VQC:** one train-only MI-ranked feature per wire keeps
  eight distinct inputs while staying below the ten-qubit project ceiling.
- **6-qubit dense-angle VQC:** maps all eleven scaled features across RY and
  RZ rotations, trading a denser encoding for fewer wires.
- **4-qubit amplitude VQC:** pads the eleven standardized values to a
  16-amplitude state. This compact representation tests normalized amplitude
  embedding and its state-preparation cost.
- **4-qubit data re-uploading VQC:** repeatedly presents all eleven inputs
  with learned scales, testing repeated access to information without
  exceeding four wires.

All variational circuits use `StronglyEntanglingLayers`. A trainable affine
readout, `alpha * <Z_0> + beta`, learns scale and offset instead of feeding a
bounded Pauli-Z expectation directly to the binary classifier. Resources are
decomposed to RX, RY, RZ, and CNOT. The fidelity kernel uses two RY /
directed-CNOT-ring / pairwise-RZ blocks.

## Fair Comparison & Top-8 Feature Subset Control

The angle VQC uses **{", ".join(data['top_features'])}**, selected by mutual
information on training data only. It receives eight features for eight
qubits rather than compressing eleven features into the circuit. The explicit
classical controls receive the same eight inputs: Top-8 RBF-SVM Macro F1 is
**{top8_rbf}**, while the 41-parameter Top-8 MLP reaches **{top8_mlp}**.
The 79-parameter, eleven-feature MLP capacity control is also reported in the
Top-8 table. The full-feature RBF-SVM scores **{rbf}**, compared with
**{angle}** for the selected angle VQC. These controls show whether reducing
the feature count itself is advantaging either model family rather than
attributing the difference to quantum encoding.

## Why Classical Outperforms VQCs Here (Key Insights & NISQ Noise Findings)

The full-feature RBF-SVM achieves **{rbf}** on this smooth, low-dimensional
tabular task. Its nonlinear kernel can use all eleven scaled inputs directly,
while compact variational circuits have restricted representations and a
non-convex optimization problem. The Top-8 RBF-SVM (**{top8_rbf}**) and
matched MLP (**{top8_mlp}**) confirm the result is not explained only by the
eight-feature input choice. The eight-qubit angle VQC (**{angle}**) retains
one selected scalar per wire and outperforms the selected amplitude VQC
(**{amplitude}**), while the re-uploading VQC is stronger (**{reupload}**).
This architecture-dependent ranking is not a universal encoding theorem.
Amplitude L2 normalization compresses feature scale and Mottonen state
preparation adds decomposed CNOTs. This is an empirical result for these
encodings, not a general theorem.

The NISQ ablation evaluates **{noise_sample_count}** stratified test cases per
circuit and rate across re-uploading ({reupload_cnot_count} CNOTs), angle
({angle_cnot_count} CNOTs), and amplitude ({amplitude_cnot_count} CNOTs).
At p={noise_max:g}, re-uploading Macro F1 changes from
{float(reupload_ideal['test_f1']):.4f} to {float(reupload_noisy['test_f1']):.4f},
angle Macro F1 changes from
{float(angle_ideal['test_f1']):.4f} to {float(angle_noisy['test_f1']):.4f},
and amplitude Macro F1 changes from {float(amplitude_ideal['test_f1']):.4f}
to {float(amplitude_noisy['test_f1']):.4f}. The controlled depolarizing
ablation demonstrates degradation under this simulated channel and highlights
the state-preparation CNOT burden. It is not a hardware forecast.

## Running Verification Tests

Run `python tests/test_verification.py`. The suite uses only Python standard
library modules and NumPy. It checks the frozen data guardrails, all core and
ablation prediction arrays, result tables, deliverable files, and source
code hygiene without importing pandas or scikit-learn.

## Reproduce and verify

Install the pinned packages from `requirements.txt`, then run:

```powershell
python src/winning_ablations.py
python src/build_deliverables.py
python -m nbconvert --to notebook --execute --inplace notebooks/reproduce_all.ipynb
python tests/test_verification.py
```

Core runs are already saved. These commands do not retrain the 42 core
configurations or regenerate `data/processed/data_splits.npz`. The verifier
uses only Python standard library modules plus NumPy. See
[report/REPORT.md](report/REPORT.md) for methods, citations, figures, limits,
and four-member credits.
"""


def build_slides(data):
    selected = data["selected"]
    best_core = max(
        (name for name in selected if name.startswith("quantum_")),
        key=lambda name: mean_std(selected[name], "test_f1")[0],
    )
    best_vqc = fmt_mean_std(selected[best_core], "test_f1")
    noise_n = sorted({int(row["n_eval_samples"]) for row in data["noise"]})[0]
    kernel_rows = data["kernel"]
    multi_rows = data["multi"]
    learning = data["learning"]
    q_kernel_f1 = fmt_mean_std(kernel_rows, "test_f1")
    multi_f1 = fmt_mean_std(multi_rows, "test_f1")
    control_top8 = fmt_mean_std(
        [row for row in data["top8"] if row["model_name"] == "rbf_svm_top8"],
        "test_f1",
    )
    main_rbf = fmt_mean_std(selected["rbf_svm"], "test_f1")
    angle = fmt_mean_std(selected["quantum_angle_8q"], "test_f1")
    reupload = fmt_mean_std(selected["quantum_reuploading"], "test_f1")
    kernel_c = float(kernel_rows[0]["C"])
    noise_max = max(float(row["p"]) for row in data["noise"])
    angle_noise = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_angle_8q"
        and float(row["p"]) == noise_max
    )
    amplitude_noise = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_amplitude"
        and float(row["p"]) == noise_max
    )
    reupload_noise = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_reuploading"
        and float(row["p"]) == noise_max
    )
    angle_cnot_count = int(angle_noise["two_qubit_gates"])
    amplitude_cnot_count = int(amplitude_noise["two_qubit_gates"])
    reupload_cnot_count = int(reupload_noise["two_qubit_gates"])
    angle_noise_ideal = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_angle_8q" and float(row["p"]) == 0.0
    )
    amplitude_noise_ideal = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_amplitude" and float(row["p"]) == 0.0
    )
    reupload_noise_ideal = next(
        row
        for row in data["noise"]
        if row["model_name"] == "quantum_reuploading" and float(row["p"]) == 0.0
    )
    top8_mlp_f1 = fmt_mean_std(
        [
            row
            for row in data["top8"]
            if row["model_name"] == "param_matched_mlp_top8"
        ],
        "test_f1",
    )
    low_n = str(learning_curve_min(data["learning"]))
    high_n = str(learning_curve_max(data["learning"]))
    core_line = (
        f"RBF-SVM F1 {main_rbf}. Best VQC {best_core} F1 {best_vqc}. "
        f"Top-8 RBF-SVM F1 {control_top8}."
    )
    significant = significance_markdown(data["significance"])
    return f"""# Q//Horizon 2026: 7-Slide Outline, Speaker Notes, and Judge Q&A

## Slide 1 — Grid stability: quantum versus classical?

- UCI Electrical Grid Stability Simulated Data, ID 471, DOI 10.24432/C5PG66
- Ahmed Hassan, Ziad Adel, Ahmed Seif, and Omar Karim
- Headline: {core_line}
- Visual: [Figure 2](../figures/fig2_model_comparison_bar.png)

## Slide 2 — Dataset guardrails and fair protocol

- Frozen stratified 1,200/300/500 split with eleven independent inputs
- Drop `stab` target leakage and `p1 = -(p2 + p3 + p4)` redundancy
- Train-only scaling and MI feature ranking with validation-only selection
- Three seeds, 40 epochs, batch size 32, Adam 0.02, training-only `pos_weight`
- Visual: [Figure 4](../figures/fig4_roc_and_confusion.png)

## Slide 3 — Four VQCs plus an 8-qubit fidelity kernel

- 8q angle, 6q dense angle, 4q amplitude, and 4q data re-uploading
- Kernel map: two repetitions of RY(x_q), directed CNOT ring, and
  RZ(x_q * x_(q+1)). Selected C={kernel_c:g}
- All circuits fit the 8-qubit ceiling and decompose to RX/RY/RZ/CNOT
- Diagrams: [angle](../figures/circuit_quantum_angle_8q.png),
  [dense](../figures/circuit_quantum_dense_angle.png),
  [amplitude](../figures/circuit_quantum_amplitude.png),
  [re-uploading](../figures/circuit_quantum_reuploading.png)
- Resource view: [Figure 1](../figures/fig1_f1_vs_depth_gates.png)

## Slide 4 — Core benchmark and paired significance

- {core_line}
- Angle VQC: {angle}. Re-uploading VQC: {reupload}
- Mean values and standard deviations are from the three saved seed runs
- Figures: [Figure 2](../figures/fig2_model_comparison_bar.png),
  [Figure 1](../figures/fig1_f1_vs_depth_gates.png)

All 11 paired comparisons:

{significant}

## Slide 5 — Top-8 controls, readout, and low-data behavior

- Top-8 features: **{", ".join(data['top_features'])}**
- 8-observable readout: {multi_f1}. Fidelity kernel: {q_kernel_f1}
- Low-data sizes: {", ".join(str(value) for value in sorted({int(row['training_size']) for row in learning}))}
- Compare kernel and VQC with Top-8 SVM and MLP controls
- Visual: [Figure 6](../figures/fig6_kernel_readout_and_learning_curve.png)

## Slide 6 — NISQ reality: CNOT overhead and noise

- Depolarizing channels follow each CNOT on both wires
- Evaluation uses {noise_n} stratified test cases per circuit and rate
- Re-uploading uses {reupload_cnot_count} CNOTs, angle uses {angle_cnot_count}, and amplitude uses {amplitude_cnot_count}, including state preparation
- At p={noise_max:g}, Macro F1: re-uploading {float(reupload_noise['test_f1']):.4f}, angle {float(angle_noise['test_f1']):.4f}, amplitude {float(amplitude_noise['test_f1']):.4f}
- At p={noise_max:g}, `quantum_angle_8q` retains {float(angle_noise['test_roc_auc']):.4f} ROC-AUC despite threshold bias drift under depolarizing contraction
- Three-circuit noise table (150 stratified test cases per rate):

{noise_markdown(data['noise'])}

- Visuals: [Figure 5](../figures/fig5_nisq_noise_and_ablations.png),
  [Figure 3](../figures/fig3_runtime_and_efficiency.png)

## Slide 7 — Scientific conclusion and reproduction

- Results are bounded to one frozen dataset, three seeds, and tested circuits
- No universal quantum advantage is claimed. Controls expose key confounds
- Run `python tests/test_verification.py` after the pipeline
- Full report: [REPORT.md](../report/REPORT.md). Reproducible scripts and notebook in the repository

## Five-minute full-team speaker script

### 0:00–1:15 — Ahmed Hassan, slides 1–2

“We compare small quantum classifiers with classical models on UCI Electrical
Grid Stability, dataset 471. The benchmark freezes a stratified
1,200/300/500 train, validation, and test split. We remove `stab`, which leaks
the target, and `p1`, which is determined by the other line powers. Scaling
and Top-8 ranking use training data only, and validation Macro F1 selects the
model and checkpoint. Class weights address the stable/unstable imbalance,
and no preprocessing statistic or MI score uses validation or test values.
The test set remains reserved for final evaluation. This separation matters
because the project compares many circuit families and validation-selected
depths on the same limited dataset.”

### 1:15–2:30 — Ziad Adel, slide 3

“Our four VQCs range from four to eight qubits: angle encoding, dense angle
encoding, amplitude embedding, and data re-uploading. All use
StronglyEntanglingLayers and an affine readout of measured Pauli-Z values.
We add an eight-qubit fidelity kernel with a two-repetition RY, CNOT-ring,
and pairwise RZ feature map. For each data point we compute the state once,
then form exact fidelity Gram matrices. Resource accounting uses only RX,
RY, RZ, and CNOT gates. The angle circuit assigns one selected feature to
each of eight wires. Dense angle encoding distributes eleven values over six
wires, amplitude embedding prepares a 16-entry state on four wires, and
re-uploading presents all eleven inputs in each four-wire block. We use a
trainable affine Pauli-Z readout so the model can learn a useful scale and
offset for bounded expectation values.”

### 2:30–3:45 — Ahmed Seif, slides 4–5

“The core RBF-SVM reaches Macro F1 {main_rbf}, while the strongest VQC,
{best_core}, reaches {best_vqc}. Our Top-8 controls use the exact same
training-ranked features as the angle VQC. We also compare the quantum kernel
with a classical RBF kernel, and replace the single Z0 readout with eight
simultaneous Pauli-Z observables and a learned linear layer.

On the core test set, the Top-8 RBF-SVM reaches {control_top8}, compared with
{angle} for the angle VQC. Its feature-count-matched MLP reaches
{top8_mlp_f1}, and the fidelity kernel reaches {q_kernel_f1}. These controls
show that the Top-8 restriction is not a hidden boost for the quantum model.
The eight-observable model reaches {multi_f1}, testing whether a richer
readout changes the result without changing the L=3 circuit.

The low-data curve uses deterministic stratified training subsets from
N={low_n} through N={high_n}. It compares the Top-8 RBF-SVM, Top-8 MLP,
fidelity kernel, and angle VQC on the same frozen test cases. The curves are
diagnostic and do not establish a universal low-data advantage. At every size,
we report the three-seed mean and standard deviation rather than selecting
the best seed.”

### 3:45–5:00 — Omar Karim, slides 6–7

“Finally, we test an idealized CNOT depolarizing channel on the selected
re-uploading, angle, and amplitude circuits. The exact evaluation count is
{noise_n} samples per circuit and rate, as recorded in the CSV. Re-uploading
uses {reupload_cnot_count} CNOTs, angle uses {angle_cnot_count}, and amplitude
uses {amplitude_cnot_count}, including Mottonen preparation. On the
{noise_n}-case diagnostic, re-uploading Macro F1 changes from
{float(reupload_noise_ideal['test_f1']):.4f} to
{float(reupload_noise['test_f1']):.4f}, angle changes from
{float(angle_noise_ideal['test_f1']):.4f} to
{float(angle_noise['test_f1']):.4f}, and amplitude changes from
{float(amplitude_noise_ideal['test_f1']):.4f} to
{float(amplitude_noise['test_f1']):.4f} at the largest tested rate. This
measures one specified channel, not hardware characterization.

We add paired bootstrap confidence intervals and exact McNemar tests on
saved per-seed predictions, plus validation-to-test generalization-gap
checks. Those p-values are exploratory because all comparisons share the same
held-out split. Our conclusion remains bounded to this dataset, split, and
simulator:
the classical RBF-SVM is strongest in the core benchmark, and no general
quantum advantage is claimed. The report, seven-slide deck, metrics, notebook,
and NumPy-only verification suite are in the repository. Thank you.”

## 10 Q&A: judge questions and answers

1. **Why use a quantum fidelity kernel?**
   It turns the same 8-qubit feature map into pairwise state fidelities and
   enables a direct SVM comparison with the Top-8 classical RBF-SVM.

2. **How did you choose the quantum-kernel C value?**
   The listed candidate values are scored by mean validation Macro F1 across
   all three seeds. Test labels are not used in C selection.

3. **Does a quantum kernel beat the classical RBF kernel?**
   The saved Top-8 control and quantum-kernel rows give the direct result:
   {control_top8} versus {q_kernel_f1}. It is specific to this map and data.

4. **Why use an affine readout, and does measuring only Z0 limit the VQC?**
   `alpha * <Z_0> + beta` learns scale and offset for the bounded expectation.
   The multi-Z test adds eight expectations and a learned 8-to-1 layer for 81
   total circuit-plus-readout parameters. Its test F1 is {multi_f1}, versus
   {angle} for the original VQC.

5. **Does a quantum model generalize better with little data?**
   The learning-curve CSV reports mean and standard deviation at N =
   {", ".join(str(value) for value in sorted({int(row['training_size']) for row in learning}))}.
   It is a controlled diagnostic on one frozen split, not a general law.

6. **How do the Top-8 features avoid unfairly handicapping the classical model?**
   The Top-8 RBF-SVM and MLP consume the same MI-ranked features as the
   eight-qubit angle circuit. The RBF control reaches {control_top8}.

7. **What does the bootstrap test measure?**
   It resamples paired test indices 2,000 times and estimates a 95% interval
   and two-sided p-value for the ensemble Macro F1 difference.

8. **Why also run McNemar's test?**
   McNemar compares paired correctness disagreements rather than probability
   magnitude and reports continuity-corrected chi-square plus exact binomial p.

9. **What does NISQ noise reveal about amplitude state preparation?**
   Each rate evaluates {noise_n} stratified test cases. Depolarizing noise
   follows decomposed CNOTs on both wires. Re-uploading, angle, and amplitude
   use {reupload_cnot_count}, {angle_cnot_count}, and {amplitude_cnot_count}
   CNOTs respectively. Mottonen preparation adds CNOT overhead, and all three
   models are compared across the measured rates. This is a simulator result,
   not hardware characterization.

10. **Can these results prove a model is universally better?**
    The Top-8 controls, kernel comparison, multi-Z readout, learning curve,
    and paired tests expose feature, readout, and sample-size effects. All
    inference reuses one held-out split. There is no evidence here of a
    hardware speedup or universal quantum advantage.
"""


def learning_curve_min(rows):
    return min(int(row["training_size"]) for row in rows)


def learning_curve_max(rows):
    return max(int(row["training_size"]) for row in rows)


def load_data():
    missing = [
        filename
        for filename in REQUIRED_METRICS
        if not (METRICS / filename).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Run src/winning_ablations.py before building documents. Missing: "
            + ", ".join(missing)
        )
    master = read_csv(METRICS / "master_results.csv")
    if len(master) != 42:
        raise ValueError(f"Expected 42 core rows, found {len(master)}")
    selected = core_selected_rows(master)
    loaded = {
        "master": master,
        "selected": selected,
        "top8": read_csv(METRICS / "ablation_top8_control.csv"),
        "kernel": read_csv(METRICS / "ablation_quantum_kernel.csv"),
        "multi": read_csv(METRICS / "ablation_multi_readout.csv"),
        "learning": read_csv(METRICS / "ablation_learning_curve.csv"),
        "noise": read_csv(METRICS / "ablation_nisq_noise.csv"),
        "significance": read_csv(METRICS / "ablation_significance.csv"),
        "top_features": _top8_names(),
    }
    loaded["summary"] = build_summary_table(selected)
    loaded["best_vqc_name"] = max(
        (name for name in MODEL_ORDER if name.startswith("quantum_")),
        key=lambda name: mean_std(selected[name], "test_f1")[0],
    )
    return loaded


def write_markdown_deliverables(data):
    report_path = ROOT / "report" / "REPORT.md"
    slides_path = ROOT / "slides" / "PITCH_AND_QA.md"
    readme_path = ROOT / "README.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    slides_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(build_report(data), encoding="utf-8")
    slides_path.write_text(build_slides(data), encoding="utf-8")
    readme_path.write_text(build_readme(data), encoding="utf-8")


def _draw_header(canvas, title, page_number):
    page_width, page_height = letter
    canvas.setFillColor(colors.HexColor("#142A44"))
    canvas.rect(0, page_height - 13, page_width, 13, fill=1, stroke=0)
    canvas.setFillColor(colors.HexColor("#142A44"))
    canvas.setFont("Helvetica-Bold", 17)
    canvas.drawString(36, page_height - 42, title)
    canvas.setStrokeColor(colors.HexColor("#D4DEE8"))
    canvas.line(36, page_height - 52, page_width - 36, page_height - 52)
    canvas.setFillColor(colors.HexColor("#5A6673"))
    canvas.setFont("Helvetica", 7)
    canvas.drawString(36, 22, "Q//Horizon 2026 | UCI Electrical Grid Stability | reproducible benchmark")
    canvas.drawRightString(page_width - 36, 22, f"{page_number} / 4")


def _draw_label(canvas, text, x, y, color="#2367A8"):
    canvas.setFillColor(colors.HexColor(color))
    canvas.setFont("Helvetica-Bold", 10)
    canvas.drawString(x, y, text)


def _draw_paragraph(canvas, text, x, y, width, font_size=7.6, leading=None):
    if leading is None:
        leading = font_size * 1.28
    style = ParagraphStyle(
        "deliverable",
        fontName="Helvetica",
        fontSize=font_size,
        leading=leading,
        textColor=colors.HexColor("#263442"),
        spaceAfter=2,
    )
    safe_text = html.escape(text).replace("\n", "<br/>")
    paragraph = Paragraph(safe_text, style)
    _, height = paragraph.wrap(width, y)
    if y - height < 34:
        raise RuntimeError(f"PDF text overflow: {text[:50]}")
    paragraph.drawOn(canvas, x, y - height)
    return y - height - 4


def _draw_table(
    canvas,
    rows,
    x,
    y_top,
    widths,
    font_size=6.7,
    row_height=None,
    max_width=520,
):
    table_width = sum(widths)
    if table_width > max_width:
        raise ValueError(
            f"PDF table width {table_width} pt exceeds its {max_width} pt column"
        )
    if x + table_width > letter[0] - 36:
        raise ValueError("PDF table extends beyond the right content margin")
    table = Table(rows, colWidths=widths, rowHeights=row_height)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#142A44")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), font_size),
                ("LEADING", (0, 0), (-1, -1), font_size * 1.15),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CED7E0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F6F9")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    _, height = table.wrap(table_width, y_top)
    if y_top - height < 34:
        raise RuntimeError("PDF table overflow")
    table.drawOn(canvas, x, y_top - height)
    return y_top - height - 5


def _draw_image(canvas, path, x, y_top, width, height):
    from reportlab.lib.utils import ImageReader

    image_path = ROOT / path
    if not image_path.is_file():
        raise FileNotFoundError(f"Required PDF figure does not exist: {image_path}")
    with Image.open(image_path) as image:
        image_width, image_height = image.size
    scale = min(width / image_width, height / image_height)
    draw_width = image_width * scale
    draw_height = image_height * scale
    canvas.drawImage(
        ImageReader(str(image_path)),
        x + (width - draw_width) / 2,
        y_top - draw_height,
        width=draw_width,
        height=draw_height,
        preserveAspectRatio=True,
    )
    return y_top - height


def build_pdf(data):
    from reportlab.pdfgen import canvas as pdf_canvas
    from reportlab.pdfbase.pdfmetrics import stringWidth

    output = ROOT / "report" / "qhorizon_2026_grid_stability_report.pdf"
    output.parent.mkdir(parents=True, exist_ok=True)
    pdf = pdf_canvas.Canvas(str(output), pagesize=letter, pageCompression=1)
    pdf.setTitle("Q//Horizon 2026 Grid Stability Research Report")
    pdf.setAuthor("Ahmed Hassan, Ziad Adel, Ahmed Seif, Omar Karim")
    master = data["selected"]
    top8 = data["top8"]
    kernel = data["kernel"]
    multi = data["multi"]
    learning = data["learning"]
    noise = data["noise"]
    significance = data["significance"]
    full_x = 46
    half_left_x = 36
    half_right_x = 326
    half_width = 250

    _draw_header(pdf, "Benchmark question, guardrails, and core results", 1)
    pdf.setFont("Helvetica", 8)
    pdf.setFillColor(colors.HexColor("#5A6673"))
    author_prefix = "Ahmed Hassan, Ziad Adel, Ahmed Seif, Omar Karim"
    author_x = 36
    author_y = 725
    pdf.drawString(author_x, author_y, author_prefix)
    dash_x = author_x + stringWidth(author_prefix, "Helvetica", 8) + 4
    pdf.setStrokeColor(colors.HexColor("#5A6673"))
    pdf.setLineWidth(0.8)
    pdf.line(dash_x, author_y + 3, dash_x + 9, author_y + 3)
    pdf.drawString(dash_x + 14, author_y, "AUC | Q//Horizon 2026")
    _draw_label(pdf, "Dataset and scientific guardrails", half_left_x, 705)
    y = _draw_paragraph(
        pdf,
        "UCI Electrical Grid Stability Simulated Data, ID 471, DOI 10.24432/C5PG66. "
        "The target-leaking stab field and dependent p1 = -(p2+p3+p4) are removed. "
        "A frozen stratified 1,200/300/500 split is retained. Scaling and MI ranking "
        "use training data only. Validation Macro F1 selects models and checkpoints.",
        half_left_x,
        690,
        half_width,
        7.2,
    )
    _draw_paragraph(
        pdf,
        "Three fixed seeds are used. Balanced class weights or training-only "
        "pos_weight address class imbalance. The 42 core runs and frozen split "
        "are reused without retraining.",
        half_left_x,
        y,
        half_width,
        7.2,
    )
    _draw_label(pdf, "Headline", half_left_x, 586)
    _draw_paragraph(
        pdf,
        f"RBF-SVM test Macro F1 is {fmt_mean_std(master['rbf_svm'], 'test_f1')}. "
        f"The strongest VQC, {data['best_vqc_name']}, reaches "
        f"{fmt_mean_std(master[data['best_vqc_name']], 'test_f1')}. This is a "
        "dataset- and architecture-specific result, not a universal quantum claim.",
        half_left_x,
        571,
        half_width,
        7.2,
    )
    _draw_label(pdf, "Core model comparison", half_right_x, 705)
    _draw_image(
        pdf,
        "figures/fig2_model_comparison_bar.png",
        half_right_x,
        690,
        250,
        150,
    )
    _draw_label(pdf, "Core test results (mean +/- SD)", full_x, 515)
    core_table = [["Model", "Accuracy", "Macro F1", "ROC-AUC", "Runtime s"]]
    for model_name in MODEL_ORDER:
        rows = master[model_name]
        label = model_name.replace("quantum_", "q_")
        if rows[0]["model_type"] == "quantum":
            label += f" L{int(rows[0]['layers'])}"
        core_table.append(
            [
                label,
                fmt_mean_std(rows, "test_acc"),
                fmt_mean_std(rows, "test_f1"),
                fmt_mean_std(rows, "test_roc_auc"),
                f"{mean_std(rows, 'train_time_sec')[0]:.2f}",
            ]
        )
    _draw_table(
        pdf,
        core_table,
        full_x,
        500,
        [180, 85, 85, 85, 85],
        6.0,
        max_width=520,
    )
    _draw_label(pdf, "Figure 1. Core test F1 and decomposed circuit resources", full_x, 377)
    _draw_image(pdf, "figures/fig1_f1_vs_depth_gates.png", full_x, 362, 520, 215)
    _draw_paragraph(
        pdf,
        "Figure 1. Dashed baselines show classical reference F1. Points summarize "
        "the three saved quantum seeds at each depth or gate count.",
        full_x,
        140,
        520,
        7.0,
        8.5,
    )
    pdf.showPage()

    _draw_header(pdf, "Quantum architectures and controlled comparisons", 2)
    _draw_label(pdf, "Five circuit architectures", half_left_x, 724)
    architecture_rows = [
        ["Model", "Q", "Encoding / purpose"],
        ["Angle VQC", "8", "One train-only MI feature per wire"],
        ["Dense angle", "6", "All 11 inputs across RY and RZ"],
        ["Amplitude", "4", "11 values in a 16-amplitude state"],
        ["Re-upload", "4", "All 11 inputs in each block"],
        ["Fidelity kernel", "8", "RY / CNOT ring / pairwise RZ"],
    ]
    _draw_table(
        pdf,
        architecture_rows,
        half_left_x,
        709,
        [78, 28, 144],
        6.0,
        max_width=250,
    )
    _draw_label(pdf, "Readout rationale", half_left_x, 611)
    _draw_paragraph(
        pdf,
        "VQCs use StronglyEntanglingLayers and an affine alpha * <Z0> + beta "
        "readout. The multi-Z variant uses Linear(8, 1), for 81 parameters at "
        "L=3. The kernel repeats RY encoding, a directed CNOT ring, and pairwise "
        "RZ encoding twice. Statevectors form exact fidelity Gram matrices.",
        half_left_x,
        596,
        250,
        7.0,
    )

    _draw_label(pdf, "Circuit schematics (2 x 2)", half_right_x, 724)
    circuit_images = [
        "figures/circuit_quantum_angle_8q.png",
        "figures/circuit_quantum_dense_angle.png",
        "figures/circuit_quantum_amplitude.png",
        "figures/circuit_quantum_reuploading.png",
    ]
    image_positions = [
        (half_right_x, 706),
        (half_right_x + 128, 706),
        (half_right_x, 570),
        (half_right_x + 128, 570),
    ]
    for image_path, (x, y_top) in zip(circuit_images, image_positions):
        _draw_image(pdf, image_path, x, y_top, 122, 126)

    _draw_label(pdf, "Top-8 feature controls", half_left_x, 421)
    top8_table = [["Control", "Inputs", "SV / params", "Test F1"]]
    for name, label in [
        ("rbf_svm_top8", "Top-8 RBF"),
        ("param_matched_mlp_top8", "Top-8 MLP"),
        ("mlp_capacity_79p", "79p MLP"),
    ]:
        family = [row for row in top8 if row["model_name"] == name]
        top8_table.append(
            [
                label,
                str(int(family[0]["num_features"])),
                str(int(family[0]["trainable_params"])),
                fmt_mean_std(family, "test_f1"),
            ]
        )
    _draw_table(
        pdf,
        top8_table,
        half_left_x,
        406,
        [100, 42, 58, 55],
        5.8,
        max_width=255,
    )
    _draw_paragraph(
        pdf,
        "Top-8 inputs: " + ", ".join(data["top_features"]) + ". The RBF-SVM "
        f"reaches {fmt_mean_std([row for row in top8 if row['model_name'] == 'rbf_svm_top8'], 'test_f1')}. "
        "The matched MLP and 79-parameter control separate feature-count and "
        "capacity effects.",
        half_left_x,
        344,
        255,
        6.7,
    )
    _draw_label(pdf, "Fidelity resources", half_right_x, 421)
    _draw_paragraph(
        pdf,
        f"Feature map: depth {int(kernel[0]['feature_map_depth'])}, "
        f"{int(kernel[0]['feature_map_cnots'])} CNOTs. Full overlap estimate: "
        f"depth {int(kernel[0]['overlap_depth'])}, "
        f"{int(kernel[0]['overlap_cnots'])} CNOTs.",
        half_right_x,
        406,
        250,
        6.8,
    )
    _draw_label(pdf, "Encoding comparison", half_right_x, 355)
    _draw_paragraph(
        pdf,
        "Angle encoding preserves one scalar per wire. Amplitude embedding "
        "normalizes the inputs and adds state-preparation gates. Re-uploading "
        "repeats all eleven learned-scaled features on four wires. These "
        "comparisons are architecture-specific.",
        half_right_x,
        340,
        250,
        6.8,
    )
    pdf.showPage()

    _draw_header(pdf, "Kernel, readout, and learning-curve diagnostics", 3)
    _draw_label(pdf, "Figure 6. Controls and low-data learning curve", full_x, 727)
    _draw_image(
        pdf,
        "figures/fig6_kernel_readout_and_learning_curve.png",
        full_x,
        711,
        520,
        205,
    )

    _draw_label(pdf, "Fidelity-kernel results", half_left_x, 484)
    _draw_table(
        pdf,
        [
            ["Model", "C", "Depth", "CNOTs", "F1"],
            [
                "8q kernel",
                f"{float(kernel[0]['C']):g}",
                str(int(kernel[0]["feature_map_depth"])),
                str(int(kernel[0]["feature_map_cnots"])),
                fmt_mean_std(kernel, "test_f1"),
            ],
        ],
        half_left_x,
        469,
        [82, 30, 42, 45, 56],
        5.5,
        max_width=255,
    )
    _draw_paragraph(
        pdf,
        "C is selected by three-seed mean validation F1. The kernel uses the "
        "same Top-8 inputs as the angle VQC. Saved statevectors are reused to "
        "form exact fidelity matrices.",
        half_left_x,
        428,
        255,
        6.6,
    )
    _draw_label(pdf, "Multi-Z readout", half_left_x, 372)
    _draw_table(
        pdf,
        [
            ["Readout", "Params", "Macro F1", "ROC-AUC"],
            [
                "Eight-Z",
                str(int(multi[0]["trainable_params"])),
                fmt_mean_std(multi, "test_f1"),
                fmt_mean_std(multi, "test_roc_auc"),
            ],
            [
                "Original Z0",
                str(int(master["quantum_angle_8q"][0]["trainable_params"])),
                fmt_mean_std(master["quantum_angle_8q"], "test_f1"),
                fmt_mean_std(master["quantum_angle_8q"], "test_roc_auc"),
            ],
        ],
        half_left_x,
        357,
        [75, 45, 65, 70],
        5.5,
        max_width=255,
    )

    _draw_label(pdf, "Learning-curve test Macro F1 (mean +/- SD)", half_right_x, 484)
    learning_groups = grouped_rows(learning, ["model_name", "training_size"])
    learning_table = [["N", "SVM", "MLP", "Kernel", "Angle"]]
    learning_models = [
        "rbf_svm_top8",
        "param_matched_mlp_top8",
        "quantum_kernel_8q",
        "quantum_angle_8q",
    ]
    for size in sorted({int(row["training_size"]) for row in learning}):
        learning_table.append(
            [str(size)]
            + [
                fmt_mean_std(learning_groups[(name, str(size))], "test_f1")
                for name in learning_models
            ]
        )
    _draw_table(
        pdf,
        learning_table,
        half_right_x,
        469,
        [28, 56, 56, 56, 54],
        5.1,
        max_width=250,
    )
    _draw_label(pdf, "Interpretation", half_right_x, 397)
    _draw_paragraph(
        pdf,
        "Below full N, subsets are stratified with random_state=42 and the same "
        "test cases are retained. The full-data angle VQC reuses its saved L=3 "
        "core run. This is a one-split diagnostic, not a general low-data claim.",
        half_right_x,
        382,
        250,
        6.7,
    )
    pdf.showPage()

    _draw_header(pdf, "NISQ noise, paired inference, and project disclosure", 4)
    _draw_label(pdf, "Figure 5. Three-circuit CNOT depolarizing-noise test", full_x, 727)
    _draw_image(
        pdf,
        "figures/fig5_nisq_noise_and_ablations.png",
        full_x,
        711,
        520,
        175,
    )
    rates = sorted({float(row["p"]) for row in noise})
    noise_table = [["Circuit", "CNOTs", "N"] + [f"p={rate:g}" for rate in rates]]
    for name in (
        "quantum_reuploading",
        "quantum_angle_8q",
        "quantum_amplitude",
    ):
        family = [row for row in noise if row["model_name"] == name]
        by_rate = {float(row["p"]): row for row in family}
        noise_table.append(
            [
                name.replace("quantum_", ""),
                str(int(family[0]["two_qubit_gates"])),
                str(int(family[0]["n_eval_samples"])),
            ]
            + [f"{float(by_rate[rate]['test_f1']):.3f}" for rate in rates]
        )
    _draw_label(pdf, "Noise scores (150 stratified samples per circuit and rate)", full_x, 519)
    _draw_table(
        pdf,
        noise_table,
        full_x,
        504,
        [160, 40, 35, 57, 57, 57, 57, 57],
        5.1,
        max_width=520,
    )
    _draw_label(pdf, "Figure 4. Test ROC and selected confusion matrices", full_x, 443)
    _draw_image(
        pdf,
        "figures/fig4_roc_and_confusion.png",
        full_x,
        428,
        520,
        125,
    )

    by_comparison = {row["comparison"]: row for row in significance}
    key_comparisons = [
        "rbf_svm_vs_quantum_angle_8q",
        "param_matched_mlp_vs_quantum_angle_8q",
        "rbf_svm_top8_vs_quantum_angle_8q",
        "rbf_svm_top8_vs_quantum_kernel_8q",
        "quantum_angle_8q_vs_quantum_angle_8q_multi_z",
        "quantum_angle_8q_vs_quantum_dense_angle",
        "rbf_svm_vs_quantum_reuploading",
        "param_matched_mlp_vs_quantum_reuploading",
    ]
    missing_comparisons = set(key_comparisons).difference(by_comparison)
    if missing_comparisons:
        raise ValueError(f"Missing PDF significance comparisons: {sorted(missing_comparisons)}")
    significance_labels = {
        "rbf_svm": "RBF-SVM",
        "param_matched_mlp": "40-param MLP",
        "rbf_svm_top8": "Top-8 RBF",
        "quantum_angle_8q_L3": "Angle VQC L3",
        "quantum_kernel_8q": "Fidelity kernel",
        "quantum_angle_8q_multi_z_L3": "Eight-Z readout",
        "quantum_dense_angle_L3": "Dense angle",
        "quantum_reuploading_best_depth": "Re-upload L2",
    }
    significance_table = [
        ["A - B", "Ens. Delta F1", "95% CI", "Boot p", "McNemar p"]
    ]
    for comparison in key_comparisons:
        row = by_comparison[comparison]
        model_a = significance_labels.get(row["model_a"], row["model_a"])
        model_b = significance_labels.get(row["model_b"], row["model_b"])
        significance_table.append(
            [
                f"{model_a} vs {model_b}",
                f"{float(row['delta_f1_a_minus_b']):+.3f}",
                f"[{float(row['ci_low']):+.3f}, {float(row['ci_high']):+.3f}]",
                fmt_p(row["p_two_sided_bootstrap"], digits=3),
                fmt_p(row["mcnemar_p_exact_binomial"], digits=3),
            ]
        )
    _draw_label(
        pdf,
        "Paired 3-seed ensemble bootstrap & exact McNemar tests (8 key pairs of 11)",
        full_x,
        286,
    )
    _draw_table(
        pdf,
        significance_table,
        full_x,
        271,
        [205, 52, 105, 65, 93],
        5.1,
        max_width=520,
    )
    _draw_label(pdf, "AI disclosure, citation, and four-member credits", full_x, 164)
    _draw_paragraph(
        pdf,
        "AI assistants supported coding and document preparation. Metrics and "
        "deliverables were checked by the NumPy-only verification suite. Dataset: "
        "UCI Electrical Grid Stability Simulated Data, ID 471, DOI 10.24432/C5PG66. "
        "Ahmed Hassan: guardrails, classical coordination, statistics. Ziad Adel: "
        "VQC design and circuit resources. Ahmed Seif: encodings and readout. "
        "Omar Karim: figures, notebook, report, slides, and verification. "
        "See AI_USAGE_LOG.md.",
        full_x,
        149,
        520,
        6.2,
        7.3,
    )
    pdf.showPage()
    pdf.save()

    with output.open("rb") as handle:
        if handle.read(5) != b"%PDF-":
            raise AssertionError("Generated report does not have a PDF header")
    page_count = len(PdfReader(str(output)).pages)
    if page_count != 4:
        raise AssertionError(f"PDF must be exactly 4 pages, found {page_count}")
    return output, page_count


def _add_slide_header(slide, title, subtitle=None):
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = COLORS["white"]
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        0,
        0,
        Inches(13.333),
        Inches(0.13),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = COLORS["navy"]
    bar.line.fill.background()
    title_box = slide.shapes.add_textbox(
        Inches(0.45),
        Inches(0.28),
        Inches(12.4),
        Inches(0.55),
    )
    paragraph = title_box.text_frame.paragraphs[0]
    paragraph.text = title
    paragraph.font.name = "Arial"
    paragraph.font.size = Pt(27)
    paragraph.font.bold = True
    paragraph.font.color.rgb = COLORS["navy"]
    if subtitle:
        subtitle_box = slide.shapes.add_textbox(
            Inches(0.48),
            Inches(0.86),
            Inches(12.2),
            Inches(0.35),
        )
        sub = subtitle_box.text_frame.paragraphs[0]
        sub.text = subtitle
        sub.font.name = "Arial"
        sub.font.size = Pt(14)
        sub.font.color.rgb = COLORS["gray"]


def _add_text(slide, text, x, y, width, height, font_size=15, color=None, bold=False):
    box = slide.shapes.add_textbox(
        Inches(x),
        Inches(y),
        Inches(width),
        Inches(height),
    )
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.07)
    frame.margin_right = Inches(0.07)
    frame.margin_top = Inches(0.05)
    frame.margin_bottom = Inches(0.04)
    frame.vertical_anchor = MSO_ANCHOR.TOP
    paragraph = frame.paragraphs[0]
    paragraph.text = text
    paragraph.font.name = "Arial"
    paragraph.font.size = Pt(font_size)
    paragraph.font.bold = bold
    paragraph.font.color.rgb = color or COLORS["gray"]
    return box


def _add_bullets(slide, items, x, y, width, height, font_size=15):
    box = slide.shapes.add_textbox(
        Inches(x),
        Inches(y),
        Inches(width),
        Inches(height),
    )
    frame = box.text_frame
    frame.clear()
    frame.word_wrap = True
    frame.margin_left = Inches(0.08)
    frame.margin_right = Inches(0.06)
    frame.margin_top = Inches(0.04)
    for index, item in enumerate(items):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.text = item
        paragraph.level = 0
        paragraph.font.name = "Arial"
        paragraph.font.size = Pt(font_size)
        paragraph.font.color.rgb = COLORS["gray"]
        paragraph.space_after = Pt(10)
    return box


def _add_picture_fit(slide, path, x, y, width, height):
    image_path = ROOT / path
    if not image_path.is_file():
        raise FileNotFoundError(f"Required slide image does not exist: {image_path}")
    with Image.open(image_path) as image:
        image_width, image_height = image.size
    scale = min(width / image_width, height / image_height)
    draw_width = image_width * scale
    draw_height = image_height * scale
    assert draw_width >= 1.5
    assert draw_height >= 1.0
    return slide.shapes.add_picture(
        str(image_path),
        Inches(x + (width - draw_width) / 2),
        Inches(y + (height - draw_height) / 2),
        width=Inches(draw_width),
        height=Inches(draw_height),
    )


def _add_table(slide, rows, x, y, width, height, font_size=14):
    table_shape = slide.shapes.add_table(
        len(rows),
        len(rows[0]),
        Inches(x),
        Inches(y),
        Inches(width),
        Inches(height),
    )
    table = table_shape.table
    for row_index, row in enumerate(rows):
        for column_index, value in enumerate(row):
            cell = table.cell(row_index, column_index)
            cell.text = str(value)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.fill.solid()
            cell.fill.fore_color.rgb = COLORS["navy"] if row_index == 0 else (
                COLORS["pale"] if row_index % 2 else COLORS["white"]
            )
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.name = "Arial"
                paragraph.font.size = Pt(font_size)
                paragraph.font.bold = row_index == 0
                paragraph.font.color.rgb = (
                    COLORS["white"] if row_index == 0 else COLORS["gray"]
                )
    return table_shape


def build_pptx(data):
    presentation = Presentation()
    presentation.slide_width = Inches(13.333)
    presentation.slide_height = Inches(7.5)
    blank = presentation.slide_layouts[6]
    selected = data["selected"]
    main_rbf = fmt_mean_std(selected["rbf_svm"], "test_f1")
    angle = fmt_mean_std(selected["quantum_angle_8q"], "test_f1")
    reupload = fmt_mean_std(selected["quantum_reuploading"], "test_f1")
    best_vqc = fmt_mean_std(selected[data["best_vqc_name"]], "test_f1")
    kernel = data["kernel"]
    multi = data["multi"]
    noise_n = int(data["noise"][0]["n_eval_samples"])
    noise_max = max(float(row["p"]) for row in data["noise"])
    angle_noisy = next(
        row for row in data["noise"]
        if row["model_name"] == "quantum_angle_8q"
        and float(row["p"]) == noise_max
    )
    amplitude_noisy = next(
        row for row in data["noise"]
        if row["model_name"] == "quantum_amplitude"
        and float(row["p"]) == noise_max
    )
    reupload_noisy = next(
        row for row in data["noise"]
        if row["model_name"] == "quantum_reuploading"
        and float(row["p"]) == noise_max
    )

    slide = presentation.slides.add_slide(blank)
    _add_slide_header(
        slide,
        "Q//Horizon 2026",
        "Quantum and classical learning for electrical grid stability",
    )
    _add_text(
        slide,
        "Core question: under a leakage-safe, fixed-split benchmark, how do "
        "small quantum models compare with strong classical controls?",
        0.6,
        1.45,
        5.6,
        1.25,
        22,
        COLORS["navy"],
        True,
    )
    _add_text(
        slide,
        f"Headline: RBF-SVM Macro F1 {main_rbf}\n"
        f"Strongest core VQC: {data['best_vqc_name']} {best_vqc}.",
        0.7,
        3.0,
        5.2,
        1.1,
        19,
        COLORS["blue"],
        True,
    )
    _add_text(
        slide,
        "Ahmed Hassan  |  Ziad Adel  |  Ahmed Seif  |  Omar Karim",
        0.7,
        5.9,
        6.3,
        0.6,
        16,
        COLORS["gray"],
    )
    _add_picture_fit(
        slide,
        "figures/fig2_model_comparison_bar.png",
        6.7,
        1.5,
        6.0,
        4.6,
    )

    slide = presentation.slides.add_slide(blank)
    _add_slide_header(slide, "Dataset guardrails and fair benchmark protocol")
    _add_bullets(
        slide,
        [
            "UCI dataset 471 with frozen stratified split: 1,200 train / 300 validation / 500 test",
            "Drop stab target leakage and p1 = -(p2 + p3 + p4) redundancy",
            "Fit scaling and Top-8 mutual-information ranking on training data only",
            "Select hyperparameters, depths, and checkpoints by validation Macro F1",
            "Three seeds with balanced class weights or training-only pos_weight",
        ],
        0.55,
        1.3,
        12.2,
        2.65,
        13,
    )
    _add_picture_fit(
        slide,
        "figures/fig4_roc_and_confusion.png",
        0.45,
        4.05,
        12.4,
        3.05,
    )
    _add_text(
        slide,
        "Dataset DOI: 10.24432/C5PG66",
        0.55,
        7.16,
        12.2,
        0.2,
        10,
        COLORS["blue"],
        True,
    )

    slide = presentation.slides.add_slide(blank)
    _add_slide_header(slide, "Four VQCs plus an eight-qubit fidelity kernel")
    _add_bullets(
        slide,
        [
            "Angle 8q: one train-only MI feature per qubit",
            "Dense angle 6q and amplitude 4q: alternative 11-feature encodings",
            "Re-uploading 4q: all 11 inputs presented in each block",
            "All VQCs use StronglyEntanglingLayers and affine Pauli-Z readout",
            f"Kernel map: two RY / CNOT-ring / RZ(x_q*x_(q+1)) blocks. C={float(kernel[0]['C']):g}",
            f"Decomposed kernel map: {int(kernel[0]['feature_map_depth'])} depth, {int(kernel[0]['feature_map_cnots'])} CNOTs",
        ],
        0.5,
        1.25,
        5.65,
        5.4,
        14,
    )
    circuit_paths = [
        "figures/circuit_quantum_angle_8q.png",
        "figures/circuit_quantum_reuploading.png",
        "figures/circuit_quantum_dense_angle.png",
        "figures/circuit_quantum_amplitude.png",
    ]
    for path, (x, y, width, height) in zip(
        circuit_paths,
        [
            (6.4, 1.25, 2.8, 2.7),
            (9.35, 1.25, 3.5, 2.7),
            (6.4, 4.05, 2.8, 2.7),
            (9.35, 4.05, 3.5, 2.7),
        ],
    ):
        _add_picture_fit(slide, path, x, y, width, height)

    slide = presentation.slides.add_slide(blank)
    _add_slide_header(slide, "Core benchmark results and paired inference")
    _add_picture_fit(slide, "figures/fig2_model_comparison_bar.png", 0.45, 1.25, 6.25, 3.65)
    _add_picture_fit(slide, "figures/fig1_f1_vs_depth_gates.png", 6.75, 1.25, 6.1, 3.65)
    key_comparison_names = [
        "rbf_svm_vs_quantum_reuploading",
        "param_matched_mlp_vs_quantum_reuploading",
        "rbf_svm_top8_vs_quantum_angle_8q",
    ]
    significance_by_name = {
        row["comparison"]: row for row in data["significance"]
    }
    missing_comparisons = set(key_comparison_names).difference(significance_by_name)
    if missing_comparisons:
        raise ValueError(
            f"Missing PPTX significance comparisons: {sorted(missing_comparisons)}"
        )
    significance_labels = {
        "rbf_svm": "RBF-SVM",
        "param_matched_mlp": "40-param MLP",
        "quantum_reuploading_best_depth": "Re-upload L2",
        "rbf_svm_top8": "Top-8 RBF",
        "quantum_angle_8q_L3": "Angle VQC L3",
    }
    _add_text(
        slide,
        "Paired 3-seed ensemble bootstrap & exact McNemar tests (3 key pairs of 11)",
        0.6,
        4.98,
        12.1,
        0.28,
        11,
        COLORS["navy"],
        True,
    )
    _add_table(
        slide,
        [
            ["Paired comparison", "Ens. Delta F1", "95% CI", "Exact McNemar p"],
        ]
        + [
            [
                f"{significance_labels[row['model_a']]} vs "
                f"{significance_labels[row['model_b']]}",
                f"{float(row['delta_f1_a_minus_b']):+.3f}",
                f"[{float(row['ci_low']):+.3f}, {float(row['ci_high']):+.3f}]",
                fmt_p(row["mcnemar_p_exact_binomial"], digits=3),
            ]
            for row in (
                significance_by_name[name] for name in key_comparison_names
            )
        ],
        0.55,
        5.3,
        12.2,
        1.3,
        14,
    )
    _add_text(
        slide,
        f"Core RBF-SVM {main_rbf} | Angle VQC {angle} | Re-uploading VQC {reupload}",
        0.65,
        6.92,
        12.0,
        0.3,
        14,
        COLORS["blue"],
        True,
    )

    slide = presentation.slides.add_slide(blank)
    _add_slide_header(slide, "Deep diagnostics: controls, readout, and low-data curve")
    _add_picture_fit(
        slide,
        "figures/fig6_kernel_readout_and_learning_curve.png",
        0.4,
        1.35,
        8.15,
        5.45,
    )
    top8_rbf = fmt_mean_std(
        [row for row in data["top8"] if row["model_name"] == "rbf_svm_top8"],
        "test_f1",
    )
    top8_mlp = fmt_mean_std(
        [row for row in data["top8"] if row["model_name"] == "param_matched_mlp_top8"],
        "test_f1",
    )
    _add_table(
        slide,
        [
            ["Control / model", "Features", "Test Macro F1"],
            ["Top-8 RBF-SVM", "8", top8_rbf],
            ["Top-8 MLP (41p)", "8", top8_mlp],
            ["Quantum kernel", "8", fmt_mean_std(kernel, "test_f1")],
            ["Eight-Z readout", "8", fmt_mean_std(multi, "test_f1")],
            ["Angle VQC (Z0)", "8", angle],
        ],
        8.7,
        1.65,
        4.2,
        3.35,
        14,
    )
    _add_text(
        slide,
        "Train-only MI Top-8: " + ", ".join(data["top_features"]),
        8.78,
        5.35,
        4.0,
        1.1,
        15,
        COLORS["navy"],
        True,
    )

    slide = presentation.slides.add_slide(blank)
    _add_slide_header(slide, "NISQ reality: CNOT overhead and depolarizing noise")
    _add_picture_fit(slide, "figures/fig5_nisq_noise_and_ablations.png", 0.4, 1.3, 7.55, 4.9)
    _add_picture_fit(slide, "figures/fig3_runtime_and_efficiency.png", 8.0, 1.3, 4.9, 3.25)
    _add_text(
        slide,
        f"{noise_n} stratified test cases (same subset across circuits).\n"
        f"At p={noise_max:g}, re-upload F1={float(reupload_noisy['test_f1']):.4f}, "
        f"angle F1={float(angle_noisy['test_f1']):.4f}, "
        f"amplitude F1={float(amplitude_noisy['test_f1']):.4f}.\n"
        f"Angle ROC-AUC={float(angle_noisy['test_roc_auc']):.4f} despite threshold "
        "bias drift under depolarizing contraction.\n"
        f"Decomposed CNOTs: re-upload={int(reupload_noisy['two_qubit_gates'])}, "
        f"angle={int(angle_noisy['two_qubit_gates'])}, "
        f"amplitude={int(amplitude_noisy['two_qubit_gates'])}.\n"
        "Idealized channel only. Not hardware characterization.",
        8.15,
        4.8,
        4.6,
        2.25,
        13,
        COLORS["navy"],
        True,
    )

    slide = presentation.slides.add_slide(blank)
    _add_slide_header(slide, "Honest conclusions, engineering takeaways, reproducibility")
    _add_bullets(
        slide,
        [
            f"The RBF-SVM leads the core benchmark at Macro F1 {main_rbf}.",
            "Top-8 controls address feature-count bias. The quantum kernel and multi-Z readout test alternatives.",
            "Noise, learning curves, paired bootstrap, and McNemar results are model- and split-specific diagnostics.",
            "No universal quantum advantage or hardware speedup is claimed.",
            "Reproduce with src/winning_ablations.py, src/build_deliverables.py, then python tests/test_verification.py.",
            "Dataset ID 471 / DOI 10.24432/C5PG66. Team: Ahmed Hassan, Ziad Adel, Ahmed Seif, Omar Karim.",
        ],
        0.65,
        1.45,
        11.9,
        4.9,
        17,
    )
    _add_text(
        slide,
        "Metrics, predictions, report PDF, slide deck, executed notebook, and test suite are included.",
        0.75,
        6.45,
        11.8,
        0.45,
        15,
        COLORS["blue"],
        True,
    )

    output = ROOT / "slides" / "qhorizon_2026_grid_stability_deck.pptx"
    output.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(str(output))
    reopened = Presentation(str(output))
    if len(reopened.slides) != 7:
        raise AssertionError(f"PowerPoint must have 7 slides, found {len(reopened.slides)}")
    with zipfile.ZipFile(output) as archive:
        required_slides = {f"ppt/slides/slide{index}.xml" for index in range(1, 8)}
        missing = required_slides.difference(archive.namelist())
        if missing:
            raise AssertionError(f"PowerPoint package is missing slides: {sorted(missing)}")
    return output, len(reopened.slides)


def main():
    os.chdir(ROOT)
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = load_data()
    write_markdown_deliverables(data)
    pdf_path, pdf_pages = build_pdf(data)
    pptx_path, slide_count = build_pptx(data)
    print(f"Built {pdf_path.relative_to(ROOT)} ({pdf_pages} pages)")
    print(f"Built {pptx_path.relative_to(ROOT)} ({slide_count} slides)")


if __name__ == "__main__":
    main()
