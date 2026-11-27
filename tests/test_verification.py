"""Stdlib-based integrity checks for the Q//Horizon benchmark outputs."""

import csv
import json
import math
import unittest
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "processed" / "data_splits.npz"
MASTER_PATH = ROOT / "results" / "metrics" / "master_results.csv"
PREDICTIONS = ROOT / "results" / "predictions"
SEEDS = {42, 100, 2026}
FEATURES = [
    "tau1",
    "tau2",
    "tau3",
    "tau4",
    "p2",
    "p3",
    "p4",
    "g1",
    "g2",
    "g3",
    "g4",
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def calc_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must have the same non-empty shape")
    return float(np.mean(y_true == y_pred))


def calc_macro_f1(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must have the same non-empty shape")
    f1_scores = []
    labels = np.unique(np.concatenate((y_true, y_pred)))
    for label in labels:
        true_positive = int(np.sum((y_true == label) & (y_pred == label)))
        false_positive = int(np.sum((y_true != label) & (y_pred == label)))
        false_negative = int(np.sum((y_true == label) & (y_pred != label)))
        denominator = 2 * true_positive + false_positive + false_negative
        f1_scores.append(2 * true_positive / denominator if denominator else 0.0)
    return float(np.mean(f1_scores))


def calc_roc_auc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.shape != y_score.shape or y_true.size == 0:
        raise ValueError("y_true and y_score must have the same non-empty shape")
    positive = y_true == 1
    positive_count = int(np.sum(positive))
    negative_count = len(y_true) - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("ROC-AUC requires both classes")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=np.float64)
    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end
    rank_sum = float(np.sum(ranks[positive]))
    auc = (
        rank_sum - positive_count * (positive_count + 1) / 2.0
    ) / (positive_count * negative_count)
    return float(auc)


class TestQHorizonSubmission(unittest.TestCase):
    def test_required_deliverables_and_checkpoints_exist(self):
        required = [
            "README.md",
            "requirements.txt",
            "AI_USAGE_LOG.md",
            "data/processed/data_splits.npz",
            "results/summary_table.md",
            "results/metrics/master_results.csv",
            "results/metrics/classical_baselines.csv",
            "results/metrics/quantum_angle_8q.csv",
            "results/metrics/quantum_dense_angle.csv",
            "results/metrics/quantum_amplitude.csv",
            "results/metrics/quantum_reuploading.csv",
            "results/metrics/ablation_top8_control.csv",
            "results/metrics/ablation_quantum_kernel.csv",
            "results/metrics/ablation_multi_readout.csv",
            "results/metrics/ablation_learning_curve.csv",
            "results/metrics/ablation_nisq_noise.csv",
            "results/metrics/ablation_significance.csv",
            "notebooks/reproduce_all.ipynb",
            "report/REPORT.md",
            "report/qhorizon_2026_grid_stability_report.pdf",
            "slides/PITCH_AND_QA.md",
            "slides/qhorizon_2026_grid_stability_deck.pptx",
            "src/data_prep.py",
            "src/winning_ablations.py",
            "src/build_deliverables.py",
            "src/classical_baselines.py",
            "src/quantum_angle_8q.py",
            "src/quantum_dense_angle.py",
            "src/quantum_amplitude.py",
            "src/quantum_reuploading.py",
            "src/quantum_utils.py",
            "src/ablations.py",
            "src/evaluate.py",
            "figures/circuit_quantum_angle_8q.png",
            "figures/circuit_quantum_dense_angle.png",
            "figures/circuit_quantum_amplitude.png",
            "figures/circuit_quantum_reuploading.png",
            "figures/fig1_f1_vs_depth_gates.png",
            "figures/fig2_model_comparison_bar.png",
            "figures/fig3_runtime_and_efficiency.png",
            "figures/fig4_roc_and_confusion.png",
            "figures/fig5_nisq_noise_and_ablations.png",
            "figures/fig6_kernel_readout_and_learning_curve.png",
        ]
        missing = [item for item in required if not (ROOT / item).is_file()]
        self.assertEqual(missing, [], f"Missing required files: {missing}")
        for deliverable in ("report/REPORT.md", "slides/PITCH_AND_QA.md"):
            path = ROOT / deliverable
            self.assertGreater(path.stat().st_size, 0, f"Empty deliverable: {path}")
        self.assertFalse((ROOT / "notebooks" / ".gitkeep").exists())

        model_names = {
            "quantum_angle_8q": (2, 3),
            "quantum_dense_angle": (2, 3),
            "quantum_amplitude": (2, 3, 4),
            "quantum_reuploading": (2, 3, 4),
        }
        checkpoints = list((ROOT / "results" / "models").glob("*.pt"))
        self.assertEqual(len(checkpoints), 30)
        for model, depths in model_names.items():
            for depth in depths:
                for seed in SEEDS:
                    path = ROOT / "results" / "models" / f"{model}_L{depth}_seed{seed}.pt"
                    self.assertTrue(path.is_file(), f"Missing checkpoint: {path}")

    def test_split_integrity_and_preprocessing_guardrails(self):
        data = np.load(DATA_PATH, allow_pickle=True)
        names = data["feature_names"].tolist()
        self.assertEqual(names, FEATURES)
        self.assertNotIn("stab", names)
        self.assertNotIn("p1", names)
        self.assertEqual(data["top8_idx"].shape, (8,))
        self.assertEqual(len(set(data["top8_idx"].tolist())), 8)

        expected_shapes = {
            "X_train_std": (1200, 11),
            "X_val_std": (300, 11),
            "X_test_std": (500, 11),
            "X_train_ang": (1200, 11),
            "X_val_ang": (300, 11),
            "X_test_ang": (500, 11),
        }
        for key, shape in expected_shapes.items():
            array = data[key]
            self.assertEqual(array.shape, shape)
            self.assertTrue(np.isfinite(array).all(), f"Nonfinite values in {key}")
        for key in ("X_train_ang", "X_val_ang", "X_test_ang"):
            self.assertGreaterEqual(float(np.min(data[key])), -1e-5)
            self.assertLessEqual(float(np.max(data[key])), float(np.pi) + 1e-5)

        for key, expected_length in (("y_train", 1200), ("y_val", 300), ("y_test", 500)):
            labels = data[key]
            self.assertEqual(labels.shape, (expected_length,))
            self.assertEqual(set(np.unique(labels)), {0, 1})
            self.assertAlmostEqual(float(np.mean(labels)), 0.362, delta=0.015)

    def test_master_rows_and_exact_predictions(self):
        rows = read_csv(MASTER_PATH)
        self.assertEqual(len(rows), 42)
        self.assertTrue(rows)
        self.assertFalse(any(not value for row in rows for value in row.values()))
        self.assertEqual({int(row["seed"]) for row in rows}, SEEDS)
        self.assertEqual(len({(row["model_name"], int(row["layers"])) for row in rows}), 14)
        for row in rows:
            for key, value in row.items():
                if key not in {"model_name", "model_type", "encoding"}:
                    self.assertTrue(math.isfinite(float(value)), key)

        for row in rows:
            name = row["model_name"]
            layers = int(row["layers"])
            seed = int(row["seed"])
            self.assertLessEqual(int(row["qubits"]), 8)
            prediction_path = PREDICTIONS / f"{name}_L{layers}_seed{seed}.npy"
            self.assertTrue(prediction_path.is_file(), f"Missing exact prediction: {prediction_path}")

        core_predictions = [
            path
            for path in PREDICTIONS.glob("*.npy")
            if not path.name.startswith("ablation_")
        ]
        self.assertEqual(
            len(core_predictions),
            42,
            "Expected exactly 42 core benchmark prediction arrays",
        )
        data = np.load(DATA_PATH, allow_pickle=True)
        labels = data["y_test"].astype(np.int64)
        for row in rows:
            path = PREDICTIONS / (
                f"{row['model_name']}_L{int(row['layers'])}_seed{int(row['seed'])}.npy"
            )
            probabilities = np.load(path)
            self.assertEqual(probabilities.shape, (500,))
            self.assertTrue(np.isfinite(probabilities).all())
            self.assertGreaterEqual(float(np.min(probabilities)), 0.0)
            self.assertLessEqual(float(np.max(probabilities)), 1.0)
            predictions = (probabilities >= 0.5).astype(np.int64)
            accuracy = calc_accuracy(labels, predictions)
            macro_f1 = calc_macro_f1(labels, predictions)
            auc = calc_roc_auc(labels, probabilities)
            self.assertAlmostEqual(accuracy, float(row["test_acc"]), places=4)
            self.assertAlmostEqual(macro_f1, float(row["test_f1"]), places=4)
            self.assertAlmostEqual(auc, float(row["test_roc_auc"]), places=4)

    def test_pure_numpy_metric_helpers(self):
        labels = np.array([0, 0, 1, 1], dtype=np.int64)
        predictions = np.array([0, 1, 1, 1], dtype=np.int64)
        scores = np.array([0.1, 0.4, 0.35, 0.8], dtype=np.float64)
        self.assertAlmostEqual(calc_accuracy(labels, predictions), 0.75)
        self.assertAlmostEqual(calc_macro_f1(labels, predictions), 0.7333333333)
        self.assertAlmostEqual(calc_roc_auc(labels, scores), 0.75)
        tied_labels = np.array([0, 1, 0, 1], dtype=np.int64)
        tied_scores = np.array([0.2, 0.2, 0.9, 0.9], dtype=np.float64)
        self.assertAlmostEqual(calc_roc_auc(tied_labels, tied_scores), 0.5)

        source = Path(__file__).read_text(encoding="utf-8")
        for library in ("pandas", "sklearn", "torch", "pennylane"):
            self.assertNotIn("import " + library, source)
            self.assertNotIn("from " + library, source)

    def test_circuit_metrics_and_classical_row_counts(self):
        rows = read_csv(MASTER_PATH)
        quantum = [row for row in rows if row["model_type"] == "quantum"]
        classical = [row for row in rows if row["model_type"] == "classical"]
        self.assertEqual(len(quantum), 30)
        self.assertEqual(len(classical), 12)
        self.assertTrue(all(int(row["circuit_depth"]) > 0 for row in quantum))
        self.assertTrue(all(int(row["two_qubit_gates"]) > 0 for row in quantum))
        expected_parameters = {
            "quantum_angle_8q": {2: 50, 3: 74},
            "quantum_dense_angle": {2: 38, 3: 56},
            "quantum_amplitude": {2: 26, 3: 38, 4: 50},
            "quantum_reuploading": {2: 48, 3: 71, 4: 94},
        }
        for row in quantum:
            expected = expected_parameters[row["model_name"]][int(row["layers"])]
            self.assertEqual(int(row["trainable_params"]), expected)
        amplitude = [row for row in quantum if row["model_name"] == "quantum_amplitude"]
        self.assertTrue(all(int(row["circuit_depth"]) >= 60 for row in amplitude))
        self.assertTrue(all(int(row["two_qubit_gates"]) >= 36 for row in amplitude))

    def test_ablation_csv_integrity_and_noise_degradation(self):
        top8_path = ROOT / "results" / "metrics" / "ablation_top8_control.csv"
        top8 = read_csv(top8_path)
        self.assertEqual(len(top8), 9)
        self.assertEqual(
            {row["model_name"] for row in top8},
            {"rbf_svm_top8", "param_matched_mlp_top8", "mlp_capacity_79p"},
        )
        self.assertEqual({int(row["seed"]) for row in top8}, SEEDS)
        for row in top8:
            for key, value in row.items():
                if key not in {"model_name", "model_type", "encoding"}:
                    self.assertTrue(math.isfinite(float(value)), key)
        self.assertEqual(
            {int(row["trainable_params"]) for row in top8 if row["model_name"] == "param_matched_mlp_top8"},
            {41},
        )
        self.assertEqual(
            {int(row["trainable_params"]) for row in top8 if row["model_name"] == "mlp_capacity_79p"},
            {79},
        )

        noise = read_csv(ROOT / "results" / "metrics" / "ablation_nisq_noise.csv")
        self.assertEqual(len(noise), 15)
        self.assertEqual(
            {row["model_name"] for row in noise},
            {"quantum_reuploading", "quantum_angle_8q", "quantum_amplitude"},
        )
        self.assertEqual(
            {
                row["model_name"]: int(row["two_qubit_gates"])
                for row in noise
                if float(row["p"]) == 0.0
            },
            {
                "quantum_reuploading": 8,
                "quantum_angle_8q": 24,
                "quantum_amplitude": 44,
            },
        )
        rates = {float(row["p"]) for row in noise}
        self.assertEqual(rates, {0.0, 0.005, 0.01, 0.02, 0.05})
        self.assertEqual({int(row["n_eval_samples"]) for row in noise}, {150})
        for row in noise:
            for key, value in row.items():
                if key != "model_name":
                    self.assertTrue(math.isfinite(float(value)), key)
        for name in (
            "quantum_reuploading",
            "quantum_angle_8q",
            "quantum_amplitude",
        ):
            family = [row for row in noise if row["model_name"] == name]
            by_rate = {float(row["p"]): row for row in family}
            self.assertEqual(len(by_rate), 5)
            self.assertGreater(int(by_rate[0.0]["two_qubit_gates"]), 0)
            self.assertLess(
                float(by_rate[0.05]["test_f1"]),
                float(by_rate[0.0]["test_f1"]),
                f"Expected noise degradation for {name}",
            )

    def test_winning_ablation_outputs_and_prediction_integrity(self):
        expected_rows = {
            "ablation_quantum_kernel.csv": 3,
            "ablation_multi_readout.csv": 3,
            "ablation_learning_curve.csv": 48,
            "ablation_significance.csv": 11,
        }
        frames = {
            name: read_csv(ROOT / "results" / "metrics" / name)
            for name in expected_rows
        }
        for filename, count in expected_rows.items():
            rows = frames[filename]
            self.assertEqual(len(rows), count, filename)
            for row in rows:
                for value in row.values():
                    self.assertNotEqual(value, "", f"Empty CSV value in {filename}")
                    try:
                        self.assertTrue(math.isfinite(float(value)), filename)
                    except ValueError:
                        pass
                for metric in ("val_f1", "test_acc", "test_f1", "test_roc_auc"):
                    if metric in row:
                        self.assertGreaterEqual(float(row[metric]), 0.0, metric)
                        self.assertLessEqual(float(row[metric]), 1.0, metric)

        kernel = frames["ablation_quantum_kernel.csv"]
        self.assertEqual({int(row["seed"]) for row in kernel}, SEEDS)
        self.assertEqual({int(row["qubits"]) for row in kernel}, {8})
        self.assertEqual({int(row["feature_map_cnots"]) for row in kernel}, {16})
        self.assertEqual({int(row["overlap_cnots"]) for row in kernel}, {32})
        self.assertEqual(len({float(row["C"]) for row in kernel}), 1)

        multi = frames["ablation_multi_readout.csv"]
        self.assertEqual({int(row["seed"]) for row in multi}, SEEDS)
        self.assertEqual({int(row["trainable_params"]) for row in multi}, {81})
        self.assertEqual({int(row["qubits"]) for row in multi}, {8})

        learning = frames["ablation_learning_curve.csv"]
        self.assertEqual(
            {int(row["training_size"]) for row in learning},
            {100, 300, 600, 1200},
        )
        self.assertEqual(
            {row["model_name"] for row in learning},
            {
                "rbf_svm_top8",
                "param_matched_mlp_top8",
                "quantum_kernel_8q",
                "quantum_angle_8q",
            },
        )
        self.assertEqual({int(row["seed"]) for row in learning}, SEEDS)

        significance = frames["ablation_significance.csv"]
        rbf_top8_rows = [
            row for row in significance if row["model_a"] == "rbf_svm_top8"
        ]
        self.assertTrue(rbf_top8_rows)
        self.assertTrue(
            all(
                abs(float(row["val_f1_a_mean"]) - 0.8789) < 1e-4
                for row in rbf_top8_rows
            )
        )
        rbf_validation_rows = [
            row for row in significance if row["model_a"] == "rbf_svm"
        ]
        self.assertTrue(rbf_validation_rows)
        self.assertTrue(
            all(float(row["val_f1_a_mean"]) > 0.90 for row in rbf_validation_rows)
        )
        self.assertIn(
            ("rbf_svm", "quantum_reuploading_best_depth"),
            {(row["model_a"], row["model_b"]) for row in significance},
        )
        self.assertTrue(
            all(
                0.0 <= float(row[column]) <= 1.0
                for row in significance
                for column in (
                    "p_two_sided_bootstrap",
                    "mcnemar_p_chi2_cc",
                    "mcnemar_p_exact_binomial",
                )
            )
        )
        self.assertTrue(
            all(
                -1.0 <= float(row[column]) <= 1.0
                for row in significance
                for column in ("delta_f1_a_minus_b", "ci_low", "ci_high")
            )
        )

        expected_prediction_files = [
            *[
                f"ablation_quantum_kernel_8q_seed{seed}.npy"
                for seed in sorted(SEEDS)
            ],
            *[
                f"ablation_angle_8q_multi_z_L3_seed{seed}.npy"
                for seed in sorted(SEEDS)
            ],
            *[
                f"ablation_rbf_svm_top8_seed{seed}.npy"
                for seed in sorted(SEEDS)
            ],
        ]
        for filename in expected_prediction_files:
            path = PREDICTIONS / filename
            self.assertTrue(path.is_file(), f"Missing ablation prediction: {filename}")
            probabilities = np.load(path)
            self.assertEqual(probabilities.shape, (500,))
            self.assertTrue(np.isfinite(probabilities).all())
            self.assertGreaterEqual(float(np.min(probabilities)), 0.0)
            self.assertLessEqual(float(np.max(probabilities)), 1.0)

        labels = np.load(DATA_PATH, allow_pickle=True)["y_test"].astype(np.int64)
        for family, filename_pattern in (
            (kernel, "ablation_quantum_kernel_8q_seed{seed}.npy"),
            (multi, "ablation_angle_8q_multi_z_L3_seed{seed}.npy"),
            (
                read_csv(ROOT / "results" / "metrics" / "ablation_top8_control.csv"),
                "ablation_rbf_svm_top8_seed{seed}.npy",
            ),
        ):
            for row in family:
                if row["model_name"] not in {
                    "quantum_kernel_8q",
                    "quantum_angle_8q_multi_z",
                    "rbf_svm_top8",
                }:
                    continue
                probabilities = np.load(
                    PREDICTIONS / filename_pattern.format(seed=int(row["seed"]))
                )
                macro_f1 = calc_macro_f1(
                    labels,
                    (probabilities >= 0.5).astype(np.int64),
                )
                self.assertAlmostEqual(macro_f1, float(row["test_f1"]), places=4)

    def test_notebook_outputs_and_required_sections(self):
        path = ROOT / "notebooks" / "reproduce_all.ipynb"
        with path.open(encoding="utf-8") as handle:
            notebook = json.load(handle)
        cells = [cell for cell in notebook["cells"] if cell.get("cell_type") == "code"]
        self.assertGreaterEqual(len(cells), 6)
        for index, cell in enumerate(cells):
            self.assertIsNotNone(cell.get("execution_count"), f"Code cell {index} not executed")
            self.assertTrue(cell.get("outputs"), f"Code cell {index} has no saved output")
        sources = "\n".join("".join(cell.get("source", [])) for cell in cells)
        for required in (
            "data_splits.npz",
            "test_verification.py",
            "master_results.csv",
            "ablation_top8_control.csv",
            "ablation_quantum_kernel.csv",
            "ablation_multi_readout.csv",
            "ablation_learning_curve.csv",
            "ablation_nisq_noise.csv",
            "ablation_significance.csv",
            "fig5_nisq_noise_and_ablations.png",
            "fig6_kernel_readout_and_learning_curve.png",
        ):
            self.assertIn(required, sources)

    def test_pdf_pptx_and_automated_document_consistency(self):
        pdf_path = ROOT / "report" / "qhorizon_2026_grid_stability_report.pdf"
        with pdf_path.open("rb") as handle:
            self.assertEqual(handle.read(5), b"%PDF-")
        pptx_path = ROOT / "slides" / "qhorizon_2026_grid_stability_deck.pptx"
        namespaces = {
            "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
            "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
        }
        with zipfile.ZipFile(pptx_path) as package:
            for slide_number in range(1, 8):
                slide_name = f"ppt/slides/slide{slide_number}.xml"
                self.assertIn(slide_name, package.namelist())
                root = ET.fromstring(package.read(slide_name))
                for picture in root.findall(".//p:pic", namespaces):
                    extent = picture.find("./p:spPr/a:xfrm/a:ext", namespaces)
                    self.assertIsNotNone(
                        extent,
                        f"Picture has no size in {slide_name}",
                    )
                    self.assertGreaterEqual(
                        int(extent.get("cx")),
                        1371600,
                        f"Picture is narrower than 1.5 in in {slide_name}",
                    )
                    self.assertGreaterEqual(
                        int(extent.get("cy")),
                        914400,
                        f"Picture is shorter than 1.0 in in {slide_name}",
                    )

        summary_lines = (ROOT / "results" / "summary_table.md").read_text(
            encoding="utf-8"
        ).splitlines()
        header = [cell.strip() for cell in summary_lines[0].strip("|").split("|")]
        f1_column = header.index("Test Macro F1")
        key_f1 = {}
        for line in summary_lines[2:]:
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            if cells and any(
                cells[0].startswith(model)
                for model in ("rbf_svm", "quantum_angle_8q", "quantum_reuploading")
            ):
                key_f1[cells[0].split(" (")[0]] = cells[f1_column]
        self.assertEqual(
            set(key_f1),
            {"rbf_svm", "quantum_angle_8q", "quantum_reuploading"},
        )

        kernel_rows = read_csv(ROOT / "results" / "metrics" / "ablation_quantum_kernel.csv")
        kernel_scores = np.asarray(
            [float(row["test_f1"]) for row in kernel_rows],
            dtype=np.float64,
        )
        kernel_f1 = (
            f"{np.mean(kernel_scores):.4f} +/- "
            f"{np.std(kernel_scores, ddof=1):.4f}"
        )
        noise_rows = read_csv(ROOT / "results" / "metrics" / "ablation_nisq_noise.csv")
        sample_sizes = {int(row["n_eval_samples"]) for row in noise_rows}
        self.assertEqual(len(sample_sizes), 1)
        sample_count = str(next(iter(sample_sizes)))

        docs = [
            (ROOT / "README.md").read_text(encoding="utf-8"),
            (ROOT / "report" / "REPORT.md").read_text(encoding="utf-8"),
            (ROOT / "slides" / "PITCH_AND_QA.md").read_text(encoding="utf-8"),
        ]
        significance_rows = read_csv(
            ROOT / "results" / "metrics" / "ablation_significance.csv"
        )
        noise_cnot_counts = {
            "quantum_reuploading": 8,
            "quantum_angle_8q": 24,
            "quantum_amplitude": 44,
        }
        for document in docs:
            for model_name, score in key_f1.items():
                self.assertIn(score, document, f"Stale {model_name} F1 in a deliverable")
            self.assertIn(kernel_f1, document, "Stale quantum-kernel F1 in a deliverable")
            self.assertIn(sample_count, document, "Missing exact noise sample count")
            for model_name, cnot_count in noise_cnot_counts.items():
                self.assertIn(
                    f"| {model_name} | {cnot_count} | {sample_count} |",
                    document,
                    f"Missing noise-table row for {model_name}",
                )
            for row in significance_rows:
                pair = f"| {row['model_a']} vs. {row['model_b']} |"
                self.assertIn(pair, document, f"Missing significance row: {pair}")

    def test_report_slides_readme_and_code_hygiene(self):
        report = (ROOT / "report" / "REPORT.md").read_text(encoding="utf-8")
        slides = (ROOT / "slides" / "PITCH_AND_QA.md").read_text(encoding="utf-8")
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("Top-8", report)
        self.assertIn("depolarizing", report.lower())
        self.assertIn("AI_USAGE_LOG.md", report)
        self.assertIn("Ahmed Hassan", report)
        self.assertNotIn("[{'model_name'", report)
        for table_header in (
            "Support vectors / trainable parameters",
            "Selected C",
            "Eight-Z readout",
            "Training size",
            "Evaluation n",
            "Comparison (A - B)",
        ):
            self.assertIn(table_header, report)
        self.assertIn("10 Q&A", slides)
        self.assertIn("Five-minute", slides)
        question_lines = [
            line
            for line in slides.splitlines()
            if ". **" in line and line.split(". **", 1)[0].isdigit()
        ]
        self.assertEqual(len(question_lines), 10)
        self.assertIn("Deliverables", readme)
        self.assertIn("Top-8", readme)
        self.assertIn("Quantum Model Design Rationale", readme)
        self.assertIn("Fair Comparison & Top-8 Feature Subset Control", readme)
        self.assertIn("Why Classical Outperforms VQCs Here", readme)
        self.assertIn("Running Verification Tests", readme)

        source_files = list((ROOT / "src").glob("*.py"))
        source_files.extend((ROOT / "tests").glob("*.py"))
        self.assertTrue(source_files)
        for source in source_files:
            text = source.read_text(encoding="utf-8")
            self.assertNotIn(chr(59), text, f"Semicolon found in {source}")
            plotting_library = "sea" + "born"
            self.assertNotIn(
                "import " + plotting_library,
                text.lower(),
                f"{plotting_library} import found in {source}",
            )
            self.assertNotIn(
                "from " + plotting_library,
                text.lower(),
                f"{plotting_library} import found in {source}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
