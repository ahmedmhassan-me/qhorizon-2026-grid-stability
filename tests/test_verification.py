"""
Automated integrity and reproducibility verification suite for Q//Horizon 2026.

Verifies frozen splits, leakage guardrails, 10-qubit NISQ limits, decomposed gate
counts, exact metric consistency across all 42 saved prediction arrays, and
presence of all required figures and executed notebook outputs—without retraining.

Run with either:
    python tests/test_verification.py
    pytest tests/test_verification.py -v
"""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_NPZ = REPO_ROOT / "data" / "processed" / "data_splits.npz"
MASTER_CSV = REPO_ROOT / "results" / "metrics" / "master_results.csv"
PREDS_DIR = REPO_ROOT / "results" / "predictions"
FIGURES_DIR = REPO_ROOT / "figures"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "reproduce_all.ipynb"

EXPECTED_FEATURES = [
    "tau1", "tau2", "tau3", "tau4",
    "p2", "p3", "p4",
    "g1", "g2", "g3", "g4",
]
EXPECTED_SEEDS = {42, 100, 2026}


class TestQHorizonSubmission(unittest.TestCase):
    def test_required_deliverables_exist(self):
        required_files = [
            "README.md",
            "requirements.txt",
            "run_all.py",
            "AI_USAGE_LOG.md",
            "RUBRIC.md",
            "report/report.md",
            "report/report.pdf",
            "slides/presentation.html",
            "slides/presentation.pptx",
            "data/processed/data_splits.npz",
            "results/summary_table.md",
            "results/metrics/master_results.csv",
            "results/metrics/classical_baselines.csv",
            "results/metrics/quantum_angle_8q.csv",
            "results/metrics/quantum_dense_angle.csv",
            "results/metrics/quantum_amplitude.csv",
            "results/metrics/quantum_reuploading.csv",
            "notebooks/reproduce_all.ipynb",
            "src/data_prep.py",
            "src/classical_baselines.py",
            "src/quantum_angle_8q.py",
            "src/quantum_dense_angle.py",
            "src/quantum_amplitude.py",
            "src/quantum_reuploading.py",
            "src/evaluate.py",
            "figures/circuit_quantum_angle_8q.png",
            "figures/circuit_quantum_dense_angle.png",
            "figures/circuit_quantum_amplitude.png",
            "figures/circuit_quantum_reuploading.png",
            "figures/fig1_f1_vs_depth_gates.png",
            "figures/fig2_model_comparison_bar.png",
            "figures/fig3_runtime_and_efficiency.png",
            "figures/fig4_roc_and_confusion.png",
        ]
        missing = [f for f in required_files if not (REPO_ROOT / f).is_file()]
        self.assertEqual(missing, [], f"Missing required files: {missing}")

    def test_no_data_leakage_and_feature_guardrails(self):
        data = np.load(DATA_NPZ, allow_pickle=True)
        feat_names = data["feature_names"].tolist()
        self.assertNotIn("stab", feat_names, "Target-leaking column 'stab' must be dropped")
        self.assertNotIn("p1", feat_names, "Collinear column 'p1' must be dropped")
        self.assertEqual(feat_names, EXPECTED_FEATURES)

        top8_idx = data["top8_idx"].tolist()
        self.assertEqual(len(top8_idx), 8)
        self.assertEqual(len(set(top8_idx)), 8)
        self.assertTrue(all(0 <= idx < 11 for idx in top8_idx))

        for key in ("X_train_std", "X_val_std", "X_test_std", "X_train_ang", "X_val_ang", "X_test_ang"):
            arr = data[key]
            self.assertFalse(np.isnan(arr).any(), f"NaNs detected in {key}")
            self.assertFalse(np.isinf(arr).any(), f"Infs detected in {key}")

    def test_frozen_splits_stratification_and_angle_bounds(self):
        data = np.load(DATA_NPZ, allow_pickle=True)
        self.assertEqual(data["X_train_std"].shape, (1200, 11))
        self.assertEqual(data["X_val_std"].shape, (300, 11))
        self.assertEqual(data["X_test_std"].shape, (500, 11))
        self.assertEqual(data["X_train_ang"].shape, (1200, 11))
        self.assertEqual(data["X_val_ang"].shape, (300, 11))
        self.assertEqual(data["X_test_ang"].shape, (500, 11))

        for split in ("y_train", "y_val", "y_test"):
            y = data[split]
            self.assertEqual(set(np.unique(y)), {0, 1})
            pos_rate = float(y.mean())
            self.assertAlmostEqual(pos_rate, 0.362, delta=0.015, msg=f"{split} balance drifted: {pos_rate:.4f}")

        for key in ("X_train_ang", "X_val_ang", "X_test_ang"):
            arr = data[key]
            self.assertGreaterEqual(float(arr.min()), -1e-5, f"{key} min below 0")
            self.assertLessEqual(float(arr.max()), float(np.pi) + 1e-5, f"{key} max above pi")

    def test_master_results_completeness_and_nisq_constraints(self):
        df = pd.read_csv(MASTER_CSV)
        self.assertEqual(len(df), 42, f"Expected 42 rows (14 configs x 3 seeds), got {len(df)}")
        self.assertFalse(df.isna().any().any(), "master_results.csv contains missing/NaN entries")
        self.assertEqual(set(df["seed"].unique()), EXPECTED_SEEDS)

        # Every (model_name, layers) configuration must have all 3 fixed seeds
        grouped = df.groupby(["model_name", "layers"])["seed"].apply(set)
        self.assertEqual(len(grouped), 14, f"Expected 14 configs, got {len(grouped)}")
        for cfg, seeds in grouped.items():
            self.assertEqual(seeds, EXPECTED_SEEDS, f"Incomplete seeds for {cfg}: {seeds}")

        # Strict <= 10 qubit NISQ rule & decomposed gate metrics
        self.assertTrue((df["qubits"] <= 10).all(), "Circuit exceeded 10-qubit competition limit")
        q_df = df[df["model_type"] == "quantum"]
        c_df = df[df["model_type"] == "classical"]
        self.assertEqual(len(q_df), 30)
        self.assertEqual(len(c_df), 12)
        self.assertTrue((q_df["circuit_depth"] > 0).all())
        self.assertTrue((q_df["two_qubit_gates"] > 0).all())
        self.assertTrue((c_df["qubits"] == 0).all())
        self.assertTrue((c_df["circuit_depth"] == 0).all())
        self.assertTrue((c_df["two_qubit_gates"] == 0).all())

        # Amplitude embedding must reflect decomposed Mottonen state-prep overhead
        amp_df = q_df[q_df["model_name"] == "quantum_amplitude"]
        self.assertTrue((amp_df["circuit_depth"] >= 60).all())
        self.assertTrue((amp_df["two_qubit_gates"] >= 36).all())

    def test_predictions_match_master_results_exactly(self):
        data = np.load(DATA_NPZ, allow_pickle=True)
        y_test = data["y_test"]
        df = pd.read_csv(MASTER_CSV)

        npy_files = list(PREDS_DIR.glob("*.npy"))
        self.assertEqual(len(npy_files), 42, f"Expected 42 .npy prediction files, found {len(npy_files)}")

        for _, row in df.iterrows():
            name = row["model_name"]
            layers = int(row["layers"])
            seed = int(row["seed"])

            pred_path = PREDS_DIR / f"{name}_L{layers}_seed{seed}.npy"
            if not pred_path.exists():
                pred_path = PREDS_DIR / f"{name}_L0_seed{seed}.npy"
            self.assertTrue(pred_path.exists(), f"Missing prediction array for {name} L={layers} seed={seed}")

            probs = np.load(pred_path)
            self.assertEqual(probs.shape, (500,))
            self.assertGreaterEqual(float(probs.min()), 0.0)
            self.assertLessEqual(float(probs.max()), 1.0)

            preds = (probs >= 0.5).astype(int)
            acc = accuracy_score(y_test, preds)
            f1 = f1_score(y_test, preds, average="macro")
            auc = roc_auc_score(y_test, probs)

            self.assertAlmostEqual(acc, float(row["test_acc"]), places=4, msg=f"Acc mismatch on {pred_path.name}")
            self.assertAlmostEqual(f1, float(row["test_f1"]), places=4, msg=f"F1 mismatch on {pred_path.name}")
            self.assertAlmostEqual(auc, float(row["test_roc_auc"]), places=4, msg=f"AUC mismatch on {pred_path.name}")

    def test_quantum_training_protocol_is_uniform(self):
        quantum_sources = [
            "src/quantum_dense_angle.py",
            "src/quantum_amplitude.py",
            "src/quantum_reuploading.py",
            "src/quantum_angle_8q.py",
        ]
        for relative_path in quantum_sources:
            text = (REPO_ROOT / relative_path).read_text(encoding="utf-8")
            self.assertIn("epochs=25", text, f"{relative_path} must use 25 epochs")
            self.assertTrue(
                "batch=64" in text or "batch_size=64" in text,
                f"{relative_path} must use batch size 64",
            )

    def test_reported_runtime_values_match_master_results(self):
        master = pd.read_csv(MASTER_CSV)
        report = (REPO_ROOT / "report" / "report.md").read_text(encoding="utf-8")
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

        selected = [
            ("RBF-SVM", "rbf_svm", 0),
            ("Random forest", "random_forest", 0),
            ("31-param MLP", "param_matched_mlp", 2),
            ("8-qubit angle (L=3)", "quantum_angle_8q", 3),
            ("Dense angle (L=3)", "quantum_dense_angle", 3),
            ("Re-uploading (L=2)", "quantum_reuploading", 2),
            ("Amplitude (L=3)", "quantum_amplitude", 3),
        ]
        for label, name, layers in selected:
            rows = master[(master["model_name"] == name) & (master["layers"] == layers)]
            runtime = float(rows["train_time_sec"].mean())
            if label == "31-param MLP":
                # Report labels are kept in human-readable form.
                name_text = "31-param MLP"
            else:
                name_text = label
            self.assertIn(f"{runtime:.2f} s", report, f"Report runtime mismatch for {name_text}")
            self.assertIn(f"{runtime:.2f}", readme, f"README runtime mismatch for {name_text}")

    def test_feature_ablation_artifact_exists(self):
        required = [
            "results/metrics/feature_ablation.csv",
            "src/feature_ablation.py",
        ]
        missing = [path for path in required if not (REPO_ROOT / path).is_file()]
        self.assertEqual(missing, [], f"Missing feature-ablation artifacts: {missing}")
        ablation = pd.read_csv(REPO_ROOT / "results" / "metrics" / "feature_ablation.csv")
        self.assertEqual(len(ablation), 6)
        summary = ablation.groupby("feature_set")[["test_f1", "test_roc_auc"]].mean()
        self.assertGreater(float(summary.loc["full_11", "test_f1"]), float(summary.loc["top8", "test_f1"]))
        report = (REPO_ROOT / "report" / "report.md").read_text(encoding="utf-8")
        self.assertIn("Controlled feature ablation", report)
        self.assertIn("5.62-point", report)

    def test_reproduce_notebook_has_saved_outputs(self):
        with open(NOTEBOOK_PATH, encoding="utf-8") as f:
            nb = json.load(f)
        code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
        self.assertGreaterEqual(len(code_cells), 3)
        for idx, cell in enumerate(code_cells):
            self.assertIsNotNone(cell.get("execution_count"), f"Code cell {idx} not executed")
            self.assertGreater(len(cell.get("outputs", [])), 0, f"Code cell {idx} has no saved output")


if __name__ == "__main__":
    unittest.main(verbosity=2)