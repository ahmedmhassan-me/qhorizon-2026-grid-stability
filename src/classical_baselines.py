"""Reproducible classical baselines for the Q//Horizon benchmark."""

import copy
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

try:
    from src.quantum_utils import (
        COMMON_BATCH_SIZE,
        COMMON_EPOCHS,
        COMMON_LR,
        METRIC_COLUMNS,
        SEEDS,
        compute_pos_weight,
        set_seed,
    )
except ModuleNotFoundError:
    from quantum_utils import (
        COMMON_BATCH_SIZE,
        COMMON_EPOCHS,
        COMMON_LR,
        METRIC_COLUMNS,
        SEEDS,
        compute_pos_weight,
        set_seed,
    )


METRICS_PATH = "results/metrics/classical_baselines.csv"
PRED_DIR = "results/predictions"


class ParameterMatchedMLP(torch.nn.Module):
    def __init__(self, in_features: int = 11, hidden_dim: int = 3) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(in_features, hidden_dim),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def _row(
    name: str,
    encoding: str,
    features: int,
    params: int,
    seed: int,
    val_f1: float,
    train_time: float,
    y_test: np.ndarray,
    probs: np.ndarray,
) -> dict:
    predictions = (probs >= 0.5).astype(int)
    return {
        "model_name": name,
        "model_type": "classical",
        "encoding": encoding,
        "qubits": 0,
        "num_features": features,
        "layers": 0,
        "trainable_params": params,
        "circuit_depth": 0,
        "two_qubit_gates": 0,
        "train_time_sec": round(train_time, 4),
        "seed": seed,
        "val_f1": round(val_f1, 4),
        "test_acc": round(accuracy_score(y_test, predictions), 4),
        "test_f1": round(f1_score(y_test, predictions, average="macro"), 4),
        "test_roc_auc": round(roc_auc_score(y_test, probs), 4),
    }


def run_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list[dict]:
    rows = []
    best_c = None
    best_val_f1 = -1.0
    for c_value in [0.01, 0.1, 1.0, 10.0, 100.0]:
        seed_scores = []
        for seed in SEEDS:
            set_seed(seed)
            clf = LogisticRegression(
                C=c_value,
                max_iter=1000,
                class_weight="balanced",
                random_state=seed,
            )
            clf.fit(X_train, y_train)
            probabilities = clf.predict_proba(X_val)[:, 1]
            predictions = (probabilities >= 0.5).astype(int)
            seed_scores.append(f1_score(y_val, predictions, average="macro"))
        mean_score = float(np.mean(seed_scores))
        if mean_score > best_val_f1:
            best_val_f1 = mean_score
            best_c = c_value

    print(f"[LogisticRegression] Best C={best_c}, mean val_f1={best_val_f1:.4f}")
    for seed in SEEDS:
        set_seed(seed)
        start = time.perf_counter()
        clf = LogisticRegression(
            C=best_c,
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        val_probs = clf.predict_proba(X_val)[:, 1]
        val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
        test_probs = clf.predict_proba(X_test)[:, 1]
        np.save(os.path.join(PRED_DIR, f"logistic_regression_L0_seed{seed}.npy"), test_probs.astype(np.float64))
        rows.append(
            _row(
                "logistic_regression",
                "none",
                X_train.shape[1],
                X_train.shape[1] + 1,
                seed,
                val_f1,
                elapsed,
                y_test,
                test_probs,
            )
        )
    return rows


def run_rbf_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list[dict]:
    rows = []
    best_params = None
    best_val_f1 = -1.0
    for c_value in [0.1, 1.0, 10.0, 50.0]:
        for gamma in ["scale", 0.01, 0.05, 0.1, 0.5]:
            seed_scores = []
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
                clf.fit(X_train, y_train)
                probs = clf.predict_proba(X_val)[:, 1]
                preds = (probs >= 0.5).astype(int)
                seed_scores.append(f1_score(y_val, preds, average="macro"))
            mean_score = float(np.mean(seed_scores))
            if mean_score > best_val_f1:
                best_val_f1 = mean_score
                best_params = (c_value, gamma)

    best_c, best_gamma = best_params
    print(f"[RBF-SVM] Best C={best_c}, gamma={best_gamma}, mean val_f1={best_val_f1:.4f}")
    for seed in SEEDS:
        set_seed(seed)
        start = time.perf_counter()
        clf = SVC(
            C=best_c,
            gamma=best_gamma,
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=seed,
        )
        clf.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        val_probs = clf.predict_proba(X_val)[:, 1]
        val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
        test_probs = clf.predict_proba(X_test)[:, 1]
        np.save(os.path.join(PRED_DIR, f"rbf_svm_L0_seed{seed}.npy"), test_probs.astype(np.float64))
        rows.append(
            _row(
                "rbf_svm",
                "rbf_kernel",
                X_train.shape[1],
                int(clf.support_vectors_.shape[0]),
                seed,
                val_f1,
                elapsed,
                y_test,
                test_probs,
            )
        )
    return rows


def run_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list[dict]:
    rows = []
    best_params = None
    best_val_f1 = -1.0
    for n_estimators in [100, 200, 300]:
        for max_depth in [None, 8, 16]:
            seed_scores = []
            for seed in SEEDS:
                set_seed(seed)
                clf = RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                )
                clf.fit(X_train, y_train)
                probs = clf.predict_proba(X_val)[:, 1]
                preds = (probs >= 0.5).astype(int)
                seed_scores.append(f1_score(y_val, preds, average="macro"))
            mean_score = float(np.mean(seed_scores))
            if mean_score > best_val_f1:
                best_val_f1 = mean_score
                best_params = (n_estimators, max_depth)

    best_estimators, best_depth = best_params
    print(
        f"[RandomForest] Best n_estimators={best_estimators}, "
        f"max_depth={best_depth}, mean val_f1={best_val_f1:.4f}"
    )
    for seed in SEEDS:
        set_seed(seed)
        start = time.perf_counter()
        clf = RandomForestClassifier(
            n_estimators=best_estimators,
            max_depth=best_depth,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        val_probs = clf.predict_proba(X_val)[:, 1]
        val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
        test_probs = clf.predict_proba(X_test)[:, 1]
        np.save(os.path.join(PRED_DIR, f"random_forest_L0_seed{seed}.npy"), test_probs.astype(np.float64))
        rows.append(
            _row(
                "random_forest",
                "none",
                X_train.shape[1],
                sum(estimator.tree_.node_count for estimator in clf.estimators_),
                seed,
                val_f1,
                elapsed,
                y_test,
                test_probs,
            )
        )
    return rows


def run_param_matched_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> list[dict]:
    rows = []
    X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
    X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
    pos_weight = compute_pos_weight(y_train)

    for seed in SEEDS:
        set_seed(seed)
        model = ParameterMatchedMLP(X_train.shape[1], 3)
        optimizer = torch.optim.Adam(model.parameters(), lr=COMMON_LR)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=5,
            min_lr=1e-4,
        )
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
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
        np.save(
            os.path.join(PRED_DIR, f"param_matched_mlp_L0_seed{seed}.npy"),
            test_probs,
        )
        rows.append(
            _row(
                "param_matched_mlp",
                "none",
                X_train.shape[1],
                sum(parameter.numel() for parameter in model.parameters()),
                seed,
                best_val_f1,
                elapsed,
                y_test,
                test_probs,
            )
        )
        print(f"[Param-Matched MLP] seed={seed}: best_val_f1={best_val_f1:.4f}")
    return rows


def main() -> None:
    os.makedirs("results/metrics", exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)
    data = np.load("data/processed/data_splits.npz", allow_pickle=True)
    X_train = data["X_train_std"]
    X_val = data["X_val_std"]
    X_test = data["X_test_std"]
    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    all_rows = []
    all_rows.extend(run_logistic_regression(X_train, y_train, X_val, y_val, X_test, y_test))
    all_rows.extend(run_rbf_svm(X_train, y_train, X_val, y_val, X_test, y_test))
    all_rows.extend(run_random_forest(X_train, y_train, X_val, y_val, X_test, y_test))
    all_rows.extend(run_param_matched_mlp(X_train, y_train, X_val, y_val, X_test, y_test))

    frame = pd.DataFrame(all_rows, columns=METRIC_COLUMNS)
    frame.to_csv(METRICS_PATH, index=False)
    print(f"Saved all classical metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
