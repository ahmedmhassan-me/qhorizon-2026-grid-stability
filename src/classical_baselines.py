# src/classical_baselines.py
import os
import time
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

SEEDS = [42, 100, 2026]
METRICS_PATH = "results/metrics/classical_baselines.csv"
PRED_DIR = "results/predictions"
METRIC_COLUMNS = [
    "model_name", "model_type", "encoding", "qubits", "num_features",
    "layers", "trainable_params", "circuit_depth", "two_qubit_gates",
    "train_time_sec", "selection_time_sec", "seed", "val_f1", "test_acc", "test_f1", "test_roc_auc",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ParameterMatchedMLP(nn.Module):
    """
    8 -> 3 -> 1 MLP = (8*3 + 3) + (3*1 + 1) = 31 trainable parameters.
    This compact nonlinear baseline is compared fairly on the same eight features.
    """
    def __init__(self, in_features: int = 11, hidden_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def run_logistic_regression(X_train, y_train, X_val, y_val, X_test, y_test):
    rows = []
    # Tune C strictly on X_val
    c_grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    best_c, best_val_f1 = None, -1.0
    selection_t0 = time.perf_counter()
    for c in c_grid:
        clf = LogisticRegression(C=c, max_iter=1000, random_state=42)
        clf.fit(X_train, y_train)
        val_f1 = f1_score(y_val, clf.predict(X_val), average="macro")
        if val_f1 > best_val_f1:
            best_val_f1, best_c = val_f1, c
    selection_time = time.perf_counter() - selection_t0

    print(f"[LogisticRegression] Best C={best_c} (val_f1={best_val_f1:.4f})")

    for seed in SEEDS:
        set_seed(seed)
        t0 = time.perf_counter()
        clf = LogisticRegression(C=best_c, max_iter=1000, random_state=seed)
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        val_f1 = f1_score(y_val, clf.predict(X_val), average="macro")
        test_probs = clf.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= 0.5).astype(int)

        np.save(os.path.join(PRED_DIR, f"logistic_regression_L0_seed{seed}.npy"), test_probs)
        rows.append({
            "model_name": "logistic_regression",
            "model_type": "classical",
            "encoding": "none",
            "qubits": 0,
            "num_features": X_train.shape[1],
            "layers": 0,
            "trainable_params": X_train.shape[1] + 1,
            "circuit_depth": 0,
            "two_qubit_gates": 0,
            "train_time_sec": round(train_time, 4),
            "selection_time_sec": round(selection_time, 4),
            "seed": seed,
            "val_f1": round(val_f1, 4),
            "test_acc": round(accuracy_score(y_test, test_preds), 4),
            "test_f1": round(f1_score(y_test, test_preds, average="macro"), 4),
            "test_roc_auc": round(roc_auc_score(y_test, test_probs), 4),
        })
    return rows


def run_rbf_svm(X_train, y_train, X_val, y_val, X_test, y_test):
    rows = []
    # Grid search C and gamma strictly on X_val
    c_grid = [0.1, 1.0, 10.0, 50.0]
    gamma_grid = ["scale", 0.01, 0.05, 0.1, 0.5]
    best_params, best_val_f1 = None, -1.0
    tuning_t0 = time.perf_counter()

    for c in c_grid:
        for g in gamma_grid:
            clf = SVC(C=c, gamma=g, kernel="rbf", probability=True, random_state=42)
            clf.fit(X_train, y_train)
            val_probs = clf.predict_proba(X_val)[:, 1]
            val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_params = (c, g)
    tuning_time = time.perf_counter() - tuning_t0

    best_c, best_gamma = best_params
    print(f"[RBF-SVM] Best C={best_c}, gamma={best_gamma} (val_f1={best_val_f1:.4f})")

    for seed in SEEDS:
        set_seed(seed)
        t0 = time.perf_counter()
        clf = SVC(C=best_c, gamma=best_gamma, kernel="rbf", probability=True, random_state=seed)
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        val_probs = clf.predict_proba(X_val)[:, 1]
        val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
        test_probs = clf.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= 0.5).astype(int)
        num_sv = int(clf.support_vectors_.shape[0])

        np.save(os.path.join(PRED_DIR, f"rbf_svm_L0_seed{seed}.npy"), test_probs)
        rows.append({
            "model_name": "rbf_svm",
            "model_type": "classical",
            "encoding": "rbf_kernel",
            "qubits": 0,
            "num_features": X_train.shape[1],
            "layers": 0,
            "trainable_params": num_sv,  # number of support vectors
            "circuit_depth": 0,
            "two_qubit_gates": 0,
            "train_time_sec": round(train_time, 4),
            "selection_time_sec": round(tuning_time, 4),
            "seed": seed,
            "val_f1": round(val_f1, 4),
            "test_acc": round(accuracy_score(y_test, test_preds), 4),
            "test_f1": round(f1_score(y_test, test_preds, average="macro"), 4),
            "test_roc_auc": round(roc_auc_score(y_test, test_probs), 4),
        })
    return rows


def run_random_forest(X_train, y_train, X_val, y_val, X_test, y_test):
    rows = []
    estimator_grid = [100, 200, 300]
    depth_grid = [None, 8, 16]
    best_params, best_val_f1 = None, -1.0
    selection_t0 = time.perf_counter()

    for n_estimators in estimator_grid:
        for max_depth in depth_grid:
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(X_train, y_train)
            val_f1 = f1_score(y_val, clf.predict(X_val), average="macro")
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                best_params = (n_estimators, max_depth)
    selection_time = time.perf_counter() - selection_t0

    best_estimators, best_depth = best_params
    print(
        f"[RandomForest] Best n_estimators={best_estimators}, "
        f"max_depth={best_depth} (val_f1={best_val_f1:.4f})"
    )

    for seed in SEEDS:
        set_seed(seed)
        t0 = time.perf_counter()
        clf = RandomForestClassifier(
            n_estimators=best_estimators,
            max_depth=best_depth,
            random_state=seed,
            n_jobs=-1,
        )
        clf.fit(X_train, y_train)
        train_time = time.perf_counter() - t0

        val_f1 = f1_score(y_val, clf.predict(X_val), average="macro")
        test_probs = clf.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= 0.5).astype(int)

        np.save(os.path.join(PRED_DIR, f"random_forest_L0_seed{seed}.npy"), test_probs)
        rows.append({
            "model_name": "random_forest",
            "model_type": "classical",
            "encoding": "none",
            "qubits": 0,
            "num_features": X_train.shape[1],
            "layers": 0,
            "trainable_params": sum(estimator.tree_.node_count for estimator in clf.estimators_),
            "circuit_depth": 0,
            "two_qubit_gates": 0,
            "train_time_sec": round(train_time, 4),
            "selection_time_sec": round(selection_time, 4),
            "seed": seed,
            "val_f1": round(val_f1, 4),
            "test_acc": round(accuracy_score(y_test, test_preds), 4),
            "test_f1": round(f1_score(y_test, test_preds, average="macro"), 4),
            "test_roc_auc": round(roc_auc_score(y_test, test_probs), 4),
        })
    return rows


def run_param_matched_mlp(X_train, y_train, X_val, y_val, X_test, y_test, hidden_dim=3, epochs=80, batch_size=32, lr=0.02):
    rows = []
    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    y_tr_t = torch.tensor(y_train, dtype=torch.float32)
    X_va_t = torch.tensor(X_val, dtype=torch.float32)
    X_te_t = torch.tensor(X_test, dtype=torch.float32)

    for seed in SEEDS:
        set_seed(seed)
        model = ParameterMatchedMLP(in_features=X_train.shape[1], hidden_dim=hidden_dim)
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        loader = DataLoader(
            TensorDataset(X_tr_t, y_tr_t),
            batch_size=batch_size,
            shuffle=True,
            generator=torch.Generator().manual_seed(seed),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        criterion = nn.BCEWithLogitsLoss()

        best_val_f1 = -1.0
        best_state = None
        t0 = time.perf_counter()

        for _ in range(epochs):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_probs = torch.sigmoid(model(X_va_t)).numpy()
                val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_state = copy.deepcopy(model.state_dict())

        train_time = time.perf_counter() - t0
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            test_probs = torch.sigmoid(model(X_te_t)).numpy()
        test_preds = (test_probs >= 0.5).astype(int)

        np.save(os.path.join(PRED_DIR, f"param_matched_mlp_L0_seed{seed}.npy"), test_probs)
        rows.append({
            "model_name": "param_matched_mlp",
            "model_type": "classical",
            "encoding": "none",
            "qubits": 0,
            "num_features": X_train.shape[1],
            "layers": 2,
            "trainable_params": total_params,
            "circuit_depth": 0,
            "two_qubit_gates": 0,
            "train_time_sec": round(train_time, 4),
            "selection_time_sec": 0.0,
            "seed": seed,
            "val_f1": round(best_val_f1, 4),
            "test_acc": round(accuracy_score(y_test, test_preds), 4),
            "test_f1": round(f1_score(y_test, test_preds, average="macro"), 4),
            "test_roc_auc": round(roc_auc_score(y_test, test_probs), 4),
        })

    print(f"[Param-Matched MLP] Trainable params={total_params} (hidden_dim={hidden_dim})")
    return rows


def main():
    os.makedirs(os.path.dirname(METRICS_PATH), exist_ok=True)
    os.makedirs(PRED_DIR, exist_ok=True)

    data = np.load("data/processed/data_splits.npz", allow_pickle=True)
    top8_idx = data["top8_idx"]
    X_train, X_val, X_test = (
        data["X_train_std"][:, top8_idx],
        data["X_val_std"][:, top8_idx],
        data["X_test_std"][:, top8_idx],
    )
    y_train, y_val, y_test = data["y_train"], data["y_val"], data["y_test"]

    all_rows = []
    all_rows.extend(run_logistic_regression(X_train, y_train, X_val, y_val, X_test, y_test))
    all_rows.extend(run_rbf_svm(X_train, y_train, X_val, y_val, X_test, y_test))
    all_rows.extend(run_random_forest(X_train, y_train, X_val, y_val, X_test, y_test))
    all_rows.extend(run_param_matched_mlp(X_train, y_train, X_val, y_val, X_test, y_test))

    df = pd.DataFrame(all_rows, columns=METRIC_COLUMNS)
    df.to_csv(METRICS_PATH, index=False)
    print(f"\nSaved all classical metrics to {METRICS_PATH}")
    print("\n--- Summary (Mean +/- Std across 3 seeds) ---")
    summary = df.groupby("model_name")[["test_acc", "test_f1", "test_roc_auc", "train_time_sec"]].agg(["mean", "std"])
    print(summary.round(4))


if __name__ == "__main__":
    main()