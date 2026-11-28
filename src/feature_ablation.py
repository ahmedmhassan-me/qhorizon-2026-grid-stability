"""Controlled feature-count ablation on the frozen grid-stability splits."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parent.parent
SEEDS = [42, 100, 2026]


def main():
    data = np.load(ROOT / "data" / "processed" / "data_splits.npz", allow_pickle=True)
    top8 = data["top8_idx"]
    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    feature_sets = {
        "full_11": (
            data["X_train_std"],
            data["X_val_std"],
            data["X_test_std"],
        ),
        "top8": (
            data["X_train_std"][:, top8],
            data["X_val_std"][:, top8],
            data["X_test_std"][:, top8],
        ),
    }

    rows = []
    for feature_name, (X_train, X_val, X_test) in feature_sets.items():
        best_params = None
        best_val_f1 = -1.0
        for c in [0.1, 1.0, 10.0, 50.0]:
            for gamma in ["scale", 0.01, 0.05, 0.1, 0.5]:
                model = SVC(C=c, gamma=gamma, kernel="rbf", probability=True, random_state=42)
                model.fit(X_train, y_train)
                val_probs = model.predict_proba(X_val)[:, 1]
                val_f1 = f1_score(y_val, (val_probs >= 0.5).astype(int), average="macro")
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_params = (c, gamma)

        for seed in SEEDS:
            c, gamma = best_params
            model = SVC(
                C=c,
                gamma=gamma,
                kernel="rbf",
                probability=True,
                random_state=seed,
            )
            model.fit(X_train, y_train)
            test_probs = model.predict_proba(X_test)[:, 1]
            test_preds = (test_probs >= 0.5).astype(int)
            rows.append({
                "feature_set": feature_name,
                "num_features": X_train.shape[1],
                "seed": seed,
                "c": c,
                "gamma": str(gamma),
                "val_f1": round(f1_score(y_val, (model.predict_proba(X_val)[:, 1] >= 0.5).astype(int), average="macro"), 4),
                "test_acc": round(accuracy_score(y_test, test_preds), 4),
                "test_f1": round(f1_score(y_test, test_preds, average="macro"), 4),
                "test_roc_auc": round(roc_auc_score(y_test, test_probs), 4),
            })

    output = ROOT / "results" / "metrics" / "feature_ablation.csv"
    os.makedirs(output.parent, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(pd.DataFrame(rows).groupby("feature_set")[["test_acc", "test_f1", "test_roc_auc"]].agg(["mean", "std"]).round(4))
    print(f"Saved feature ablation to {output}")


if __name__ == "__main__":
    main()
