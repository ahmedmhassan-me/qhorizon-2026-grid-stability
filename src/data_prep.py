# src/data_prep.py
import os
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import mutual_info_classif


def verify_existing_split(path: str) -> None:
    expected_shapes = {
        "X_train_std": (1200, 11),
        "X_val_std": (300, 11),
        "X_test_std": (500, 11),
        "X_train_ang": (1200, 11),
        "X_val_ang": (300, 11),
        "X_test_ang": (500, 11),
        "y_train": (1200,),
        "y_val": (300,),
        "y_test": (500,),
    }
    with np.load(path, allow_pickle=True) as split:
        missing = set(expected_shapes).difference(split.files)
        if missing:
            raise ValueError(f"Frozen split is missing arrays: {sorted(missing)}")
        for key, shape in expected_shapes.items():
            values = split[key]
            if values.shape != shape:
                raise ValueError(
                    f"Frozen split {key} has shape {values.shape}, expected {shape}"
                )
            if not np.isfinite(values).all():
                raise ValueError(f"Frozen split {key} contains non-finite values")
        feature_names = split["feature_names"].tolist()
        if len(feature_names) != 11 or "stab" in feature_names or "p1" in feature_names:
            raise ValueError("Frozen split feature names violate leakage guardrails")
        top8 = split["top8_idx"]
        if top8.shape != (8,) or len(set(top8.tolist())) != 8:
            raise ValueError("Frozen split Top-8 feature indices are invalid")
        if np.any(top8 < 0) or np.any(top8 >= len(feature_names)):
            raise ValueError("Frozen split Top-8 feature index is out of range")


def main():
    os.makedirs("data/processed", exist_ok=True)
    out_path = "data/processed/data_splits.npz"
    if os.path.exists(out_path):
        verify_existing_split(out_path)
        print(
            f"Offline-safe reuse: verified frozen split and left it byte-identical: "
            f"{out_path}"
        )
        return

    # 1. Fetch UCI Electrical Grid Stability Simulated Data (ID 471)
    print("Fetching UCI Electrical Grid Stability dataset (ID 471)...")
    try:
        dataset = fetch_ucirepo(id=471)
    except Exception as error:
        if os.path.exists(out_path):
            verify_existing_split(out_path)
            print(
                f"UCI fetch failed ({error}). Verified and retained the existing "
                f"frozen split: {out_path}"
            )
            return
        raise RuntimeError(
            "UCI fetch failed and no frozen split is available for offline reuse"
        ) from error
    X_df = dataset.data.features.copy()
    y_df = dataset.data.targets.copy()

    X_raw_p1 = X_df["p1"].to_numpy(dtype=np.float64)
    X_raw_p2 = X_df["p2"].to_numpy(dtype=np.float64)
    X_raw_p3 = X_df["p3"].to_numpy(dtype=np.float64)
    X_raw_p4 = X_df["p4"].to_numpy(dtype=np.float64)
    assert np.max(np.abs(X_raw_p1 + X_raw_p2 + X_raw_p3 + X_raw_p4)) < 1e-12

    # 2. Mandatory Guardrails:
    #    - Drop 'stab' (direct target leakage: stab <= 0 <-> stable)
    #    - Drop 'p1' (exact linear dependence: p1 = -(p2 + p3 + p4))
    cols_to_drop = [c for c in ["stab", "p1"] if c in X_df.columns]
    X_df = X_df.drop(columns=cols_to_drop)

    # Extract binary target 'stabf'
    if "stabf" in y_df.columns:
        y_raw = y_df["stabf"].values
    else:
        y_raw = y_df.iloc[:, -1].values
    y = (y_raw == "stable").astype(np.int64)  # 1 = stable, 0 = unstable

    assert "stab" not in X_df.columns, "Leakage error: 'stab' still in features!"
    assert "p1" not in X_df.columns, "Redundancy error: 'p1' still in features!"
    assert X_df.shape[1] == 11, f"Expected 11 features, got {X_df.shape[1]}"
    assert not X_df.isna().any().any(), "Unexpected missing values found!"

    print(f"Clean features ({X_df.shape[1]}): {list(X_df.columns)}")
    print(f"Full dataset size: {len(y)} | Stable: {y.mean():.4f} | Unstable: {1 - y.mean():.4f}")

    # 3. Stratified 2,000-row benchmark subset -> 1,200 train / 300 val / 500 test
    X_sub, _, y_sub, _ = train_test_split(
        X_df.values, y, train_size=2000, stratify=y, random_state=42
    )
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X_sub, y_sub, test_size=500, stratify=y_sub, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=300, stratify=y_train_val, random_state=42
    )

    # 4. Fit scalers STRICTLY on X_train (zero data leakage)
    std_scaler = StandardScaler().fit(X_train)
    X_train_std = std_scaler.transform(X_train).astype(np.float32)
    X_val_std = std_scaler.transform(X_val).astype(np.float32)
    X_test_std = std_scaler.transform(X_test).astype(np.float32)

    angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi)).fit(X_train)
    X_train_ang = angle_scaler.transform(X_train).astype(np.float32)
    X_val_ang = angle_scaler.transform(X_val).astype(np.float32)
    X_test_ang = angle_scaler.transform(X_test).astype(np.float32)

    # Clip val/test angles safely to [0, pi] in case of minor out-of-range test samples
    X_val_ang = np.clip(X_val_ang, 0.0, np.pi)
    X_test_ang = np.clip(X_test_ang, 0.0, np.pi)

    mi_scores = mutual_info_classif(
        X_train_std,
        y_train,
        random_state=42,
    )
    top8_idx = np.argsort(mi_scores)[-8:][::-1].astype(np.int64)
    assert top8_idx.size == 8
    assert len(set(top8_idx.tolist())) == 8

    out_path = "data/processed/data_splits.npz"
    np.savez(
        out_path,
        X_train_std=X_train_std,
        X_val_std=X_val_std,
        X_test_std=X_test_std,
        X_train_ang=X_train_ang,
        X_val_ang=X_val_ang,
        X_test_ang=X_test_ang,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=np.array(X_df.columns),
        top8_idx=top8_idx,
    )

    print(f"Saved frozen splits to {out_path}")
    print(
        f"Train: {len(y_train)} (stable={y_train.mean():.3f}) | "
        f"Val: {len(y_val)} (stable={y_val.mean():.3f}) | "
        f"Test: {len(y_test)} (stable={y_test.mean():.3f})"
    )


if __name__ == "__main__":
    main()