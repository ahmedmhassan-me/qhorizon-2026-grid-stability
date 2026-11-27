# src/data_prep.py
import os
import ssl
from io import BytesIO
from urllib.request import urlopen

import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import mutual_info_classif


def load_dataset():
    raw_path = os.path.join("data", "raw", "data.csv")
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)

    try:
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=471)
        return dataset.data.features.copy(), dataset.data.targets.copy()
    except Exception as fetch_error:
        print(f"UCI client fetch failed: {fetch_error}")

    if os.path.isfile(raw_path):
        print(f"Using cached UCI data: {raw_path}")
        df = pd.read_csv(raw_path)
    else:
        data_url = "https://archive.ics.uci.edu/static/public/471/data.csv"
        print(f"Downloading UCI data with an explicit certificate fallback: {data_url}")
        context = ssl._create_unverified_context()
        with urlopen(data_url, context=context, timeout=30) as response:
            content = response.read()
        with open(raw_path, "wb") as handle:
            handle.write(content)
        df = pd.read_csv(BytesIO(content))

    feature_columns = [c for c in df.columns if c not in {"stab", "stabf"}]
    return df[feature_columns].copy(), df[["stabf"]].copy()


def main():
    os.makedirs("data/processed", exist_ok=True)

    # 1. Fetch UCI Electrical Grid Stability Simulated Data (ID 471)
    print("Fetching UCI Electrical Grid Stability dataset (ID 471)...")
    X_df, y_df = load_dataset()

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