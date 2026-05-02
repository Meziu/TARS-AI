import glob

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from train_data import FEATURE_COLS, MODEL_PATH, TARGET_COLS


def load_all_sessions(sessions_dir="sessions"):
    csvs = glob.glob(f"{sessions_dir}/*/manual_log.csv")
    if not csvs:
        raise FileNotFoundError(f"No session CSVs found in '{sessions_dir}/'.")
    print(f"Loading {len(csvs)} session(s)...")
    frames = []
    for f in csvs:
        df = pd.read_csv(f)
        frames.append(df)
        print(f"  {f}: {len(df)} rows")
    return pd.concat(frames, ignore_index=True)


def train(k=5, sessions_dir="sessions", output_model=MODEL_PATH):
    df = load_all_sessions(sessions_dir)

    print(f"Total rows before filtering: {len(df)}")

    # Drop rows where the car is barely moving (idling, stopped)
    df = df[df["speedX"].abs() > 5].copy()

    # Drop rows with much damage (crashes skew steering data)
    df = df[df["damage"] < 30].copy()

    print(f"Total rows after filtering:  {len(df)}")

    # Check all expected columns exist
    missing = [c for c in FEATURE_COLS + TARGET_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    X = df[FEATURE_COLS].values.astype(float)
    y = df[TARGET_COLS].values.astype(float)

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            # ("pca", PCA(n_components=22)),
            (
                "knn",
                KNeighborsRegressor(
                    n_neighbors=k, weights="distance", metric="manhattan", n_jobs=-1
                ),
            ),
        ]
    )

    print(f"Training KNN (k={k}) on {len(X)} samples...")
    model.fit(X, y)

    joblib.dump(model, output_model)
    print(f"Model saved to '{output_model}'")
    return model


if __name__ == "__main__":
    train()
