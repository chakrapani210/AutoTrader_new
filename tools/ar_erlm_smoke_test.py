"""Quick smoke test for ARErlmForecaster using synthetic data.

Generates a noisy sinusoidal series as the target, creates simple lagged
features, labels as next-step up/down, fits the model, and prints metrics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

import os, sys

# Ensure project root on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from algos.ar_erlm import ARErlmForecaster


def make_synthetic(n: int = 1000, noise: float = 0.3, seed: int = 42):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 20 * np.pi, n)
    target = np.sin(t) + 0.5 * np.sin(3 * t) + noise * rng.standard_normal(n)
    # features: lagged target, rolling mean/vol
    df = pd.DataFrame({"target": target})
    for lag in (1, 2, 3, 5):
        df[f"lag_{lag}"] = df["target"].shift(lag)
    df["roll_mean_10"] = df["target"].rolling(10).mean()
    df["roll_std_10"] = df["target"].rolling(10).std()
    df = df.dropna().reset_index(drop=True)
    # label: next step up
    y = (df["target"].shift(-1) > df["target"]).astype(int)
    df = df.iloc[:-1]
    y = y.iloc[:-1].astype(int).to_numpy()
    return df, y


def main():
    df, y = make_synthetic()
    n = len(df)
    split = int(n * 0.8)
    train_df, test_df = df.iloc[:split].copy(), df.iloc[split:].copy()
    y_tr, y_te = y[:split], y[split:]

    model = ARErlmForecaster(target_column="target", arima_order=(1, 0, 0), use_rnn=False)
    model.fit(train_df, y_tr)
    proba = model.predict_proba(test_df)
    preds = (proba >= 0.5).astype(int)

    acc = accuracy_score(y_te, preds)
    prec = precision_score(y_te, preds, zero_division=0)
    rec = recall_score(y_te, preds, zero_division=0)
    f1 = f1_score(y_te, preds, zero_division=0)

    print({
        "samples": int(n),
        "test_samples": int(len(test_df)),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
    })


if __name__ == "__main__":
    main()
