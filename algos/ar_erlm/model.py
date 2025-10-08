from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np


def _ensure_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    try:
        return np.asarray(arr)
    except Exception:
        raise TypeError("Input must be array-like")


def _train_test_split(X: np.ndarray, y: np.ndarray, test_size: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(X)
    split = int(n * (1 - test_size))
    return X[:split], X[split:], y[:split], y[split:]


def _fit_arima_like(series: np.ndarray, order: Tuple[int, int, int] = (1, 0, 0)) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit ARIMA if available; otherwise use a simple AR(p) via least squares.

    Returns in-sample predictions aligned to series and a model dict for inference.
    """
    series = _ensure_numpy(series).reshape(-1)
    p, d, q = order
    info: Dict[str, Any] = {"order": order}
    # Differencing d times
    diff_series = series.copy()
    diffs: list[np.ndarray] = []
    for _ in range(d):
        diff = np.diff(diff_series)
        diffs.append(diff_series[:1])
        diff_series = diff
    try:
        from statsmodels.tsa.arima.model import ARIMA  # type: ignore

        model = ARIMA(series, order=order)
        fitted = model.fit()
        preds = fitted.predict(start=0, end=len(series) - 1)
        preds = np.asarray(preds)
        info.update({"lib": "statsmodels", "fitted": fitted})
        return preds, info
    except Exception:
        pass
    # Fallback: AR(p) on differenced series (ignore MA component)
    z = diff_series
    n = len(z)
    if n <= p:
        # Not enough data; predict naive mean
        preds = np.full_like(series, fill_value=float(np.nan), dtype=float)
        preds[1:] = series[:-1]
        return preds, {"lib": "fallback_ar", "coeffs": None, "mean": float(np.nanmean(series))}
    # Build lagged matrix
    X = np.column_stack([z[p - k - 1 : n - k - 1] for k in range(p)])
    y = z[p:]
    # Solve least squares
    try:
        coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    except Exception:
        coeffs = np.zeros(p)
    # In-sample preds on differenced series
    z_hat = np.zeros_like(z)
    for t in range(p, n):
        z_hat[t] = float(np.dot(coeffs, z[t - p : t][::-1]))
    # Reconstruct to original scale
    recon = np.zeros_like(series, dtype=float)
    base = diffs[0][0] if diffs else series[0]
    recon[0] = base
    # integrate z_hat + residual mean adjustment
    for t in range(1, len(series)):
        dz = z_hat[t - 1] if t - 1 < len(z_hat) else 0.0
        recon[t] = recon[t - 1] + dz
    return recon, {"lib": "fallback_ar", "coeffs": coeffs.tolist(), "p": p}


def _arima_forecast_last(info: Dict[str, Any], series: np.ndarray) -> float:
    series = _ensure_numpy(series).reshape(-1)
    if info.get("lib") == "statsmodels" and "fitted" in info:
        try:
            fitted = info["fitted"]
            f = float(fitted.forecast(steps=1)[0])
            return f
        except Exception:
            pass
    # If AR fallback coefficients stored, use them
    try:
        if info.get("lib") in ("statsmodels", "fallback_ar") and "coeffs" in info and info.get("p"):
            p = int(info["p"]) or 1
            coeffs = np.asarray(info["coeffs"]).reshape(-1)
            z = series.copy().reshape(-1)
            if len(z) >= p:
                last = z[-p:][::-1]
                return float(np.dot(coeffs, last))
    except Exception:
        pass
    # Fallback: naive last value
    return float(series[-1])


def _compute_ar_fallback_coeffs(series: np.ndarray, order: Tuple[int, int, int]) -> Optional[Dict[str, Any]]:
    try:
        series = _ensure_numpy(series).reshape(-1)
        p, d, _ = order
        diff_series = series.copy()
        for _ in range(d):
            diff_series = np.diff(diff_series)
        z = diff_series
        n = len(z)
        if n <= max(1, p):
            return None
        X = np.column_stack([z[p - k - 1 : n - k - 1] for k in range(p)])
        y = z[p:]
        coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
        return {"coeffs": coeffs.tolist(), "p": p}
    except Exception:
        return None


def _maybe_lightgbm():
    try:
        import lightgbm as lgb  # type: ignore

        return lgb
    except Exception:
        return None


def _maybe_torch():
    try:
        import torch  # type: ignore
        import torch.nn as nn  # type: ignore

        return torch, nn
    except Exception:
        return None


@dataclass
class ARErlmOutputs:
    arima_pred: np.ndarray
    rnn_pred: Optional[np.ndarray]
    lgbm_pred: Optional[np.ndarray]
    stacked_pred: np.ndarray
    residuals: np.ndarray
    decision_threshold: float


class ARErlmForecaster:
    """Hybrid AR-ERLM forecaster.

    Contract:
    - fit(X_df, y): X_df must contain a primary target column named 'target' (float) and
      optional engineered features in other columns. If a separate y is provided, it will be
      used as the classification label (binary 0/1) for stacking and LightGBM.
    - predict_proba(X_df): returns probabilities for class 1 using the stacked head.

    Notes:
    - ARIMA/AR is fit on the target column to model linear trend. Residuals are used for RNN.
    - A LightGBM classifier learns non-linear mappings from features + AR/RNN signals to label.
    - A simple logistic regression stacker blends [AR_pred, RNN_pred, LGBM_logit] into final prob.
    - All heavy deps are optional; if missing, the model degrades gracefully.
    """

    def __init__(
        self,
        *,
        target_column: str = "target",
        arima_order: Tuple[int, int, int] = (1, 0, 0),
        use_rnn: bool = True,
        rnn_hidden: int = 16,
        rnn_steps: int = 20,
        lgbm_params: Optional[Dict[str, Any]] = None,
        stacker_lr: float = 1.0,
        decision_metric: str = "f1",
    ):
        self.target_column = target_column
        self.arima_order = arima_order
        self.use_rnn = use_rnn
        self.rnn_hidden = rnn_hidden
        self.rnn_steps = rnn_steps
        self.lgbm_params = lgbm_params or {}
        self.stacker_lr = stacker_lr
        self.decision_metric = decision_metric

        self._ar_info: Optional[Dict[str, Any]] = None
        self._lgbm = None
        self._torch = None
        self._nn = None
        self._rnn_model = None
        self._stack_w: Optional[np.ndarray] = None
        self._decision_threshold: float = 0.5
        # Normalization stats for stacker signals [AR, RNN, LGBM]
        self._sigs_mean = None  # type: Optional[np.ndarray]
        self._sigs_std = None   # type: Optional[np.ndarray]

    def _ensure_norm_stats_from_last_fit(self):
        try:
            if self._sigs_mean is not None and self._sigs_std is not None:
                return
            lf = getattr(self, "_last_fit", None)
            if not isinstance(lf, dict):
                return
            ar_preds = lf.get("ar_preds", None)
            rnn_pred = lf.get("rnn_pred", None)
            lgbm_pred = lf.get("lgbm_pred", None)
            if ar_preds is None:
                return
            if rnn_pred is None:
                rnn_pred = np.zeros_like(ar_preds)
            if lgbm_pred is None:
                lgbm_pred = np.zeros_like(ar_preds)
            sigs_raw = np.column_stack([ar_preds, rnn_pred, lgbm_pred])
            self._sigs_mean = sigs_raw.mean(axis=0)
            self._sigs_std = sigs_raw.std(axis=0) + 1e-6
        except Exception:
            # Best-effort; leave stats unset on failure
            pass

    # ----------------------------- helpers -----------------------------
    @staticmethod
    def _best_threshold(y_true: np.ndarray, proba: np.ndarray, metric: str = "f1") -> float:
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        y_true = (np.asarray(y_true) > 0).astype(int)
        best, thr = -1.0, 0.5
        for t in np.linspace(0.05, 0.95, 19):
            pred = (proba >= t).astype(int)
            if metric == "accuracy":
                s = accuracy_score(y_true, pred)
            elif metric == "precision":
                s = precision_score(y_true, pred, zero_division=0)
            elif metric == "recall":
                s = recall_score(y_true, pred, zero_division=0)
            else:
                s = f1_score(y_true, pred, zero_division=0)
            if s > best:
                best, thr = s, float(t)
        return thr

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x))

    def _ensure_torch(self) -> bool:
        if self._torch is not None:
            return True
        maybe = _maybe_torch()
        if maybe is None:
            return False
        self._torch, self._nn = maybe
        return True

    def _build_rnn(self, in_dim: int):
        torch, nn = self._torch, self._nn  # type: ignore
        class SimpleRNN(nn.Module):
            def __init__(self, input_dim: int, hidden: int):
                super().__init__()
                self.rnn = nn.GRU(input_dim, hidden, batch_first=True)
                self.head = nn.Linear(hidden, 1)

            def forward(self, x):
                out, _ = self.rnn(x)
                last = out[:, -1, :]
                return self.head(last)

        return SimpleRNN(in_dim, self.rnn_hidden)

    # ------------------------------ API --------------------------------
    def fit(self, X_df: Any, y: Optional[Iterable[int]] = None) -> "ARErlmForecaster":
        import pandas as pd

        if not isinstance(X_df, pd.DataFrame):
            X_df = pd.DataFrame(X_df)
        if self.target_column not in X_df.columns:
            raise ValueError(f"X_df must include a '{self.target_column}' column for ARIMA")

        y_cls = None if y is None else (np.asarray(list(y)) > 0).astype(int)

        target = X_df[self.target_column].astype(float).to_numpy()
        # ARIMA/AR on target
        ar_preds, self._ar_info = _fit_arima_like(target, self.arima_order)
        residuals = target - ar_preds
        # If statsmodels path used, also store AR fallback coeffs for portability
        if isinstance(self._ar_info, dict) and self._ar_info.get("lib") == "statsmodels":
            fb = _compute_ar_fallback_coeffs(target, self.arima_order)
            if fb is not None:
                self._ar_info.update(fb)

        # Prepare RNN input on residuals (sequence of rnn_steps)
        rnn_pred = None
        if self.use_rnn and self._ensure_torch():
            torch = self._torch  # type: ignore
            nn = self._nn  # type: ignore
            # Create sequences
            res = residuals.reshape(-1, 1)
            seqs = []
            for i in range(self.rnn_steps, len(res)):
                seqs.append(res[i - self.rnn_steps : i])
            if len(seqs) >= 5:
                Xr = np.stack(seqs, axis=0).astype(np.float32)
                yr = res[self.rnn_steps :].astype(np.float32)
                self._rnn_model = self._build_rnn(in_dim=1)
                self._rnn_model.train()
                optim = torch.optim.Adam(self._rnn_model.parameters(), lr=1e-3)
                loss_fn = nn.MSELoss()
                Xrt = torch.tensor(Xr)
                yrt = torch.tensor(yr)
                epochs = 50 if len(Xr) > 500 else 100
                for _ in range(epochs):
                    optim.zero_grad()
                    pred = self._rnn_model(Xrt)
                    loss = loss_fn(pred.reshape(-1, 1), yrt)
                    loss.backward()
                    optim.step()
                self._rnn_model.eval()
                with torch.no_grad():
                    rnn_pred_last = self._rnn_model(Xrt).cpu().numpy().reshape(-1)
                # Align back to original length (pad initial rnn_steps with zeros)
                rnn_pred = np.concatenate([np.zeros(self.rnn_steps), rnn_pred_last])
            else:
                rnn_pred = np.zeros_like(target)
        else:
            rnn_pred = np.zeros_like(target)

        # LightGBM on engineered features
        lgb = _maybe_lightgbm()
        lgbm_pred = None
        feat_cols = [c for c in X_df.columns if c != self.target_column]
        if lgb is not None and len(feat_cols) > 0 and y_cls is not None and len(y_cls) == len(X_df):
            # Keep a DataFrame with named columns so LightGBM is consistently trained with feature names
            X_feats_df = X_df[feat_cols].copy()
            Z_df = X_feats_df.copy()
            Z_df['ar_pred'] = ar_preds
            Z_df['rnn_pred'] = rnn_pred
            # Train/test split using index positions to preserve DataFrame column names
            split_idx = int(len(Z_df) * (1 - 0.2))
            X_tr, X_te = Z_df.iloc[:split_idx].copy(), Z_df.iloc[split_idx:].copy()
            y_tr, y_te = y_cls[:split_idx], y_cls[split_idx:]
            self._lgbm = lgb.LGBMClassifier(**self.lgbm_params)
            try:
                self._lgbm.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], eval_metric="binary_logloss", verbose=False, early_stopping_rounds=50)
            except Exception:
                self._lgbm.fit(X_tr, y_tr)
            try:
                lgb_proba = self._lgbm.predict_proba(Z_df)[:, 1]
            except Exception:
                # Use decision scores if probability not available
                lgb_proba = self._lgbm.predict(Z_df)
            lgbm_pred = np.asarray(lgb_proba).reshape(-1)
        else:
            lgbm_pred = np.zeros_like(target, dtype=float)

        # Stacker: logistic regression on available signals to predict y_cls
        # Inputs: [AR_fcast, RNN_pred, LGBM_logit]
        if y_cls is None:
            # If no labels provided, stacker defaults to calibrated combination
            # using equal weights and decision threshold 0.5
            sigs_raw = np.column_stack([ar_preds, rnn_pred, lgbm_pred])
            # Compute and store normalization stats from training set
            self._sigs_mean = sigs_raw.mean(axis=0)
            self._sigs_std = sigs_raw.std(axis=0) + 1e-6
            # scale using training stats
            sigs = (sigs_raw - self._sigs_mean) / self._sigs_std
            w = np.array([1.0, 1.0, 1.0])
            self._stack_w = w / np.linalg.norm(w)
            stacked = self._sigmoid(sigs @ self._stack_w)
            self._decision_threshold = 0.5
        else:
            from sklearn.linear_model import LogisticRegression

            sigs_raw = np.column_stack([ar_preds, rnn_pred, lgbm_pred])
            # Compute and store normalization stats from training set
            self._sigs_mean = sigs_raw.mean(axis=0)
            self._sigs_std = sigs_raw.std(axis=0) + 1e-6
            sigs = (sigs_raw - self._sigs_mean) / self._sigs_std
            X_tr, X_te, y_tr, y_te = _train_test_split(sigs, y_cls, test_size=0.2)
            lr = LogisticRegression(max_iter=1000)
            lr.fit(X_tr, y_tr)
            try:
                proba_all = lr.predict_proba(sigs)[:, 1]
            except Exception:
                # derive probability from decision function via sigmoid
                d = lr.decision_function(sigs)
                proba_all = self._sigmoid(d)
            self._stack_w = np.concatenate([lr.coef_.reshape(-1), np.array([lr.intercept_[0]])])
            # find threshold
            self._decision_threshold = self._best_threshold(y_cls, proba_all, metric=self.decision_metric)

        # Store last fit artifacts for inference
        self._last_fit = {
            "ar_preds": ar_preds,
            "rnn_pred": rnn_pred,
            "lgbm_pred": lgbm_pred,
            "residuals": residuals,
        }
        return self

    def predict_proba(self, X_df: Any) -> np.ndarray:
        import pandas as pd

        if not isinstance(X_df, pd.DataFrame):
            X_df = pd.DataFrame(X_df)
        if self.target_column not in X_df.columns:
            raise ValueError(f"X_df must include a '{self.target_column}' column")

        target = X_df[self.target_column].astype(float).to_numpy()
        # ARIMA/AR one-step-ahead using fitted info; fallback to last value
        ar_fcast = np.array([_arima_forecast_last(self._ar_info or {}, target[: i + 1]) for i in range(len(target))])
        residuals = target - ar_fcast

        # RNN inference if available
        if self.use_rnn and self._rnn_model is not None and self._torch is not None:
            torch = self._torch
            res = residuals.reshape(-1, 1).astype(np.float32)
            seqs = []
            for i in range(self.rnn_steps, len(res)):
                seqs.append(res[i - self.rnn_steps : i])
            if len(seqs) >= 1:
                Xr = np.stack(seqs, axis=0)
                with torch.no_grad():
                    rnn_pred_last = self._rnn_model(torch.tensor(Xr)).cpu().numpy().reshape(-1)
                rnn_pred = np.concatenate([np.zeros(self.rnn_steps), rnn_pred_last])
            else:
                rnn_pred = np.zeros_like(target)
        else:
            rnn_pred = np.zeros_like(target)

        # LightGBM probs if model exists
        feat_cols = [c for c in X_df.columns if c != self.target_column]
        if self._lgbm is not None and len(feat_cols) > 0:
            # Build a DataFrame with the same named columns used during fit
            X_feats_df = X_df[feat_cols].copy()
            Z_df = X_feats_df.copy()
            Z_df['ar_pred'] = ar_fcast
            Z_df['rnn_pred'] = rnn_pred
            try:
                lgbm_pred = self._lgbm.predict_proba(Z_df)[:, 1]
            except Exception:
                lgbm_pred = self._lgbm.predict(Z_df)
        else:
            lgbm_pred = np.zeros_like(target, dtype=float)

        # Stacker probability
        sigs = np.column_stack([ar_fcast, rnn_pred, lgbm_pred])
        # Normalize using training stats when available to avoid single-sample collapse
        if self._sigs_mean is None or self._sigs_std is None:
            # Try to backfill from last_fit for older pickles
            self._ensure_norm_stats_from_last_fit()
        if self._sigs_mean is not None and self._sigs_std is not None:
            sigs = (sigs - self._sigs_mean) / self._sigs_std
        else:
            sigs = (sigs - sigs.mean(axis=0)) / (sigs.std(axis=0) + 1e-6)
        if self._stack_w is not None and self._stack_w.shape[0] in (3, 4):
            # if 4, last element is intercept
            if self._stack_w.shape[0] == 4:
                w, b = self._stack_w[:3], self._stack_w[3]
                logits = sigs @ w + b
            else:
                logits = sigs @ self._stack_w
            proba = self._sigmoid(logits)
        else:
            proba = self._sigmoid(sigs.mean(axis=1))
        return proba.reshape(-1)

    def predict(self, X_df: Any, threshold: Optional[float] = None) -> np.ndarray:
        proba = self.predict_proba(X_df)
        thr = float(self._decision_threshold if threshold is None else threshold)
        return (proba >= thr).astype(int)

    # Convenience to expose last training artifacts
    def last_fit_outputs(self) -> ARErlmOutputs:
        ar_preds = self._last_fit.get("ar_preds") if hasattr(self, "_last_fit") else None
        rnn_pred = self._last_fit.get("rnn_pred") if hasattr(self, "_last_fit") else None
        lgbm_pred = self._last_fit.get("lgbm_pred") if hasattr(self, "_last_fit") else None
        residuals = self._last_fit.get("residuals") if hasattr(self, "_last_fit") else None
        if ar_preds is None or residuals is None:
            raise RuntimeError("Model not fitted or missing artifacts")
        # stacked for training set
        if self._stack_w is not None and len(self._stack_w) in (3, 4):
            sigs = np.column_stack([
                ar_preds,
                rnn_pred if rnn_pred is not None else np.zeros_like(ar_preds),
                lgbm_pred if lgbm_pred is not None else np.zeros_like(ar_preds),
            ])
            if self._sigs_mean is not None and self._sigs_std is not None:
                sigs = (sigs - self._sigs_mean) / self._sigs_std
            else:
                sigs = (sigs - sigs.mean(axis=0)) / (sigs.std(axis=0) + 1e-6)
            if len(self._stack_w) == 4:
                w, b = self._stack_w[:3], self._stack_w[3]
                logits = sigs @ w + b
            else:
                logits = sigs @ self._stack_w
            stacked = self._sigmoid(logits)
        else:
            stacked = np.zeros_like(ar_preds)
        return ARErlmOutputs(
            arima_pred=ar_preds,
            rnn_pred=rnn_pred,
            lgbm_pred=lgbm_pred,
            stacked_pred=stacked,
            residuals=residuals,
            decision_threshold=float(self._decision_threshold),
        )

    # -------------------------- pickling support -------------------------
    def __getstate__(self):
        state = self.__dict__.copy()
        # Remove non-picklable module references and heavy models
        state['_torch'] = None
        state['_nn'] = None
        state['_rnn_model'] = None
        # Statsmodels fitted object may be large/non-portable; keep lightweight info only
        if isinstance(state.get('_ar_info'), dict) and 'fitted' in state['_ar_info']:
            state['_ar_info'] = {k: v for k, v in state['_ar_info'].items() if k != 'fitted'}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Restore placeholders; actual modules will be reloaded on demand
        self._torch = None
        self._nn = None
        self._rnn_model = None
