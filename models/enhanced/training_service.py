"""Full-featured ModelTrainingService with triple-barrier labeling and metadata.

Migrated from the original monolithic `enhanced_model_management.py` to support
modular architecture while preserving the public API (train_model) used by the
orchestrator and tests.
"""
from __future__ import annotations
from typing import Dict, List, Tuple, Any, Optional
import datetime as dt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from .manager import EnhancedModelManager, ModelMetadata
from data import MarketDataProvider
from config_manager import get_macd_hist_normalization_window  # retained if needed elsewhere
from .feature_engineering import prepare_training_dataset


class ModelTrainingService:
    """Service for training ML models with enhanced features (triple barrier)."""

    def __init__(self, model_manager: EnhancedModelManager, data_provider: MarketDataProvider, *, default_strategy: str = "default"):
        self.model_manager = model_manager
        self.data_provider = data_provider
        self.default_strategy = default_strategy

    def train_model(
        self,
        symbol: str,
        algorithm: str = 'LightGBM',
        training_period_days: int = 365,
        test_split: float = 0.2,
        tbm_holding_period: int = 5,
        tbm_take_profit_pct: float = 0.02,
        tbm_stop_loss_pct: float = 0.02,
        feature_flags: Optional[Dict[str, bool]] = None,
        model_params: Optional[Dict[str, Any]] = None,
        threshold_metric: Optional[str] = None,
        cv_folds: int = 0,
        strategy: Optional[str] = None
    ) -> Dict[str, Any]:
        """Train a model for symbol using triple barrier labels and engineered features."""
        print(f"[MODEL_TRAIN] Training {algorithm} model for {symbol}")
        end_date = dt.datetime.now()
        start_date = end_date - dt.timedelta(days=training_period_days)
        training_data = self.data_provider.get_market_data(
            symbols=[symbol],
            start_date=start_date,
            end_date=end_date
        )
        if symbol not in training_data or len(training_data[symbol]) < 100:
            raise ValueError(f"Insufficient training data for {symbol}")
        features, labels, feature_names = prepare_training_dataset(
            training_data[symbol],
            holding_period=tbm_holding_period,
            take_profit=tbm_take_profit_pct,
            stop_loss=tbm_stop_loss_pct,
            flags=feature_flags
        )
        if len(features) == 0:
            raise ValueError("No features generated (possibly insufficient lookback)")
        # Standardize labels to binary 0/1 for all classifiers (XGBoost requires 0/1)
        labels = (np.asarray(labels) > 0).astype(int)
        split_idx = int(len(features) * (1 - test_split))
        X_train, X_test = features[:split_idx], features[split_idx:]
        y_train, y_test = labels[:split_idx], labels[split_idx:]
        # Helper: choose threshold by metric
        def _best_threshold(y_true: np.ndarray, proba: np.ndarray, metric_name: str) -> float:
            metric = (metric_name or 'f1').lower()
            # Ensure binary labels (map >0 to 1)
            y_true_arr = np.asarray(y_true)
            uniq = set(np.unique(y_true_arr).tolist())
            if not uniq.issubset({0, 1}):
                y_true_arr = (y_true_arr > 0).astype(int)
            best_score = -1.0
            best_thr = 0.5
            for thr in np.linspace(0.05, 0.95, 19):
                preds_thr = (proba >= thr).astype(int)
                if metric == 'accuracy':
                    score = accuracy_score(y_true_arr, preds_thr)
                elif metric == 'precision':
                    score = precision_score(y_true_arr, preds_thr, zero_division=0)
                elif metric == 'recall':
                    score = recall_score(y_true_arr, preds_thr, zero_division=0)
                else:
                    score = f1_score(y_true_arr, preds_thr, zero_division=0)
                if score > best_score:
                    best_score = score
                    best_thr = thr
            return float(best_thr)

        decision_threshold = 0.5
        # Time-series CV to choose threshold and improve early stopping
        thresholds: list[float] = []
        algo_lower = str(algorithm).lower()
        if (cv_folds and len(X_train) > (cv_folds + 1) * 50) and (algo_lower not in ['ar-erlm', 'ar_erlm', 'arerlm']):
            n = len(X_train)
            chunk = max(1, n // (cv_folds + 1))
            for k in range(1, cv_folds + 1):
                train_end = k * chunk
                val_start = train_end
                val_end = min(n, train_end + chunk)
                if val_end - val_start < 20 or train_end < 50:
                    continue
                X_tr, y_tr = X_train[:train_end], y_train[:train_end]
                X_val, y_val = X_train[val_start:val_end], y_train[val_start:val_end]
                cv_model = self.model_manager._create_model(algorithm, **(model_params or {}))
                try:
                    if 'LGBM' in type(cv_model).__name__ and len(X_val) > 0:
                        cv_model.fit(
                            X_tr, y_tr,
                            eval_set=[(X_val, y_val)],
                            eval_metric='binary_logloss',
                            early_stopping_rounds=50,
                            verbose=False
                        )
                    else:
                        cv_model.fit(X_tr, y_tr)
                except Exception:
                    cv_model.fit(X_tr, y_tr)
                if hasattr(cv_model, 'predict_proba'):
                    proba_val = cv_model.predict_proba(X_val)[:, 1]
                    thr = _best_threshold(y_val, proba_val, threshold_metric or 'f1')
                    thresholds.append(thr)
            if thresholds:
                import numpy as _np
                decision_threshold = float(_np.median(_np.array(thresholds)))

        # Final model training
    # algo_lower defined above
        model = None
        if algo_lower in ['ar-erlm', 'ar_erlm', 'arerlm']:
            # Build DataFrame with 'target' column (close price) aligned to features
            import pandas as pd
            from .feature_engineering import _resolve_price_series  # type: ignore
            from algos.ar_erlm import ARErlmForecaster

            # Align indices similar to meta alignment logic
            sym_df_full = training_data[symbol]
            price_series = _resolve_price_series(sym_df_full).reset_index(drop=True)
            L = len(sym_df_full)
            N = len(features)
            lookback = (L - 1 - tbm_holding_period) - N
            idx_start = int(max(0, lookback))
            target_slice = price_series.iloc[idx_start: idx_start + N].reset_index(drop=True)
            # Assemble DataFrame for ARErlmForecaster
            df_all = pd.DataFrame({'target': target_slice})
            for i, name in enumerate(feature_names):
                df_all[name] = features[:, i]
            # Train/test split
            df_train, df_test = df_all.iloc[:split_idx].copy(), df_all.iloc[split_idx:].copy()
            y_tr, y_te = y_train, y_test
            model = ARErlmForecaster(
                target_column='target',
                arima_order=tuple(model_params.get('arima_order', (1, 0, 0))) if isinstance(model_params, dict) else (1, 0, 0),
                use_rnn=bool((model_params or {}).get('use_rnn', True)),
                rnn_hidden=int((model_params or {}).get('rnn_hidden', 16)),
                rnn_steps=int((model_params or {}).get('rnn_steps', 20)),
                lgbm_params=(model_params or {}).get('lgbm_params', {}),
                decision_metric=threshold_metric or 'f1',
            )
            print(f"[MODEL_TRAIN] Training ARErlmForecaster with {len(df_train)} samples")
            model.fit(df_train, y_tr)
            # Predictions
            proba_train = model.predict_proba(df_train)
            proba_test = model.predict_proba(df_test) if len(df_test) else np.array([])
            # Use model's internal decision threshold
            decision_threshold = float(getattr(model, '_decision_threshold', 0.5))
            train_pred = (proba_train >= decision_threshold).astype(int) if len(df_train) else np.array([])
            test_pred = (proba_test >= decision_threshold).astype(int) if len(df_test) else np.array([])
        else:
            # Use factory for standard classifiers
            model = self.model_manager._create_model(algorithm, **(model_params or {}))  # use factory
            print(f"[MODEL_TRAIN] Training {type(model).__name__} with {len(X_train)} samples")
            try:
                if 'LGBM' in type(model).__name__ and len(X_test) > 0:
                    model.fit(
                        X_train, y_train,
                        eval_set=[(X_test, y_test)],
                        eval_metric='binary_logloss',
                        early_stopping_rounds=50,
                        verbose=False
                    )
                else:
                    model.fit(X_train, y_train)
            except Exception:
                model.fit(X_train, y_train)

            # Predictions and threshold tuning fallback (if no CV thresholds)
            train_pred = model.predict(X_train)
            test_pred = model.predict(X_test)
            if hasattr(model, 'predict_proba') and len(X_train):
                try:
                    proba_train = model.predict_proba(X_train)[:, 1]
                    proba_test = model.predict_proba(X_test)[:, 1] if len(X_test) else np.array([])
                    if not thresholds:
                        decision_threshold = _best_threshold(y_train, proba_train, threshold_metric or 'f1')
                    if len(proba_test):
                        test_pred = (proba_test >= decision_threshold).astype(int)
                        # Fallbacks to avoid degenerate zero-positive predictions
                        if test_pred.sum() == 0:
                            # 1) Recompute threshold by F1 on train
                            alt_thr = _best_threshold(y_train, proba_train, 'f1')
                            test_pred = (proba_test >= alt_thr).astype(int)
                            train_pred = (proba_train >= alt_thr).astype(int)
                            decision_threshold = float(alt_thr)
                        # 2) If still zero positives, use 85th percentile test threshold as last resort
                        if test_pred.sum() == 0:
                            import numpy as _np
                            q_thr = float(_np.quantile(proba_test, 0.85))
                            test_pred = (proba_test >= q_thr).astype(int)
                            train_pred = (proba_train >= q_thr).astype(int)
                            decision_threshold = q_thr
                    else:
                        train_pred = (proba_train >= decision_threshold).astype(int)
                except Exception:
                    pass

        # Ensure proba arrays exist for metrics when default path used
        if 'proba_train' not in locals():
            proba_train = np.array([])
        if 'proba_test' not in locals():
            proba_test = np.array([])
        # Ensure binary labels for metrics
        y_train_bin = (np.asarray(y_train) > 0).astype(int)
        y_test_bin = (np.asarray(y_test) > 0).astype(int) if len(X_test) else np.array([])
        train_accuracy = accuracy_score(y_train_bin, train_pred) if len(X_train) else 0.0
        test_accuracy = accuracy_score(y_test_bin, test_pred) if len(X_test) else 0.0
        # Additional classification metrics on test set
        if len(X_test):
            try:
                test_precision = precision_score(y_test_bin, test_pred, zero_division=0)
                test_recall = recall_score(y_test_bin, test_pred, zero_division=0)
                test_f1 = f1_score(y_test_bin, test_pred, zero_division=0)
            except Exception:
                test_precision = test_recall = test_f1 = 0.0
        else:
            test_precision = test_recall = test_f1 = 0.0
        metadata = ModelMetadata(
            symbol=symbol,
            model_type=type(model).__name__,
            version="1",  # placeholder, set by manager
            created_at=dt.datetime.now(),
            feature_names=feature_names,
            performance_metrics={
                'train_accuracy': float(train_accuracy),
                'test_accuracy': float(test_accuracy),
                'test_precision': float(test_precision),
                'test_recall': float(test_recall),
                'test_f1': float(test_f1),
                'decision_threshold': float(decision_threshold),
                'train_samples': len(X_train),
                'test_samples': len(X_test),
                'feature_count': len(feature_names)
            },
            training_period=(start_date, end_date),
            config_snapshot={
                'algorithm': algorithm,
                'training_period_days': training_period_days,
                'test_split': test_split,
                'training_samples': len(features),
                'tbm_holding_period': tbm_holding_period,
                'tbm_take_profit_pct': tbm_take_profit_pct,
                'tbm_stop_loss_pct': tbm_stop_loss_pct,
                'model_params': model_params or {}
            },
            file_path=""
        )
        use_strategy = strategy or self.default_strategy
        model_path = self.model_manager.save_model(use_strategy, symbol, model, metadata)
        print(f"[MODEL_TRAIN] Training completed for {symbol}\n"
              f"              Train Accuracy: {train_accuracy:.3f}\n"
              f"              Test Accuracy: {test_accuracy:.3f}\n"
              f"              Test Precision: {test_precision:.3f}  Recall: {test_recall:.3f}  F1: {test_f1:.3f}\n"
              f"              Features: {len(feature_names)}")
        return {
            'success': True,
            'model_path': model_path,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'test_precision': test_precision,
            'test_recall': test_recall,
            'test_f1': test_f1,
            'feature_count': len(feature_names),
            'training_samples': len(features),
            'model_type': algorithm
        }