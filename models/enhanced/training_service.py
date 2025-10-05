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
from sklearn.metrics import accuracy_score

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
        split_idx = int(len(features) * (1 - test_split))
        X_train, X_test = features[:split_idx], features[split_idx:]
        y_train, y_test = labels[:split_idx], labels[split_idx:]
        model = self.model_manager._create_model(algorithm)  # use factory
        print(f"[MODEL_TRAIN] Training {type(model).__name__} with {len(X_train)} samples")
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)
        train_accuracy = accuracy_score(y_train, train_pred) if len(X_train) else 0.0
        test_accuracy = accuracy_score(y_test, test_pred) if len(X_test) else 0.0
        metadata = ModelMetadata(
            symbol=symbol,
            model_type=type(model).__name__,
            version="1",  # placeholder, set by manager
            created_at=dt.datetime.now(),
            feature_names=feature_names,
            performance_metrics={
                'train_accuracy': float(train_accuracy),
                'test_accuracy': float(test_accuracy),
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
                'tbm_stop_loss_pct': tbm_stop_loss_pct
            },
            file_path=""
        )
        use_strategy = strategy or self.default_strategy
        model_path = self.model_manager.save_model(use_strategy, symbol, model, metadata)
        print(f"[MODEL_TRAIN] Training completed for {symbol}\n"
              f"              Train Accuracy: {train_accuracy:.3f}\n"
              f"              Test Accuracy: {test_accuracy:.3f}\n"
              f"              Features: {len(feature_names)}")
        return {
            'success': True,
            'model_path': model_path,
            'train_accuracy': train_accuracy,
            'test_accuracy': test_accuracy,
            'feature_count': len(feature_names),
            'training_samples': len(features),
            'model_type': algorithm
        }