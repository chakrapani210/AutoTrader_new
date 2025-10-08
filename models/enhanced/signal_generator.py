"""MLSignalGenerator extracted from monolith for clarity.

This class is optional in this repo. It no longer depends on external
interfaces. A minimal TradingSignal dataclass and base class are defined here
to keep it self-contained. If your project provides richer interfaces, you
can wire them in instead.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd
from .manager import EnhancedModelManager
from .feature_engineering import calculate_live_feature_vector

@dataclass
class TradingSignal:
    symbol: str
    timestamp: Any
    signal_type: Any
    confidence: float
    strength: float
    source: str
    metadata: Dict[str, Any]


class SignalGenerator:
    def __init__(self, name: str):
        self.name = name


class MLSignalGenerator(SignalGenerator):
    """Generates trading signals using trained ML models with enhanced features.
    Requires an EnhancedModelManager to load models and make predictions.
    """
    def __init__(self, model_manager: EnhancedModelManager, symbol: str, feature_window: int = 20, confidence_threshold: float = 0.6):
        super().__init__(name=f"ML_{symbol}")
        self.model_manager = model_manager
        self.symbol = symbol
        self.feature_window = feature_window
        self.confidence_threshold = confidence_threshold
        self.model = None
        self.metadata = None
        try:
            # Default to latest version within default strategy if using strategy-aware manager elsewhere
            self.model, self.metadata = self.model_manager.load_model("default", symbol)  # type: ignore[arg-type]
            print(f"[ML_SIGNAL] Loaded model for {symbol} v{self.metadata.version}")
        except Exception:
            print(f"[ML_SIGNAL] No trained model found for {symbol}")

    def generate_signals(self, data: pd.DataFrame) -> List[TradingSignal]:
        if self.model is None or len(data) < self.feature_window:
            return []
        signals: List[TradingSignal] = []
        for i in range(self.feature_window, len(data)):
            try:
                window_data = data.iloc[i - self.feature_window:i + 1]
                features = self._calculate_features(window_data)
                if features is None:
                    continue
                # Use default strategy context when invoking manager.predict
                pred_result = self.model_manager.predict(self.symbol, features.reshape(1, -1), strategy="default")  # type: ignore
                pred = int(pred_result.predictions[0])
                confidence = pred_result.confidence_scores[0] if pred_result.confidence_scores else float(pred_result.confidence)
                if pred != 0 and confidence >= self.confidence_threshold:
                    signal = TradingSignal(
                        symbol=self.symbol,
                        timestamp=data.index[i],
                        signal_type=(pred_result.predictions[0]),  # maintain structure, adapt if enum in project
                        confidence=confidence,
                        strength=float(abs(confidence)),
                        source='ML_PREDICTION',
                        metadata={
                            'model_version': pred_result.model_version,
                            'prediction_confidence': confidence,
                            'feature_window': self.feature_window,
                            'feature_importance': pred_result.feature_importance
                        }
                    )
                    signals.append(signal)
            except Exception as e:
                print(f"[ML_SIGNAL] Prediction failure @ index {i}: {e}")
        return signals

    # Simplified, mirrors training order
    def _calculate_features(self, data: pd.DataFrame, feature_flags: Optional[Dict[str, bool]] = None) -> Optional[np.ndarray]:
        # Determine expected feature count from metadata for backward compatibility
        target_len = len(self.metadata.feature_names) if (self.metadata and self.metadata.feature_names) else None
        return calculate_live_feature_vector(data, target_length=target_len, feature_flags=feature_flags)
