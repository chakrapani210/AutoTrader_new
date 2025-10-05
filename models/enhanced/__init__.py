"""Enhanced model management package (modularized).
Exports primary classes for convenience.
"""
from .manager import EnhancedModelManager
from .training_service import ModelTrainingService
from .market_analysis import (
    market_features_from_index,
    build_market_regime,
    rolling_symbol_market_corr,
    attach_market_features,
    gate_by_market,
)
from .market_orchestration import attach_market_features_from_provider
__all__ = [
    'EnhancedModelManager',
    'ModelTrainingService',
    'market_features_from_index',
    'build_market_regime',
    'rolling_symbol_market_corr',
    'attach_market_features',
    'gate_by_market',
    'attach_market_features_from_provider',
]
