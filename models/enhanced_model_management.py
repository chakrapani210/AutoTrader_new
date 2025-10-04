"""Backward-compatibility layer: re-export modular classes.

This file previously defined MLSignalGenerator and ModelTrainingService.
They now live in the `src.models.enhanced` package. Existing imports like:
    from src.models.enhanced_model_management import MLSignalGenerator
will continue to work during the transition.
"""

from src.models.enhanced.signal_generator import MLSignalGenerator  # noqa: F401
from src.models.enhanced.training_service import ModelTrainingService  # noqa: F401
