"""AR-ERLM package exports.

This package provides a hybrid forecaster that follows the AR-ERLM idea:
ARIMA/AR for linear trends + RNN (optional) for residual dynamics + LightGBM
for non-linear relationships, combined via a simple stacker.
"""

from .model import ARErlmForecaster, ARErlmOutputs  # noqa: F401

__all__ = [
	"ARErlmForecaster",
	"ARErlmOutputs",
]
