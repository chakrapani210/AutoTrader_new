"""AR-ERLM hybrid model (wrapper module).

The concrete implementation lives in `algos/ar_erlm/model.py` with the class
`ARErlmForecaster`. This thin wrapper re-exports it so editors or scripts that
reference this file can still locate the implementation.

Example:
	from algos.ar_erlm import ARErlmForecaster
	model = ARErlmForecaster(target_column="target", arima_order=(1,0,0), use_rnn=True)

See also: algos/ar_erlm/README.md
"""

from algos.ar_erlm import ARErlmForecaster, ARErlmOutputs  # re-export

__all__ = ["ARErlmForecaster", "ARErlmOutputs"]

