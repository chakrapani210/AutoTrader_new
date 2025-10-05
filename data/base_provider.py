from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterable
import datetime as dt
import pandas as pd


class MarketDataProvider(ABC):
    """Abstract base class for market data providers.

    Contract:
    - get_market_data returns a mapping from symbol to a pandas DataFrame.
    - Each DataFrame should contain at minimum a 'timestamp' column and one price column
      (e.g., 'Close' or 'close'). Optional columns include 'Open', 'High', 'Low', 'Volume'.
    - Providers may support different intervals; set_interval is optional.
    """

    @abstractmethod
    def get_market_data(
        self,
        symbols: Iterable[str],
        start_date: dt.datetime,
        end_date: dt.datetime,
    ) -> Dict[str, pd.DataFrame]:
        raise NotImplementedError

    def set_interval(self, interval: str) -> None:
        """Optionally adjust the provider's candle interval for subsequent requests."""
        # Default no-op; concrete providers can override
        try:
            setattr(self, "interval", interval)
        except Exception:
            pass

    @property
    def name(self) -> str:
        return self.__class__.__name__
