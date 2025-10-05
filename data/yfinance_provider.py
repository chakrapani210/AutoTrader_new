from __future__ import annotations

import datetime as dt
from typing import Dict, Iterable

import pandas as pd


from .base_provider import MarketDataProvider


class YFinanceProvider(MarketDataProvider):
    """Minimal Yahoo Finance data provider with interval support.

    Uses yfinance to fetch OHLCV; returns dict[symbol] -> DataFrame with columns including
    ['timestamp','Open','High','Low','Close','Volume'].
    """

    def __init__(self, interval: str = "1d"):
        self.interval = interval
        try:
            import yfinance as yf  # type: ignore
        except Exception as e:
            raise ImportError("yfinance is required. Install with: pip install yfinance") from e
        self.yf = yf

    def get_market_data(self, symbols: Iterable[str], start_date: dt.datetime, end_date: dt.datetime) -> Dict[str, pd.DataFrame]:
        data: Dict[str, pd.DataFrame] = {}
        for sym in symbols:
            try:
                # Explicit auto_adjust to avoid FutureWarning about default change
                df = self.yf.download(sym, start=start_date, end=end_date, interval=self.interval, progress=False, auto_adjust=True)
                if df is None or df.empty:
                    data[sym] = pd.DataFrame()
                    continue
                df = df.reset_index()
                # Normalize timestamp column name ('Datetime' for intraday, 'Date' for daily)
                ts_col = 'Datetime' if 'Datetime' in df.columns else ('Date' if 'Date' in df.columns else None)
                if ts_col is None:
                    data[sym] = pd.DataFrame()
                    continue
                # Normalize only timestamp; keep OHLCV column names as yfinance provides (uppercase)
                df = df.rename(columns={ts_col: 'timestamp'})
                # Only keep required columns; 'Adj Close' may not exist when auto_adjust=True
                keep = [c for c in ['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'] if c in df.columns]
                data[sym] = df[keep].copy()
            except Exception:
                data[sym] = pd.DataFrame()
        return data

    def set_interval(self, interval: str) -> None:
        self.interval = interval
