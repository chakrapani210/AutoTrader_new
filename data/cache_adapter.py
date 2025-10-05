from __future__ import annotations

import os
from typing import Optional

import pandas as pd


class MarketDataCache:
    """Provider-agnostic OHLCV CSV cache.

    Directory layout:
      <base_dir>/<source>/<interval>/<adj|raw>/<SYMBOL>.csv

    Data shape expectations:
      - Column 'timestamp' in datetime-like format
      - Any subset of ['Open','High','Low','Close','Volume']
    """

    def __init__(self, base_dir: Optional[str] = None, *, source: str = "ohlcv") -> None:
        self.base_dir = base_dir or os.path.join("data_cache")
        self.source = source

    # ---------------- Path helpers ----------------
    def _interval_dir(self, interval: str, adjusted: bool) -> str:
        adj_dir = "adj" if adjusted else "raw"
        return os.path.join(self.base_dir, self.source, interval, adj_dir)

    def _cache_path(self, symbol: str, interval: str, adjusted: bool) -> str:
        d = self._interval_dir(interval, adjusted)
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, f"{symbol.upper()}.csv")

    # ---------------- Basic R/W ----------------
    def read(self, symbol: str, interval: str, *, adjusted: bool) -> pd.DataFrame:
        path = self._cache_path(symbol, interval, adjusted)
        if not os.path.exists(path):
            return pd.DataFrame()
        try:
            df = pd.read_csv(path)
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            return df
        except Exception:
            return pd.DataFrame()

    def write(self, symbol: str, interval: str, df: pd.DataFrame, *, adjusted: bool) -> None:
        if df is None or df.empty:
            return
        # Flatten MultiIndex columns if present (e.g., yfinance OHLCV with ticker level)
        if isinstance(df.columns, pd.MultiIndex):
            try:
                df = df.copy()
                df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
            except Exception:
                pass
        # Ensure a 'timestamp' column exists by renaming common alternatives or using index
        if 'timestamp' not in df.columns:
            try:
                if getattr(df.index, 'name', None) and str(df.index.name).lower() in ('timestamp','date','datetime'):
                    df = df.reset_index()
                for alt in ['Datetime','Date','datetime','date']:
                    if alt in df.columns:
                        df = df.rename(columns={alt: 'timestamp'})
                        break
            except Exception:
                pass
        path = self._cache_path(symbol, interval, adjusted)
        # Ensure directory exists
        os.makedirs(os.path.dirname(path), exist_ok=True)
        keep = [c for c in ["timestamp", "Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        if not keep:
            return
        to_save = df[keep].copy()
        # Normalize timestamp to string for CSV (ISO)
        try:
            to_save["timestamp"] = pd.to_datetime(to_save["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            pass
        try:
            to_save.to_csv(path, index=False)
        except Exception:
            # best-effort cache write
            pass

    # ---------------- Utilities ----------------
    @staticmethod
    def _is_intraday(interval: str) -> bool:
        s = interval.strip().lower()
        return s.endswith("m") or s.endswith("h")

    # ---------------- Upsert + Retention ----------------
    def upsert(self,
               symbol: str,
               interval: str,
               new_df: pd.DataFrame,
               *,
               adjusted: bool,
               retention_days: Optional[int] = None) -> pd.DataFrame:
        """Merge new data into cache, enforce deduplication and optional retention.

        Returns the merged DataFrame written to disk.
        """
        if new_df is None or new_df.empty:
            # Nothing to add; return existing cache
            existing = self.read(symbol, interval, adjusted=adjusted)
            return existing

        # Flatten and normalize new_df
        if isinstance(new_df.columns, pd.MultiIndex):
            try:
                new_df = new_df.copy()
                new_df.columns = [c[0] if isinstance(c, tuple) else c for c in new_df.columns]
            except Exception:
                pass
        if "timestamp" not in new_df.columns:
            try:
                if getattr(new_df.index, 'name', None) and str(new_df.index.name).lower() in ('timestamp','date','datetime'):
                    new_df = new_df.reset_index()
                for alt in ['Datetime','Date','datetime','date']:
                    if alt in new_df.columns:
                        new_df = new_df.rename(columns={alt: 'timestamp'})
                        break
            except Exception:
                pass
        if "timestamp" in new_df.columns:
            new_df = new_df.copy()
            new_df["timestamp"] = pd.to_datetime(new_df["timestamp"])

        existing = self.read(symbol, interval, adjusted=adjusted)
        # Flatten existing as well
        if isinstance(existing.columns, pd.MultiIndex):
            try:
                existing = existing.copy()
                existing.columns = [c[0] if isinstance(c, tuple) else c for c in existing.columns]
            except Exception:
                pass
        if existing is not None and not existing.empty:
            merged = pd.concat([existing, new_df], ignore_index=True)
        else:
            merged = new_df.copy()

        if "timestamp" in merged.columns:
            try:
                merged = merged.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="last")
            except KeyError:
                # If subset label missing due to column structure, skip dedup
                pass

        # Apply retention only for intraday intervals
        if retention_days is not None and retention_days > 0 and self._is_intraday(interval):
            try:
                max_ts = pd.to_datetime(merged["timestamp"]).max()
                cutoff = max_ts - pd.Timedelta(days=int(retention_days))
                merged = merged[merged["timestamp"] >= cutoff]
            except Exception:
                # If anything goes wrong, skip retention pruning
                pass

        self.write(symbol, interval, merged, adjusted=adjusted)
        return merged
