from __future__ import annotations

import datetime as dt
import os
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd

from .base_provider import MarketDataProvider
from .cache_adapter import MarketDataCache


class PolygonProvider(MarketDataProvider):
    """Polygon.io Market Data Provider using Aggregates API.

    Requires an API key via constructor or POLYGON_API_KEY env var.
    Returns DataFrame with columns: ['timestamp','Open','High','Low','Close','Volume'] in UTC-naive timestamps.
    """

    BASE_URL = os.environ.get("POLYGON_BASE_URL", "https://api.polygon.io")

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        interval: str = "1d",
        cache_enabled: bool = True,
        cache_dir: Optional[str] = None,
        retention_days: Optional[int] = None,
        adjusted: bool = True,
        rth_only: bool = True,
        session_tz: str = "US/Eastern",
        session_start: str = "09:30",
        session_end: str = "16:00",
        verbose: bool = False,
    ) -> None:
        self.api_key = api_key or os.environ.get("POLYGON_API_KEY")
        if not self.api_key:
            raise ValueError("Polygon API key missing. Provide via api_key parameter or POLYGON_API_KEY env var.")
        self.interval = interval
        self.cache_enabled = cache_enabled
        self.retention_days = retention_days
        self.adjusted = adjusted
        self.rth_only = rth_only
        self.session_tz = session_tz
        self.session_start = session_start
        self.session_end = session_end
        self.verbose = verbose
        base_cache_dir = cache_dir or os.path.join("data_cache")
        self.cache = MarketDataCache(base_dir=base_cache_dir, source="polygon")
        try:
            import requests  # type: ignore
        except Exception as e:
            raise ImportError("requests is required for PolygonProvider. Install with: pip install requests") from e
        self._requests = requests

    def set_interval(self, interval: str) -> None:
        self.interval = interval

    # Mapping like '5m' -> (5,'minute'), '1h' -> (1,'hour'), '1d' -> (1,'day')
    def _map_interval(self, interval: str) -> Tuple[int, str]:
        s = interval.strip().lower()
        if s.endswith("m"):
            return int(s[:-1] or 1), "minute"
        if s.endswith("h"):
            return int(s[:-1] or 1), "hour"
        if s.endswith("d"):
            return int(s[:-1] or 1), "day"
        if s.endswith("wk"):
            return int(s[:-2] or 1), "week"
        if s.endswith("mo"):
            return int(s[:-2] or 1), "month"
        return 1, "day"

    def _is_intraday(self) -> bool:
        s = str(self.interval).lower()
        return s.endswith("m") or s.endswith("h")

    def _filter_session_hours(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty or 'timestamp' not in df.columns:
            return df
        try:
            ts = pd.to_datetime(df['timestamp'])
            ts_aware = ts.dt.tz_localize('UTC')
            ts_local = ts_aware.dt.tz_convert(self.session_tz)
            start_t = dt.datetime.strptime(self.session_start, "%H:%M").time()
            end_t = dt.datetime.strptime(self.session_end, "%H:%M").time()
            local_times = ts_local.dt.time
            mask = (local_times >= start_t) & (local_times <= end_t)
            return df.loc[mask].copy()
        except Exception:
            return df

    def _fetch_aggregates(self, symbol: str, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
        mult, span = self._map_interval(self.interval)
        # Polygon expects ISO8601. Ensure UTC and format without timezone offset for consistency
        start_iso = start.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = end.strftime("%Y-%m-%dT%H:%M:%SZ")
        url = f"{self.BASE_URL}/v2/aggs/ticker/{symbol.upper()}/range/{mult}/{span}/{start_iso}/{end_iso}"
        params = {
            "adjusted": str(self.adjusted).lower(),
            "sort": "asc",
            "limit": 50000,
            "apiKey": self.api_key,
        }
        try:
            resp = self._requests.get(url, params=params, timeout=30)
            resp.raise_for_status()
            data = resp.json() or {}
            results = data.get("results") or []
            if not results:
                return pd.DataFrame()
            df = pd.DataFrame(results)
            # t(ms), o,h,l,c,v keys
            if df.empty:
                return df
            # Convert ms epoch to UTC-naive
            df['timestamp'] = pd.to_datetime(df['t'], unit='ms', utc=True).dt.tz_convert('UTC').dt.tz_localize(None)
            rename = {
                'o': 'Open',
                'h': 'High',
                'l': 'Low',
                'c': 'Close',
                'v': 'Volume',
            }
            keep = ['timestamp'] + list(rename.values())
            df = df.rename(columns=rename)
            df = df[keep]
            return df
        except Exception as e:
            if self.verbose:
                import traceback
                print(f"[POLY ERROR] fetch symbol={symbol} interval={self.interval} {start_iso}->{end_iso}: {e}\n{traceback.format_exc()}")
            return pd.DataFrame()

    def get_market_data(self, symbols: Iterable[str], start_date: dt.datetime, end_date: dt.datetime) -> Dict[str, pd.DataFrame]:
        out: Dict[str, pd.DataFrame] = {}
        # Normalize to UTC-naive
        start = pd.to_datetime(start_date).to_pydatetime()
        end = pd.to_datetime(end_date).to_pydatetime()
        # Chunk large windows to avoid API issues; 30d per call for intraday, 365d for daily+
        chunk_days = 30 if self._is_intraday() else 365
        for sym in symbols:
            frames = []
            cur = start
            while cur < end:
                nxt = min(cur + dt.timedelta(days=chunk_days), end)
                part = self._fetch_aggregates(sym, cur, nxt)
                if part is not None and not part.empty:
                    frames.append(part)
                # progress with small overlap to ensure continuity
                cur = nxt - dt.timedelta(seconds=1)
            if not frames:
                out[sym] = pd.DataFrame()
                continue
            df = pd.concat(frames, ignore_index=True)
            # Sort & de-duplicate
            if 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df = df.sort_values('timestamp')
                try:
                    dup = df['timestamp'].duplicated(keep='last')
                    df = df.loc[~dup]
                except Exception:
                    pass
            # Optional RTH filtering
            if self.rth_only:
                df = self._filter_session_hours(df)
            # Cache
            if self.cache_enabled and not df.empty:
                try:
                    df = self.cache.upsert(
                        symbol=sym,
                        interval=self.interval,
                        new_df=df,
                        adjusted=True,  # adjusted already applied based on parameter
                        retention_days=self.retention_days,
                    )
                except Exception:
                    pass
            # Clip to requested window and return standard columns
            if 'timestamp' in df.columns:
                mask = (df['timestamp'] >= pd.to_datetime(start)) & (df['timestamp'] <= pd.to_datetime(end))
                cols = ['timestamp'] + [c for c in ['Open','High','Low','Close','Volume'] if c in df.columns]
                df = df.loc[mask, cols].reset_index(drop=True)
            out[sym] = df
        return out
