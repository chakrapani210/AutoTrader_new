from __future__ import annotations

import datetime as dt
from typing import Dict, Iterable, Optional
import os

import pandas as pd
from zoneinfo import ZoneInfo


from .base_provider import MarketDataProvider
from .cache_adapter import MarketDataCache


class YFinanceProvider(MarketDataProvider):
    """Minimal Yahoo Finance data provider with interval support.

    Uses yfinance to fetch OHLCV; returns dict[symbol] -> DataFrame with columns including
    ['timestamp','Open','High','Low','Close','Volume'].
    """

    def __init__(self, interval: str = "1d", *, cache_enabled: bool = True, cache_dir: Optional[str] = None, auto_adjust: bool = True, retention_days: Optional[int] = None, prepost: bool = False, rth_only: bool = True, session_tz: str = "US/Eastern", session_start: str = "09:30", session_end: str = "16:00", verbose: bool = False, cache_only: bool = False):
        self.interval = interval
        self.cache_enabled = cache_enabled
        self.auto_adjust = auto_adjust
        self.retention_days = retention_days
        self.prepost = prepost
        self.rth_only = rth_only
        self.session_tz = session_tz
        self.session_start = session_start
        self.session_end = session_end
        self.verbose = verbose
        self.cache_only = cache_only
        # Default cache directory under project
        base_cache_dir = cache_dir or os.path.join("data_cache")
        # Provider-agnostic cache adapter; source namespace 'yfinance'
        self.cache = MarketDataCache(base_dir=base_cache_dir, source="yfinance")
        try:
            import yfinance as yf  # type: ignore
        except Exception as e:
            raise ImportError("yfinance is required. Install with: pip install yfinance") from e
        self.yf = yf

    def get_market_data(self, symbols: Iterable[str], start_date: dt.datetime, end_date: dt.datetime) -> Dict[str, pd.DataFrame]:
        data: Dict[str, pd.DataFrame] = {}
        for sym in symbols:
            combined = pd.DataFrame()
            cached = pd.DataFrame()
            # Load cache
            if self.cache_enabled:
                cached = self.cache.read(sym, self.interval, adjusted=self.auto_adjust)
            # Determine fetch range
            fetch_start = start_date
            if not cached.empty:
                try:
                    if 'timestamp' in cached.columns:
                        last_ts = pd.to_datetime(cached['timestamp']).max()
                        # Add a small delta to avoid duplicate last bar
                        fetch_start = max(start_date, (last_ts + pd.Timedelta(seconds=1)).to_pydatetime())
                    else:
                        # Unrecognized cache schema; ignore cache windowing
                        fetch_start = start_date
                except Exception:
                    fetch_start = start_date
            # Fetch missing (with chunking for intraday intervals)
            new_df = pd.DataFrame()
            try:
                if not self.cache_only and fetch_start < end_date:
                    if self._is_intraday():
                        if self.rth_only:
                            # Use period-based chunks for better coverage, then filter to session
                            new_df = self._download_intraday_period_chunks(sym, fetch_start, end_date, chunk_days=7)
                            if new_df is not None and not new_df.empty:
                                new_df = self._filter_session_hours(new_df)
                        else:
                            days = (end_date - fetch_start).days
                            if days > 5:
                                new_df = self._download_chunked(sym, fetch_start, end_date, chunk_days=5)
                            else:
                                new_df = self._download(sym, fetch_start, end_date)
                    else:
                        new_df = self._download(sym, fetch_start, end_date)
            except Exception as e:
                if self.verbose:
                    import traceback
                    print(f"[YF ERROR] symbol={sym} interval={self.interval} fetch_start={fetch_start} end_date={end_date}: {e}\n{traceback.format_exc()}")
                new_df = pd.DataFrame()
            # Combine cache + new
            if not cached.empty and not new_df.empty:
                combined = pd.concat([cached, new_df], ignore_index=True)
            elif not cached.empty:
                combined = cached.copy()
            else:
                combined = new_df.copy()
            if not combined.empty:
                # Normalize timestamp to datetime and standard columns
                # Ensure a 'timestamp' column exists (handle alternative names or index)
                if 'timestamp' not in combined.columns:
                    # If index name implies timestamp, reset
                    if getattr(combined.index, 'name', None) and str(combined.index.name).lower() in ('timestamp','date','datetime'):
                        combined = combined.reset_index()
                    # Try common alternatives
                    for alt in ['Datetime', 'Date', 'datetime', 'date']:
                        if alt in combined.columns:
                            combined = combined.rename(columns={alt: 'timestamp'})
                            break
                # As a last resort, skip if still missing
                if 'timestamp' not in combined.columns:
                    data[sym] = pd.DataFrame()
                    continue
                # Ensure tz-naive timestamps for consistent comparisons
                try:
                    if pd.api.types.is_datetime64tz_dtype(combined['timestamp']):
                        combined['timestamp'] = pd.to_datetime(combined['timestamp']).dt.tz_convert('UTC').dt.tz_localize(None)
                    else:
                        combined['timestamp'] = pd.to_datetime(combined['timestamp'])
                except Exception:
                    combined['timestamp'] = pd.to_datetime(combined['timestamp'])
                combined = combined.sort_values('timestamp')
                try:
                    # Use Series.duplicated to avoid subset KeyError on some pandas versions
                    dup_mask = combined['timestamp'].duplicated(keep='last')
                    combined = combined.loc[~dup_mask]
                except Exception:
                    # Fallback: keep as-is
                    pass
                # Return requested slice
                if 'timestamp' in combined.columns:
                    # Optionally filter to regular trading hours in the given session timezone
                    if self.rth_only:
                        combined = self._filter_session_hours(combined)
                    # Persist updated cache with optional retention (after filtering if RTH-only)
                    if self.cache_enabled:
                        try:
                            combined = self.cache.upsert(
                                symbol=sym,
                                interval=self.interval,
                                new_df=combined,
                                adjusted=self.auto_adjust,
                                retention_days=self.retention_days,
                            )
                        except Exception:
                            pass
                    # Align start/end to UTC-naive for comparisons
                    sd = pd.to_datetime(start_date)
                    ed = pd.to_datetime(end_date)
                    if getattr(sd, 'tzinfo', None) is not None and sd.tzinfo is not None:
                        sd = sd.tz_convert('UTC').tz_localize(None)
                    if getattr(ed, 'tzinfo', None) is not None and ed.tzinfo is not None:
                        ed = ed.tz_convert('UTC').tz_localize(None)
                    mask = (combined['timestamp'] >= sd) & (combined['timestamp'] <= ed)
                    cols = ['timestamp'] + [c for c in ['Open','High','Low','Close','Volume'] if c in combined.columns]
                    cols = [c for c in cols if c in combined.columns]
                    try:
                        out = combined.loc[mask, cols].copy() if cols else combined.loc[mask].copy()
                    except KeyError:
                        # Fallback to all available columns if specific cols are missing
                        out = combined.loc[mask].copy()
                    data[sym] = out.reset_index(drop=True)
                else:
                    # If timestamp missing, return whatever we have
                    data[sym] = combined.reset_index(drop=True)
            else:
                # Fallback to empty
                data[sym] = pd.DataFrame()
        return data

    def set_interval(self, interval: str) -> None:
        self.interval = interval

    # ----------------------- Internal helpers -----------------------
    def _is_intraday(self) -> bool:
        try:
            s = str(self.interval).strip().lower()
        except Exception:
            s = ""
        return s.endswith("m") or s.endswith("h")

    def _download_chunked(self, sym: str, start: dt.datetime, end: dt.datetime, *, chunk_days: int = 5) -> pd.DataFrame:
        if start >= end:
            return pd.DataFrame()
        frames = []
        cur = start
        delta = dt.timedelta(days=int(chunk_days))
        overlap = dt.timedelta(minutes=1)
        while cur < end:
            nxt = min(cur + delta, end)
            try:
                part = self._download(sym, cur, nxt)
                if part is not None and not part.empty:
                    frames.append(part)
            except Exception:
                # skip on failure
                pass
            # If we've reached the end, break; otherwise progress with a small overlap
            if nxt >= end:
                break
            # Ensure forward progress; avoid zero/negative step
            cur = max(nxt - overlap, cur + dt.timedelta(seconds=1))
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        if 'timestamp' in out.columns:
            out['timestamp'] = pd.to_datetime(out['timestamp'])
            out = out.sort_values('timestamp')
            try:
                dup = out['timestamp'].duplicated(keep='last')
                out = out.loc[~dup]
            except Exception:
                pass
        return out

    def _download_intraday_period_chunks(self, sym: str, start: dt.datetime, end: dt.datetime, *, chunk_days: int = 7) -> pd.DataFrame:
        if start >= end:
            return pd.DataFrame()
        # yfinance supports up to 60d for 5m interval; request a single period window and slice
        total_days = max(1, (end - start).days + 2)
        period_days = min(60, total_days)
        try:
            df = self.yf.download(sym, period=f"{int(period_days)}d", interval=self.interval, progress=False, auto_adjust=self.auto_adjust, prepost=self.prepost)
        except Exception as e:
            if self.verbose:
                import traceback
                print(f"[YF ERROR] period-download symbol={sym} interval={self.interval} period_days={period_days}: {e}\n{traceback.format_exc()}")
            df = pd.DataFrame()
        if df is None or df.empty:
            return pd.DataFrame()
        # Normalize
        try:
            idx_tz = getattr(df.index, 'tz', None)
        except Exception:
            idx_tz = None
        df = df.reset_index()
        ts_col = 'Datetime' if 'Datetime' in df.columns else ('Date' if 'Date' in df.columns else None)
        if ts_col is None:
            return pd.DataFrame()
        df = df.rename(columns={ts_col: 'timestamp'})
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        try:
            if idx_tz is not None:
                df['timestamp'] = df['timestamp'].dt.tz_localize(idx_tz).dt.tz_convert('UTC').dt.tz_localize(None)
            else:
                # If yfinance returned tz-naive intraday bars, they are typically in the exchange local tz (US/Eastern for US equities).
                # Localize to the configured session timezone, then convert to UTC and drop tz to keep UTC-naive internally.
                if self._is_intraday():
                    local_tz = self.session_tz or 'US/Eastern'
                    try:
                        df['timestamp'] = df['timestamp'].dt.tz_localize(local_tz).dt.tz_convert('UTC').dt.tz_localize(None)
                    except Exception:
                        # Fallback: treat as UTC-naive if localization fails
                        pass
                else:
                    # Daily data: keep as-is (dates without tz)
                    pass
        except Exception:
            pass
        keep = [c for c in ['timestamp','Open','High','Low','Close','Volume'] if c in df.columns]
        out = df[keep].copy() if keep else pd.DataFrame()
        if out.empty:
            return out
        # Ensure timestamps are UTC-naive for comparison
        if 'timestamp' in out.columns:
            out['timestamp'] = pd.to_datetime(out['timestamp'])
            try:
                if pd.api.types.is_datetime64tz_dtype(out['timestamp']):
                    out['timestamp'] = out['timestamp'].dt.tz_convert('UTC').dt.tz_localize(None)
            except Exception:
                pass
        # Clip to requested absolute window; align start/end to UTC-naive to match out['timestamp']
        s = pd.to_datetime(start)
        e = pd.to_datetime(end)
        # If tz-aware, convert to UTC and drop tz
        if getattr(s, 'tzinfo', None) is not None and s.tzinfo is not None:
            s = s.tz_convert('UTC').tz_localize(None)
        if getattr(e, 'tzinfo', None) is not None and e.tzinfo is not None:
            e = e.tz_convert('UTC').tz_localize(None)
        mask = (out['timestamp'] >= s) & (out['timestamp'] <= e)
        out = out.loc[mask]
        if 'timestamp' in out.columns:
            out['timestamp'] = pd.to_datetime(out['timestamp'])
            out = out.sort_values('timestamp')
            try:
                dup = out['timestamp'].duplicated(keep='last')
                out = out.loc[~dup]
            except Exception:
                pass
        return out

    def _session_interval_utc(self, d: dt.date) -> tuple[dt.datetime, dt.datetime]:
        # Build session start/end in session timezone, convert to UTC and return tz-naive UTC
        st = dt.datetime.strptime(self.session_start, "%H:%M").time()
        et = dt.datetime.strptime(self.session_end, "%H:%M").time()
        local_tz = ZoneInfo(self.session_tz)
        start_local = dt.datetime.combine(d, st, tzinfo=local_tz)
        end_local = dt.datetime.combine(d, et, tzinfo=local_tz)
        start_utc = start_local.astimezone(ZoneInfo("UTC"))
        end_utc = end_local.astimezone(ZoneInfo("UTC"))
        # Return tz-naive UTC for uniform internal handling
        start_utc = dt.datetime(start_utc.year, start_utc.month, start_utc.day, start_utc.hour, start_utc.minute, start_utc.second)
        end_utc = dt.datetime(end_utc.year, end_utc.month, end_utc.day, end_utc.hour, end_utc.minute, end_utc.second)
        return start_utc, end_utc

    def _download_intraday_session_aligned(self, sym: str, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
        if start >= end:
            return pd.DataFrame()
        frames = []
        # Iterate each calendar day between start and end
        day = start.date()
        last_day = end.date()
        while day <= last_day:
            # Skip weekends quickly
            if day.weekday() < 5:
                sess_start, sess_end = self._session_interval_utc(day)
                seg_start = sess_start
                seg_end = sess_end
                if day == start.date():
                    seg_start = max(seg_start, start)
                if day == end.date():
                    seg_end = min(seg_end, end)
                if seg_start < seg_end:
                    try:
                        part = self._download(sym, seg_start, seg_end)
                        if part is not None and not part.empty:
                            frames.append(part)
                    except Exception:
                        pass
            day = day + dt.timedelta(days=1)
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        if 'timestamp' in out.columns:
            out['timestamp'] = pd.to_datetime(out['timestamp'])
            out = out.sort_values('timestamp')
            try:
                dup = out['timestamp'].duplicated(keep='last')
                out = out.loc[~dup]
            except Exception:
                pass
        return out

    def _download(self, sym: str, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
        # Explicit auto_adjust to avoid FutureWarning about default change
        try:
            df = self.yf.download(sym, start=start, end=end, interval=self.interval, progress=False, auto_adjust=self.auto_adjust, prepost=self.prepost)
        except Exception as e:
            if self.verbose:
                import traceback
                print(f"[YF ERROR] range-download symbol={sym} interval={self.interval} start={start} end={end}: {e}\n{traceback.format_exc()}")
            return pd.DataFrame()
        if df is None or df.empty:
            return pd.DataFrame()
        # Capture original index timezone if available before resetting index
        try:
            idx_tz = getattr(df.index, 'tz', None)
        except Exception:
            idx_tz = None
        df = df.reset_index()
        # Normalize timestamp column name ('Datetime' for intraday, 'Date' for daily)
        ts_col = 'Datetime' if 'Datetime' in df.columns else ('Date' if 'Date' in df.columns else None)
        if ts_col is None:
            return pd.DataFrame()
        # Normalize only timestamp; keep OHLCV column names as yfinance provides (uppercase)
        df = df.rename(columns={ts_col: 'timestamp'})
        # Ensure timezone-naive UTC timestamps for consistent comparisons
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        try:
            if idx_tz is not None:
                # Localize to original tz then convert to UTC
                df['timestamp'] = df['timestamp'].dt.tz_localize(idx_tz).dt.tz_convert('UTC').dt.tz_localize(None)
            else:
                # Assume UTC when tz info is missing; keep as UTC-naive for intraday as well
                pass
        except Exception:
            # As a last resort, keep as parsed naive
            pass
        # Only keep required columns; 'Adj Close' may not exist when auto_adjust=True
        keep = [c for c in ['timestamp', 'Open', 'High', 'Low', 'Close', 'Volume'] if c in df.columns]
        return df[keep].copy()

    def _filter_session_hours(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty or 'timestamp' not in df.columns:
            return df
        try:
            # We treat 'timestamp' as UTC-naive; localize to UTC then convert to session tz
            ts = pd.to_datetime(df['timestamp'])
            ts_aware = ts.dt.tz_localize('UTC')
            ts_local = ts_aware.dt.tz_convert(self.session_tz)
            start_t = dt.datetime.strptime(self.session_start, "%H:%M").time()
            end_t = dt.datetime.strptime(self.session_end, "%H:%M").time()
            local_times = ts_local.dt.time
            mask = (local_times >= start_t) & (local_times <= end_t)
            out = df.loc[mask].copy()
            # Keep 'timestamp' as UTC-naive
            return out
        except Exception:
            return df
