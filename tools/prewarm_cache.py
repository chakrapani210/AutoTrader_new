from __future__ import annotations

"""
CLI to pre-warm the local data cache for symbols and intervals.

Examples (PowerShell):
  python tools/prewarm_cache.py --symbols TSLA,UCO,SCO --intervals 1m,5m,1d --days 60 --source yfinance --auto-adjust --retention-days 30

Notes:
  - Uses provider-agnostic MarketDataCache via YFinanceProvider.
  - For intraday intervals, Yahoo may limit history length.
"""

import argparse
import datetime as dt
import os
import sys
from typing import List
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data import YFinanceProvider, PolygonProvider


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pre-warm local OHLCV cache")
    p.add_argument("--symbols", type=str, required=True, help="Comma-separated symbols, e.g., TSLA,SPY,QQQ")
    p.add_argument("--intervals", type=str, default="1d", help="Comma-separated intervals, e.g., 1m,5m,1d")
    p.add_argument("--days", type=int, default=60, help="How many days back to fetch")
    p.add_argument("--cache-dir", type=str, default="data_cache", help="Base cache directory")
    p.add_argument("--auto-adjust", action="store_true", help="Use adjusted prices (yfinance auto_adjust=True)")
    p.add_argument("--no-auto-adjust", dest="auto_adjust", action="store_false")
    p.add_argument("--retention-days", type=int, default=None, help="Retention in days for intraday data")
    # Session / RTH controls
    p.add_argument("--prepost", action="store_true", help="Include pre/post-market in yfinance download")
    p.add_argument("--no-prepost", dest="prepost", action="store_false")
    p.add_argument("--rth-only", action="store_true", help="Filter to Regular Trading Hours and use session window for intraday fetch")
    p.add_argument("--no-rth-only", dest="rth_only", action="store_false")
    p.add_argument("--session-tz", type=str, default="US/Eastern", help="Session timezone, e.g., US/Eastern")
    p.add_argument("--session-start", type=str, default="09:30", help="Session start HH:MM")
    p.add_argument("--session-end", type=str, default="16:00", help="Session end HH:MM")
    p.add_argument("--provider", type=str, default="yfinance", choices=["yfinance","polygon"], help="Data provider to use")
    p.add_argument("--api-key", type=str, default=None, help="Provider API key (e.g., Polygon)")
    p.add_argument("--verbose", action="store_true", help="Print full exceptions")
    p.set_defaults(auto_adjust=True, prepost=False, rth_only=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    symbols: List[str] = [s.strip() for s in args.symbols.split(",") if s.strip()]
    intervals: List[str] = [i.strip() for i in args.intervals.split(",") if i.strip()]

    end_date = dt.datetime.now()
    start_date = end_date - dt.timedelta(days=int(args.days))

    total = 0
    for interval in intervals:
        print(f"\n[PREWARM] interval={interval}, auto_adjust={args.auto_adjust}, retention_days={args.retention_days}")
        if args.provider == "yfinance":
            provider = YFinanceProvider(
                interval=interval,
                cache_enabled=True,
                cache_dir=args.cache_dir,
                auto_adjust=bool(args.auto_adjust),
                retention_days=args.retention_days,
                prepost=bool(args.prepost),
                rth_only=bool(args.rth_only),
                session_tz=str(args.session_tz),
                session_start=str(args.session_start),
                session_end=str(args.session_end),
                verbose=bool(args.verbose),
            )
        else:
            provider = PolygonProvider(
                api_key=args.api_key,
                interval=interval,
                cache_enabled=True,
                cache_dir=args.cache_dir,
                retention_days=args.retention_days,
                adjusted=bool(args.auto_adjust),
                rth_only=bool(args.rth_only),
                session_tz=str(args.session_tz),
                session_start=str(args.session_start),
                session_end=str(args.session_end),
            )
        try:
            out = provider.get_market_data(symbols=symbols, start_date=start_date, end_date=end_date)
            # After fetch, read from cache to capture first/last timestamps
            from data import MarketDataCache
            source = 'yfinance' if args.provider == 'yfinance' else 'polygon'
            cache = MarketDataCache(base_dir=args.cache_dir, source=source)
            for sym in symbols:
                df = out.get(sym)
                # Prefer reading back from cache to include dedup/retention effects
                cached_df = cache.read(sym, interval, adjusted=bool(args.auto_adjust))
                # If cache is empty but we have fresh data, upsert now to ensure CSV exists
                if (cached_df is None or cached_df.empty) and (df is not None and not df.empty):
                    try:
                        cache.upsert(symbol=sym, interval=interval, new_df=df, adjusted=bool(args.auto_adjust), retention_days=args.retention_days)
                        cached_df = cache.read(sym, interval, adjusted=bool(args.auto_adjust))
                    except Exception as e:
                        if args.verbose:
                            import traceback
                            print(f"[CACHE ERROR] write symbol={sym} interval={interval}: {e}\n{traceback.format_exc()}")
                        # Fallback: normalize columns and write directly
                        try:
                            df2 = df.copy()
                            if 'timestamp' not in df2.columns:
                                # Try to recover timestamp column
                                if getattr(df2.index, 'name', None) and str(df2.index.name).lower() in ('timestamp','date','datetime'):
                                    df2 = df2.reset_index()
                                for alt in ['Datetime','Date','datetime','date']:
                                    if alt in df2.columns:
                                        df2 = df2.rename(columns={alt: 'timestamp'})
                                        break
                            # Keep only expected columns
                            keep = ['timestamp','Open','High','Low','Close','Volume']
                            cols = [c for c in keep if c in df2.columns]
                            if 'timestamp' in cols:
                                cache.write(sym, interval, df2[cols], adjusted=bool(args.auto_adjust))
                                cached_df = cache.read(sym, interval, adjusted=bool(args.auto_adjust))
                        except Exception as e2:
                            if args.verbose:
                                import traceback
                                print(f"[CACHE ERROR] fallback-write symbol={sym} interval={interval}: {e2}\n{traceback.format_exc()}")
                if cached_df is not None and not cached_df.empty and 'timestamp' in cached_df.columns:
                    ts = pd.to_datetime(cached_df['timestamp'])
                    first_ts = str(ts.min())
                    last_ts = str(ts.max())
                    n = len(cached_df)
                else:
                    first_ts = None
                    last_ts = None
                    n = 0 if df is None else len(df)
                print(f"  - {sym}: {n} rows cached, first={first_ts}, last={last_ts}")
                total += n
        except Exception as e:
            if args.verbose:
                import traceback
                print(f"[ERROR] interval={interval}: {e}\n{traceback.format_exc()}")
            else:
                print(f"[ERROR] interval={interval}: {e}")

    print(f"\n[DONE] Prewarm complete. Total rows across intervals: {total}")


if __name__ == "__main__":
    main()
