"""Orchestration helper to enrich decisions with market context using a data provider.

This module fetches SPY/QQQ/VIX/HYG/LQD and builds a liquidity proxy (ADV) for the
traded symbol, then delegates to `attach_market_features` with configurable defaults.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional
import datetime as dt
import pandas as pd

from .market_analysis import attach_market_features


def _as_prices_df(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    # Flatten potential MultiIndex or tuple-based columns
    if isinstance(df.columns, pd.MultiIndex) or any(isinstance(c, tuple) for c in df.columns):
        try:
            new_cols = []
            for c in df.columns:
                if isinstance(c, tuple):
                    # Prefer the first non-empty part
                    new_cols.append(next((str(p) for p in c if p not in (None, '', ' ')), str(c)))
                else:
                    new_cols.append(str(c))
            df = df.copy()
            df.columns = new_cols
        except Exception:
            df = df.copy()
            df.columns = [str(c) for c in df.columns]
    # Normalize column name case
    rename = {}
    if 'timestamp' not in df.columns:
        # Try alternative common time column names
        for cand in ['time', 'date', 'datetime']:
            if cand in df.columns:
                rename[cand] = 'timestamp'
                break
    if 'close' not in df.columns:
        # Try alternative price column names
        for cand in ['Close', 'Adj Close', 'adj_close', 'adjclose', 'close_price', 'price']:
            if cand in df.columns:
                rename[cand] = 'close'
                break
    out = df.rename(columns=rename)
    if 'timestamp' not in out.columns or 'close' not in out.columns:
        return None
    out = out.loc[:, ['timestamp', 'close']].copy()
    # Normalize timestamp dtype to datetime64[ns]
    out['timestamp'] = pd.to_datetime(out['timestamp'], errors='coerce')
    return out.dropna(subset=['timestamp']).sort_values('timestamp')


# Removed unused helper with incorrect type annotation


def _build_adv_df(symbol_df: Optional[pd.DataFrame], *, adv_rolling_window: int, adv_value: str) -> Optional[pd.DataFrame]:
    if symbol_df is None or symbol_df.empty:
        return None
    if adv_value == 'volume':
        if 'volume' in symbol_df.columns:
            return symbol_df.loc[:, ['timestamp', 'volume']].copy()
        if 'Volume' in symbol_df.columns:
            sdf = symbol_df.rename(columns={'Volume': 'volume'})
            return sdf.loc[:, ['timestamp', 'volume']].copy()
        return None
    # Compute ADV from volume
    if 'volume' not in symbol_df.columns and 'Volume' not in symbol_df.columns:
        return None
    if 'volume' in symbol_df.columns:
        a = symbol_df.loc[:, ['timestamp', 'volume']].copy().sort_values('timestamp')
    else:
        a = symbol_df.rename(columns={'Volume': 'volume'}).loc[:, ['timestamp', 'volume']].copy().sort_values('timestamp')
    a['adv'] = a['volume'].rolling(adv_rolling_window, min_periods=max(1, adv_rolling_window // 2)).mean()
    return a.loc[:, ['timestamp', 'adv']]


def attach_market_features_from_provider(
    decisions: pd.DataFrame,
    data_provider,
    *,
    symbol: str,
    start_date: dt.datetime,
    end_date: dt.datetime,
    tickers: Dict[str, str] | None = None,
    ret_windows: Iterable[int] = (5, 20, 60),
    vol_window: int = 20,
    fast_ma: int = 50,
    slow_ma: int = 200,
    drawdown_window: int = 60,
    corr_window: int = 60,
    vix_change_windows: Iterable[int] = (1, 5, 20),
    credit_ret_windows: Iterable[int] = (5, 20),
    adv_change_windows: Iterable[int] = (5, 20),
    adv_value: str = 'adv',  # 'adv' to compute rolling mean, or 'volume' to use raw
    adv_rolling_window: int = 20,
    add_corr_alias: bool = True,
) -> pd.DataFrame:
    """Fetch market context series and enrich decisions with market features.

    Parameters are fully configurable and mirror `attach_market_features`.

    tickers: optional mapping of canonical keys to your provider tickers.
      Defaults: {'SPY':'SPY','QQQ':'QQQ','VIX':'VIX','HYG':'HYG','LQD':'LQD'}
    """
    if tickers is None:
        tickers = {
            'SPY': 'SPY',
            'QQQ': 'QQQ',
            'VIX': '^VIX',
            'HYG': 'HYG',
            'LQD': 'LQD',
        }

    symbols = [s for s in [symbol, tickers.get('SPY'), tickers.get('QQQ'), tickers.get('VIX'), tickers.get('HYG'), tickers.get('LQD')] if s]
    # The provider is expected to support get_market_data(symbols=[...], start_date=..., end_date=...)
    market_data = data_provider.get_market_data(symbols=symbols, start_date=start_date, end_date=end_date)

    # Extract & normalize frames
    sym_df = market_data.get(symbol)
    spy_df = _as_prices_df(market_data.get(tickers.get('SPY'))) if tickers.get('SPY') in market_data else _as_prices_df(market_data.get('SPY'))
    qqq_df = _as_prices_df(market_data.get(tickers.get('QQQ'))) if tickers.get('QQQ') in market_data else _as_prices_df(market_data.get('QQQ'))
    vix_df = _as_prices_df(market_data.get(tickers.get('VIX'))) if tickers.get('VIX') in market_data else _as_prices_df(market_data.get('VIX'))
    hyg_df = _as_prices_df(market_data.get(tickers.get('HYG'))) if tickers.get('HYG') in market_data else _as_prices_df(market_data.get('HYG'))
    lqd_df = _as_prices_df(market_data.get(tickers.get('LQD'))) if tickers.get('LQD') in market_data else _as_prices_df(market_data.get('LQD'))

    # ADV dataframe: prefer computed ADV from symbol volume if available; else None or raw volume
    adv_df = None
    if sym_df is not None and 'volume' in sym_df.columns:
        adv_df = _build_adv_df(sym_df, adv_rolling_window=adv_rolling_window, adv_value=adv_value)

    # Only pass data that exists; attach_market_features gracefully skips None
    enriched = attach_market_features(
        decisions=decisions,
        spy_prices=spy_df if spy_df is not None else pd.DataFrame(columns=['timestamp','close']),
        qqq_prices=qqq_df if qqq_df is not None else pd.DataFrame(columns=['timestamp','close']),
        symbol_prices=_as_prices_df(sym_df) if sym_df is not None else None,
        sector_prices=None,
        vix_prices=vix_df,
        hyg_prices=hyg_df,
        lqd_prices=lqd_df,
        adv_df=adv_df,
        ret_windows=ret_windows,
        vol_window=vol_window,
        fast_ma=fast_ma,
        slow_ma=slow_ma,
        drawdown_window=drawdown_window,
        corr_window=corr_window,
        vix_change_windows=vix_change_windows,
        credit_ret_windows=credit_ret_windows,
        adv_change_windows=adv_change_windows,
        adv_value_col='adv' if adv_df is not None and 'adv' in adv_df.columns else 'volume',
        add_corr_alias=add_corr_alias,
    )
    return enriched
