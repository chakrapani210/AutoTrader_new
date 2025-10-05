"""Centralized feature engineering utilities for both training and live inference.

This module consolidates the duplicated indicator / feature calculations that were
previously embedded separately inside `training_service.py` and
`signal_generator.py`.

Two primary entry points:
  * prepare_training_dataset(df, holding_period, take_profit, stop_loss) -> (X, y, feature_names)
      - Generates supervised learning samples using the triple barrier method.
  * calculate_live_feature_vector(window_df) -> np.ndarray | None
      - Produces a single feature vector for the most recent row of a rolling
        window suitable for real‑time signal generation.

The feature ordering of both functions is intentionally aligned so that a live
vector produced from approximately the same lookback context corresponds
positionally to the columns used during training.
"""
from __future__ import annotations
from typing import List, Tuple, Optional, Union, Dict
import numpy as np
import pandas as pd

from config_manager import (
    get_sma_periods,
    get_ema_periods,
    get_macd_periods,
    get_volume_config,
    get_bollinger_config,
    get_macd_hist_normalization_window,
    get_feature_flags,
)

# ---------------------------------------------------------------------------
# Helper internal utilities
# ---------------------------------------------------------------------------

def _resolve_price_series(data: Union[pd.Series, pd.DataFrame]) -> pd.Series:
    if isinstance(data, pd.DataFrame):
        # Prefer standard yfinance column
        for cand in ['Close', 'close', 'Adj Close', 'adj_close', 'Price', 'price']:
            if cand in data.columns:
                s = data[cand]
                if isinstance(s, pd.DataFrame):
                    # squeeze to Series if single column, else take first column
                    if s.shape[1] >= 1:
                        s = s.iloc[:, 0]
                return pd.to_numeric(s, errors='coerce')
        # Avoid timestamp column; pick the first numeric column
        for col in data.columns:
            if col.lower() in ('timestamp', 'date', 'datetime'):
                continue
            s = data[col]
            if isinstance(s, pd.DataFrame):
                if s.shape[1] >= 1:
                    s = s.iloc[:, 0]
            s = pd.to_numeric(s, errors='coerce')
            if s.notna().sum() >= 3:
                return s
        # Fallback to first column coerced
        return pd.to_numeric(data.iloc[:, 0], errors='coerce')
    return pd.to_numeric(data, errors='coerce')


def _get_core_periods():
    # SMA periods
    sma_cfg = get_sma_periods()
    if not isinstance(sma_cfg, list) or len(sma_cfg) == 0:
        sma_cfg = [5, 10]
    if len(sma_cfg) == 1:
        sma_cfg.append(sma_cfg[0] * 2)
    short_sma, long_sma = int(sma_cfg[0]), int(sma_cfg[1])
    # EMA periods
    ema_cfg = get_ema_periods()
    if not isinstance(ema_cfg, list) or len(ema_cfg) == 0:
        ema_cfg = [12, 26]
    if len(ema_cfg) == 1:
        ema_cfg.append(ema_cfg[0] * 2)
    ema_short, ema_long = int(ema_cfg[0]), int(ema_cfg[1])
    # MACD
    macd_cfg = get_macd_periods()
    macd_fast = int(macd_cfg.get('fast', 12))
    macd_slow = int(macd_cfg.get('slow', 26))
    macd_signal = int(macd_cfg.get('signal', 9))
    # Bollinger
    boll_cfg = get_bollinger_config()
    boll_period = int(boll_cfg.get('period', 20))
    boll_std_mult = float(boll_cfg.get('std_dev', 2))
    # Volume
    vol_cfg = get_volume_config()
    vol_sma_period = int(vol_cfg.get('volume_sma_period', 20))
    volume_spike_threshold = float(vol_cfg.get('volume_spike_threshold', 2.0))
    # MACD hist normalization window
    macd_norm_window = max(20, get_macd_hist_normalization_window())
    return {
        'sma_short': short_sma,
        'sma_long': long_sma,
        'ema_short': ema_short,
        'ema_long': ema_long,
        'macd_fast': macd_fast,
        'macd_slow': macd_slow,
        'macd_signal': macd_signal,
        'boll_period': boll_period,
        'boll_std': boll_std_mult,
        'vol_period': vol_sma_period,
        'vol_spike_thr': volume_spike_threshold,
        'macd_norm_window': macd_norm_window,
    }

# Ordered feature names (training will embed period numbers for clarity)
# Live vector mirrors positional order; training adds dynamic period values into names.
BASE_FEATURE_NAMES = [
    # Core existing features (order preserved for backward compatibility with saved models)
    'price_change_1d',
    'price_change_5d',
    'sma_short_diff',
    'sma_long_diff',
    'ema_short_diff',
    'ema_long_diff',
    'macd_line',
    'macd_signal',
    'macd_hist',
    'macd_hist_z',
    'volatility_10',
    'rsi_14',
    'price_position_lookback',
    'boll_pct_b',
    'boll_bandwidth',
    'golden_cross',
    'death_cross',
    'volume_sma_ratio',
    'obv_norm',
    'volume_spike',
    # New extended features (appended so older models can still function by truncation)
    'atr_14_norm',
    'vwap_diff',
    'return_skew_20',
    'return_kurtosis_20'
]

# ---------------------------------------------------------------------------
# Public: Live / real-time single vector calculation
# ---------------------------------------------------------------------------

def calculate_live_feature_vector(
    data: Union[pd.Series, pd.DataFrame],
    target_length: Optional[int] = None,
    flags: Optional[Dict[str, bool]] = None
) -> Optional[np.ndarray]:
    """Return a single feature vector for the latest point in the provided window.

    Expects at least a handful of rows (>=5) for stability of indicators.
    Returns None if insufficient data.
    """
    try:
        if len(data) < 5:
            return None
        cfg = _get_core_periods()
        price_series = _resolve_price_series(data)
        price_series = price_series.astype(float)
        # Align with data index and drop NaNs that may arise from coercion
        valid = price_series.notna()
        if isinstance(data, pd.DataFrame):
            data = data.loc[valid]
        price_series = price_series.loc[valid]
        current_price = price_series.iloc[-1]
        flags = get_feature_flags() if flags is None else flags
        # Price changes
        if flags.get('price_change'):
            price_change_1d = (price_series.iloc[-1] - price_series.iloc[-2]) / price_series.iloc[-2]
            price_change_5d = (price_series.iloc[-1] - price_series.iloc[-6]) / price_series.iloc[-6] if len(price_series) >= 6 else 0.0
        else:
            price_change_1d = 0.0; price_change_5d = 0.0
        # SMA
        if flags.get('sma'):
            sma_short = price_series.rolling(cfg['sma_short']).mean().iloc[-1] if len(price_series) >= cfg['sma_short'] else current_price
            sma_long = price_series.rolling(cfg['sma_long']).mean().iloc[-1] if len(price_series) >= cfg['sma_long'] else current_price
        else:
            sma_short = sma_long = current_price
        # EMA
        if flags.get('ema'):
            ema_short_val = price_series.ewm(span=cfg['ema_short'], adjust=False).mean().iloc[-1]
            ema_long_val = price_series.ewm(span=cfg['ema_long'], adjust=False).mean().iloc[-1]
        else:
            ema_short_val = ema_long_val = current_price
        # MACD components
        if flags.get('macd'):
            macd_fast_series = price_series.ewm(span=cfg['macd_fast'], adjust=False).mean()
            macd_slow_series = price_series.ewm(span=cfg['macd_slow'], adjust=False).mean()
            macd_line = macd_fast_series - macd_slow_series
            macd_signal_line = macd_line.ewm(span=cfg['macd_signal'], adjust=False).mean()
            macd_hist = macd_line - macd_signal_line
            if len(macd_hist) >= 5:
                subset = macd_hist.iloc[-cfg['macd_norm_window']:] if len(macd_hist) >= cfg['macd_norm_window'] else macd_hist
                hist_std = subset.std(); hist_mean = subset.mean()
                macd_hist_z = (macd_hist.iloc[-1] - hist_mean) / hist_std if hist_std else 0.0
            else:
                macd_hist_z = 0.0
        else:
            macd_line = macd_signal_line = macd_hist = pd.Series([0.0]*len(price_series), index=price_series.index)
            macd_hist_z = 0.0
        # Bollinger
        if flags.get('bollinger'):
            boll_window = price_series.iloc[-cfg['boll_period']:] if len(price_series) >= cfg['boll_period'] else price_series
            mid = boll_window.mean(); stdv = boll_window.std()
            if not stdv or stdv == 0 or np.isnan(stdv):
                upper = lower = mid
            else:
                upper = mid + cfg['boll_std'] * stdv
                lower = mid - cfg['boll_std'] * stdv
            boll_pct_b = (current_price - lower) / (upper - lower) if (upper - lower) != 0 else 0.5
            boll_bandwidth = (upper - lower) / mid if mid else 0.0
        else:
            boll_pct_b = 0.0; boll_bandwidth = 0.0
        # Cross signals
        if flags.get('crosses') and len(price_series) >= cfg['sma_long'] + 1:
            prev_short = price_series.iloc[-(cfg['sma_short'] + 1):-1].mean()
            prev_long = price_series.iloc[-(cfg['sma_long'] + 1):-1].mean()
            golden_cross = 1.0 if (prev_short <= prev_long and sma_short > sma_long) else 0.0
            death_cross = 1.0 if (prev_short >= prev_long and sma_short < sma_long) else 0.0
        else:
            golden_cross = death_cross = 0.0
        # Volatility
        volatility_10 = price_series.rolling(10).std().iloc[-1] if (flags.get('volatility') and len(price_series) >= 10) else 0.0
        # Volume features
        volume_sma_ratio = obv_norm = 0.5; volume_spike = 0.0
        if isinstance(data, pd.DataFrame) and 'Volume' in data.columns and (flags.get('volume_ratio') or flags.get('obv') or flags.get('volume_spike')):
            volume_series = data['Volume'].astype(float)
            vol_current = volume_series.iloc[-1]
            vol_sma = volume_series.rolling(cfg['vol_period']).mean().iloc[-1] if len(volume_series) >= cfg['vol_period'] else vol_current
            if flags.get('volume_ratio'):
                volume_sma_ratio = vol_current / vol_sma if vol_sma else 1.0
            if flags.get('volume_spike'):
                volume_spike = 1.0 if volume_sma_ratio >= cfg['vol_spike_thr'] else 0.0
            direction = np.sign(price_series.diff().fillna(0))
            obv_series = (direction * volume_series).cumsum()
            tail = obv_series.iloc[-min(len(obv_series), 50):]
            if flags.get('obv'):
                obv_norm = (tail.iloc[-1] - tail.min()) / (tail.max() - tail.min()) if (tail.max() - tail.min()) != 0 else 0.5
        # RSI
        returns = price_series.pct_change().dropna()
        if flags.get('rsi') and len(returns) >= 14:
            gains = returns.where(returns > 0, 0)
            losses = -returns.where(returns < 0, 0)
            avg_gain = gains.rolling(14).mean().iloc[-1]; avg_loss = losses.rolling(14).mean().iloc[-1]
            rs = avg_gain / avg_loss if avg_loss != 0 else 100
            rsi = 100 - (100 / (1 + rs))
        else:
            rsi = 50
        rsi_norm = rsi / 100.0
        # Extended features (feature flags) ---------------------------------
        flags = get_feature_flags()
        atr_norm = vwap_diff = return_skew = return_kurt = 0.0
        if any([flags.get('atr'), flags.get('vwap'), flags.get('return_skew'), flags.get('return_kurtosis')]):
            try:
                if isinstance(data, pd.DataFrame) and all(col in data.columns for col in ['High', 'Low', 'Close']):
                    high = data['High'].astype(float)
                    low = data['Low'].astype(float)
                    close = data['Close'].astype(float)
                    if flags.get('atr'):
                        prev_close = close.shift(1)
                        tr1 = (high - low)
                        tr2 = (high - prev_close).abs()
                        tr3 = (low - prev_close).abs()
                        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
                        atr_series = true_range.rolling(14).mean()
                        atr = atr_series.iloc[-1]
                        atr_norm = (atr / current_price) if current_price else 0.0
                    if flags.get('vwap') and 'Volume' in data.columns:
                        volume = data['Volume'].astype(float)
                        typical_price = (high + low + close) / 3.0
                        cum_vp = (typical_price * volume).cumsum()
                        cum_vol = volume.cumsum()
                        vwap_series = cum_vp / cum_vol.replace(0, np.nan)
                        vwap_val = vwap_series.iloc[-1]
                        if not np.isnan(vwap_val) and current_price:
                            vwap_diff = (current_price - vwap_val) / current_price
                if flags.get('return_skew') or flags.get('return_kurtosis'):
                    returns_ext = price_series.pct_change().dropna()
                    if len(returns_ext) >= 20:
                        recent = returns_ext.iloc[-20:]
                        if flags.get('return_skew'):
                            val = recent.skew(); return_skew = float(val) if not np.isnan(val) else 0.0
                        if flags.get('return_kurtosis'):
                            val = recent.kurt(); return_kurt = float(val) if not np.isnan(val) else 0.0
            except Exception:
                pass

        # Assemble
        feature_vector = [
            price_change_1d,
            price_change_5d,
            (sma_short - current_price) / current_price,
            (sma_long - current_price) / current_price,
            (ema_short_val - current_price) / current_price,
            (ema_long_val - current_price) / current_price,
            macd_line.iloc[-1],
            macd_signal_line.iloc[-1],
            macd_hist.iloc[-1],
            macd_hist_z,
            volatility_10,
            rsi_norm,
            (current_price - price_series.min()) / (price_series.max() - price_series.min()) if price_series.max() != price_series.min() else 0.5,
            boll_pct_b,
            boll_bandwidth,
            golden_cross,
            death_cross,
            volume_sma_ratio,
            obv_norm,
            volume_spike,
            atr_norm,
            vwap_diff,
            return_skew,
            return_kurt
        ]
        vec = np.array(feature_vector, dtype=np.float32)
        if target_length is not None and target_length < len(vec):
            return vec[:target_length]
        return vec
    except Exception as e:
        print(f"[FEATURE_LIVE] Failed to compute live features: {e}")
        return None

# ---------------------------------------------------------------------------
# Public: Training dataset construction (triple barrier labeling)
# ---------------------------------------------------------------------------

def prepare_training_dataset(
    data: pd.DataFrame,
    holding_period: int = 5,
    take_profit: float = 0.02,
    stop_loss: float = 0.02,
    flags: Optional[Dict[str, bool]] = None
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Generate (features, labels, feature_names) using triple barrier labels.

    Mirrors prior implementation from the original monolith.
    """
    try:
        if not isinstance(data, pd.DataFrame):
            raise ValueError("prepare_training_dataset expects a DataFrame with OHLCV columns from the provider")
        price_series = _resolve_price_series(data)
        price_series = pd.to_numeric(price_series, errors='coerce')
        valid = price_series.notna()
        price_series = price_series.loc[valid]
        if isinstance(data, pd.DataFrame):
            data = data.loc[valid]
        cfg = _get_core_periods()
        flags = get_feature_flags() if flags is None else flags
        feature_names = [
            'price_change_1d',
            'price_change_5d',
            f"sma_{cfg['sma_short']}_diff",
            f"sma_{cfg['sma_long']}_diff",
            f"ema_{cfg['ema_short']}_diff",
            f"ema_{cfg['ema_long']}_diff",
            'macd_line', 'macd_signal', 'macd_hist', 'macd_hist_z',
            'volatility_10', 'rsi_14', 'price_position_20', 'boll_pct_b', 'boll_bandwidth',
            'golden_cross', 'death_cross', f"volume_sma_ratio_{cfg['vol_period']}", 'obv_norm', 'volume_spike',
            'atr_14_norm', 'vwap_diff', 'return_skew_20', 'return_kurtosis_20'
        ]
        lookback = max(20, cfg['sma_short'], cfg['sma_long'], cfg['boll_period'])
        if len(price_series) < lookback + holding_period + 5:
            raise ValueError(f"Insufficient lookback: have {len(price_series)}, need {lookback + holding_period + 5}")
        returns = price_series.pct_change().fillna(0)
        # Precompute extended feature series (honor feature flags) ----------
        high = data['High'].astype(float) if 'High' in data.columns else None
        low = data['Low'].astype(float) if 'Low' in data.columns else None
        close = price_series
        volume = data['Volume'].astype(float) if 'Volume' in data.columns else None
        # ATR
        if high is not None and low is not None and flags.get('atr'):
            prev_close = close.shift(1)
            tr1 = (high - low)
            tr2 = (high - prev_close).abs()
            tr3 = (low - prev_close).abs()
            true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
            atr_series = true_range.rolling(14).mean()
            atr_norm_series = atr_series / close.replace(0, np.nan)
        else:
            atr_norm_series = pd.Series([0.0] * len(price_series), index=price_series.index)
        # VWAP
        if high is not None and low is not None and volume is not None and flags.get('vwap'):
            typical_price = (high + low + close) / 3.0
            cum_vp = (typical_price * volume).cumsum()
            cum_vol = volume.cumsum().replace(0, np.nan)
            vwap_series = cum_vp / cum_vol
            vwap_diff_series = (close - vwap_series) / close.replace(0, np.nan)
        else:
            vwap_diff_series = pd.Series([0.0] * len(price_series), index=price_series.index)
        # Skew / Kurtosis
        skew_series = returns.rolling(20).skew() if flags.get('return_skew') else pd.Series([0.0] * len(price_series), index=price_series.index)
        kurt_series = returns.rolling(20).kurt() if flags.get('return_kurtosis') else pd.Series([0.0] * len(price_series), index=price_series.index)
        # EMA
        if flags.get('ema'):
            ema_short_series = price_series.ewm(span=cfg['ema_short'], adjust=False).mean()
            ema_long_series = price_series.ewm(span=cfg['ema_long'], adjust=False).mean()
        else:
            ema_short_series = ema_long_series = pd.Series([price_series.iloc[0]] * len(price_series), index=price_series.index)
        # MACD
        if flags.get('macd'):
            macd_fast_series = price_series.ewm(span=cfg['macd_fast'], adjust=False).mean()
            macd_slow_series = price_series.ewm(span=cfg['macd_slow'], adjust=False).mean()
            macd_line_series = macd_fast_series - macd_slow_series
            macd_signal_series = macd_line_series.ewm(span=cfg['macd_signal'], adjust=False).mean()
            macd_hist_series = macd_line_series - macd_signal_series
            macd_hist_mean = macd_hist_series.rolling(cfg['macd_norm_window']).mean()
            macd_hist_std = macd_hist_series.rolling(cfg['macd_norm_window']).std()
            macd_hist_z_series = (macd_hist_series - macd_hist_mean) / macd_hist_std.replace(0, np.nan)
        else:
            macd_line_series = macd_signal_series = macd_hist_series = pd.Series([0.0] * len(price_series), index=price_series.index)
            macd_hist_z_series = pd.Series([0.0] * len(price_series), index=price_series.index)
        if 'Volume' in data.columns:
            volume_series = data['Volume'].astype(float)
            volume_sma_series = volume_series.rolling(cfg['vol_period']).mean()
            direction = np.sign(price_series.diff().fillna(0))
            obv_series = (direction * volume_series).cumsum()
            obv_window = obv_series.rolling(lookback).apply(
                lambda arr: (arr[-1] - arr.min()) / (arr.max() - arr.min()) if (arr.max() - arr.min()) != 0 else 0.5,
                raw=True
            )
        else:
            volume_series = volume_sma_series = obv_series = obv_window = None
        features_list: List[List[float]] = []
        labels_list: List[int] = []
        max_index = len(price_series) - 1
        for i in range(lookback, max_index - holding_period):
            entry_price = price_series.iloc[i]
            if entry_price <= 0:
                continue
            horizon_end_idx = min(i + holding_period, max_index)
            upper_barrier = entry_price * (1 + take_profit)
            lower_barrier = entry_price * (1 - stop_loss)
            label = 0
            barrier_hit = False
            for j in range(i + 1, horizon_end_idx + 1):
                price_j = price_series.iloc[j]
                if price_j >= upper_barrier:
                    label = 1; barrier_hit = True; break
                if price_j <= lower_barrier:
                    label = -1; barrier_hit = True; break
            if not barrier_hit:
                final_ret = (price_series.iloc[horizon_end_idx] - entry_price) / entry_price
                label = 1 if final_ret > 0 else (-1 if final_ret < 0 else 0)
            price_change_1d = (price_series.iloc[i] - price_series.iloc[i - 1]) / price_series.iloc[i - 1] if flags.get('price_change') else 0.0
            price_change_5d = ((price_series.iloc[i] - price_series.iloc[i - 5]) / price_series.iloc[i - 5] if i >= 5 else 0.0) if flags.get('price_change') else 0.0
            if i >= cfg['sma_short'] - 1:
                sma_short = price_series.iloc[i - (cfg['sma_short'] - 1):i + 1].mean()
            else:
                sma_short = price_series.iloc[:i + 1].mean()
            if i >= cfg['sma_long'] - 1:
                sma_long = price_series.iloc[i - (cfg['sma_long'] - 1):i + 1].mean()
            else:
                sma_long = price_series.iloc[:i + 1].mean()
            sma_short_diff = (sma_short - entry_price) / entry_price if flags.get('sma') else 0.0
            sma_long_diff = (sma_long - entry_price) / entry_price if flags.get('sma') else 0.0
            ema_short_val = ema_short_series.iloc[i]
            ema_long_val = ema_long_series.iloc[i]
            ema_short_diff = ((ema_short_val - entry_price) / entry_price if entry_price != 0 else 0.0) if flags.get('ema') else 0.0
            ema_long_diff = ((ema_long_val - entry_price) / entry_price if entry_price != 0 else 0.0) if flags.get('ema') else 0.0
            macd_line_val = macd_line_series.iloc[i] if flags.get('macd') else 0.0
            macd_signal_val = macd_signal_series.iloc[i] if flags.get('macd') else 0.0
            macd_hist_val = macd_hist_series.iloc[i] if flags.get('macd') else 0.0
            macd_hist_z_val = (macd_hist_z_series.iloc[i] if flags.get('macd') and not np.isnan(macd_hist_z_series.iloc[i]) else 0.0)
            volatility_10 = price_series.iloc[i - 9:i + 1].std() if (flags.get('volatility') and i >= 9) else 0.0
            if volume_series is not None:
                # Extract robust scalars for current volume and its SMA
                vc_raw = volume_series.iloc[i]
                vc_arr = np.asarray(vc_raw)
                vc_val = float(vc_arr.reshape(-1)[0]) if vc_arr.size > 0 else float('nan')
                if volume_sma_series is not None:
                    sma_raw = volume_sma_series.iloc[i]
                    sma_arr = np.asarray(sma_raw)
                    vol_sma_val = float(sma_arr.reshape(-1)[0]) if sma_arr.size > 0 else float('nan')
                else:
                    vol_sma_val = float('nan')
                if flags.get('volume_ratio'):
                    if np.isnan(vol_sma_val) or vol_sma_val == 0:
                        volume_sma_ratio = 1.0
                    else:
                        volume_sma_ratio = vc_val / vol_sma_val
                else:
                    volume_sma_ratio = 0.0
                volume_spike = (1.0 if volume_sma_ratio >= cfg['vol_spike_thr'] else 0.0) if flags.get('volume_spike') else 0.0
                if obv_window is not None:
                    val = obv_window.iloc[i]
                    try:
                        val_f = float(val)
                        obv_norm = 0.5 if np.isnan(val_f) else val_f
                    except Exception:
                        obv_norm = 0.5
                else:
                    obv_norm = 0.5
                if not flags.get('obv'):
                    obv_norm = 0.0
            else:
                volume_sma_ratio = 0.0; volume_spike = 0.0; obv_norm = 0.0
            if i >= cfg['boll_period'] - 1:
                boll_window = price_series.iloc[i - (cfg['boll_period'] - 1): i + 1]
            else:
                boll_window = price_series.iloc[:i + 1]
            boll_mid = boll_window.mean(); boll_stdv = boll_window.std()
            if boll_stdv == 0 or np.isnan(boll_stdv):
                boll_upper = boll_lower = boll_mid
            else:
                boll_upper = boll_mid + cfg['boll_std'] * boll_stdv
                boll_lower = boll_mid - cfg['boll_std'] * boll_stdv
            boll_pct_b = ((entry_price - boll_lower) / (boll_upper - boll_lower) if (boll_upper - boll_lower) != 0 else 0.5) if flags.get('bollinger') else 0.0
            boll_bandwidth = (((boll_upper - boll_lower) / boll_mid) if boll_mid != 0 else 0.0) if flags.get('bollinger') else 0.0
            if i > 0:
                if i - 1 >= cfg['sma_short'] - 1:
                    prev_sma_short = price_series.iloc[(i - 1) - (cfg['sma_short'] - 1): i].mean()
                else:
                    prev_sma_short = price_series.iloc[:i].mean()
                if i - 1 >= cfg['sma_long'] - 1:
                    prev_sma_long = price_series.iloc[(i - 1) - (cfg['sma_long'] - 1): i].mean()
                else:
                    prev_sma_long = price_series.iloc[:i].mean()
                golden_cross = (1.0 if (prev_sma_short <= prev_sma_long and sma_short > sma_long) else 0.0) if flags.get('crosses') else 0.0
                death_cross = (1.0 if (prev_sma_short >= prev_sma_long and sma_short < sma_long) else 0.0) if flags.get('crosses') else 0.0
            else:
                golden_cross = death_cross = 0.0
            rsi_period = 14
            if flags.get('rsi') and i >= rsi_period:
                r_window = returns.iloc[i - rsi_period + 1:i + 1]
                gains = r_window.clip(lower=0)
                losses = -r_window.clip(upper=0)
                avg_gain = gains.mean(); avg_loss = losses.mean()
                rs = avg_gain / avg_loss if avg_loss != 0 else 100
                rsi = 100 - (100 / (1 + rs))
            else:
                rsi = 50.0
            rsi_norm = rsi / 100.0
            window_lookback = price_series.iloc[i - lookback:i + 1]
            price_position_20 = ((entry_price - window_lookback.min()) / (window_lookback.max() - window_lookback.min()) if window_lookback.max() != window_lookback.min() else 0.5) if flags.get('price_position') else 0.0
            def _scalar(x):
                try:
                    arr = np.asarray(x)
                    if arr.ndim == 0:
                        return float(arr)
                    if arr.size == 0:
                        return float('nan')
                    return float(arr.reshape(-1)[0])
                except Exception:
                    try:
                        return float(x)
                    except Exception:
                        return float('nan')
            feature_vector = [
                price_change_1d, price_change_5d, sma_short_diff, sma_long_diff, ema_short_diff, ema_long_diff,
                macd_line_val, macd_signal_val, macd_hist_val, macd_hist_z_val, volatility_10, rsi_norm,
                price_position_20, boll_pct_b, boll_bandwidth, golden_cross, death_cross,
                volume_sma_ratio, obv_norm, volume_spike,
                (lambda v: (v if not np.isnan(v) else 0.0))(_scalar(atr_norm_series.iloc[i])),
                (lambda v: (v if not np.isnan(v) else 0.0))(_scalar(vwap_diff_series.iloc[i])),
                (lambda v: (v if not np.isnan(v) else 0.0))(_scalar(skew_series.iloc[i])),
                (lambda v: (v if not np.isnan(v) else 0.0))(_scalar(kurt_series.iloc[i]))
            ]
            features_list.append(feature_vector)
            labels_list.append(label)
        X = np.array(features_list, dtype=np.float32)
        y = np.array(labels_list, dtype=np.int8)
        if X.size == 0:
            raise ValueError("No features after processing; check flags and data alignment")
        return X, y, feature_names
    except Exception as e:
        import traceback
        print(f"[FEATURE_TRAIN] Failed to prepare training dataset: {e}\n{traceback.format_exc()}")
        raise
