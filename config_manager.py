"""Lightweight configuration facade for training and meta model defaults.

This stub provides sensible defaults and keeps runtime self-contained.
If you have a real config system, replace these with actual lookups.
"""
from __future__ import annotations
from typing import Dict, List, Optional, Any
import os

# Optional: runtime config loaded from strategy YAML
_RUNTIME_CFG: Optional[Dict[str, Any]] = None

def set_runtime_config(cfg: Optional[Dict[str, Any]]) -> None:
    global _RUNTIME_CFG
    _RUNTIME_CFG = cfg or {}

def _get_meta_cfg() -> Dict[str, Any]:
    if isinstance(_RUNTIME_CFG, dict):
        meta = _RUNTIME_CFG.get('meta', {}) or {}
        # Backward-compat: allow nested under 'models' or similar keys if ever added
        return dict(meta)
    return {}


def _get_env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except Exception:
        return default


def _get_env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except Exception:
        return default


def _get_env_bool(name: str, default: bool) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "y", "on")


# ----- Primary/training helpers -----
def get_macd_hist_normalization_window() -> int:
    return _get_env_int("MACD_HIST_NORM_WINDOW", 50)


# ----- Feature engineering parameter providers -----
def get_sma_periods() -> List[int]:
    # Comma-separated env like "5,10"
    raw = os.environ.get("SMA_PERIODS")
    if raw:
        try:
            vals = [int(x.strip()) for x in raw.split(',') if x.strip()]
            if vals:
                return vals[:2]
        except Exception:
            pass
    return [5, 10]


def get_ema_periods() -> List[int]:
    raw = os.environ.get("EMA_PERIODS")
    if raw:
        try:
            vals = [int(x.strip()) for x in raw.split(',') if x.strip()]
            if vals:
                return vals[:2]
        except Exception:
            pass
    return [12, 26]


def get_macd_periods() -> Dict[str, int]:
    return {
        'fast': _get_env_int('MACD_FAST', 12),
        'slow': _get_env_int('MACD_SLOW', 26),
        'signal': _get_env_int('MACD_SIGNAL', 9),
    }


def get_bollinger_config() -> Dict[str, float]:
    return {
        'period': _get_env_int('BOLL_PERIOD', 20),
        'std_dev': _get_env_float('BOLL_STD', 2.0),
    }


def get_volume_config() -> Dict[str, float]:
    return {
        'volume_sma_period': _get_env_int('VOLUME_SMA_PERIOD', 20),
        'volume_spike_threshold': _get_env_float('VOLUME_SPIKE_THRESHOLD', 2.0),
    }


def get_feature_flags() -> Dict[str, bool]:
    # Defaults align with strategy YAML; env vars can override selectively
    def b(name: str, default: bool) -> bool:
        return _get_env_bool(name, default)
    return {
        'price_change': b('FEAT_PRICE_CHANGE', True),
        'sma': b('FEAT_SMA', True),
        'ema': b('FEAT_EMA', True),
        'macd': b('FEAT_MACD', True),
        'bollinger': b('FEAT_BOLLINGER', True),
        'crosses': b('FEAT_CROSSES', True),
        'volatility': b('FEAT_VOLATILITY', True),
        'volume_ratio': b('FEAT_VOLUME_RATIO', True),
        'volume_spike': b('FEAT_VOLUME_SPIKE', True),
        'obv': b('FEAT_OBV', True),
        'rsi': b('FEAT_RSI', True),
        'price_position': b('FEAT_PRICE_POSITION', True),
        'atr': b('FEAT_ATR', True),
        'vwap': b('FEAT_VWAP', True),
        'return_skew': b('FEAT_RETURN_SKEW', True),
        'return_kurtosis': b('FEAT_RETURN_KURTOSIS', True),
    }


# ----- Meta model toggles and parameters -----
def is_meta_enabled() -> bool:
    meta = _get_meta_cfg()
    if 'enabled' in meta:
        try:
            return bool(meta.get('enabled'))
        except Exception:
            pass
    return _get_env_bool("META_ENABLED", True)


def get_meta_mode() -> str:
    # e.g., "filter" or "sizing"; consumer decides behavior
    meta = _get_meta_cfg()
    if 'mode' in meta and isinstance(meta['mode'], str):
        return meta['mode']
    return os.environ.get("META_MODE", "filter")


def get_meta_probability_threshold() -> float:
    meta = _get_meta_cfg()
    if 'probability_threshold' in meta:
        try:
            return float(meta['probability_threshold'])
        except Exception:
            pass
    return _get_env_float("META_PROB_THRESHOLD", 0.5)


def get_meta_min_events() -> int:
    meta = _get_meta_cfg()
    if 'min_events' in meta:
        try:
            return int(meta['min_events'])
        except Exception:
            pass
    return _get_env_int("META_MIN_EVENTS", 50)


def get_meta_retrain_days() -> int:
    meta = _get_meta_cfg()
    if 'retrain_days' in meta:
        try:
            return int(meta['retrain_days'])
        except Exception:
            pass
    return _get_env_int("META_RETRAIN_DAYS", 7)


def get_meta_sizing_bounds() -> Dict[str, float]:
    meta = _get_meta_cfg()
    if isinstance(meta.get('sizing_bounds'), dict):
        sb = meta['sizing_bounds']
        try:
            return {
                'min_scale': float(sb.get('min_scale', _get_env_float("META_MIN_SCALE", 0.5))),
                'max_scale': float(sb.get('max_scale', _get_env_float("META_MAX_SCALE", 1.5))),
            }
        except Exception:
            pass
    return {
        'min_scale': _get_env_float("META_MIN_SCALE", 0.5),
        'max_scale': _get_env_float("META_MAX_SCALE", 1.5),
    }


def get_meta_primary_conf_req() -> float:
    meta = _get_meta_cfg()
    if 'primary_conf_req' in meta:
        try:
            return float(meta['primary_conf_req'])
        except Exception:
            pass
    return _get_env_float("META_PRIMARY_CONF_REQ", 0.0)


def get_meta_feature_config() -> Dict[str, bool]:
    # Centralized feature flags used by MetaModelService.build_meta_features
    defaults = {
        'include_primary_confidence': _get_env_bool("META_F_PRIMARY_CONF", True),
        'include_strength': _get_env_bool("META_F_STRENGTH", True),
        'include_indicator_agreement': _get_env_bool("META_F_INDICATOR_AGREE", False),
        'include_volatility_features': _get_env_bool("META_F_VOL", True),
        'include_market_drawdown': _get_env_bool("META_F_DRAWDOWN", True),
        'include_market_regime': _get_env_bool("META_F_REGIME", True),
        'include_market_correlation': _get_env_bool("META_F_CORR", True),
        'include_vix_features': _get_env_bool("META_F_VIX", True),
        'include_credit_spread': _get_env_bool("META_F_CREDIT", True),
        'include_adv_change': _get_env_bool("META_F_ADV", True),
        'include_time_features': _get_env_bool("META_F_TIME", True),
    }
    meta = _get_meta_cfg()
    flags = meta.get('feature_flags') if isinstance(meta.get('feature_flags'), dict) else None
    if flags:
        merged = dict(defaults)
        for k, v in flags.items():
            try:
                merged[str(k)] = bool(v)
            except Exception:
                pass
        return merged
    return defaults


def get_meta_model_subdir() -> str:
    meta = _get_meta_cfg()
    if isinstance(meta.get('model_subdir'), str):
        return meta['model_subdir']
    return os.environ.get("META_MODEL_SUBDIR", "meta_models")
