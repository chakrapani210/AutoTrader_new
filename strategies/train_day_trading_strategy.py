"""Train day-trading models for symbols configured in short_term_strategy_config.yaml using YFinance.

This script:
- Loads YAML config for symbols and feature flags/parameters
- Fetches market data from Yahoo Finance (configurable interval)
- Enriches decisions with market features (SPY/QQQ/VIX/HYG/LQD/ADV)
- Trains models and saves them under per-strategy folders
"""
from __future__ import annotations

import os
import sys
import datetime as dt
from typing import Dict, Any, Optional

import yaml  # PyYAML
import pandas as pd

# Ensure project root is on sys.path so we can import sibling packages
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Import logging setup after sys.path includes project root
try:
    from src.logging_setup import setup_logging
except Exception:
    # Minimal fallback logger if logging_setup is unavailable
    import logging
    def setup_logging():
        logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(asctime)s %(name)s: %(message)s')
        return logging.getLogger('autotrader')

from models.enhanced import (
    EnhancedModelManager,
    ModelTrainingService,
    attach_market_features_from_provider,
)
from models.meta_model_service import MetaModelService
from config_manager import set_runtime_config
from data import YFinanceProvider, MarketDataProvider, PolygonProvider


DEFAULT_CONFIG_PATH = "day_trading_strategy_15m.yaml"
DEFAULT_STRATEGY = "day_trading"


"""
YFinanceProvider moved to data/yfinance_provider.py
"""


def load_yaml_config(path: str) -> Dict[str, Any]:
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}


def build_feature_flags(cfg: Dict[str, Any]) -> Dict[str, bool]:
    flags = cfg.get('feature_flags', {}) or {}
    return {str(k): bool(v) for k, v in flags.items()}


def main(config_path: Optional[str] = None, strategy: Optional[str] = None):
    train_model(config_path, strategy)

def train_model(config_path: Optional[str] = None, strategy: Optional[str] = None):
    log = setup_logging()
    cfg_path = config_path or DEFAULT_CONFIG_PATH
    strat = strategy or DEFAULT_STRATEGY
    cfg = load_yaml_config(cfg_path)
    # Make config globally available to meta configuration getters
    try:
        set_runtime_config(cfg)
    except Exception:
        pass

    symbols = cfg.get('symbols', [])
    if not symbols:
        log.error("Config must include a non-empty 'symbols' list")
        raise ValueError("Config must include a non-empty 'symbols' list")

    # Candle interval per strategy (default 1d); examples: 1m,5m,15m,1h,1d,1wk
    interval = cfg.get('interval', '1m')

    # Training window
    days = int(cfg.get('training_period_days', 30))
    end_date = dt.datetime.now()
    start_date = end_date - dt.timedelta(days=days)

    # Model params
    algorithm = cfg.get('algorithm', 'LightGBM')
    test_split = float(cfg.get('test_split', 0.2))
    model_params = cfg.get('model_params', {}) or {}
    threshold_metric = str(cfg.get('threshold_metric', 'f1'))
    cv_folds = int(cfg.get('cv_folds', 0) or 0)
    tbm = cfg.get('tbm', {}) or {}
    tbm_holding_period = int(tbm.get('holding_period', 5))
    tbm_take_profit_pct = float(tbm.get('take_profit_pct', 0.02))
    tbm_stop_loss_pct = float(tbm.get('stop_loss_pct', 0.02))

    # Market feature params
    market_params = cfg.get('market_features', {}) or {}
    ret_windows = tuple(market_params.get('ret_windows', (5, 20, 60)))
    vol_window = int(market_params.get('vol_window', 20))
    fast_ma = int(market_params.get('fast_ma', 50))
    slow_ma = int(market_params.get('slow_ma', 200))
    drawdown_window = int(market_params.get('drawdown_window', 60))
    corr_window = int(market_params.get('corr_window', 60))
    vix_change_windows = tuple(market_params.get('vix_change_windows', (1, 5, 20)))
    credit_ret_windows = tuple(market_params.get('credit_ret_windows', (5, 20)))
    adv_change_windows = tuple(market_params.get('adv_change_windows', (5, 20)))
    adv_value = str(market_params.get('adv_value', 'adv'))
    adv_rolling_window = int(market_params.get('adv_rolling_window', 20))

    # Optional tickers mapping for market indices
    tickers_map = None
    if isinstance(market_params.get('tickers'), dict):
        # Normalize keys to expected canonical names
        tm = market_params.get('tickers') or {}
        tickers_map = {
            'SPY': tm.get('SPY', tm.get('spy', 'SPY')),
            'QQQ': tm.get('QQQ', tm.get('qqq', 'QQQ')),
            'VIX': tm.get('VIX', tm.get('vix', '^VIX')),
            'HYG': tm.get('HYG', tm.get('hyg', 'HYG')),
            'LQD': tm.get('LQD', tm.get('lqd', 'LQD')),
        }

    # Feature flags
    feature_flags = build_feature_flags(cfg)
    # Override global config_manager feature flags for this run
    try:
        import config_manager as _cfg
        def _ff():
            return feature_flags
        _cfg.get_feature_flags = _ff  # type: ignore[attr-defined]
    except Exception:
        log.debug("config_manager not available; skipping global feature flag override")

    # Provider settings (optional)
    dp_cfg = cfg.get('data_provider', {}) or {}
    cache_enabled = bool(dp_cfg.get('cache_enabled', True))
    cache_dir = dp_cfg.get('cache_dir', 'data_cache')
    auto_adjust = bool(dp_cfg.get('auto_adjust', True))
    retention_days = dp_cfg.get('retention_days', None)
    try:
        retention_days = int(retention_days) if retention_days is not None else None
    except Exception:
        retention_days = None
    prepost = bool(dp_cfg.get('prepost', False))
    rth_only = bool(dp_cfg.get('rth_only', True))
    session_tz = str(dp_cfg.get('session_tz', 'US/Eastern'))
    session_start = str(dp_cfg.get('session_start', '09:30'))
    session_end = str(dp_cfg.get('session_end', '16:00'))

    dp_type = str(dp_cfg.get('type', 'yfinance')).lower()
    log.info(f"Building data provider type={dp_type} interval={interval} cache_dir={cache_dir}")
    if dp_type == 'polygon':
        api_key = dp_cfg.get('api_key') or os.environ.get('POLYGON_API_KEY')
        data_provider: MarketDataProvider = PolygonProvider(
            api_key=api_key,
            interval=interval,
            cache_enabled=cache_enabled,
            cache_dir=cache_dir,
            retention_days=retention_days,
            adjusted=auto_adjust,
            rth_only=rth_only,
            session_tz=session_tz,
            session_start=session_start,
            session_end=session_end,
        )
    else:
        data_provider: MarketDataProvider = YFinanceProvider(
            interval=interval,
            cache_enabled=cache_enabled,
            cache_dir=cache_dir,
            auto_adjust=auto_adjust,
            retention_days=retention_days,
            prepost=prepost,
            rth_only=rth_only,
            session_tz=session_tz,
            session_start=session_start,
            session_end=session_end,
        )
    # Use provided/default strategy name for model storage
    strat = strat
    manager = EnhancedModelManager(base_path=cfg.get('models_base_path', 'training'))
    trainer = ModelTrainingService(manager, data_provider, default_strategy=strat)
    meta_service = MetaModelService(base_models_dir=cfg.get('models_base_path', 'training'), strategy=strat)
    log.info(f"Training {strat} for {len(symbols)} symbols: {symbols}")

    summaries = []
    for symbol in symbols:
        log.info(f"[TRAIN] {strat}: {symbol} (interval={interval})")
        market_data = data_provider.get_market_data(symbols=[symbol], start_date=start_date, end_date=end_date)
        sym_df = market_data.get(symbol)
        used_daily = False
        # Yahoo free intraday often doesn't provide full 30-day 5m history. Fallback to daily if empty.
        if sym_df is None or len(sym_df) < 100:
            if interval != '1d':
                log.warning(f"[FALLBACK] Insufficient intraday data for {symbol}. Retrying with daily interval.")
                if dp_type == 'polygon':
                    api_key = dp_cfg.get('api_key') or os.environ.get('POLYGON_API_KEY')
                    daily_provider: MarketDataProvider = PolygonProvider(
                        api_key=api_key,
                        interval='1d',
                        cache_enabled=cache_enabled,
                        cache_dir=cache_dir,
                        retention_days=retention_days,
                        adjusted=auto_adjust,
                        rth_only=rth_only,
                        session_tz=session_tz,
                        session_start=session_start,
                        session_end=session_end,
                    )
                else:
                    daily_provider: MarketDataProvider = YFinanceProvider(
                        interval='1d',
                        cache_enabled=cache_enabled,
                        cache_dir=cache_dir,
                        auto_adjust=auto_adjust,
                        retention_days=retention_days,
                        prepost=prepost,
                        rth_only=rth_only,
                        session_tz=session_tz,
                        session_start=session_start,
                        session_end=session_end,
                    )
                market_data = daily_provider.get_market_data(symbols=[symbol], start_date=start_date, end_date=end_date)
                sym_df = market_data.get(symbol)
                used_daily = True
        if sym_df is None or len(sym_df) < 100:
            log.warning(f"[SKIP] Insufficient data for {symbol}")
            continue
        try:
            sym_summary = {
                'symbol': symbol,
                'used_interval': '1d' if used_daily else interval,
                'primary': None,
                'meta': None,
                'status': 'pending',
                'error': None,
            }
            trainer_for_symbol = ModelTrainingService(manager, daily_provider, default_strategy=strat) if 'used_daily' in locals() and used_daily else trainer
            result = trainer_for_symbol.train_model(
                symbol=symbol,
                algorithm=algorithm,
                training_period_days=days,
                test_split=test_split,
                tbm_holding_period=tbm_holding_period,
                tbm_take_profit_pct=tbm_take_profit_pct,
                tbm_stop_loss_pct=tbm_stop_loss_pct,
                feature_flags=feature_flags,
                model_params=model_params,
                threshold_metric=threshold_metric,
                cv_folds=cv_folds,
                strategy=strat,
            )
            log.info(f"[DONE] {symbol}: saved at {result['model_path']}")
            sym_summary['primary'] = {
                'model_path': result.get('model_path'),
                'train_accuracy': float(result.get('train_accuracy', 0.0)),
                'test_accuracy': float(result.get('test_accuracy', 0.0)),
                'feature_count': int(result.get('feature_count', 0)),
                'training_samples': int(result.get('training_samples', 0)),
                'model_type': result.get('model_type'),
            }
            # Build decisions for meta labeling using trained primary model predictions
            from models.enhanced.feature_engineering import prepare_training_dataset
            X, y, _ = prepare_training_dataset(
                sym_df,
                holding_period=tbm_holding_period,
                take_profit=tbm_take_profit_pct,
                stop_loss=tbm_stop_loss_pct,
                flags=feature_flags,
            )
            if len(X) == 0:
                log.info(f"[META] Skipping meta training for {symbol}: no samples")
                continue
            # Derive sample timestamps to align with features
            L = len(sym_df)
            N = len(X)
            lookback = (L - 1 - tbm_holding_period) - N
            idx_start = int(max(0, lookback))
            sample_ts = pd.to_datetime(sym_df['timestamp']).iloc[idx_start: idx_start + N].reset_index(drop=True)
            # Load trained primary model for probabilities (explicit algorithm)
            model, metadata = manager.load_model(strat, symbol, algorithm=algorithm)
            import numpy as np
            # Support ARErlmForecaster which expects a DataFrame with a 'target' column
            is_ar_erlm = 'ARErlmForecaster' in type(model).__name__
            if is_ar_erlm:
                import pandas as _pd
                # Build target slice aligned to features (inline close extractor)
                def _inline_close(df: pd.DataFrame) -> pd.Series:
                    candidates = []
                    for name in ['close', 'Close', 'Adj Close']:
                        if name in df.columns:
                            candidates.append(name)
                    if not candidates:
                        candidates = [c for c in df.columns if str(c).lower() not in ('timestamp','date','datetime')]
                    if not candidates:
                        return pd.Series(dtype=float)
                    s = df[candidates[0]]
                    if isinstance(s, pd.DataFrame):
                        s = s.iloc[:, 0]
                    import numpy as _np
                    arr = _np.asarray(s)
                    if arr.ndim > 1:
                        arr = arr.reshape(-1)
                    return pd.Series(arr)
                close_series = _inline_close(sym_df).reset_index(drop=True)
                target_slice = close_series.iloc[idx_start: idx_start + N].reset_index(drop=True)
                # Build DataFrame with same feature names used in training
                feat_names = metadata.feature_names or [f'f{k}' for k in range(X.shape[1])]
                feats_df = _pd.DataFrame(X, columns=list(feat_names))
                df_all = feats_df.copy()
                df_all.insert(0, 'target', target_slice.values)
                try:
                    p = model.predict_proba(df_all)
                    proba = p if p.ndim == 1 else p[:, 1]
                except Exception:
                    preds_raw = model.predict(df_all)
                    proba = preds_raw.astype(float)
            else:
                try:
                    proba = model.predict_proba(X)[:, 1]
                except Exception:
                    # Fallback: use predictions as pseudo-confidence
                    preds_raw = model.predict(X)
                    proba = preds_raw.astype(float)
            import numpy as _np
            preds = (proba >= 0.5).astype(int)
            # If no positive predictions, fallback to top-confidence selection for meta
            if preds.sum() == 0:
                log.info(f"[META] No positives at p>=0.5 for {symbol}; selecting top-confidence samples for meta.")
                min_meta = max(20, int(0.05 * len(proba)))  # at least 5% or 20
                min_meta = min(min_meta, 500)  # cap
                # pick top-k by probability
                order = _np.argsort(proba)[::-1]
                choose = order[:min_meta]
                mask = _np.zeros_like(proba, dtype=bool)
                mask[choose] = True
                preds = mask.astype(int)
            # Build decisions rows for predicted positives
            # Accommodate provider column casing and potential 2D structures
            def _extract_close(df: pd.DataFrame) -> pd.Series:
                candidates = []
                for name in ['close', 'Close', 'Adj Close']:
                    if name in df.columns:
                        candidates.append(name)
                if not candidates:
                    candidates = [c for c in df.columns if str(c).lower() not in ('timestamp','date','datetime')]
                if not candidates:
                    return pd.Series(dtype=float)
                s = df[candidates[0]]
                # If s is a DataFrame (e.g., multiindex), reduce to first column
                if isinstance(s, pd.DataFrame):
                    s = s.iloc[:, 0]
                # Convert to 1D vector
                import numpy as _np
                arr = _np.asarray(s)
                if arr.ndim > 1:
                    arr = arr.reshape(-1)
                return pd.Series(arr)
            close_series = _extract_close(sym_df).reset_index(drop=True)
            # Align entry prices to same indices as sample_ts slice
            entry_prices = close_series.iloc[idx_start: idx_start + N].reset_index(drop=True)
            records = []
            for i in range(N):
                if preds[i] != 1:
                    continue
                records.append({
                    'symbol': symbol,
                    'action': 'BUY',
                    'confidence': float(proba[i]),
                    'strength': float(proba[i]),
                    'entry_price': float(entry_prices.iloc[i]) if not pd.isna(entry_prices.iloc[i]) else None,
                    'outcome_label': int(y[i]),
                    'primary_timestamp': sample_ts.iloc[i],
                })
            if not records:
                log.info(f"[META] No positive predictions to train meta model for {symbol}")
                sym_summary['status'] = 'trained'
                summaries.append(sym_summary)
                continue
            decisions = pd.DataFrame.from_records(records)
            # Enrich with market context (market_orchestration now normalizes Close->close)
            # Use a cache-only provider for market features to avoid network calls during training
            cache_only_provider = YFinanceProvider(
                interval=interval,
                cache_enabled=True,
                cache_dir=cache_dir,
                auto_adjust=auto_adjust,
                retention_days=retention_days,
                prepost=prepost,
                rth_only=rth_only,
                session_tz=session_tz,
                session_start=session_start,
                session_end=session_end,
                verbose=False,
                cache_only=True,
            ) if dp_type != 'polygon' else data_provider
            decisions = attach_market_features_from_provider(
                decisions=decisions,
                data_provider=cache_only_provider,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                tickers=tickers_map,
                ret_windows=ret_windows,
                vol_window=vol_window,
                fast_ma=fast_ma,
                slow_ma=slow_ma,
                drawdown_window=drawdown_window,
                corr_window=corr_window,
                vix_change_windows=vix_change_windows,
                credit_ret_windows=credit_ret_windows,
                adv_change_windows=adv_change_windows,
                adv_value=adv_value,
                adv_rolling_window=adv_rolling_window,
            )
            meta_result = meta_service.train(symbol, decisions)
            if meta_result:
                log.info(f"[META] Trained meta model for {symbol}: F1={meta_result.performance.get('f1', 0):.3f}, samples={meta_result.samples}")
                meta_path = os.path.join(meta_service.meta_dir, symbol, 'meta_model.pkl')
                sym_summary['meta'] = {
                    'samples': int(meta_result.samples),
                    'mode': meta_result.mode,
                    'features': list(meta_result.features),
                    'performance': dict(meta_result.performance),
                    'model_path': meta_path,
                }
            sym_summary['status'] = 'trained'
            summaries.append(sym_summary)
        except Exception as e:
            import traceback
            log.exception(f"[ERROR] Training failed for {symbol}: {e}")
            summaries.append({
                'symbol': symbol,
                'used_interval': '1d' if used_daily else interval,
                'primary': None,
                'meta': None,
                'status': 'error',
                'error': str(e),
            })

    # Print end-of-run summary
    if summaries:
        log.info("================= TRAINING SUMMARY =================")
        for s in summaries:
            log.info(f"- {s['symbol']} (interval={s.get('used_interval')}) -> {s['status']}")
            if s['status'] == 'error':
                log.error(f"  ERROR: {s.get('error')}")
                continue
            p = s.get('primary') or {}
            if p:
                log.info(f"  Primary: train_acc={p.get('train_accuracy', 0):.3f}, test_acc={p.get('test_accuracy', 0):.3f}, features={p.get('feature_count', 0)}, samples={p.get('training_samples', 0)}")
                if p.get('model_path'):
                    log.info(f"           model_path={p.get('model_path')}")
            m = s.get('meta') or {}
            if m:
                perf = m.get('performance', {})
                log.info(f"  Meta:    f1={float(perf.get('f1', 0)):.3f}, precision={float(perf.get('precision', 0)):.3f}, recall={float(perf.get('recall', 0)):.3f}, samples={m.get('samples', 0)}, mode={m.get('mode')}")
                if m.get('model_path'):
                    log.info(f"           model_path={m.get('model_path')}")
            else:
                log.info("  Meta:    not trained")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    strat = sys.argv[2] if len(sys.argv) > 2 else None
    main(config_path=path, strategy=strat)
