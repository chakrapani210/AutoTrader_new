"""Run model-driven backtests using backtesting.py.

- Loads models via EnhancedModelManager (strategy-aware)
- Fetches OHLCV via configured MarketDataProvider (YFinance by default)
- Generates bar-by-bar model probabilities and trading signals
- Runs a backtest and saves an interactive HTML report (signals, trades, equity)

Usage:
  python backtests/run_backtest.py --config strategies/day_trading_strategy_15m.yaml --strategy day_trading \
         --symbols TSLA --start 2024-01-01 --end 2025-10-01 --threshold 0.6 --tp 0.02 --sl 0.01 --cash 100000
"""
from __future__ import annotations
import os, sys, argparse, datetime as dt
import pandas as pd
import numpy as np
import yaml

# Ensure project root on sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.enhanced.manager import EnhancedModelManager
from models.enhanced.feature_engineering import calculate_live_feature_vector
from models.enhanced.training_service import ModelTrainingService  # for provider typing only
from data import YFinanceProvider, PolygonProvider, MarketDataProvider
from models.meta_model_service import MetaModelService
from config_manager import is_meta_enabled, get_meta_mode, get_meta_primary_conf_req, set_runtime_config

# Optional import: backtesting lib
try:
    from backtesting import Backtest, Strategy
except Exception as e:
    print("[BACKTEST] backtesting.py not installed. Install with: pip install backtesting plotly")
    raise

# Local indicator implementations to ensure compatibility across versions
def SMA(series, period: int):
    try:
        s = pd.Series(np.asarray(series, dtype=float))
        return s.rolling(int(period)).mean().values
    except Exception:
        arr = np.asarray(series, dtype=float)
        n = int(period)
        out = np.full_like(arr, np.nan, dtype=float)
        if n > 0 and len(arr) >= n:
            csum = np.cumsum(np.insert(arr, 0, 0.0))
            vr = (csum[n:] - csum[:-n]) / n
            out[n-1:] = vr
        return out

def EMA(series, period: int):
    try:
        s = pd.Series(np.asarray(series, dtype=float))
        return s.ewm(span=int(period), adjust=False).mean().values
    except Exception:
        arr = np.asarray(series, dtype=float)
        n = int(period)
        out = np.full_like(arr, np.nan, dtype=float)
        if n <= 1:
            return arr
        alpha = 2.0 / (n + 1)
        ema = None
        for i, x in enumerate(arr):
            if np.isnan(x):
                out[i] = np.nan
                continue
            if ema is None:
                ema = x
            else:
                ema = alpha * x + (1 - alpha) * ema
            out[i] = ema
        return out

def RSI(series, period: int = 14):
    arr = pd.Series(np.asarray(series, dtype=float))
    delta = arr.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, adjust=False).mean()
    rs = avg_gain / (avg_loss.replace(0, np.nan))
    rsi = 100 - (100 / (1 + rs))
    return rsi.values


def load_yaml(path: str) -> dict:
    with open(path, 'r') as f:
        return yaml.safe_load(f) or {}


def build_provider(cfg: dict, interval: str) -> MarketDataProvider:
    dp_cfg = cfg.get('data_provider', {}) or {}
    dp_type = str(dp_cfg.get('type', 'yfinance')).lower()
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
    if dp_type == 'polygon':
        api_key = dp_cfg.get('api_key') or os.environ.get('POLYGON_API_KEY')
        return PolygonProvider(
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
    return YFinanceProvider(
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


def make_prediction_series(model_manager: EnhancedModelManager, strategy: str, symbol: str, ohlcv: pd.DataFrame, flags: dict, window: int = 120, algorithm: str | None = None) -> pd.DataFrame:
    """Return a DataFrame with index aligned to ohlcv.index and columns:
    - proba_long: P(y>0) if model supports predict_proba; else scaled prediction
    - pred_label: raw predicted label (if available)
    """
    # Load latest model (optionally filter by algorithm)
    if algorithm:
        model, metadata = model_manager.load_model(strategy, symbol, algorithm=algorithm)
    else:
        model, metadata = model_manager.load_model(strategy, symbol)
    # We'll compute features rolling; align to index
    proba = np.full(len(ohlcv), np.nan, dtype=float)
    pred_label = np.full(len(ohlcv), np.nan, dtype=float)
    # Ensure needed columns exist for features
    df = ohlcv.copy()
    # Use calculation utility which aligns with training feature order
    vec_none = 0
    pred_errors = 0
    made_preds = 0
    for i in range(window, len(df)):
        window_df = df.iloc[i - window:i + 1]
        vec = calculate_live_feature_vector(window_df, target_length=len(metadata.feature_names) if metadata.feature_names else None, flags=flags)
        if vec is None:
            vec_none += 1
            continue
        # Sanitize feature vector to avoid NaNs/Infs propagating into predictions
        try:
            vec = np.asarray(vec, dtype=float)
            vec = np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)
        except Exception:
            pred_errors += 1
            continue
        try:
            import pandas as _pd
            # Detect ARErlmForecaster by class name
            is_ar_erlm = 'ARErlmForecaster' in type(model).__name__
            if is_ar_erlm:
                # Build one-row DataFrame with required 'target' and named features
                # Target: use latest Close price
                try:
                    close_val = float(window_df['Close'].iloc[-1])
                except Exception:
                    # fallback to any available price-like column
                    close_val = float(df.iloc[i]['Close']) if 'Close' in df.columns else float(df.iloc[i, 0])
                # Use metadata feature_names to map values; fill any missing with 0.0
                feats = metadata.feature_names or [f'f{k}' for k in range(len(vec))]
                row_vals = {}
                for j, name in enumerate(feats):
                    if j < len(vec):
                        v = float(vec[j])
                        if not np.isfinite(v):
                            v = 0.0
                        row_vals[name] = v
                    else:
                        row_vals[name] = 0.0
                # Construct DataFrame with exact column order: target + feats
                cols = ['target'] + list(feats)
                df_row = _pd.DataFrame([[close_val] + [row_vals[n] for n in feats]], columns=cols)
                p = model.predict_proba(df_row)
                proba[i] = float(p[0]) if np.ndim(p) == 1 else float(p[0, -1])
                yhat = model.predict(df_row)
                pred_label[i] = float(yhat[0])
            else:
                # Build a DataFrame with feature names for models that expect them (e.g., LightGBM)
                df_input = None
                try:
                    if metadata.feature_names and len(metadata.feature_names) == len(vec):
                        df_input = _pd.DataFrame([vec], columns=metadata.feature_names)
                except Exception:
                    df_input = None
                use_df = df_input is not None and ('LGBM' in type(model).__name__ or hasattr(model, 'feature_name_'))
                inp = df_input if use_df else vec.reshape(1, -1)
                if hasattr(model, 'predict_proba'):
                    p = model.predict_proba(inp)
                    if isinstance(p, (list, tuple)):
                        p = np.asarray(p)
                    if p.ndim == 1:
                        proba[i] = float(p[0])
                    else:
                        if p.shape[1] == 2:
                            proba[i] = float(p[0, 1])
                        else:
                            classes = getattr(model, 'classes_', None)
                            idx = None
                            if classes is not None:
                                for j, c in enumerate(classes):
                                    if c == 1 or c == '1' or c == True:
                                        idx = j; break
                            idx = idx if idx is not None else int(p.shape[1] - 1)
                            proba[i] = float(p[0, idx])
                else:
                    yhat = model.predict(inp)
                    proba[i] = float(np.clip((float(yhat[0]) + 1) / 2.0, 0, 1))
                ypred = model.predict(inp)
                pred_label[i] = float(ypred[0])
        except Exception:
            pred_errors += 1
            continue
    out = pd.DataFrame({'proba_long': proba, 'pred_label': pred_label}, index=ohlcv.index)
    try:
        non_nan = int(np.sum(np.isfinite(out['proba_long'].values)))
        total = int(len(out))
        print(f"[BACKTEST] Prediction summary [{symbol}]: proba count={non_nan}/{total}, vec_none={vec_none}, pred_errors={pred_errors}, window={window}")
    except Exception:
        pass
    return out


class ModelStrategy(Strategy):
    # Strategy parameters (can be overridden by Backtest.optimize)
    threshold = 0.6
    exit_threshold = 0.4
    tp = 0.02
    sl = 0.01
    max_hold = 0  # 0 means no max hold

    # Class-level hook to inject predictions before running Backtest
    preds: pd.DataFrame | None = None
    symbol: str | None = None
    meta_service: MetaModelService | None = None

    def init(self):
        # Use class attribute to access externally provided prediction series
        def _proba_vector():
            if type(self).preds is None:
                return np.full(len(self.data), np.nan)
            return type(self).preds['proba_long'].values
        self.proba_long = self.I(_proba_vector)

        # Binary signal for visibility (1 when proba >= threshold, else 0)
        def _signal_vector():
            vals = _proba_vector()
            try:
                thr = float(self.threshold)
            except Exception:
                thr = 0.5
            arr = np.zeros_like(vals, dtype=float)
            nan_mask = np.isnan(vals)
            arr[~nan_mask] = (vals[~nan_mask] >= thr).astype(float)
            arr[nan_mask] = np.nan
            return arr
        self.signal_line = self.I(_signal_vector)

        # Add common technical indicators for the report (optional)
        try:
            self.sma_fast = self.I(SMA, self.data.Close, 10)
            self.sma_slow = self.I(SMA, self.data.Close, 20)
            self.ema_fast = self.I(EMA, self.data.Close, 12)
            self.ema_slow = self.I(EMA, self.data.Close, 26)
            self.rsi_14 = self.I(RSI, self.data.Close, 14)
            def _vol():
                return np.array(self.data.Volume)
            self.volume = self.I(_vol)
        except Exception:
            # Indicators are optional; continue if unavailable
            pass

    def next(self):
        i = len(self.data) - 1
        p = self.proba_long[-1]
        price = float(self.data.Close[-1])
        # Entry
        if not self.position and p is not None and not np.isnan(p) and p >= self.threshold:
            # Optional: primary confidence requirement for meta
            try:
                primary_conf_req = float(get_meta_primary_conf_req())
            except Exception:
                primary_conf_req = 0.0
            if p >= primary_conf_req:
                # Meta gating/sizing
                allow_entry = True
                order_size = 1
                try:
                    svc = type(self).meta_service
                    sym = type(self).symbol
                    if svc is not None and sym is not None and is_meta_enabled():
                        # Build minimal feature row for meta inference
                        # Include time hints if needed
                        ts = None
                        try:
                            ts = self.data.index[-1]
                        except Exception:
                            ts = None
                        feat = {
                            'primary_confidence': float(p),
                            'signal_strength': float(p),
                        }
                        if ts is not None:
                            try:
                                feat['day_of_week'] = int(pd.Timestamp(ts).weekday())
                                feat['month'] = int(pd.Timestamp(ts).month)
                            except Exception:
                                pass
                        meta_prob = svc.predict(sym, feat)
                        mode = get_meta_mode()
                        if mode == 'filter' and svc.should_filter(meta_prob):
                            allow_entry = False
                        elif mode == 'sizing':
                            order_size = svc.scale_quantity(getattr(type(self), 'base_qty', 1), meta_prob)
                except Exception:
                    # Fail-open on meta errors
                    allow_entry = True
                    order_size = getattr(type(self), 'base_qty', 1)
                if allow_entry:
                    self.buy(
                        size=order_size,
                        sl=price * (1 - self.sl) if self.sl else None,
                        tp=price * (1 + self.tp) if self.tp else None
                    )
                    self._entry_bar = i
        # Exit
        if self.position:
            should_exit = False
            if p is not None and not np.isnan(p) and p <= self.exit_threshold:
                should_exit = True
            if self.max_hold and hasattr(self, '_entry_bar') and (i - self._entry_bar) >= int(self.max_hold):
                should_exit = True
            if should_exit:
                self.position.close()


def run_one(symbol: str, cfg_path: str, strategy_name: str, start: str, end: str, threshold: float, exit_threshold: float,
            tp: float, sl: float, cash: float, commission: float, interval_override: str | None = None,
            max_hold: int = 0, report_dir: str = 'reports/backtests', base_qty: int = 1) -> dict:
    cfg = load_yaml(cfg_path)
    try:
        set_runtime_config(cfg)
    except Exception:
        pass
    interval = interval_override or cfg.get('interval', '5m')
    feature_flags = cfg.get('feature_flags', {}) or {}
    provider = build_provider(cfg, interval)
    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)
    md = provider.get_market_data(symbols=[symbol], start_date=start_dt.to_pydatetime(), end_date=end_dt.to_pydatetime())
    df = md.get(symbol)
    if df is None or len(df) < 100:
        raise RuntimeError(f"No data for {symbol} in range {start}..{end} interval={interval}")
    # Ensure standard OHLCV columns for backtesting.py
    df = df.copy()
    # Normalize column casing
    colmap = {}
    for cand in [('Open','Open'), ('High','High'), ('Low','Low'), ('Close','Close'), ('Volume','Volume')]:
        if cand[0] not in df.columns:
            alt = next((c for c in df.columns if c.lower() == cand[0].lower()), None)
            if alt:
                colmap[alt] = cand[0]
    if colmap:
        df = df.rename(columns=colmap)
    if not all(c in df.columns for c in ['Open','High','Low','Close','Volume']):
        raise RuntimeError("Provider data missing OHLCV columns required for backtest")
    # Index to datetime
    if 'timestamp' in df.columns:
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.dropna(subset=['timestamp']).sort_values('timestamp').set_index('timestamp')
    else:
        # If index is already datetime-like, keep
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors='coerce')
            df = df.dropna().sort_index()
    # Build prediction series
    manager = EnhancedModelManager(base_path=cfg.get('models_base_path', 'training'))
    # Determine algorithm from config if present
    algo = cfg.get('algorithm') if isinstance(cfg, dict) else None
    preds = make_prediction_series(manager, strategy_name, symbol, df, feature_flags, window=50, algorithm=algo)
    # Export predictions for transparency/debugging
    try:
        os.makedirs(report_dir, exist_ok=True)
        ts_preds = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
        preds_path = os.path.join(report_dir, f"{strategy_name}_{symbol}_{interval}_{ts_preds}_preds.csv")
        preds.to_csv(preds_path, index=True)
        print(f"[BACKTEST] Predictions exported: {preds_path}")
    except Exception:
        pass
    # Backtesting
    bt = Backtest(df, ModelStrategy, cash=float(cash), commission=float(commission), exclusive_orders=True)
    # Inject prediction series and meta service via class attributes
    ModelStrategy.preds = preds
    ModelStrategy.symbol = symbol
    try:
        meta_service = MetaModelService(base_models_dir=cfg.get('models_base_path', 'training'), strategy=strategy_name)
    except Exception:
        meta_service = None
    ModelStrategy.meta_service = meta_service
    ModelStrategy.base_qty = int(base_qty)
    stats = bt.run(
        threshold=threshold,
        exit_threshold=exit_threshold,
        tp=tp,
        sl=sl,
        max_hold=max_hold,
    )
    # Plot and save report (backtesting.py uses Bokeh; it will write to filename)
    os.makedirs(report_dir, exist_ok=True)
    ts = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    # Include strategy name in filenames for easier comparisons across models
    safe_strategy = str(strategy_name)
    out_path = os.path.join(report_dir, f"{safe_strategy}_{symbol}_{interval}_{ts}.html")
    try:
        bt.plot(open_browser=False, filename=out_path)
        print(f"[BACKTEST] Report saved: {out_path}")
    except Exception as e:
        print(f"[BACKTEST] Failed to save HTML report: {e}")
    # Save trades and equity curve if available
    try:
        trades = getattr(stats, '_trades', None)
        eq = getattr(stats, '_equity_curve', None)
        if trades is None and isinstance(stats, (dict, pd.Series)) and '_trades' in stats:
            trades = stats['_trades']
        if eq is None and isinstance(stats, (dict, pd.Series)) and '_equity_curve' in stats:
            eq = stats['_equity_curve']
        if isinstance(trades, pd.DataFrame):
            trades_path = os.path.join(report_dir, f"{safe_strategy}_{symbol}_{interval}_{ts}_trades.csv")
            trades.to_csv(trades_path, index=False)
            print(f"[BACKTEST] Trades saved: {trades_path}")
        if isinstance(eq, pd.DataFrame):
            eq_path = os.path.join(report_dir, f"{safe_strategy}_{symbol}_{interval}_{ts}_equity.csv")
            eq.to_csv(eq_path, index=True)
            print(f"[BACKTEST] Equity curve saved: {eq_path}")
    except Exception as e:
        print(f"[BACKTEST] Failed to export trades/equity: {e}")
    return {'symbol': symbol, 'interval': interval, 'stats': stats, 'report': out_path}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='Path to YAML config (reuses provider and feature flags)')
    ap.add_argument('--strategy', default='day_trading', help='Strategy name under training/')
    ap.add_argument('--symbols', required=True, help='Comma-separated symbols')
    ap.add_argument('--start', required=True)
    ap.add_argument('--end', required=True)
    ap.add_argument('--threshold', type=float, default=0.6)
    ap.add_argument('--exit-threshold', type=float, default=0.4)
    ap.add_argument('--tp', type=float, default=0.02)
    ap.add_argument('--sl', type=float, default=0.01)
    ap.add_argument('--cash', type=float, default=100000)
    ap.add_argument('--commission', type=float, default=0.0005)
    ap.add_argument('--interval', type=str, default=None, help='Override interval (defaults to config interval)')
    ap.add_argument('--max-hold', type=int, default=0)
    ap.add_argument('--base-qty', type=int, default=1, help='Base order size')
    args = ap.parse_args()

    # Meta overrides removed; use config defaults

    symbols = [s.strip() for s in args.symbols.split(',') if s.strip()]
    results = []
    for sym in symbols:
        res = run_one(
            symbol=sym,
            cfg_path=args.config,
            strategy_name=args.strategy,
            start=args.start,
            end=args.end,
            threshold=args.threshold,
            exit_threshold=args.exit_threshold,
            tp=args.tp,
            sl=args.sl,
            cash=args.cash,
            commission=args.commission,
            interval_override=args.interval,
            max_hold=args.max_hold,
            base_qty=args.base_qty,
        )
        print({k: (v if k != 'stats' else '...') for k, v in res.items()})
        results.append(res)

if __name__ == '__main__':
    main()
