"""Market analysis utilities

This module builds market-context features (SPY/QQQ/sector) and attaches them
to a decisions DataFrame for use by primary or meta models.

Key outputs added to decisions when using `attach_market_features`:
- market_regime_score: Composite regime signal from SPY/QQQ (z-scored returns/trend, penalized by volatility)
- recent_volatility: Recent market volatility proxy (SPY 20d vol fallback to QQQ)
- drawdown_60_{spy,qqq}: 60-day drawdown for sanity checks or gating
- symbol_spy_corr_60: Rolling 60-period correlation between symbol and SPY (if symbol prices provided)
Optional indices:
- VIX: vix_level and vix_change_{w}
- Credit spread proxy (HYG vs LQD): credit_spread_ret_{w} = ret_w(HYG) - ret_w(LQD)
- Liquidity proxy (ADV changes): adv_change_{w} from an ADV time series

Assumptions:
- DataFrames use columns: ['timestamp', 'close'] for price series
- `decisions` has a 'primary_timestamp' column that aligns to the market bar timestamps

All merges are time-aware using merge_asof(direction='backward') to avoid lookahead.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


# ---------------------------- Helpers ----------------------------
def _require_columns(df: pd.DataFrame, cols: Sequence[str], name: str = "DataFrame"):
	missing = [c for c in cols if c not in df.columns]
	if missing:
		raise ValueError(f"{name} missing required columns: {missing}")


def _prep_price_df(df: pd.DataFrame) -> pd.DataFrame:
	"""Return a sorted copy with canonical column names: ['timestamp','close'].
	Allows input with alternative price columns if 'close' exists; raises otherwise.
	"""
	_require_columns(df, ["timestamp", "close"], name="price df")
	out = df.copy()
	# Ensure timestamp is datetime64[ns]
	out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
	out = out.loc[:, ["timestamp", "close"]].sort_values("timestamp").dropna(subset=["timestamp"]) 
	return out


def _zscore_rolling(s: pd.Series, window: int = 252, min_periods: int = 60) -> pd.Series:
	mean = s.rolling(window, min_periods=min_periods).mean()
	std = s.rolling(window, min_periods=min_periods).std()
	return (s - mean) / (std.replace(0, np.nan) + 1e-9)


# ---------------------- Feature Construction ---------------------
def market_features_from_index(
	df: pd.DataFrame,
	ret_windows: Iterable[int] = (5, 20, 60),
	vol_window: int = 20,
	fast_ma: int = 50,
	slow_ma: int = 200,
	drawdown_window: int = 60,
) -> pd.DataFrame:
	"""Compute basic market features from an index ETF price series.

	Parameters
	- df: DataFrame with ['timestamp','close']
	- ret_windows: rolling return horizons (in bars)
	- vol_window: realized volatility window (on 1-bar returns), annualized with sqrt(252)
	- fast_ma, slow_ma: moving averages for trend measures
	- drawdown_window: rolling window to compute drawdown from recent high

	Returns DataFrame with ['timestamp', 'ret_5', 'ret_20', 'ret_60', 'vol_20', 'ma_50', 'ma_200',
	'ma_spread', 'drawdown_60'] (names reflect parameter values).
	"""
	p = _prep_price_df(df)
	out = p.copy()
	out["ret_1"] = out["close"].pct_change()
	for w in ret_windows:
		out[f"ret_{w}"] = out["close"].pct_change(w)
	out[f"vol_{vol_window}"] = out["ret_1"].rolling(vol_window).std() * np.sqrt(252)
	out[f"ma_{fast_ma}"] = out["close"].rolling(fast_ma).mean()
	out[f"ma_{slow_ma}"] = out["close"].rolling(slow_ma).mean()
	out["ma_spread"] = out[f"ma_{fast_ma}"] - out[f"ma_{slow_ma}"]
	roll_high = out["close"].rolling(drawdown_window).max()
	out[f"drawdown_{drawdown_window}"] = (out["close"] / roll_high) - 1.0
	keep_cols = [
		"timestamp",
		*[f"ret_{w}" for w in ret_windows],
		f"vol_{vol_window}",
		f"ma_{fast_ma}",
		f"ma_{slow_ma}",
		"ma_spread",
		f"drawdown_{drawdown_window}",
	]
	return out.loc[:, keep_cols]


def vix_features(
	vix_prices: pd.DataFrame,
	*,
	change_windows: Iterable[int] = (1, 5, 20),
) -> pd.DataFrame:
	"""Build VIX features: level and multi-horizon changes.

	Expects ['timestamp','close'] where 'close' is the VIX level. Adds columns:
	- vix_level
	- vix_change_{w} = pct_change(w) on level
	"""
	v = _prep_price_df(vix_prices).copy()
	v = v.sort_values('timestamp')
	v['vix_level'] = v['close']
	for w in change_windows:
		v[f'vix_change_{int(w)}'] = v['vix_level'].pct_change(int(w))
	keep = ['timestamp', 'vix_level'] + [f'vix_change_{int(w)}' for w in change_windows]
	return v[keep]


def credit_spread_features(
	hyg_prices: pd.DataFrame,
	lqd_prices: pd.DataFrame,
	*,
	ret_windows: Iterable[int] = (5, 20),
) -> pd.DataFrame:
	"""Credit spread proxy using relative performance of HYG vs LQD.

	For each window w, credit_spread_ret_{w} = ret_w(HYG) - ret_w(LQD).
	Returns ['timestamp', 'credit_spread_ret_{w}', ...].
	"""
	hyg = _prep_price_df(hyg_prices)
	lqd = _prep_price_df(lqd_prices)
	h = hyg.copy().sort_values('timestamp')
	l = lqd.copy().sort_values('timestamp')
	for w in ret_windows:
		h[f'ret_{int(w)}'] = h['close'].pct_change(int(w))
		l[f'ret_{int(w)}'] = l['close'].pct_change(int(w))
	merged = h.merge(l, on='timestamp', how='inner', suffixes=('_hyg', '_lqd'))
	out = pd.DataFrame({'timestamp': merged['timestamp']})
	for w in ret_windows:
		out[f'credit_spread_ret_{int(w)}'] = merged[f'ret_{int(w)}_hyg'] - merged[f'ret_{int(w)}_lqd']
	return out


def adv_change_features(
	adv_df: pd.DataFrame,
	*,
	value_col: Optional[str] = None,
	change_windows: Iterable[int] = (5, 20),
) -> pd.DataFrame:
	"""Liquidity proxy from ADV (Average Daily Volume) changes.

	Expects a DataFrame with ['timestamp', '<value_col>'] where value_col is ADV or 'volume'.
	Adds adv_change_{w} = pct_change(w).
	"""
	if value_col is None:
		if 'adv' in adv_df.columns:
			value_col = 'adv'
		elif 'volume' in adv_df.columns:
			value_col = 'volume'
		else:
			raise ValueError("adv_df must contain either 'adv' or 'volume' column, or specify value_col explicitly.")
	_require_columns(adv_df, ['timestamp', value_col], name='adv_df')
	a = adv_df.loc[:, ['timestamp', value_col]].copy().sort_values('timestamp')
	for w in change_windows:
		a[f'adv_change_{int(w)}'] = a[value_col].pct_change(int(w))
	keep = ['timestamp'] + [f'adv_change_{int(w)}' for w in change_windows]
	return a[keep]


def build_market_regime(
	spy_feats: pd.DataFrame,
	qqq_feats: pd.DataFrame,
	*,
	# Which return windows to include in the regime score; will select columns 'ret_{w}'.
	ret_windows_for_regime: Optional[Iterable[int]] = (5, 20),
	# Column name to use for trend; defaults to 'ma_spread'.
	trend_col: str = "ma_spread",
	# Optionally specify volatility and drawdown column names explicitly (one per frame);
	# when None, they are auto-detected as the first column starting with 'vol_'/'drawdown_'.
	vol_cols: Optional[Tuple[str, str]] = None,
	drawdown_cols: Optional[Tuple[str, str]] = None,
	# Z-score configuration
	z_window: int = 252,
	z_min_periods: int = 60,
	# Weights for components. If not provided, defaults are used.
	# For returns, you can pass ret_weights keyed by window size, e.g., {5:0.5, 20:0.5}.
	weights: Optional[Dict[str, float]] = None,
	ret_weights: Optional[Dict[int, float]] = None,
) -> pd.DataFrame:
	"""Create a composite market regime score from SPY and QQQ features.

	Default regime formula (weighted): sum_w{ w_ret * [z(ret_w_spy)+z(ret_w_qqq)] } + w_trend*[z(trend_spy)+z(trend_qqq)] - w_vol*[z(vol_spy)+z(vol_qqq)].
	Returns DataFrame with ['timestamp','market_regime_score','vol_spy','vol_qqq','drawdown_spy','drawdown_qqq'].
	"""
	s = spy_feats.copy().sort_values("timestamp").reset_index(drop=True)
	q = qqq_feats.copy().sort_values("timestamp").reset_index(drop=True)

	# Infer column names or use provided
	if vol_cols is None:
		vol_col_spy = next((c for c in s.columns if c.startswith("vol_")), None)
		vol_col_qqq = next((c for c in q.columns if c.startswith("vol_")), None)
	else:
		vol_col_spy, vol_col_qqq = vol_cols
	if drawdown_cols is None:
		dd_col_spy = next((c for c in s.columns if c.startswith("drawdown_")), None)
		dd_col_qqq = next((c for c in q.columns if c.startswith("drawdown_")), None)
	else:
		dd_col_spy, dd_col_qqq = drawdown_cols
	if vol_col_spy is None or vol_col_qqq is None:
		raise ValueError("spy_feats/qqq_feats must include a 'vol_*' column. Use market_features_from_index().")
	if dd_col_spy is None or dd_col_qqq is None:
		raise ValueError("spy_feats/qqq_feats must include a 'drawdown_*' column. Use market_features_from_index().")

	merged = s.merge(q, on="timestamp", how="inner", suffixes=("_spy", "_qqq"))

	def z(x: pd.Series) -> pd.Series:
		return _zscore_rolling(x, window=z_window, min_periods=z_min_periods)

	# Returns: dynamically include windows
	ret_cols_available = sorted({
		int(c.split("ret_")[1].split("_")[0])
		for c in merged.columns if c.startswith("ret_") and (c.endswith("_spy") or c.endswith("_qqq"))
	})
	if ret_windows_for_regime is None:
		ret_windows_for_regime = ret_cols_available
	missing = [w for w in ret_windows_for_regime if f"ret_{w}_spy" not in merged.columns or f"ret_{w}_qqq" not in merged.columns]
	if missing:
		raise ValueError(f"Missing return windows in features: {missing}. Ensure market_features_from_index generated these.")
	# Trend
	trend_spy_col = f"{trend_col}_spy"
	trend_qqq_col = f"{trend_col}_qqq"
	if trend_spy_col not in merged.columns or trend_qqq_col not in merged.columns:
		raise ValueError(f"Missing trend columns '{trend_col}'. Ensure inputs included '{trend_col}'.")

	# Component z-scores
	z_trend = z(merged[trend_spy_col]) + z(merged[trend_qqq_col])
	z_vol = z(merged[f"{vol_col_spy}_spy"]) + z(merged[f"{vol_col_qqq}_qqq"])  # penalize high vol

	# Weights
	if weights is None:
		weights = {"trend": 0.40, "vol_penalty": 0.25}
	# Return component weights: equal if not specified
	if ret_weights is None:
		n = max(len(list(ret_windows_for_regime)), 1)
		ret_weights = {int(w): 1.0 / n for w in ret_windows_for_regime}

	# Sum over selected return windows
	regime_ret = None
	for w in ret_windows_for_regime:
		comp = z(merged[f"ret_{int(w)}_spy"]) + z(merged[f"ret_{int(w)}_qqq"]) 
		weighted = ret_weights.get(int(w), 0.0) * comp
		regime_ret = weighted if regime_ret is None else (regime_ret + weighted)

	regime = (regime_ret if regime_ret is not None else 0.0) 
	regime = regime + weights.get("trend", 0.40) * z_trend - weights.get("vol_penalty", 0.25) * z_vol

	out = pd.DataFrame(
		{
			"timestamp": merged["timestamp"],
			"market_regime_score": regime,
			f"{vol_col_spy}": merged[f"{vol_col_spy}_spy"],
			f"{vol_col_qqq}": merged[f"{vol_col_qqq}_qqq"],
			f"{dd_col_spy}": merged[f"{dd_col_spy}_spy"],
			f"{dd_col_qqq}": merged[f"{dd_col_qqq}_qqq"],
		}
	)
	# Standardize column names for downstream mapping
	out = out.rename(
		columns={
			vol_col_spy: "vol_spy",
			vol_col_qqq: "vol_qqq",
			dd_col_spy: "drawdown_spy",
			dd_col_qqq: "drawdown_qqq",
		}
	)
	return out


def rolling_symbol_market_corr(
	symbol_df: pd.DataFrame,
	market_df: pd.DataFrame,
	window: int = 60,
) -> pd.DataFrame:
	"""Compute rolling correlation of symbol returns vs market returns, aligned by timestamp.

	Returns DataFrame with ['timestamp','symbol_market_corr_{window}'].
	"""
	sym = _prep_price_df(symbol_df)
	mkt = _prep_price_df(market_df)
	sym["ret_1"] = sym["close"].pct_change()
	mkt["ret_1"] = mkt["close"].pct_change()
	# Align on timestamp
	merged = sym.merge(mkt, on="timestamp", how="inner", suffixes=("_sym", "_mkt"))
	merged = merged.sort_values("timestamp")
	# Rolling corr between two aligned Series
	corr = (
		merged.set_index("timestamp")["ret_1_sym"].rolling(window).corr(
			merged.set_index("timestamp")["ret_1_mkt"]
		)
	)
	return corr.reset_index().rename(columns={"ret_1_sym": f"symbol_market_corr_{window}"})


# ----------------------- Attachment Pipeline ----------------------
def attach_market_features(
	decisions: pd.DataFrame,
	spy_prices: pd.DataFrame,
	qqq_prices: pd.DataFrame,
	*,
	symbol_prices: Optional[pd.DataFrame] = None,
	sector_prices: Optional[pd.DataFrame] = None,
	vix_prices: Optional[pd.DataFrame] = None,
	hyg_prices: Optional[pd.DataFrame] = None,
	lqd_prices: Optional[pd.DataFrame] = None,
	adv_df: Optional[pd.DataFrame] = None,
	ret_windows: Iterable[int] = (5, 20, 60),
	vol_window: int = 20,
	fast_ma: int = 50,
	slow_ma: int = 200,
	drawdown_window: int = 60,
	corr_window: int = 60,
	vix_change_windows: Iterable[int] = (1, 5, 20),
	credit_ret_windows: Iterable[int] = (5, 20),
	adv_change_windows: Iterable[int] = (5, 20),
	adv_value_col: Optional[str] = None,
	add_corr_alias: bool = True,
) -> pd.DataFrame:
	"""Attach market features to decisions using SPY/QQQ (and optional symbol/sector).

	The function performs:
	1) Build SPY/QQQ feature frames
	2) Build composite regime
	3) merge_asof onto decisions['primary_timestamp']
	4) Optionally compute rolling correlation of symbol vs SPY and attach

	Returns a copy of `decisions` with added columns used by MetaModelService:
	- market_regime_score
	- recent_volatility (from SPY vol, fallback QQQ)
	- drawdown_spy/drawdown_qqq (standardized names)
	- symbol_spy_corr_{corr_window} (if symbol_prices provided)
	- vix_level, vix_change_{w} (if vix_prices provided)
	- credit_spread_ret_{w} (if hyg_prices & lqd_prices provided)
	- adv_change_{w} (if adv_df provided)
	"""
	_require_columns(decisions, ["primary_timestamp"], name="decisions")
	spy_feats = market_features_from_index(
		spy_prices,
		ret_windows=ret_windows,
		vol_window=vol_window,
		fast_ma=fast_ma,
		slow_ma=slow_ma,
		drawdown_window=drawdown_window,
	)
	qqq_feats = market_features_from_index(
		qqq_prices,
		ret_windows=ret_windows,
		vol_window=vol_window,
		fast_ma=fast_ma,
		slow_ma=slow_ma,
		drawdown_window=drawdown_window,
	)

	regime = build_market_regime(spy_feats, qqq_feats)
	regime = regime.sort_values("timestamp")

	# Prepare decisions: ensure datetime for primary_timestamp
	dec = decisions.copy()
	dec["primary_timestamp"] = pd.to_datetime(dec["primary_timestamp"], errors="coerce")
	dec = dec.dropna(subset=["primary_timestamp"]).sort_values("primary_timestamp")
	dec = pd.merge_asof(
		dec,
		regime.rename(columns={"timestamp": "regime_ts"}).sort_values("regime_ts"),
		left_on="primary_timestamp",
		right_on="regime_ts",
		direction="backward",
	)

	# Map to expected feature names in MetaModelService
	# Ensure numeric type and avoid future downcasting warnings
	dec["market_regime_score"] = pd.to_numeric(dec["market_regime_score"], errors="coerce").fillna(0.0)
	# Prefer SPY vol, fallback to QQQ
	dec["recent_volatility"] = (
		dec.get("vol_spy", pd.Series(index=dec.index))
		.fillna(dec.get("vol_qqq", pd.Series(index=dec.index)))
		.fillna(0.0)
	)

	# Optional: symbol vs SPY correlation
	if symbol_prices is not None:
		try:
			corr_df = rolling_symbol_market_corr(symbol_prices, spy_prices, window=corr_window)
			corr_col_name = f"symbol_market_corr_{corr_window}"
			target_corr_col = f"symbol_spy_corr_{corr_window}"
			corr_df = corr_df.sort_values("timestamp").rename(columns={corr_col_name: target_corr_col})
			dec = pd.merge_asof(
				dec,
				corr_df.rename(columns={"timestamp": "corr_ts"}).sort_values("corr_ts"),
				left_on="primary_timestamp",
				right_on="corr_ts",
				direction="backward",
			)
			dec[target_corr_col] = dec[target_corr_col].fillna(0.0)
			if add_corr_alias:
				dec['symbol_spy_corr'] = dec[target_corr_col]
		except Exception:
			# Keep robust if correlation cannot be computed due to sparse data
			dec[f"symbol_spy_corr_{corr_window}"] = 0.0
			if add_corr_alias:
				dec['symbol_spy_corr'] = 0.0

	# Optional: sector features (treated like another market context) – attach drawdown/vol if given
	if sector_prices is not None:
		try:
			sector_feats = market_features_from_index(
				sector_prices,
				ret_windows=ret_windows,
				vol_window=vol_window,
				fast_ma=fast_ma,
				slow_ma=slow_ma,
				drawdown_window=drawdown_window,
			).rename(columns={
				f"vol_{vol_window}": "vol_sector",
				f"drawdown_{drawdown_window}": "drawdown_sector",
			})
			dec = pd.merge_asof(
				dec,
				sector_feats.rename(columns={"timestamp": "sector_ts"}).sort_values("sector_ts"),
				left_on="primary_timestamp",
				right_on="sector_ts",
				direction="backward",
			)
		except Exception:
			pass

	# Optional: VIX features
	if vix_prices is not None:
		try:
			vixf = vix_features(vix_prices, change_windows=vix_change_windows)
			dec = pd.merge_asof(
				dec,
				vixf.rename(columns={'timestamp': 'vix_ts'}).sort_values('vix_ts'),
				left_on='primary_timestamp',
				right_on='vix_ts',
				direction='backward',
			)
		except Exception:
			pass

	# Optional: Credit spread features (HYG vs LQD)
	if hyg_prices is not None and lqd_prices is not None:
		try:
			cs = credit_spread_features(hyg_prices, lqd_prices, ret_windows=credit_ret_windows)
			dec = pd.merge_asof(
				dec,
				cs.rename(columns={'timestamp': 'credit_ts'}).sort_values('credit_ts'),
				left_on='primary_timestamp',
				right_on='credit_ts',
				direction='backward',
			)
		except Exception:
			pass

	# Optional: Liquidity proxy (ADV changes)
	if adv_df is not None:
		try:
			advf = adv_change_features(adv_df, value_col=adv_value_col, change_windows=adv_change_windows)
			dec = pd.merge_asof(
				dec,
				advf.rename(columns={'timestamp': 'adv_ts'}).sort_values('adv_ts'),
				left_on='primary_timestamp',
				right_on='adv_ts',
				direction='backward',
			)
		except Exception:
			pass

	# Clean up helper TS columns if present
	dec = dec.drop(columns=[c for c in ["regime_ts", "corr_ts", "sector_ts", "vix_ts", "credit_ts", "adv_ts"] if c in dec.columns])

	# Backfill any remaining NaNs with safe defaults
	# Fill standard columns
	for c in [
		"market_regime_score",
		"recent_volatility",
		"drawdown_spy",
		"drawdown_qqq",
		f"symbol_spy_corr_{corr_window}",
		"vol_spy",
		"vol_qqq",
		"vol_sector",
		"drawdown_sector",
	]:
		if c in dec.columns:
			if dec[c].dtype == "O":
				dec[c] = pd.to_numeric(dec[c], errors="coerce").fillna(0.0)
			else:
				dec[c] = dec[c].fillna(0.0)

	# Fill dynamic optional families
	for prefix in ["vix_", "credit_spread_ret_", "adv_change_"]:
		for c in [col for col in dec.columns if isinstance(col, str) and col.startswith(prefix)]:
			if dec[c].dtype == "O":
				dec[c] = pd.to_numeric(dec[c], errors="coerce").fillna(0.0)
			else:
				dec[c] = dec[c].fillna(0.0)

	return dec


# ----------------------------- Gating -----------------------------
def gate_by_market(
	decisions: pd.DataFrame,
	*,
	regime_threshold: Optional[float] = None,
	max_drawdown: Optional[float] = None,
) -> pd.DataFrame:
	"""Add boolean gates based on market regime and drawdown thresholds.

	- regime_threshold: if set, gate_on_regime = market_regime_score >= threshold
	- max_drawdown: if set (negative number, e.g., -0.15), gate_on_drawdown = drawdown_spy >= max_drawdown

	Returns a copy with added columns: gate_on_regime, gate_on_drawdown, gate_all
	"""
	dec = decisions.copy()
	if regime_threshold is not None:
		dec["gate_on_regime"] = dec.get("market_regime_score", 0.0) >= float(regime_threshold)
	if max_drawdown is not None:
		draw_spy = dec.get("drawdown_spy", 0.0)
		dec["gate_on_drawdown"] = draw_spy >= float(max_drawdown)
	if "gate_on_regime" in dec.columns or "gate_on_drawdown" in dec.columns:
		terms = []
		if "gate_on_regime" in dec.columns:
			terms.append(dec["gate_on_regime"]) 
		if "gate_on_drawdown" in dec.columns:
			terms.append(dec["gate_on_drawdown"]) 
		dec["gate_all"] = np.logical_and.reduce(terms) if terms else True
	return dec

