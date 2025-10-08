"""Meta Labeling Model Service
Provides training and inference for secondary (meta) model that evaluates
primary model trade candidates.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple
import os
import json
import datetime as dt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.base import BaseEstimator

from config_manager import (
    is_meta_enabled,
    get_meta_mode,
    get_meta_probability_threshold,
    get_meta_min_events,
    get_meta_retrain_days,
    get_meta_sizing_bounds,
    get_meta_primary_conf_req,
    get_meta_feature_config,
    get_meta_model_subdir,
)

META_MODEL_FILENAME = "meta_model.pkl"
META_METADATA_FILENAME = "meta_metadata.json"

@dataclass
class MetaModelMetadata:
    symbol: str
    created_at: dt.datetime
    version: int
    samples: int
    positive_rate: float
    mode: str
    features: List[str]
    performance: Dict[str, float]

class MetaModelService:
    def __init__(self, base_models_dir: str = "training", strategy: Optional[str] = None):
        self.base_dir = base_models_dir
        self.strategy = strategy
        # Place meta models under models/<strategy>/meta_models if strategy provided; fallback to legacy path otherwise
        if strategy:
            self.meta_dir = os.path.join(base_models_dir, strategy, get_meta_model_subdir())
        else:
            self.meta_dir = os.path.join(base_models_dir, get_meta_model_subdir())
        os.makedirs(self.meta_dir, exist_ok=True)
        self._models: Dict[str, BaseEstimator] = {}
        self._meta: Dict[str, MetaModelMetadata] = {}
        # Attempt eager load of existing meta models
        self._load_existing_models()

    # ---------- Persistence ----------
    def _symbol_dir(self, symbol: str) -> str:
        d = os.path.join(self.meta_dir, symbol)
        os.makedirs(d, exist_ok=True)
        return d

    def save(self, symbol: str):
        model = self._models.get(symbol)
        meta = self._meta.get(symbol)
        if model is None or meta is None:
            return
        sym_dir = self._symbol_dir(symbol)
        model_path = os.path.join(sym_dir, META_MODEL_FILENAME)
        meta_path = os.path.join(sym_dir, META_METADATA_FILENAME)
        try:
            import pickle
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            with open(meta_path, 'w') as f:
                json.dump({
                    'symbol': meta.symbol,
                    'created_at': meta.created_at.isoformat(),
                    'version': meta.version,
                    'samples': meta.samples,
                    'positive_rate': meta.positive_rate,
                    'mode': meta.mode,
                    'features': meta.features,
                    'performance': meta.performance
                }, f, indent=2)
        except Exception as e:
            print(f"[META] Save failed for {symbol}: {e}")

    def load(self, symbol: str):
        sym_dir = self._symbol_dir(symbol)
        model_path = os.path.join(sym_dir, META_MODEL_FILENAME)
        meta_path = os.path.join(sym_dir, META_METADATA_FILENAME)
        if not os.path.exists(model_path) or not os.path.exists(meta_path):
            return
        try:
            import pickle
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            with open(meta_path, 'r') as f:
                meta_dict = json.load(f)
            meta = MetaModelMetadata(
                symbol=meta_dict['symbol'],
                created_at=dt.datetime.fromisoformat(meta_dict['created_at']),
                version=meta_dict['version'],
                samples=meta_dict['samples'],
                positive_rate=meta_dict['positive_rate'],
                mode=meta_dict['mode'],
                features=meta_dict['features'],
                performance=meta_dict['performance']
            )
            self._models[symbol] = model
            self._meta[symbol] = meta
        except Exception as e:
            print(f"[META] Load failed for {symbol}: {e}")

    def _load_existing_models(self):
        try:
            for symbol in os.listdir(self.meta_dir):
                sym_path = os.path.join(self.meta_dir, symbol)
                if os.path.isdir(sym_path):
                    self.load(symbol)
        except Exception:
            return

    # ---------- Feature Construction ----------
    def build_meta_features(self, decisions: pd.DataFrame, feature_cfg: Optional[Dict[str, bool]] = None) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
        """Build meta features from a historical decisions DataFrame.
        Expected columns in decisions:
          ['symbol','action','confidence','strength','entry_price','outcome_label','primary_timestamp', ...]
        outcome_label is 1 for profitable, 0 for not (derived from TBM events).
        """
        if feature_cfg is None:
            feature_cfg = get_meta_feature_config()
        rows = []
        for _, row in decisions.iterrows():
            if row.get('action') not in ('BUY','SELL'):
                continue
            feat: Dict[str, Any] = {}
            if feature_cfg.get('include_primary_confidence', True):
                feat['primary_confidence'] = row.get('confidence', 0.0)
            if feature_cfg.get('include_strength', True):
                feat['signal_strength'] = row.get('strength', row.get('confidence', 0.0))
            if feature_cfg.get('include_indicator_agreement', True):
                feat['indicator_agreement'] = row.get('indicator_agreement', 0)
            if feature_cfg.get('include_volatility_features', True):
                feat['recent_volatility'] = row.get('recent_volatility', 0.0)
            # New: include market drawdown if available
            if feature_cfg.get('include_market_drawdown', False):
                feat['drawdown_spy'] = row.get('drawdown_spy', row.get('drawdown_60_spy', 0.0))
                feat['drawdown_qqq'] = row.get('drawdown_qqq', row.get('drawdown_60_qqq', 0.0))
            if feature_cfg.get('include_market_regime', True):
                feat['market_regime_score'] = row.get('market_regime_score', 0.0)
            # New: include market correlation (symbol vs SPY) if available
            if feature_cfg.get('include_market_correlation', False):
                # Try to read any symbol_spy_corr_{window} column if present
                corr_val = None
                for k, v in row.items():
                    if isinstance(k, str) and k.startswith('symbol_spy_corr_'):
                        corr_val = v
                        break
                feat['symbol_spy_corr'] = float(corr_val) if corr_val is not None else float(row.get('symbol_spy_corr', 0.0))
            # Optional: VIX level and changes
            if feature_cfg.get('include_vix_features', False):
                feat['vix_level'] = row.get('vix_level', 0.0)
                # Include any vix_change_* columns found
                for k, v in row.items():
                    if isinstance(k, str) and k.startswith('vix_change_'):
                        try:
                            feat[k] = float(v)
                        except Exception:
                            pass
            # Optional: credit spread features
            if feature_cfg.get('include_credit_spread', False):
                for k, v in row.items():
                    if isinstance(k, str) and k.startswith('credit_spread_ret_'):
                        try:
                            feat[k] = float(v)
                        except Exception:
                            pass
            # Optional: ADV change features
            if feature_cfg.get('include_adv_change', False):
                for k, v in row.items():
                    if isinstance(k, str) and k.startswith('adv_change_'):
                        try:
                            feat[k] = float(v)
                        except Exception:
                            pass
            if feature_cfg.get('include_time_features', True):
                ts = row.get('primary_timestamp')
                if isinstance(ts, str):
                    try:
                        ts = dt.datetime.fromisoformat(ts)
                    except Exception:
                        ts = None
                if isinstance(ts, dt.datetime):
                    feat['day_of_week'] = ts.weekday()
                    feat['month'] = ts.month
                else:
                    feat['day_of_week'] = 0
                    feat['month'] = 0
            feat['is_buy'] = 1 if row.get('action') == 'BUY' else 0
            # Outcome label
            label = row.get('outcome_label')
            if label is None:
                continue
            # Ensure binary 0/1 label (TBM may produce -1/0/1)
            try:
                lv = int(label)
            except Exception:
                try:
                    lv = int(float(label))
                except Exception:
                    lv = 0
            feat['label'] = 1 if lv > 0 else 0
            rows.append(feat)
        if not rows:
            return pd.DataFrame(), pd.Series(dtype=int), []
        df = pd.DataFrame(rows)
        y = df.pop('label')
        features = list(df.columns)
        return df, y, features

    # ---------- Training ----------
    def train(self, symbol: str, decisions: pd.DataFrame) -> Optional[MetaModelMetadata]:
        if not is_meta_enabled():
            return None
        mode = get_meta_mode()
        min_events = get_meta_min_events()
        df, y, features = self.build_meta_features(decisions)
        if df.empty or len(df) < min_events:
            return None
        model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42, class_weight='balanced')
        model.fit(df.values, y.values)
        preds = model.predict(df.values)
        prec = precision_score(y, preds, zero_division=0)
        rec = recall_score(y, preds, zero_division=0)
        f1 = f1_score(y, preds, zero_division=0)
        meta = MetaModelMetadata(
            symbol=symbol,
            created_at=dt.datetime.utcnow(),
            version=int(dt.datetime.utcnow().timestamp()),
            samples=len(df),
            positive_rate=float(y.mean()),
            mode=mode,
            features=features,
            performance={'precision':prec,'recall':rec,'f1':f1}
        )
        self._models[symbol] = model
        self._meta[symbol] = meta
        self.save(symbol)
        return meta

    # ---------- Inference ----------
    def predict(self, symbol: str, feature_row: Dict[str, Any]) -> Optional[float]:
        model = self._models.get(symbol)
        if model is None:
            return None
        meta = self._meta.get(symbol)
        if not meta:
            return None
        # Align feature vector
        fv = []
        for name in meta.features:
            fv.append(feature_row.get(name, 0.0))
        proba = None
        if hasattr(model, 'predict_proba'):
            try:
                proba = model.predict_proba([fv])[0][1]
            except Exception:
                proba = None
        if proba is None:
            # Fallback: decision_function or raw predict
            try:
                raw = model.predict([fv])[0]
                proba = float(raw)
            except Exception:
                proba = None
        return float(proba) if proba is not None else None

    def should_filter(self, meta_prob: Optional[float]) -> bool:
        if meta_prob is None:
            return False
        threshold = get_meta_probability_threshold()
        return meta_prob < threshold

    def scale_quantity(self, base_qty: int, meta_prob: Optional[float]) -> int:
        if meta_prob is None:
            return base_qty
        bounds = get_meta_sizing_bounds()
        scale = meta_prob
        scale = max(bounds['min_scale'], min(bounds['max_scale'], scale))
        return max(int(round(base_qty * scale)), 1)

# NOTE: Integration points (to be wired):
# - During decision making, gather meta feature snapshot and call MetaModelService.predict.
# - Adjust Decision.meta_probability, meta_filter_pass, meta_mode accordingly.
# - Apply gating or sizing behavior based on config.
