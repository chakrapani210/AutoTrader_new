"""Model manager implementation (persistence, algorithm factory, prediction).

This refactored version now includes prediction utilities and model listing/deletion
that previously lived in the monolithic `enhanced_model_management.py` so that
other modular components (signal generator, training service) can depend solely
on this file.
"""
from __future__ import annotations
import os, json, pickle, datetime as dt
from typing import Dict, Tuple, Optional, List, Any
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
try:
    import lightgbm as lgb  # type: ignore
    LIGHTGBM_AVAILABLE = True
except Exception:
    LIGHTGBM_AVAILABLE = False
try:
    import xgboost as xgb  # type: ignore
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

from dataclasses import dataclass


class ModelStatus:
    TRAINED = "TRAINED"


@dataclass
class ModelMetadata:
    symbol: str
    version: str
    created_at: dt.datetime
    model_type: str
    performance_metrics: Dict[str, Any]
    feature_names: List[str]
    training_period: Tuple[dt.datetime, dt.datetime]
    config_snapshot: Dict[str, Any]
    file_path: str
    status: str = ModelStatus.TRAINED

    def to_dict(self) -> Dict[str, Any]:
        return {
            'symbol': self.symbol,
            'version': self.version,
            'created_at': self.created_at.isoformat(),
            'model_type': self.model_type,
            'performance_metrics': self.performance_metrics,
            'feature_names': self.feature_names,
            'training_period': (self.training_period[0].isoformat(), self.training_period[1].isoformat()),
            'config_snapshot': self.config_snapshot,
            'file_path': self.file_path,
            'status': self.status,
        }


@dataclass
class PredictionResult:
    predictions: Any
    confidence: float
    confidence_scores: List[float]
    model_version: str
    feature_importance: Optional[Dict[str, Any]]
    prediction_metadata: Dict[str, Any]

class EnhancedModelManager:
    def __init__(self, base_path: str = "training"):
        self.base_path = base_path
        # Default (legacy) directories; strategy-specific directories will be used in save/load
        self.models_dir = os.path.join(base_path, "models")
        self.metadata_dir = os.path.join(base_path, "metadata")
        os.makedirs(self.models_dir, exist_ok=True)
        os.makedirs(self.metadata_dir, exist_ok=True)
        self._model_cache: Dict[str, BaseEstimator] = {}
        self._metadata_cache: Dict[str, ModelMetadata] = {}

    def _strategy_dirs(self, strategy: str) -> Tuple[str, str]:
        """Return (models_dir, metadata_dir) for a given strategy; ensure they exist."""
        strat_base = os.path.join(self.base_path, strategy)
        models_dir = os.path.join(strat_base, "models")
        metadata_dir = os.path.join(strat_base, "metadata")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(metadata_dir, exist_ok=True)
        return models_dir, metadata_dir

    # Persistence -------------------------------------------------
    def save_model(self, strategy: str, symbol: str, model: BaseEstimator, metadata: ModelMetadata) -> str:
        """Save model and metadata to disk under the specified strategy and symbol, returns the model file path."""
        models_dir, metadata_dir = self._strategy_dirs(strategy)
        version = metadata.version if metadata.version and metadata.version != "1" else str(self._get_next_version(strategy, symbol))
        metadata.version = version

        cache_key = f"{strategy}:{symbol}_v{version}"
        model_filename = f"{symbol}_v{version}.pkl"
        model_path = os.path.join(models_dir, model_filename)
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        metadata.file_path = model_path
        metadata_path = os.path.join(metadata_dir, f"{symbol}_v{version}_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(metadata.to_dict(), f, default=str)
        self._model_cache[cache_key] = model
        self._metadata_cache[cache_key] = metadata
        print(f"[MODEL_SAVE] [{strategy}] Saved model {symbol} v{version}")
        return model_path

    def load_model(self, strategy: str, symbol: str, version: Optional[str] = None) -> Tuple[BaseEstimator, ModelMetadata]:
        models_dir, metadata_dir = self._strategy_dirs(strategy)
        if version is None:
            version = self._get_latest_version(strategy, symbol)
        cache_key = f"{strategy}:{symbol}_v{version}"
        if cache_key in self._model_cache:
            return self._model_cache[cache_key], self._metadata_cache[cache_key]
        model_files = [f for f in os.listdir(models_dir) if f.startswith(f"{symbol}_v{version}") and f.endswith('.pkl')]
        if not model_files:
            raise FileNotFoundError(f"No model found for {symbol} version {version}")
        model_path = os.path.join(models_dir, model_files[0])
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        meta_files = [f for f in os.listdir(metadata_dir) if f.startswith(f"{symbol}_v{version}") and f.endswith('_metadata.json')]
        if meta_files:
            with open(os.path.join(metadata_dir, meta_files[0]), 'r') as f:
                meta_dict = json.load(f)
            metadata = ModelMetadata(
                symbol=meta_dict['symbol'],
                version=meta_dict['version'],
                created_at=dt.datetime.fromisoformat(meta_dict['created_at']),
                model_type=meta_dict['model_type'],
                performance_metrics=meta_dict.get('performance_metrics', {}),
                feature_names=meta_dict.get('feature_names', []),
                training_period=(dt.datetime.fromisoformat(meta_dict['training_period'][0]),
                                 dt.datetime.fromisoformat(meta_dict['training_period'][1])) if meta_dict.get('training_period') else (dt.datetime.now(), dt.datetime.now()),
                config_snapshot=meta_dict.get('config_snapshot', {}),
                # Always reflect the actual on-disk location in case artifacts were moved
                file_path=model_path,
                status=ModelStatus.TRAINED
            )
        else:
            metadata = ModelMetadata(
                symbol=symbol,
                version=version,
                created_at=dt.datetime.now(),
                model_type=type(model).__name__,
                performance_metrics={},
                feature_names=[],
                training_period=(dt.datetime.now() - dt.timedelta(days=365), dt.datetime.now()),
                config_snapshot={},
                file_path=model_path
            )
        self._model_cache[cache_key] = model
        self._metadata_cache[cache_key] = metadata
        return model, metadata

    # Version helpers --------------------------------------------
    def _get_next_version(self, strategy: str, symbol: str) -> int:
        _, metadata_dir = self._strategy_dirs(strategy)
        existing = [f for f in os.listdir(metadata_dir) if f.startswith(f"{symbol}_v")]
        versions = []
        for f in existing:
            try:
                part = f.split('_v')[1].split('_')[0]
                versions.append(int(part))
            except Exception:
                continue
        return max(versions) + 1 if versions else 1

    def _get_latest_version(self, strategy: str, symbol: str) -> str:
        _, metadata_dir = self._strategy_dirs(strategy)
        existing = [f for f in os.listdir(metadata_dir) if f.startswith(f"{symbol}_v")]
        versions = []
        for f in existing:
            try:
                part = f.split('_v')[1].split('_')[0]
                versions.append(int(part))
            except Exception:
                continue
        if not versions:
            raise FileNotFoundError(f"No models found for symbol {symbol}")
        return str(max(versions))

    # Algorithm factory -----------------------------------------
    def _create_model(self, algorithm: str, **params) -> BaseEstimator:
        algo = algorithm.lower()
        default_params = {
            'random_state': params.get('random_state', 42),
            'n_jobs': params.get('n_jobs', -1)
        }
        if algo in ['decisiontree', 'dt']:
            return DecisionTreeClassifier(
                max_depth=params.get('max_depth', 5),
                min_samples_split=params.get('min_samples_split', 20),
                min_samples_leaf=params.get('min_samples_leaf', 10),
                random_state=default_params['random_state']
            )
        if algo in ['randomforest', 'rf']:
            return RandomForestClassifier(
                n_estimators=params.get('n_estimators', 100),
                max_depth=params.get('max_depth', 5),
                min_samples_split=params.get('min_samples_split', 20),
                min_samples_leaf=params.get('min_samples_leaf', 10),
                random_state=default_params['random_state'],
                n_jobs=default_params['n_jobs']
            )
        if algo in ['xgboost', 'xgb']:
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost not available. Install with: pip install xgboost")
            return xgb.XGBClassifier(
                n_estimators=params.get('n_estimators', 100),
                max_depth=params.get('max_depth', 6),
                learning_rate=params.get('learning_rate', 0.1),
                subsample=params.get('subsample', 0.8),
                colsample_bytree=params.get('colsample_bytree', 0.8),
                reg_alpha=params.get('reg_alpha', 0.1),
                reg_lambda=params.get('reg_lambda', 1.0),
                random_state=default_params['random_state'],
                n_jobs=default_params['n_jobs'],
                eval_metric='logloss',
                use_label_encoder=False
            )
        if algo in ['lightgbm', 'lgb']:
            if not LIGHTGBM_AVAILABLE:
                raise ImportError("LightGBM not available. Install with: pip install lightgbm")
            return lgb.LGBMClassifier(
                n_estimators=params.get('n_estimators', 100),
                max_depth=params.get('max_depth', 6),
                learning_rate=params.get('learning_rate', 0.1),
                num_leaves=params.get('num_leaves', 31),
                subsample=params.get('subsample', 0.8),
                colsample_bytree=params.get('colsample_bytree', 0.8),
                reg_alpha=params.get('reg_alpha', 0.1),
                reg_lambda=params.get('reg_lambda', 1.0),
                # Additional useful params for class imbalance and regularization
                is_unbalance=params.get('is_unbalance', False),
                scale_pos_weight=params.get('scale_pos_weight', None),
                class_weight=params.get('class_weight', None),
                min_child_samples=params.get('min_child_samples', 20),
                min_split_gain=params.get('min_split_gain', 0.0),
                subsample_freq=params.get('subsample_freq', 0),
                random_state=default_params['random_state'],
                n_jobs=default_params['n_jobs'],
                verbose=-1
            )
        if algo in ['svm', 'svc']:
            return SVC(
                C=params.get('C', 1.0),
                kernel=params.get('kernel', 'rbf'),
                gamma=params.get('gamma', 'scale'),
                probability=True,
                random_state=default_params['random_state']
            )
        """ if algo in ['neuralnetwork', 'mlp', 'nn']:
            return MLPClassifier(
                hidden_layer_sizes=params.get('hidden_layer_sizes', (100, 50)),
                activation=params.get('activation', 'relu'),
                solver=params.get('solver', 'adam'),
                alpha=params.get('alpha', 0.001),
                learning_rate=params.get('learning_rate', 'constant'),
                max_iter=params.get('max_iter', 500),
                random_state=default_params['random_state']
            ) """
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    # Public alias for backward compatibility
    def create_algorithm_instance(self, algorithm: str, **params) -> BaseEstimator:
        return self._create_model(algorithm, **params)

    # Prediction & metadata utilities ---------------------------
    def predict(self, symbol: str, features: np.ndarray, version: Optional[str] = None) -> PredictionResult:
        """Run inference on a model for the given symbol.

        Validates feature dimensionality against stored metadata (when available)
        and returns a structured PredictionResult including optional per-feature
        importance metrics where the underlying estimator supports them.
        """
        model, metadata = self.load_model(symbol, version)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        expected = len(metadata.feature_names) if metadata.feature_names else features.shape[1]
        if features.shape[1] != expected:
            raise ValueError(f"Feature mismatch: expected {expected}, got {features.shape[1]}")
        try:
            preds = model.predict(features)
            proba = None
            if hasattr(model, 'predict_proba'):
                try:
                    proba = model.predict_proba(features)
                except Exception:
                    proba = None
            confidence_scores = self._calculate_confidence_scores(preds, proba)
            overall_conf = float(np.mean(confidence_scores)) if confidence_scores else 0.0
            return PredictionResult(
                predictions=preds,
                confidence=overall_conf,
                confidence_scores=confidence_scores,
                model_version=metadata.version,
                feature_importance=self._get_feature_importance(model, metadata.feature_names),
                prediction_metadata={
                    'model_type': metadata.model_type,
                    'prediction_timestamp': dt.datetime.now().isoformat(),
                    'feature_count': features.shape[1],
                    'sample_count': features.shape[0],
                    'has_probabilities': proba is not None,
                    'confidence_scores': confidence_scores
                }
            )
        except Exception as e:
            raise RuntimeError(f"Prediction failed for {symbol}: {e}") from e

    def list_models(self, symbol: Optional[str] = None) -> List[ModelMetadata]:
        models: List[ModelMetadata] = []
        if symbol:
            # Gather only for symbol
            for metadata_file in os.listdir(self.metadata_dir):
                if metadata_file.startswith(f"{symbol}_v") and metadata_file.endswith('_metadata.json'):
                    path = os.path.join(self.metadata_dir, metadata_file)
                    try:
                        with open(path, 'r') as f:
                            md = json.load(f)
                        # created_at may be string
                        if isinstance(md.get('created_at'), str):
                            md['created_at'] = dt.datetime.fromisoformat(md['created_at'])
                        models.append(ModelMetadata(**md))
                    except Exception:
                        continue
        else:
            for metadata_file in os.listdir(self.metadata_dir):
                if metadata_file.endswith('_metadata.json'):
                    path = os.path.join(self.metadata_dir, metadata_file)
                    try:
                        with open(path, 'r') as f:
                            md = json.load(f)
                        if isinstance(md.get('created_at'), str):
                            md['created_at'] = dt.datetime.fromisoformat(md['created_at'])
                        models.append(ModelMetadata(**md))
                    except Exception:
                        continue
        models.sort(key=lambda m: m.created_at, reverse=True)
        return models

    def delete_model(self, symbol: str, version: str) -> bool:
        try:
            cache_key = f"{symbol}_v{version}"
            self._model_cache.pop(cache_key, None)
            self._metadata_cache.pop(cache_key, None)
            # Delete model file
            model_files = [f for f in os.listdir(self.models_dir) if f.startswith(f"{symbol}_v{version}") and f.endswith('.pkl')]
            for mf in model_files:
                try:
                    os.remove(os.path.join(self.models_dir, mf))
                except Exception:
                    pass
            # Delete metadata file
            meta_files = [f for f in os.listdir(self.metadata_dir) if f.startswith(f"{symbol}_v{version}") and f.endswith('_metadata.json')]
            for mf in meta_files:
                try:
                    os.remove(os.path.join(self.metadata_dir, mf))
                except Exception:
                    pass
            print(f"[MODEL_DELETE] Deleted model {symbol} v{version}")
            return True
        except Exception as e:
            print(f"[MODEL_DELETE] Failed for {symbol} v{version}: {e}")
            return False

    # Helper calculations ---------------------------------------
    def _calculate_confidence_scores(self, predictions: np.ndarray, probabilities: Optional[np.ndarray]) -> List[float]:
        if probabilities is not None:
            return np.max(probabilities, axis=1).tolist()
        return [0.7 if p != 0 else 0.3 for p in predictions]

    def _get_feature_importance(self, model: BaseEstimator, feature_names: List[str]) -> Optional[Dict[str, Any]]:
        if hasattr(model, 'feature_importances_') and feature_names:
            importances = getattr(model, 'feature_importances_')
            if len(importances) == len(feature_names):
                pairs = list(zip(feature_names, importances))
                pairs.sort(key=lambda x: x[1], reverse=True)
                return {
                    'top_features': pairs[:10],
                    'all_features': pairs
                }
        return None
