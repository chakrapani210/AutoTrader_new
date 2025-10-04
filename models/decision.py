from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional

@dataclass
class Decision:
    """Normalized trading decision produced by application decision makers.

    Fields align with prior dict structure so existing code can migrate easily.
    """
    symbol: str
    action: str  # BUY | SELL | HOLD
    confidence: float
    reasoning: str
    strength: float = 0.0
    signal_type: Optional[str] = None
    raw_signal: Optional[Dict[str, Any]] = None
    market_context: Optional[Dict[str, Any]] = None
    market_adjustments: bool = False
    market_context_boost: float = 1.0
    # Meta labeling augmentation
    meta_probability: Optional[float] = None
    meta_filter_pass: Optional[bool] = None
    meta_mode: Optional[str] = None
    meta_features_used: Optional[Dict[str, Any]] = None
    created_at: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to backwards-compatible dict representation."""
        return {
            'symbol': self.symbol,
            'action': self.action,
            'confidence': self.confidence,
            'strength': self.strength,
            'signal_type': self.signal_type,
            'reasoning': self.reasoning,
            'raw_signal': self.raw_signal,
            'market_context': self.market_context,
            'market_adjustments': self.market_adjustments,
            'market_context_boost': self.market_context_boost,
            'meta_probability': self.meta_probability,
            'meta_filter_pass': self.meta_filter_pass,
            'meta_mode': self.meta_mode,
            'meta_features_used': self.meta_features_used,
            'created_at': self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'Decision':
        return cls(
            symbol=d['symbol'],
            action=d.get('action', 'HOLD'),
            confidence=float(d.get('confidence', 0.0) or 0.0),
            reasoning=d.get('reasoning', ''),
            strength=float(d.get('strength', d.get('confidence', 0.0)) or 0.0),
            signal_type=d.get('signal_type'),
            raw_signal=d.get('raw_signal'),
            market_context=d.get('market_context'),
            market_adjustments=bool(d.get('market_adjustments', False)),
            market_context_boost=float(d.get('market_context_boost', 1.0) or 1.0),
            meta_probability=d.get('meta_probability'),
            meta_filter_pass=d.get('meta_filter_pass'),
            meta_mode=d.get('meta_mode'),
            meta_features_used=d.get('meta_features_used'),
            created_at=datetime.fromisoformat(d['created_at']) if 'created_at' in d else datetime.utcnow()
        )

    def is_actionable(self) -> bool:
        return self.action in ('BUY', 'SELL') and self.confidence > 0
