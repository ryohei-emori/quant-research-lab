"""
Leverage optimizer plugins implementing BaseOptimizer interface.
"""

from typing import Dict, Any
import numpy as np
from scipy.optimize import minimize

from framework.interfaces import BaseOptimizer


class SharpeRatioOptimizer(BaseOptimizer):
    """Sharpe ratio optimization plugin."""
    
    def get_name(self) -> str:
        return "sharpe_ratio"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'risk_aversion': 1.0,
            'max_leverage': 2.0,
            'min_leverage': 0.0,
            'transaction_cost': 0.001
        }
    
    def optimize(self, predictions: np.ndarray, **kwargs) -> np.ndarray:
        """Optimize leverage using Sharpe ratio maximization."""
        confidence = kwargs.get('confidence', np.ones_like(predictions))
        risk_aversion = kwargs.get('risk_aversion', 1.0)
        max_leverage = kwargs.get('max_leverage', 2.0)
        
        # Simple Sharpe-based optimization
        adjusted_predictions = predictions * confidence
        leverage = np.clip(adjusted_predictions / risk_aversion, 0, max_leverage)
        
        return leverage


class KellyOptimizer(BaseOptimizer):
    """Kelly criterion optimization plugin."""
    
    def get_name(self) -> str:
        return "kelly"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'max_leverage': 2.0,
            'min_leverage': 0.0,
            'volatility_window': 252,
            'kelly_fraction': 0.25  # Fractional Kelly for safety
        }
    
    def optimize(self, predictions: np.ndarray, **kwargs) -> np.ndarray:
        """Optimize leverage using Kelly criterion."""
        volatility = kwargs.get('volatility', 0.2)  # Default 20% volatility
        kelly_fraction = kwargs.get('kelly_fraction', 0.25)
        max_leverage = kwargs.get('max_leverage', 2.0)
        
        # Kelly formula: f = (bp - q) / b
        # Simplified: f = expected_return / variance
        kelly_leverage = predictions / (volatility ** 2)
        
        # Apply fractional Kelly and constraints
        leverage = np.clip(kelly_leverage * kelly_fraction, 0, max_leverage)
        
        return leverage


class RiskParityOptimizer(BaseOptimizer):
    """Risk parity optimization plugin."""
    
    def get_name(self) -> str:
        return "risk_parity"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'target_volatility': 0.15,
            'max_leverage': 2.0,
            'min_leverage': 0.0,
            'lookback_window': 252
        }
    
    def optimize(self, predictions: np.ndarray, **kwargs) -> np.ndarray:
        """Optimize leverage using risk parity approach."""
        target_vol = kwargs.get('target_volatility', 0.15)
        realized_vol = kwargs.get('realized_volatility', 0.2)
        max_leverage = kwargs.get('max_leverage', 2.0)
        
        # Scale leverage to target volatility
        vol_scaling = target_vol / realized_vol
        base_leverage = np.sign(predictions) * vol_scaling
        
        leverage = np.clip(base_leverage, 0, max_leverage)
        
        return leverage


def register_optimizers():
    """Register all optimizer plugins."""
    try:
        from ..framework.interfaces import registry
    except ImportError:
        # Fallback for direct execution
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from framework.interfaces import registry
    
    optimizers = [
        SharpeRatioOptimizer(),
        KellyOptimizer(),
        RiskParityOptimizer()
    ]
    
    for optimizer in optimizers:
        registry.register_optimizer(optimizer)