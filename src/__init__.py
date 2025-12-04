"""
Hull Tactical System - Main package initialization.
Provides convenient imports for notebooks and external usage.
"""

# Core components
from .core.pipeline import HullTacticalPipeline
from .core.prediction_model import PredictionModel, ModelSelector
from .core.leverage_optimizer import LeverageOptimizer
from .core.model_ensemble import ModelEnsemble
from .core.feature_engineering import FeatureEngineering
from .core.backtester import BacktestSimulator
from .core.scorer import SharpeScorer

# Framework components
from .framework.factory import ComponentFactory, ConfigurationManager
from .framework.interfaces import registry

# Utils
from .utils.validation import ValidationError, ModelError
from .utils.data_models import MarketData, Prediction, Position

# Auto-register plugins
try:
    from . import plugins
except ImportError:
    pass

__all__ = [
    'HullTacticalPipeline',
    'PredictionModel', 
    'ModelSelector',
    'LeverageOptimizer',
    'ModelEnsemble',
    'FeatureEngineering',
    'BacktestSimulator',
    'SharpeScorer',
    'ComponentFactory',
    'ConfigurationManager',
    'registry',
    'ValidationError',
    'ModelError',
    'MarketData',
    'Prediction',
    'Position'
]