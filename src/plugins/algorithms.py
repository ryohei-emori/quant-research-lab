"""
Algorithm plugins implementing BaseAlgorithm interface.
"""

from typing import Dict, Any
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, LinearRegression
import xgboost as xgb
import lightgbm as lgb

from framework.interfaces import BaseAlgorithm


class RandomForestAlgorithm(BaseAlgorithm):
    """Random Forest algorithm plugin."""
    
    def get_name(self) -> str:
        return "random_forest"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'n_estimators': 100,
            'max_depth': 10,
            'random_state': 42
        }
    
    def create_model(self, params: Dict[str, Any]):
        return RandomForestRegressor(**params)
    
    def supports_feature_importance(self) -> bool:
        return True


class XGBoostAlgorithm(BaseAlgorithm):
    """XGBoost algorithm plugin."""
    
    def get_name(self) -> str:
        return "xgboost"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'n_estimators': 100,
            'max_depth': 6,
            'learning_rate': 0.1,
            'random_state': 42
        }
    
    def create_model(self, params: Dict[str, Any]):
        return xgb.XGBRegressor(**params)
    
    def supports_feature_importance(self) -> bool:
        return True


class LightGBMAlgorithm(BaseAlgorithm):
    """LightGBM algorithm plugin."""
    
    def get_name(self) -> str:
        return "lightgbm"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'n_estimators': 100,
            'num_leaves': 31,
            'learning_rate': 0.1,
            'random_state': 42
        }
    
    def create_model(self, params: Dict[str, Any]):
        return lgb.LGBMRegressor(**params)
    
    def supports_feature_importance(self) -> bool:
        return True


class RidgeAlgorithm(BaseAlgorithm):
    """Ridge regression algorithm plugin."""
    
    def get_name(self) -> str:
        return "ridge"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'alpha': 1.0,
            'random_state': 42
        }
    
    def create_model(self, params: Dict[str, Any]):
        return Ridge(**params)
    
    def supports_feature_importance(self) -> bool:
        return False


class LinearAlgorithm(BaseAlgorithm):
    """Linear regression algorithm plugin."""
    
    def get_name(self) -> str:
        return "linear"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {}
    
    def create_model(self, params: Dict[str, Any]):
        return LinearRegression(**params)
    
    def supports_feature_importance(self) -> bool:
        return False


# Auto-registration function
def register_algorithms():
    """Register all algorithm plugins."""
    try:
        from ..framework.interfaces import registry
    except ImportError:
        # Fallback for direct execution
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from framework.interfaces import registry
    
    algorithms = [
        RandomForestAlgorithm(),
        XGBoostAlgorithm(),
        LightGBMAlgorithm(),
        RidgeAlgorithm(),
        LinearAlgorithm()
    ]
    
    for algorithm in algorithms:
        registry.register_algorithm(algorithm)