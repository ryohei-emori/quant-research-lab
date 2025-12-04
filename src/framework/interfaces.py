"""
Abstract interfaces for all system components.
Enables plugin-based architecture with loose coupling.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union, Tuple
import numpy as np


class BaseAlgorithm(ABC):
    """Abstract base class for all ML algorithms."""
    
    @abstractmethod
    def get_name(self) -> str:
        """Return algorithm name."""
        pass
    
    @abstractmethod
    def get_default_params(self) -> Dict[str, Any]:
        """Return default parameters for this algorithm."""
        pass
    
    @abstractmethod
    def create_model(self, params: Dict[str, Any]):
        """Create and return the actual model instance."""
        pass
    
    @abstractmethod
    def supports_feature_importance(self) -> bool:
        """Return True if algorithm supports feature importance."""
        pass


class BaseFeatureTransform(ABC):
    """Abstract base class for feature transformations."""
    
    @abstractmethod
    def get_name(self) -> str:
        """Return transformation name."""
        pass
    
    @abstractmethod
    def transform(self, data, **kwargs):
        """Apply transformation to data."""
        pass
    
    @abstractmethod
    def get_required_columns(self) -> list:
        """Return list of required columns."""
        pass


class BaseOptimizer(ABC):
    """Abstract base class for leverage optimizers."""
    
    @abstractmethod
    def get_name(self) -> str:
        """Return optimizer name."""
        pass
    
    @abstractmethod
    def optimize(self, predictions: np.ndarray, **kwargs) -> np.ndarray:
        """Optimize leverage positions."""
        pass
    
    @abstractmethod
    def get_default_params(self) -> Dict[str, Any]:
        """Return default parameters."""
        pass


class BaseEnsembleStrategy(ABC):
    """Abstract base class for ensemble strategies."""
    
    @abstractmethod
    def get_name(self) -> str:
        """Return strategy name."""
        pass
    
    @abstractmethod
    def fit(self, models: list, X, y, **kwargs) -> None:
        """Fit the ensemble strategy."""
        pass
    
    @abstractmethod
    def predict(self, models: list, X, **kwargs) -> np.ndarray:
        """Generate ensemble predictions."""
        pass


class BaseScorer(ABC):
    """Abstract base class for scoring methods."""
    
    @abstractmethod
    def get_name(self) -> str:
        """Return scorer name."""
        pass
    
    @abstractmethod
    def score(self, strategy_returns: np.ndarray, 
              market_returns: np.ndarray,
              risk_free_rate: np.ndarray,
              positions: np.ndarray) -> Dict[str, float]:
        """Calculate score."""
        pass
    
    @abstractmethod
    def get_default_params(self) -> Dict[str, Any]:
        """Return default parameters."""
        pass


class ComponentRegistry:
    """Registry for dynamically registering and discovering components."""
    
    def __init__(self):
        self._algorithms = {}
        self._transforms = {}
        self._optimizers = {}
        self._ensemble_strategies = {}
        self._scorers = {}
    
    def register_algorithm(self, algorithm: BaseAlgorithm):
        """Register a new algorithm."""
        self._algorithms[algorithm.get_name()] = algorithm
    
    def register_transform(self, transform: BaseFeatureTransform):
        """Register a new feature transform."""
        self._transforms[transform.get_name()] = transform
    
    def register_optimizer(self, optimizer: BaseOptimizer):
        """Register a new optimizer."""
        self._optimizers[optimizer.get_name()] = optimizer
    
    def register_ensemble_strategy(self, strategy: BaseEnsembleStrategy):
        """Register a new ensemble strategy."""
        self._ensemble_strategies[strategy.get_name()] = strategy
    
    def register_scorer(self, scorer: BaseScorer):
        """Register a new scorer."""
        self._scorers[scorer.get_name()] = scorer
    
    def get_algorithm(self, name: str) -> BaseAlgorithm:
        """Get algorithm by name."""
        if name not in self._algorithms:
            raise ValueError(f"Algorithm '{name}' not registered")
        return self._algorithms[name]
    
    def get_transform(self, name: str) -> BaseFeatureTransform:
        """Get transform by name."""
        if name not in self._transforms:
            raise ValueError(f"Transform '{name}' not registered")
        return self._transforms[name]
    
    def get_optimizer(self, name: str) -> BaseOptimizer:
        """Get optimizer by name."""
        if name not in self._optimizers:
            raise ValueError(f"Optimizer '{name}' not registered")
        return self._optimizers[name]
    
    def get_ensemble_strategy(self, name: str) -> BaseEnsembleStrategy:
        """Get ensemble strategy by name."""
        if name not in self._ensemble_strategies:
            raise ValueError(f"Ensemble strategy '{name}' not registered")
        return self._ensemble_strategies[name]
    
    def get_scorer(self, name: str) -> BaseScorer:
        """Get scorer by name."""
        if name not in self._scorers:
            raise ValueError(f"Scorer '{name}' not registered")
        return self._scorers[name]
    
    def list_algorithms(self) -> list:
        """List all registered algorithms."""
        return list(self._algorithms.keys())
    
    def list_transforms(self) -> list:
        """List all registered transforms."""
        return list(self._transforms.keys())
    
    def list_optimizers(self) -> list:
        """List all registered optimizers."""
        return list(self._optimizers.keys())
    
    def list_ensemble_strategies(self) -> list:
        """List all registered ensemble strategies."""
        return list(self._ensemble_strategies.keys())
    
    def list_scorers(self) -> list:
        """List all registered scorers."""
        return list(self._scorers.keys())


# Global registry instance
registry = ComponentRegistry()