"""
Factory pattern for creating components from configuration.
Enables complete decoupling of configuration from implementation.
"""

from typing import Dict, Any, Optional
import importlib
import os
from pathlib import Path

from framework.interfaces import registry
from utils.validation import ValidationError


class ComponentFactory:
    """Factory for creating components from configuration."""
    
    @staticmethod
    def create_prediction_model(config: Dict[str, Any]):
        """Create prediction model from configuration."""
        try:
            from ..core.prediction_model import PredictionModel
        except ImportError:
            from core.prediction_model import PredictionModel
        
        algorithm = config.get('algorithm', 'random_forest')
        
        # Ensure algorithm is registered
        if algorithm not in registry.list_algorithms():
            ComponentFactory._try_load_plugin('algorithms', algorithm)
        
        return PredictionModel(
            algorithm=algorithm,
            algorithm_params=config.get('algorithm_params', {}),
            scaler_type=config.get('scaler_type', 'standard'),
            imputer_type=config.get('imputer_type', 'simple'),
            handle_missing=config.get('handle_missing', True),
            random_state=config.get('random_state', 42)
        )
    
    @staticmethod
    def create_feature_engineering(config: Dict[str, Any]):
        """Create feature engineering from configuration."""
        try:
            from ..core.feature_engineering import FeatureEngineering
        except ImportError:
            from core.feature_engineering import FeatureEngineering
        
        transformations = config.get('transformations', [])
        
        # Ensure all transformations are registered
        for transform in transformations:
            if transform not in registry.list_transforms():
                ComponentFactory._try_load_plugin('transforms', transform)
        
        return FeatureEngineering(
            feature_store_path=config.get('feature_store_path', 'data/features'),
            transformations=transformations
        )
    
    @staticmethod
    def create_leverage_optimizer(config: Dict[str, Any]):
        """Create leverage optimizer from configuration."""
        try:
            from ..core.leverage_optimizer import LeverageOptimizer
        except ImportError:
            from core.leverage_optimizer import LeverageOptimizer
        
        method = config.get('optimization_method', 'sharpe_ratio')
        
        # Ensure optimizer is registered
        if method not in registry.list_optimizers():
            ComponentFactory._try_load_plugin('optimizers', method)
        
        return LeverageOptimizer(
            optimization_method=method,
            **{k: v for k, v in config.items() if k != 'optimization_method'}
        )
    
    @staticmethod
    def create_ensemble_model(config: Dict[str, Any]):
        """Create ensemble model from configuration."""
        try:
            from ..core.model_ensemble import ModelEnsemble
        except ImportError:
            from core.model_ensemble import ModelEnsemble
        
        strategy = config.get('strategy', 'weighted_average')
        
        # Ensure strategy is registered
        if strategy not in registry.list_ensemble_strategies():
            ComponentFactory._try_load_plugin('ensemble_strategies', strategy)
        
        # Filter out parameters that ModelEnsemble doesn't accept
        valid_params = {
            'strategy': strategy,
            'meta_model_algorithm': config.get('meta_model_algorithm', 'ridge'),
            'meta_model_params': config.get('meta_model_params', {}),
            'cv_folds': config.get('cv_folds', 5),
            'random_state': config.get('random_state', 42)
        }
        
        return ModelEnsemble(**valid_params)
    
    @staticmethod
    def create_scorer(config: Dict[str, Any]):
        """Create scorer from configuration."""
        scorer_type = config.get('type', 'sharpe')
        
        # Ensure scorer is registered
        if scorer_type not in registry.list_scorers():
            ComponentFactory._try_load_plugin('scorers', scorer_type)
        
        scorer_plugin = registry.get_scorer(scorer_type)
        return scorer_plugin
    
    @staticmethod
    def _try_load_plugin(plugin_type: str, plugin_name: str):
        """Try to dynamically load a plugin."""
        try:
            # Try to load from plugins directory
            module_name = f".plugins.{plugin_type}"
            module = importlib.import_module(module_name, package=__package__)
            
            # Call registration function if it exists
            register_func = getattr(module, f'register_{plugin_type}', None)
            if register_func:
                register_func()
            
        except ImportError:
            # Try to load from external plugins
            ComponentFactory._try_load_external_plugin(plugin_type, plugin_name)
    
    @staticmethod
    def _try_load_external_plugin(plugin_type: str, plugin_name: str):
        """Try to load external plugin from plugins directory."""
        plugins_dir = Path('plugins')
        if not plugins_dir.exists():
            return
        
        plugin_file = plugins_dir / f"{plugin_name}.py"
        if plugin_file.exists():
            try:
                spec = importlib.util.spec_from_file_location(
                    f"external_{plugin_name}", plugin_file
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                
                # Auto-register if registration function exists
                register_func = getattr(module, 'register', None)
                if register_func:
                    register_func()
                    
            except Exception as e:
                print(f"Failed to load external plugin {plugin_name}: {e}")


class ConfigurationManager:
    """Manages configuration with plugin support."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration manager."""
        self.config = self._load_config(config_path)
        self._discover_plugins()
    
    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from file or use defaults."""
        if config_path and os.path.exists(config_path):
            import json
            with open(config_path, 'r') as f:
                return json.load(f)
        else:
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration."""
        return {
            "prediction_model": {
                "algorithm": "random_forest",
                "algorithm_params": {"n_estimators": 100, "random_state": 42}
            },
            "ensemble_model": {
                "enabled": True,
                "strategy": "weighted_average",
                "algorithms": ["random_forest", "xgboost", "lightgbm"]
            },
            "feature_engineering": {
                "transformations": ["returns", "volatility", "momentum"]
            },
            "leverage_optimizer": {
                "optimization_method": "sharpe_ratio",
                "risk_aversion": 1.0
            },
            "scorer": {
                "type": "sharpe"
            }
        }
    
    def _discover_plugins(self):
        """Discover and register all available plugins."""
        # Discover built-in plugins
        ComponentFactory._try_load_plugin('algorithms', '')
        ComponentFactory._try_load_plugin('transforms', '')
        ComponentFactory._try_load_plugin('optimizers', '')
        ComponentFactory._try_load_plugin('ensemble_strategies', '')
        ComponentFactory._try_load_plugin('scorers', '')
        
        # Discover external plugins
        plugins_dir = Path('plugins')
        if plugins_dir.exists():
            for plugin_file in plugins_dir.glob('*.py'):
                if plugin_file.name != '__init__.py':
                    ComponentFactory._try_load_external_plugin('', plugin_file.stem)
    
    def create_component(self, component_type: str, **override_params):
        """Create component with optional parameter overrides."""
        config = self.config.get(component_type, {}).copy()
        config.update(override_params)
        
        if component_type == 'prediction_model':
            return ComponentFactory.create_prediction_model(config)
        elif component_type == 'ensemble_model':
            return ComponentFactory.create_ensemble_model(config)
        elif component_type == 'feature_engineering':
            return ComponentFactory.create_feature_engineering(config)
        elif component_type == 'leverage_optimizer':
            return ComponentFactory.create_leverage_optimizer(config)
        elif component_type == 'scorer':
            return ComponentFactory.create_scorer(config)
        else:
            raise ValidationError(f"Unknown component type: {component_type}")
    
    def list_available_components(self) -> Dict[str, list]:
        """List all available components."""
        return {
            'algorithms': registry.list_algorithms(),
            'transforms': registry.list_transforms(),
            'optimizers': registry.list_optimizers(),
            'ensemble_strategies': registry.list_ensemble_strategies(),
            'scorers': registry.list_scorers()
        }