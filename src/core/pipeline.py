"""
Main pipeline for the Hull Tactical System.

This module provides the end-to-end pipeline that connects all components:
- Configuration management and parameter handling
- Data flow from feature engineering to scoring
- Complete strategy execution workflow
- Error handling and logging integration

Requirements addressed: 5.1, 5.2
"""

import os
import json
import logging
from typing import Dict, List, Optional, Any, Union, Tuple
from datetime import datetime
from pathlib import Path
import polars as pl
import numpy as np

# Core components (relative imports within package)
from .feature_engineering import FeatureEngineering
from .prediction_model import PredictionModel, ModelSelector
from .model_ensemble import ModelEnsemble, create_ensemble_from_algorithms
from .leverage_optimizer import LeverageOptimizer
from .backtester import BacktestSimulator
from .scorer import SharpeScorer, BatchSharpeScorer

# Utils and framework (absolute imports with PYTHONPATH=/workspace/src)
from utils.validation import ValidationError, ModelError
from utils.data_models import validate_polars_dataframe, MarketData, to_market_data
from utils.error_handling import ErrorHandler, HealthChecker, SystemValidator, error_handler_decorator
from utils.logging_system import StructuredLogger, PerformanceMonitor, performance_monitor_decorator
from framework.factory import ComponentFactory, ConfigurationManager


class PipelineConfig:
    """Configuration management for the Hull Tactical pipeline."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize pipeline configuration.
        
        Args:
            config_path: Optional path to configuration file
        """
        self.config_path = config_path
        self.config = self._load_default_config()
        
        if config_path and os.path.exists(config_path):
            self._load_config_file(config_path)
    
    def _load_default_config(self) -> Dict[str, Any]:
        """Load default configuration parameters."""
        return {
            'data': {
                'feature_store_path': 'data/features',
                'model_store_path': 'models',
                'results_path': 'results',
                'timestamp_column': 'timestamp',
                'forward_returns_column': 'forward_returns',
                'risk_free_rate_column': 'risk_free_rate'
            },
            'feature_engineering': {
                'transformations': ['returns', 'volatility', 'momentum', 'technical'],
                'version': 'v1',
                'format': 'parquet'
            },
            'prediction_model': {
                'algorithm': 'random_forest',
                'algorithm_params': {
                    'n_estimators': 100,
                    'max_depth': 10,
                    'random_state': 42
                },
                'scaler_type': 'standard',
                'imputer_type': 'simple',
                'handle_missing': True,
                'cross_validation_folds': 5
            },
            'ensemble_model': {
                'enabled': True,
                'algorithms': ['random_forest', 'xgboost', 'lightgbm'],
                'strategy': 'weighted_average',
                'meta_model_algorithm': 'ridge',
                'cv_folds': 5,
                'min_models': 2,
                'max_models': 5
            },
            'leverage_optimizer': {
                'risk_free_rate': 0.02,
                'max_leverage': 2.0,
                'min_leverage': 0.0,
                'risk_aversion': 1.0,
                'transaction_cost': 0.001,
                'lookback_window': 252,
                'confidence_threshold': 0.0
            },
            'backtester': {
                'initial_lookback': 252,
                'rebalance_frequency': 1,
                'transaction_cost': 0.001,
                'slippage': 0.0005,
                'min_history_length': 50
            },
            'scorer': {
                'volatility_threshold': 1.2,
                'volatility_penalty_factor': 0.1,
                'return_penalty_factor': 0.05,
                'annualization_factor': 252.0
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'file_path': 'logs/pipeline.log'
            }
        }
    
    def _load_config_file(self, config_path: str) -> None:
        """Load configuration from JSON file."""
        try:
            with open(config_path, 'r') as f:
                file_config = json.load(f)
            
            # Deep merge with default config
            self._deep_merge(self.config, file_config)
            
        except Exception as e:
            raise ValidationError(f"Failed to load configuration from {config_path}: {e}")
    
    def _deep_merge(self, base_dict: Dict, update_dict: Dict) -> None:
        """Deep merge two dictionaries."""
        for key, value in update_dict.items():
            if key in base_dict and isinstance(base_dict[key], dict) and isinstance(value, dict):
                self._deep_merge(base_dict[key], value)
            else:
                base_dict[key] = value
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to configuration value
            default: Default value if key not found
        
        Returns:
            Configuration value
        """
        keys = key_path.split('.')
        value = self.config
        
        try:
            for key in keys:
                value = value[key]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key_path: str, value: Any) -> None:
        """
        Set configuration value using dot notation.
        
        Args:
            key_path: Dot-separated path to configuration value
            value: Value to set
        """
        keys = key_path.split('.')
        config_dict = self.config
        
        for key in keys[:-1]:
            if key not in config_dict:
                config_dict[key] = {}
            config_dict = config_dict[key]
        
        config_dict[keys[-1]] = value
    
    def save(self, path: Optional[str] = None) -> None:
        """
        Save configuration to file.
        
        Args:
            path: Optional path to save configuration (uses config_path if None)
        """
        save_path = path or self.config_path
        if not save_path:
            raise ValidationError("No path specified for saving configuration")
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        with open(save_path, 'w') as f:
            json.dump(self.config, f, indent=2, default=str)


class HullTacticalPipeline:
    """
    Main pipeline for the Hull Tactical System.
    
    Orchestrates the complete workflow from raw data to strategy evaluation,
    with comprehensive error handling and logging.
    """
    
    def __init__(self, config: Optional[Union[str, PipelineConfig, Dict[str, Any]]] = None):
        """
        Initialize the Hull Tactical pipeline.
        
        Args:
            config: Configuration file path, PipelineConfig instance, or config dict
        """
        # Initialize configuration
        if isinstance(config, str):
            self.config = PipelineConfig(config)
        elif isinstance(config, PipelineConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = PipelineConfig()
            self.config.config.update(config)
        else:
            self.config = PipelineConfig()
        
        # Initialize plugin-based component factory
        self.component_factory = ConfigurationManager()
        if hasattr(self.config, 'config'):
            self.component_factory.config = self.config.config
        
        # Check if this is a plugin-based pipeline
        self.is_plugin_pipeline = self.config.get('pipeline_version') == 'plugin_v2'
        
        # Initialize logging and monitoring
        self._setup_logging()
        self._setup_error_handling()
        self._setup_monitoring()
        
        # Initialize components (will be created as needed)
        self.feature_engineering = None
        self.prediction_model = None
        self.ensemble_model = None
        self.leverage_optimizer = None
        self.backtester = None
        self.scorer = None
        
        # Pipeline state
        self.pipeline_results = {}
        self.execution_metadata = {}
        
        pipeline_type = "Plugin-based" if self.is_plugin_pipeline else "Legacy"
        self.logger.info(f"Hull Tactical Pipeline initialized ({pipeline_type})")
    
    def _setup_logging(self) -> None:
        """Setup comprehensive logging configuration."""
        log_config = self.config.get('logging', {})
        
        # Create structured logger
        self.logger = StructuredLogger(
            name='hull_tactical_pipeline',
            log_directory=log_config.get('directory', 'logs'),
            log_level=log_config.get('level', 'INFO'),
            enable_console=True,
            enable_file=True,
            enable_json=True
        )
        
        # Set pipeline context
        self.logger.set_context(
            pipeline_id=f"pipeline_{int(datetime.now().timestamp())}",
            config_version=self.config.get('version', 'default')
        )
    
    def _setup_error_handling(self) -> None:
        """Setup comprehensive error handling."""
        log_config = self.config.get('logging', {})
        
        self.error_handler = ErrorHandler(
            log_file=os.path.join(log_config.get('directory', 'logs'), 'errors.log'),
            max_retry_attempts=3,
            retry_delay=1.0,
            enable_recovery=True
        )
        
        # Setup health checker
        self.health_checker = HealthChecker()
        
        # Setup system validator
        self.system_validator = SystemValidator()
    
    def _setup_monitoring(self) -> None:
        """Setup performance monitoring."""
        self.performance_monitor = PerformanceMonitor(self.logger)
    
    def _initialize_components(self) -> None:
        """Initialize all pipeline components with configuration."""
        try:
            if self.is_plugin_pipeline:
                self._initialize_plugin_components()
            else:
                self._initialize_legacy_components()
            
            self.logger.info("All pipeline components initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize components: {e}")
            raise ModelError(f"Component initialization failed: {e}")
    
    def _initialize_plugin_components(self) -> None:
        """Initialize components using plugin system."""
        # Feature Engineering
        fe_config = self.config.get('feature_engineering', {})
        self.feature_engineering = self.component_factory.create_component(
            'feature_engineering', **fe_config
        )
        
        # Prediction Model
        pm_config = self.config.get('prediction_model', {})
        self.prediction_model = self.component_factory.create_component(
            'prediction_model', **pm_config
        )
        
        # Leverage Optimizer
        lo_config = self.config.get('leverage_optimizer', {})
        self.leverage_optimizer = self.component_factory.create_component(
            'leverage_optimizer', **lo_config
        )
        
        # Ensemble Model (optional)
        ensemble_config = self.config.get('ensemble_model', {})
        if ensemble_config.get('enabled', False):
            self.ensemble_model = self.component_factory.create_component(
                'ensemble_model', **ensemble_config
            )
        
        # Scorer
        scorer_config = self.config.get('scorer', {})
        self.scorer = self.component_factory.create_component(
            'scorer', **scorer_config
        )
        
        self.logger.info("Plugin-based components initialized")
    
    def _initialize_legacy_components(self) -> None:
        """Initialize components using legacy method."""
        # Feature Engineering
        fe_config = self.config.get('feature_engineering', {})
        data_config = self.config.get('data', {})
        
        self.feature_engineering = FeatureEngineering(
            feature_store_path=data_config.get('feature_store_path', 'data/features'),
            metadata_path=os.path.join(data_config.get('feature_store_path', 'data/features'), 'metadata')
        )
        
        # Prediction Model
        pm_config = self.config.get('prediction_model', {})
        self.prediction_model = PredictionModel(
            algorithm=pm_config.get('algorithm', 'random_forest'),
            algorithm_params=pm_config.get('algorithm_params', {}),
            scaler_type=pm_config.get('scaler_type', 'standard'),
            imputer_type=pm_config.get('imputer_type', 'simple'),
            handle_missing=pm_config.get('handle_missing', True),
            random_state=pm_config.get('algorithm_params', {}).get('random_state', 42)
        )
        
        # Leverage Optimizer
        lo_config = self.config.get('leverage_optimizer', {})
        self.leverage_optimizer = LeverageOptimizer(
            optimization_method=lo_config.get('optimization_method', 'sharpe_ratio'),
            risk_free_rate=lo_config.get('risk_free_rate', 0.02),
            max_leverage=lo_config.get('max_leverage', 2.0),
            min_leverage=lo_config.get('min_leverage', 0.0),
            risk_aversion=lo_config.get('risk_aversion', 1.0),
            transaction_cost=lo_config.get('transaction_cost', 0.001),
            lookback_window=lo_config.get('lookback_window', 252),
            confidence_threshold=lo_config.get('confidence_threshold', 0.0),
            random_state=pm_config.get('algorithm_params', {}).get('random_state', 42)
        )
        
        # Scorer
        scorer_config = self.config.get('scorer', {})
        self.scorer = SharpeScorer(
            volatility_threshold=scorer_config.get('volatility_threshold', 1.2),
            volatility_penalty_factor=scorer_config.get('volatility_penalty_factor', 0.1),
            return_penalty_factor=scorer_config.get('return_penalty_factor', 0.05),
            annualization_factor=scorer_config.get('annualization_factor', 252.0)
        )
        
        self.logger.info("Legacy components initialized")
    
    def load_data(self, data_path: str) -> pl.DataFrame:
        """
        Load and validate raw market data.
        
        Args:
            data_path: Path to data file (CSV or Parquet)
        
        Returns:
            Loaded and validated Polars DataFrame
        """
        # Start performance monitoring
        op_id = self.performance_monitor.start_operation('pipeline', 'load_data', data_path=data_path)
        
        try:
            self.logger.info(f"Loading data from {data_path}", data_path=data_path)
            
            # Load data based on file extension
            if data_path.endswith('.parquet'):
                data = pl.read_parquet(data_path)
            elif data_path.endswith('.csv'):
                data = pl.read_csv(data_path)
            else:
                raise ValidationError(f"Unsupported file format: {data_path}")
            
            # Log data information
            self.logger.log_data_info(data, 'load_data')
            
            # Validate data structure
            data_config = self.config.get('data', {})
            required_columns = [
                data_config.get('timestamp_column', 'timestamp'),
                data_config.get('forward_returns_column', 'forward_returns'),
                data_config.get('risk_free_rate_column', 'risk_free_rate')
            ]
            
            validate_polars_dataframe(data, required_columns, min_rows=100)
            
            # Convert timestamp column and sort
            timestamp_col = data_config.get('timestamp_column', 'timestamp')
            data = data.with_columns(
                pl.col(timestamp_col).str.strptime(pl.Datetime, format=None, strict=False)
            ).sort(timestamp_col)
            
            # End performance monitoring with success
            self.performance_monitor.end_operation(op_id, success=True, input_size=data.height)
            
            self.logger.info(f"Successfully loaded {data.height} rows of data", 
                           rows_loaded=data.height, columns_loaded=len(data.columns))
            return data
            
        except Exception as e:
            # Handle error
            error_context = self.error_handler.handle_error(
                error=e,
                component='pipeline',
                operation='load_data',
                input_data={'data_path': data_path}
            )
            
            # End performance monitoring with failure
            self.performance_monitor.end_operation(op_id, success=False, error=str(e))
            
            self.logger.error(f"Failed to load data: {e}", 
                            data_path=data_path, error_type=type(e).__name__)
            raise ValidationError(f"Data loading failed: {e}")
    
    def create_features(self, data: pl.DataFrame, version: Optional[str] = None) -> pl.DataFrame:
        """
        Create and save engineered features.
        
        Args:
            data: Raw market data
            version: Optional version identifier for features
        
        Returns:
            DataFrame with engineered features
        """
        # Start performance monitoring
        op_id = self.performance_monitor.start_operation('pipeline', 'create_features', version=version)
        
        try:
            if self.feature_engineering is None:
                self._initialize_components()
            
            fe_config = self.config.get('feature_engineering', {})
            version = version or fe_config.get('version', 'v1')
            
            self.logger.info(f"Creating features version {version}", 
                           feature_version=version, input_rows=data.height)
            
            # Log input data
            self.logger.log_data_info(data, 'create_features_input')
            
            # Create features
            features = self.feature_engineering.create_features(
                raw_data=data,
                transformations=fe_config.get('transformations', ['returns', 'volatility', 'momentum', 'technical'])
            )
            
            # Log output data
            self.logger.log_data_info(features, 'create_features_output')
            
            # Save features
            self.feature_engineering.save_features(
                features=features,
                version=version,
                description=f"Features created by pipeline at {datetime.now()}",
                transformations=fe_config.get('transformations'),
                format=fe_config.get('format', 'parquet')
            )
            
            # End performance monitoring with success
            self.performance_monitor.end_operation(
                op_id, success=True, 
                input_size=data.height, 
                output_size=features.height,
                features_created=len(features.columns)
            )
            
            self.logger.info(f"Created and saved {len(features.columns)} features", 
                           features_created=len(features.columns), feature_version=version)
            return features
            
        except Exception as e:
            # Handle error
            error_context = self.error_handler.handle_error(
                error=e,
                component='pipeline',
                operation='create_features',
                input_data=data,
                system_state={'version': version}
            )
            
            # End performance monitoring with failure
            self.performance_monitor.end_operation(op_id, success=False, error=str(e))
            
            self.logger.error(f"Feature creation failed: {e}", 
                            feature_version=version, error_type=type(e).__name__)
            raise ModelError(f"Feature creation failed: {e}")
    
    def train_model(self, features: pl.DataFrame, target_column: Optional[str] = None) -> PredictionModel:
        """
        Train the prediction model.
        
        Args:
            features: DataFrame with features
            target_column: Name of target column (uses config default if None)
        
        Returns:
            Trained PredictionModel
        """
        try:
            if self.prediction_model is None:
                self._initialize_components()
            
            data_config = self.config.get('data', {})
            target_column = target_column or data_config.get('forward_returns_column', 'forward_returns')
            
            self.logger.info("Training prediction model")
            
            # Prepare training data
            feature_columns = [col for col in features.columns 
                             if col not in {data_config.get('timestamp_column', 'timestamp'), 
                                          target_column, 
                                          data_config.get('risk_free_rate_column', 'risk_free_rate')}]
            
            X = features.select(feature_columns)
            y = features[target_column]  # Get as Series, not DataFrame
            
            # Remove rows with missing target values
            valid_mask = y.is_not_null()
            X = X.filter(valid_mask)
            y = y.filter(valid_mask)
            
            self.logger.info(f"Training on {X.height} samples with {len(feature_columns)} features")
            
            # Train model
            self.prediction_model.fit(X, y)
            
            # Perform cross-validation
            pm_config = self.config.get('prediction_model', {})
            cv_results = self.prediction_model.cross_validate(
                X, y, cv=pm_config.get('cross_validation_folds', 5)
            )
            
            self.logger.info(f"Model trained successfully. CV score: {cv_results['test_score_mean']:.4f} ± {cv_results['test_score_std']:.4f}")
            
            # Save model
            model_path = os.path.join(
                self.config.get('data.model_store_path', 'models'),
                f"prediction_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            )
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            self.prediction_model.save_model(model_path)
            
            return self.prediction_model
            
        except Exception as e:
            self.logger.error(f"Model training failed: {e}")
            raise ModelError(f"Model training failed: {e}")
    
    def train_ensemble_model(self, features: pl.DataFrame, target_column: Optional[str] = None) -> Optional[ModelEnsemble]:
        """
        Train ensemble model using multiple algorithms.
        
        Args:
            features: DataFrame with features
            target_column: Name of target column (uses config default if None)
        
        Returns:
            Trained ModelEnsemble or None if ensemble is disabled
        """
        try:
            ensemble_config = self.config.get('ensemble_model', {})
            
            if not ensemble_config.get('enabled', True):
                self.logger.info("Ensemble model training disabled")
                return None
            
            data_config = self.config.get('data', {})
            target_column = target_column or data_config.get('forward_returns_column', 'forward_returns')
            
            self.logger.info("Training ensemble model")
            
            # Prepare training data
            feature_columns = [col for col in features.columns 
                             if col not in {data_config.get('timestamp_column', 'timestamp'), 
                                          target_column, 
                                          data_config.get('risk_free_rate_column', 'risk_free_rate')}]
            
            X = features.select(feature_columns)
            y = features[target_column]  # Get as Series, not DataFrame
            
            # Remove rows with missing target values
            valid_mask = y.is_not_null()
            X = X.filter(valid_mask)
            y = y.filter(valid_mask)
            
            # Create ensemble from algorithms
            algorithms = ensemble_config.get('algorithms', ['random_forest', 'xgboost', 'lightgbm'])
            strategy = ensemble_config.get('strategy', 'weighted_average')
            cv_folds = ensemble_config.get('cv_folds', 5)
            
            self.logger.info(f"Creating ensemble with {len(algorithms)} algorithms using {strategy} strategy")
            
            self.ensemble_model = create_ensemble_from_algorithms(
                algorithms=algorithms,
                X=X,
                y=y,
                strategy=strategy,
                cv_folds=cv_folds,
                random_state=self.config.get('prediction_model.algorithm_params.random_state', 42)
            )
            
            self.logger.info(f"Ensemble model trained successfully with {len(self.ensemble_model.models)} models")
            
            # Save ensemble model
            ensemble_path = os.path.join(
                self.config.get('data.model_store_path', 'models'),
                f"ensemble_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            )
            os.makedirs(os.path.dirname(ensemble_path), exist_ok=True)
            self.ensemble_model.save_ensemble(ensemble_path)
            
            return self.ensemble_model
            
        except Exception as e:
            self.logger.error(f"Ensemble model training failed: {e}")
            # Don't raise error - ensemble is optional
            return None
    
    def fit_optimizer(self, data: pl.DataFrame) -> LeverageOptimizer:
        """
        Fit the leverage optimizer using historical data.
        
        Args:
            data: Historical data with returns, predictions, and positions
        
        Returns:
            Fitted LeverageOptimizer
        """
        try:
            if self.leverage_optimizer is None:
                self._initialize_components()
            
            self.logger.info("Fitting leverage optimizer")
            
            # For initial fitting, we need to create some historical data
            # This is a simplified approach - in practice, you'd have historical strategy data
            data_config = self.config.get('data', {})
            
            # Create synthetic historical data for optimizer fitting
            historical_data = pl.DataFrame({
                'returns': data[data_config.get('forward_returns_column', 'forward_returns')].to_numpy(),
                'predictions': np.random.normal(0, 0.01, len(data)),  # Placeholder predictions
                'positions': np.random.uniform(0, 2, len(data))  # Placeholder positions
            })
            
            self.leverage_optimizer.fit_optimizer(historical_data)
            
            self.logger.info("Leverage optimizer fitted successfully")
            
            # Save optimizer
            optimizer_path = os.path.join(
                self.config.get('data.model_store_path', 'models'),
                f"leverage_optimizer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pkl"
            )
            os.makedirs(os.path.dirname(optimizer_path), exist_ok=True)
            self.leverage_optimizer.save_optimizer(optimizer_path)
            
            return self.leverage_optimizer
            
        except Exception as e:
            self.logger.error(f"Optimizer fitting failed: {e}")
            raise ModelError(f"Optimizer fitting failed: {e}")
    
    def run_backtest(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Run backtesting simulation.
        
        Args:
            data: Market data for backtesting
        
        Returns:
            DataFrame with backtest results
        """
        try:
            # Ensure all components are initialized and fitted
            if not all([self.prediction_model, self.leverage_optimizer]):
                raise ModelError("Prediction model and leverage optimizer must be fitted before backtesting")
            
            if not self.prediction_model.is_fitted_:
                raise ModelError("Prediction model is not fitted")
            
            if not self.leverage_optimizer.is_fitted_:
                raise ModelError("Leverage optimizer is not fitted")
            
            # Initialize backtester
            bt_config = self.config.get('backtester', {})
            self.backtester = BacktestSimulator(
                prediction_model=self.prediction_model,
                leverage_optimizer=self.leverage_optimizer,
                initial_lookback=bt_config.get('initial_lookback', 252),
                rebalance_frequency=bt_config.get('rebalance_frequency', 1),
                transaction_cost=bt_config.get('transaction_cost', 0.001),
                slippage=bt_config.get('slippage', 0.0005),
                min_history_length=bt_config.get('min_history_length', 50)
            )
            
            self.logger.info("Running backtest simulation")
            
            # Run simulation
            results = self.backtester.simulate(data)
            
            # Get performance metrics
            performance = self.backtester.get_performance_metrics()
            
            self.logger.info(f"Backtest completed. Sharpe ratio: {performance['sharpe_ratio']:.4f}")
            
            # Save results
            results_path = os.path.join(
                self.config.get('data.results_path', 'results'),
                f"backtest_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            )
            os.makedirs(os.path.dirname(results_path), exist_ok=True)
            results.to_csv(results_path, index=False)
            
            return results
            
        except Exception as e:
            self.logger.error(f"Backtesting failed: {e}")
            raise ModelError(f"Backtesting failed: {e}")
    
    def calculate_score(self, backtest_results: pl.DataFrame) -> Dict[str, float]:
        """
        Calculate final strategy score.
        
        Args:
            backtest_results: Results from backtesting
        
        Returns:
            Dictionary with scoring results
        """
        try:
            if self.scorer is None:
                self._initialize_components()
            
            self.logger.info("Calculating strategy score")
            
            # Extract returns for scoring
            strategy_returns = backtest_results['strategy_return']
            market_returns = backtest_results['market_return']
            risk_free_rate = backtest_results['risk_free_rate']
            positions = backtest_results['position']
            
            # Calculate score
            scoring_result = self.scorer.score(
                strategy_returns=strategy_returns,
                market_returns=market_returns,
                risk_free_rate=risk_free_rate,
                positions=positions
            )
            
            score_dict = scoring_result.to_dict()
            
            self.logger.info(f"Final score calculated: {score_dict['final_score']:.4f}")
            
            return score_dict
            
        except Exception as e:
            self.logger.error(f"Scoring failed: {e}")
            raise ModelError(f"Scoring failed: {e}")
    
    def run_health_check(self) -> Dict[str, Any]:
        """
        Run comprehensive health check on pipeline and components.
        
        Returns:
            Dictionary with health check results
        """
        self.logger.info("Running pipeline health check")
        
        # Run system health checks
        system_health = self.health_checker.run_all_health_checks()
        
        # Check component health
        component_health = {}
        components = {
            'feature_engineering': self.feature_engineering,
            'prediction_model': self.prediction_model,
            'leverage_optimizer': self.leverage_optimizer,
            'backtester': self.backtester,
            'scorer': self.scorer
        }
        
        for name, component in components.items():
            component_health[name] = self.health_checker.validate_component_health(component, name)
        
        # Validate system state
        system_validation = self.system_validator.validate_system_state(**components)
        
        # Compile health report
        health_report = {
            'timestamp': datetime.now().isoformat(),
            'overall_status': 'healthy',
            'system_health': system_health,
            'component_health': component_health,
            'system_validation': system_validation,
            'error_summary': self.error_handler.get_error_summary(),
            'performance_summary': self.performance_monitor.get_performance_summary()
        }
        
        # Determine overall status
        if system_health['overall_status'] != 'healthy' or not system_validation['overall_valid']:
            health_report['overall_status'] = 'critical'
        elif any(comp['status'] == 'warning' for comp in component_health.values()):
            health_report['overall_status'] = 'warning'
        
        self.logger.info(f"Health check completed. Overall status: {health_report['overall_status']}")
        
        return health_report
    
    def run_full_pipeline(self, data_path: str, feature_version: Optional[str] = None) -> Dict[str, Any]:
        """
        Run the complete end-to-end pipeline.
        
        Args:
            data_path: Path to input data file
            feature_version: Optional version identifier for features
        
        Returns:
            Dictionary with complete pipeline results
        """
        # Start performance monitoring for full pipeline
        pipeline_op_id = self.performance_monitor.start_operation('pipeline', 'run_full_pipeline', data_path=data_path)
        
        try:
            self.logger.info("Starting full pipeline execution", 
                           data_path=data_path, feature_version=feature_version)
            start_time = datetime.now()
            
            # Run initial health check
            initial_health = self.run_health_check()
            if initial_health['overall_status'] == 'critical':
                raise ModelError("Pipeline health check failed - cannot proceed with execution")
            
            # Step 1: Load data
            self.logger.info("Pipeline Step 1: Loading data")
            data = self.load_data(data_path)
            
            # Step 2: Create features
            self.logger.info("Pipeline Step 2: Creating features")
            features = self.create_features(data, feature_version)
            
            # Step 3: Train model
            self.logger.info("Pipeline Step 3: Training model")
            model = self.train_model(features)
            
            # Step 3.5: Train ensemble model (optional)
            self.logger.info("Pipeline Step 3.5: Training ensemble model")
            ensemble_model = self.train_ensemble_model(features)
            
            # Step 4: Fit optimizer
            self.logger.info("Pipeline Step 4: Fitting optimizer")
            optimizer = self.fit_optimizer(data)
            
            # Step 5: Run backtest
            self.logger.info("Pipeline Step 5: Running backtest")
            backtest_results = self.run_backtest(features)
            
            # Step 6: Calculate score
            self.logger.info("Pipeline Step 6: Calculating score")
            score_results = self.calculate_score(backtest_results)
            
            # Run final health check
            final_health = self.run_health_check()
            
            # Compile results
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            
            pipeline_results = {
                'execution_metadata': {
                    'start_time': start_time.isoformat(),
                    'end_time': end_time.isoformat(),
                    'execution_time_seconds': execution_time,
                    'data_path': data_path,
                    'feature_version': feature_version or self.config.get('feature_engineering.version', 'v1'),
                    'n_data_points': len(data),
                    'n_features': len(features.columns),
                    'n_backtest_periods': len(backtest_results),
                    'initial_health_status': initial_health['overall_status'],
                    'final_health_status': final_health['overall_status']
                },
                'model_performance': {
                    'algorithm': model.algorithm,
                    'training_metadata': model.get_training_metadata(),
                    'cross_validation_score': model.cross_validate(
                        features[[col for col in features.columns 
                                if col not in {self.config.get('data.timestamp_column', 'timestamp'),
                                             self.config.get('data.forward_returns_column', 'forward_returns'),
                                             self.config.get('data.risk_free_rate_column', 'risk_free_rate')}]],
                        features[self.config.get('data.forward_returns_column', 'forward_returns')].dropna()
                    )['test_score_mean']
                },
                'backtest_performance': self.backtester.get_performance_metrics(),
                'scoring_results': score_results,
                'optimizer_parameters': optimizer.get_fitted_parameters(),
                'health_reports': {
                    'initial_health': initial_health,
                    'final_health': final_health
                },
                'performance_summary': self.performance_monitor.get_performance_summary(),
                'error_summary': self.error_handler.get_error_summary()
            }
            
            # Save complete results
            results_path = os.path.join(
                self.config.get('data.results_path', 'results'),
                f"pipeline_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            )
            os.makedirs(os.path.dirname(results_path), exist_ok=True)
            
            with open(results_path, 'w') as f:
                json.dump(pipeline_results, f, indent=2, default=str)
            
            # End performance monitoring with success
            self.performance_monitor.end_operation(
                pipeline_op_id, success=True, 
                execution_time_seconds=execution_time,
                final_score=score_results['final_score']
            )
            
            self.pipeline_results = pipeline_results
            
            self.logger.info(f"Pipeline completed successfully in {execution_time:.2f} seconds",
                           execution_time_seconds=execution_time,
                           final_score=score_results['final_score'],
                           health_status=final_health['overall_status'])
            
            return pipeline_results
            
        except Exception as e:
            # Handle pipeline-level error
            error_context = self.error_handler.handle_error(
                error=e,
                component='pipeline',
                operation='run_full_pipeline',
                input_data={'data_path': data_path, 'feature_version': feature_version}
            )
            
            # End performance monitoring with failure
            self.performance_monitor.end_operation(pipeline_op_id, success=False, error=str(e))
            
            self.logger.error(f"Pipeline execution failed: {e}",
                            data_path=data_path,
                            feature_version=feature_version,
                            error_type=type(e).__name__)
            raise ModelError(f"Pipeline execution failed: {e}")
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """
        Get current pipeline status and component states.
        
        Returns:
            Dictionary with pipeline status information
        """
        return {
            'components_initialized': {
                'feature_engineering': self.feature_engineering is not None,
                'prediction_model': self.prediction_model is not None,
                'leverage_optimizer': self.leverage_optimizer is not None,
                'backtester': self.backtester is not None,
                'scorer': self.scorer is not None
            },
            'components_fitted': {
                'prediction_model': self.prediction_model.is_fitted_ if self.prediction_model else False,
                'leverage_optimizer': self.leverage_optimizer.is_fitted_ if self.leverage_optimizer else False
            },
            'pipeline_results_available': bool(self.pipeline_results),
            'configuration': self.config.config
        }
    
    def save_pipeline_state(self, path: str) -> None:
        """
        Save complete pipeline state for later restoration.
        
        Args:
            path: Directory path to save pipeline state
        """
        try:
            os.makedirs(path, exist_ok=True)
            
            # Save configuration
            self.config.save(os.path.join(path, 'config.json'))
            
            # Save fitted components
            # If ensemble is available, prioritize it over single model
            if self.ensemble_model and self.ensemble_model.is_fitted_:
                self.ensemble_model.save_ensemble(os.path.join(path, 'ensemble_model.pkl'))
                self.logger.info("Saved ensemble model (contains all individual models)")
            elif self.prediction_model and self.prediction_model.is_fitted_:
                self.prediction_model.save_model(os.path.join(path, 'prediction_model.pkl'))
                self.logger.info("Saved single prediction model")
            
            if self.leverage_optimizer and self.leverage_optimizer.is_fitted_:
                self.leverage_optimizer.save_optimizer(os.path.join(path, 'leverage_optimizer.pkl'))
            
            # Save pipeline results if available
            if self.pipeline_results:
                with open(os.path.join(path, 'pipeline_results.json'), 'w') as f:
                    json.dump(self.pipeline_results, f, indent=2, default=str)
            
            self.logger.info(f"Pipeline state saved to {path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save pipeline state: {e}")
            raise ModelError(f"Failed to save pipeline state: {e}")
    
    def load_pipeline_state(self, path: str) -> None:
        """
        Load complete pipeline state from saved files.
        
        Args:
            path: Directory path containing saved pipeline state
        """
        try:
            # Load configuration
            config_path = os.path.join(path, 'config.json')
            if os.path.exists(config_path):
                self.config = PipelineConfig(config_path)
                self._setup_logging()
            
            # Initialize components
            self._initialize_components()
            
            # Load fitted models
            model_path = os.path.join(path, 'prediction_model.pkl')
            if os.path.exists(model_path):
                self.prediction_model.load_model(model_path)
            
            ensemble_path = os.path.join(path, 'ensemble_model.pkl')
            if os.path.exists(ensemble_path):
                if self.ensemble_model is None:
                    self.ensemble_model = ModelEnsemble()
                self.ensemble_model.load_ensemble(ensemble_path)
            
            optimizer_path = os.path.join(path, 'leverage_optimizer.pkl')
            if os.path.exists(optimizer_path):
                self.leverage_optimizer.load_optimizer(optimizer_path)
            
            # Load pipeline results
            results_path = os.path.join(path, 'pipeline_results.json')
            if os.path.exists(results_path):
                with open(results_path, 'r') as f:
                    self.pipeline_results = json.load(f)
            
            self.logger.info(f"Pipeline state loaded from {path}")
            
        except Exception as e:
            self.logger.error(f"Failed to load pipeline state: {e}")
            raise ModelError(f"Failed to load pipeline state: {e}")


# Utility functions for pipeline management

def create_default_config(save_path: str) -> PipelineConfig:
    """
    Create and save a default configuration file.
    
    Args:
        save_path: Path to save the configuration file
    
    Returns:
        PipelineConfig instance with default settings
    """
    config = PipelineConfig()
    config.save(save_path)
    return config


def run_pipeline_from_config(config_path: str, data_path: str) -> Dict[str, Any]:
    """
    Convenience function to run pipeline from configuration file.
    
    Args:
        config_path: Path to configuration file
        data_path: Path to input data file
    
    Returns:
        Dictionary with pipeline results
    """
    pipeline = HullTacticalPipeline(config_path)
    return pipeline.run_full_pipeline(data_path)


def compare_pipeline_configurations(configs: Dict[str, str], data_path: str) -> pl.DataFrame:
    """
    Compare multiple pipeline configurations on the same data.
    
    Args:
        configs: Dictionary mapping configuration names to config file paths
        data_path: Path to input data file
    
    Returns:
        DataFrame with comparison results
    """
    results = []
    
    for config_name, config_path in configs.items():
        try:
            pipeline = HullTacticalPipeline(config_path)
            pipeline_results = pipeline.run_full_pipeline(data_path)
            
            result = {
                'config_name': config_name,
                'final_score': pipeline_results['scoring_results']['final_score'],
                'sharpe_ratio': pipeline_results['scoring_results']['sharpe_ratio'],
                'total_return': pipeline_results['backtest_performance']['total_strategy_return'],
                'max_drawdown': pipeline_results['backtest_performance']['max_drawdown'],
                'volatility': pipeline_results['backtest_performance']['strategy_volatility'],
                'execution_time': pipeline_results['execution_metadata']['execution_time_seconds'],
                'algorithm': pipeline_results['model_performance']['algorithm'],
                'status': 'success'
            }
            
        except Exception as e:
            result = {
                'config_name': config_name,
                'status': 'failed',
                'error': str(e),
                'final_score': np.nan
            }
        
        results.append(result)
    
    comparison_df = pl.DataFrame(results)
    
    # Sort by final score
    if 'final_score' in comparison_df.columns:
        comparison_df = comparison_df.sort_values('final_score', ascending=False, na_last=True)
    
    return comparison_df