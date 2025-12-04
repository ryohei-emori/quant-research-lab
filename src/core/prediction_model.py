"""
PredictionModel component for the Hull Tactical System.

This module provides:
- PredictionModel class with fit and predict methods
- Model persistence (save_model, load_model) functionality
- Automatic preprocessing and missing data handling
- Cross-validation and model selection capabilities
- Support for multiple algorithms and ensemble methods

Requirements addressed: 1.1, 1.2, 1.3, 1.4, 1.5
"""

import os
import pickle
import warnings
from typing import Dict, List, Optional, Union, Any, Tuple
from datetime import datetime
import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import cross_val_score, cross_validate, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb

# Use absolute imports (PYTHONPATH=/workspace/src)
from utils.validation import ValidationError, ModelError, validate_not_none, validate_dataframe_structure, validate_consistent_length
from utils.data_models import validate_polars_dataframe, MarketData, Prediction, to_prediction
from framework.interfaces import registry
import plugins  # Auto-register plugins


class PredictionModel:
    """
    Machine learning model for forward return prediction.
    
    Supports multiple algorithms, automatic preprocessing, missing data handling,
    model persistence, and cross-validation capabilities.
    """
    
# Algorithms are now managed by the plugin system
    # See plugins/algorithms.py for available implementations
    
    def __init__(self, 
                 algorithm: str = 'random_forest',
                 algorithm_params: Optional[Dict[str, Any]] = None,
                 scaler_type: str = 'standard',
                 imputer_type: str = 'simple',
                 handle_missing: bool = True,
                 feature_selection: bool = False,
                 random_state: int = 42):
        """
        Initialize PredictionModel.
        
        Args:
            algorithm: Algorithm to use ('linear', 'ridge', 'lasso', 'random_forest', 
                      'gradient_boosting', 'xgboost', 'lightgbm')
            algorithm_params: Parameters for the algorithm
            scaler_type: Type of scaler ('standard', 'robust', 'none')
            imputer_type: Type of imputer ('simple', 'knn', 'none')
            handle_missing: Whether to handle missing data automatically
            feature_selection: Whether to perform automatic feature selection
            random_state: Random state for reproducibility
        
        Raises:
            ValidationError: If algorithm is not supported
        """
        # Validate algorithm is available via plugins
        available_algorithms = registry.list_algorithms()
        if algorithm not in available_algorithms:
            raise ValidationError(f"Algorithm '{algorithm}' not available. "
                                f"Available: {available_algorithms}")
        
        self.algorithm_name = algorithm
        self.algorithm_plugin = registry.get_algorithm(algorithm)
        self.algorithm_params = algorithm_params or {}
        self.scaler_type = scaler_type
        self.imputer_type = imputer_type
        self.handle_missing = handle_missing
        self.feature_selection = feature_selection
        self.random_state = random_state
        
        # Initialize components
        self.model = None
        self.scaler = None
        self.imputer = None
        self.feature_names_ = None
        self.is_fitted_ = False
        
        # Training metadata
        self.training_metadata_ = {}
        
        self._initialize_components()
    
    def _initialize_components(self) -> None:
        """Initialize preprocessing components."""
        # Initialize scaler
        if self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.scaler_type == 'robust':
            self.scaler = RobustScaler()
        elif self.scaler_type == 'none':
            self.scaler = None
        else:
            raise ValidationError(f"Unsupported scaler type: {self.scaler_type}")
        
        # Initialize imputer
        if self.imputer_type == 'simple':
            self.imputer = SimpleImputer(strategy='median')
        elif self.imputer_type == 'knn':
            self.imputer = KNNImputer(n_neighbors=5)
        elif self.imputer_type == 'none':
            self.imputer = None
        else:
            raise ValidationError(f"Unsupported imputer type: {self.imputer_type}")
        
        # Initialize model using plugin system
        default_params = self.algorithm_plugin.get_default_params()
        
        # Merge default params with user params
        merged_params = {**default_params, **self.algorithm_params}
        
        # Add random state if supported
        if 'random_state' in default_params:
            merged_params.setdefault('random_state', self.random_state)
        
        self.model = self.algorithm_plugin.create_model(merged_params)
    
    def fit(self, X: pl.DataFrame, y: pl.Series) -> 'PredictionModel':
        """
        Fit the prediction model to training data.
        
        Args:
            X: Feature matrix (Polars DataFrame)
            y: Target values (Polars Series) - forward returns
        
        Returns:
            Self for method chaining
        
        Raises:
            ValidationError: If input data is invalid
            ModelError: If model fitting fails
        """
        try:
            # Validate inputs
            validate_polars_dataframe(X, required_columns=[], min_rows=10)
            
            if X.height != y.len():
                raise ValidationError(f"X and y must have same length: {X.height} vs {y.len()}")
            
            if y.len() < 10:
                raise ValidationError("Need at least 10 samples for training")
            
            # Store feature names
            self.feature_names_ = list(X.columns)
            
            # Preprocess data (this will convert to numpy internally)
            X_processed = self._preprocess_features(X, fit=True)
            y_processed = self._preprocess_target(y)
            
            # Fit model
            self.model.fit(X_processed, y_processed)
            self.is_fitted_ = True
            
            # Store training metadata
            self.training_metadata_ = {
                'n_samples': len(X),
                'n_features': len(X.columns),
                'feature_names': self.feature_names_,
                'algorithm': self.algorithm_name,
                'algorithm_params': self.algorithm_params,
                'training_date': datetime.now().isoformat(),
                'target_mean': float(y.mean()),
                'target_std': float(y.std())
            }
            
            return self
            
        except Exception as e:
            if isinstance(e, ValidationError):
                raise
            raise ModelError(f"Model fitting failed: {e}")
    
    def predict(self, X: pl.DataFrame) -> np.ndarray:
        """
        Generate predictions for new data.
        
        Args:
            X: Feature matrix (Polars DataFrame)
        
        Returns:
            Array of predicted forward returns
        
        Raises:
            ValidationError: If input data is invalid
            ModelError: If model is not fitted or prediction fails
        """
        if not self.is_fitted_:
            raise ModelError("Model must be fitted before making predictions")
        
        try:
            # Validate input
            validate_polars_dataframe(X, required_columns=[], min_rows=1)
            
            # Check feature consistency
            if self.feature_names_ and list(X.columns) != self.feature_names_:
                missing_features = set(self.feature_names_) - set(X.columns)
                extra_features = set(X.columns) - set(self.feature_names_)
                
                if missing_features:
                    raise ValidationError(f"Missing features: {missing_features}")
                if extra_features:
                    warnings.warn(f"Extra features will be ignored: {extra_features}")
                
                # Reorder and select features to match training
                X = X.select(self.feature_names_)
            
            # Preprocess data (this will convert to numpy internally)
            X_processed = self._preprocess_features(X, fit=False)
            
            # Make predictions
            predictions = self.model.predict(X_processed)
            
            return predictions
            
        except Exception as e:
            if isinstance(e, (ValidationError, ModelError)):
                raise
            raise ModelError(f"Prediction failed: {e}")
    
    def predict_with_confidence(self, X: pl.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions with confidence estimates.
        
        Args:
            X: Feature matrix (DataFrame)
        
        Returns:
            Tuple of (predictions, confidence_scores)
            
        Note:
            Confidence estimation method depends on the algorithm:
            - Tree-based: Uses prediction variance across trees
            - Linear: Uses prediction intervals
            - Others: Returns uniform confidence
        """
        predictions = self.predict(X)
        
        # Algorithm-specific confidence estimation
        if self.algorithm_name in ['random_forest', 'gradient_boosting']:
            # For tree-based models, use prediction variance
            if hasattr(self.model, 'estimators_'):
                tree_predictions = np.array([
                    tree.predict(self._preprocess_features(X, fit=False))
                    for tree in self.model.estimators_
                ])
                confidence = 1.0 / (1.0 + np.std(tree_predictions, axis=0))
            else:
                confidence = np.ones(len(predictions)) * 0.5
        else:
            # For other models, return uniform confidence
            confidence = np.ones(len(predictions)) * 0.5
        
        return predictions, confidence
    
    def _preprocess_features(self, X: pl.DataFrame, fit: bool = False) -> np.ndarray:
        """
        Preprocess feature matrix.
        
        Args:
            X: Feature matrix
            fit: Whether to fit preprocessors
        
        Returns:
            Preprocessed feature array
        """
        X_processed = X.clone()
        
        # Convert to numpy for sklearn compatibility
        X_numpy = X_processed.to_numpy()
        
        # Handle missing values
        if self.handle_missing and self.imputer is not None:
            if fit:
                X_numpy = self.imputer.fit_transform(X_numpy)
            else:
                X_numpy = self.imputer.transform(X_numpy)
        
        # Scale features
        if self.scaler is not None:
            if fit:
                X_numpy = self.scaler.fit_transform(X_numpy)
            else:
                X_numpy = self.scaler.transform(X_numpy)
        
        return X_numpy
    
    def _preprocess_target(self, y: pl.Series) -> np.ndarray:
        """
        Preprocess target variable.
        
        Args:
            y: Target series
        
        Returns:
            Preprocessed target array
        """
        # For now, just convert to numpy array
        # Could add target transformations here (e.g., log, standardization)
        return y.to_numpy()
    
    def cross_validate(self, 
                      X: pl.DataFrame, 
                      y: pl.Series,
                      cv: int = 5,
                      scoring: str = 'neg_mean_squared_error',
                      return_train_score: bool = False) -> Dict[str, Any]:
        """
        Perform cross-validation on the model.
        
        Args:
            X: Feature matrix
            y: Target values
            cv: Number of cross-validation folds
            scoring: Scoring metric
            return_train_score: Whether to return training scores
        
        Returns:
            Dictionary with cross-validation results
        
        Raises:
            ValidationError: If input data is invalid
            ModelError: If cross-validation fails
        """
        try:
            # Validate inputs
            validate_not_none(X, "X")
            validate_not_none(y, "y")
            validate_dataframe_structure(X, required_columns=[], name="X")
            validate_consistent_length([X, y])
            
            # Use TimeSeriesSplit for time series data
            cv_splitter = TimeSeriesSplit(n_splits=cv)
            
            # Preprocess data
            X_processed = self._preprocess_features(X, fit=True)
            y_processed = self._preprocess_target(y)
            
            # Perform cross-validation
            cv_results = cross_validate(
                self.model, X_processed, y_processed,
                cv=cv_splitter, scoring=scoring,
                return_train_score=return_train_score
            )
            
            test_scores = cv_results['test_score']
            results = {
                'test_scores': test_scores,
                'test_score_mean': test_scores.mean(),
                'test_score_std': test_scores.std(),
                'cv_folds': cv,
                'scoring': scoring
            }
            
            if return_train_score and 'train_score' in cv_results:
                train_scores = cv_results['train_score']
                results.update({
                    'train_scores': train_scores,
                    'train_score_mean': train_scores.mean(),
                    'train_score_std': train_scores.std()
                })
            
            return results
            
        except Exception as e:
            if isinstance(e, ValidationError):
                raise
            raise ModelError(f"Cross-validation failed: {e}")
    
    def evaluate(self, X: pl.DataFrame, y: pl.Series) -> Dict[str, float]:
        """
        Evaluate model performance on test data.
        
        Args:
            X: Feature matrix
            y: True target values
        
        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(X)
        
        return {
            'mse': mean_squared_error(y, predictions),
            'mae': mean_absolute_error(y, predictions),
            'r2': r2_score(y, predictions),
            'rmse': np.sqrt(mean_squared_error(y, predictions))
        }
    
    def save_model(self, path: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            path: File path to save the model
        
        Raises:
            ModelError: If model is not fitted or saving fails
        """
        if not self.is_fitted_:
            raise ModelError("Cannot save unfitted model")
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            # Prepare model data
            model_data = {
                'model': self.model,
                'scaler': self.scaler,
                'imputer': self.imputer,
                'feature_names_': self.feature_names_,
                'algorithm': self.algorithm_name,
                'algorithm_params': self.algorithm_params,
                'scaler_type': self.scaler_type,
                'imputer_type': self.imputer_type,
                'handle_missing': self.handle_missing,
                'feature_selection': self.feature_selection,
                'random_state': self.random_state,
                'is_fitted_': self.is_fitted_,
                'training_metadata_': self.training_metadata_
            }
            
            # Save to pickle file
            with open(path, 'wb') as f:
                pickle.dump(model_data, f)
                
        except Exception as e:
            raise ModelError(f"Failed to save model: {e}")
    
    def load_model(self, path: str) -> 'PredictionModel':
        """
        Load a trained model from disk.
        
        Args:
            path: File path to load the model from
        
        Returns:
            Self for method chaining
        
        Raises:
            ModelError: If loading fails
        """
        try:
            # Load model data
            with open(path, 'rb') as f:
                model_data = pickle.load(f)
            
            # Restore model state
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.imputer = model_data['imputer']
            self.feature_names_ = model_data['feature_names_']
            self.algorithm_name = model_data['algorithm']
            self.algorithm_params = model_data['algorithm_params']
            self.scaler_type = model_data['scaler_type']
            self.imputer_type = model_data['imputer_type']
            self.handle_missing = model_data['handle_missing']
            self.feature_selection = model_data['feature_selection']
            self.random_state = model_data['random_state']
            self.is_fitted_ = model_data['is_fitted_']
            self.training_metadata_ = model_data.get('training_metadata_', {})
            
            return self
            
        except Exception as e:
            raise ModelError(f"Failed to load model: {e}")
    
    def get_feature_importance(self) -> Optional[pl.DataFrame]:
        """
        Get feature importance scores if available.
        
        Returns:
            DataFrame with feature importance scores, or None if not available
        """
        if not self.is_fitted_:
            return None
        
        # Check if algorithm plugin supports feature importance
        if not self.algorithm_plugin.supports_feature_importance():
            return None
        
        if hasattr(self.model, 'feature_importances_'):
            return pl.DataFrame({
                'feature': self.feature_names_,
                'importance': self.model.feature_importances_
            }).sort('importance', descending=True)
        elif hasattr(self.model, 'coef_'):
            return pl.DataFrame({
                'feature': self.feature_names_,
                'importance': np.abs(self.model.coef_)
            }).sort('importance', descending=True)
        else:
            return None
    
    def get_training_metadata(self) -> Dict[str, Any]:
        """
        Get metadata about model training.
        
        Returns:
            Dictionary with training metadata
        """
        return self.training_metadata_.copy()
    
    def __repr__(self) -> str:
        """String representation of the model."""
        status = "fitted" if self.is_fitted_ else "not fitted"
        return f"PredictionModel(algorithm={self.algorithm_name}, status={status})"


class ModelSelector:
    """
    Utility class for comparing multiple algorithms and selecting the best one.
    """
    
    def __init__(self, 
                 algorithms: Optional[List[str]] = None,
                 cv_folds: int = 5,
                 scoring: str = 'neg_mean_squared_error',
                 random_state: int = 42):
        """
        Initialize ModelSelector.
        
        Args:
            algorithms: List of algorithms to compare
            cv_folds: Number of cross-validation folds
            scoring: Scoring metric for comparison
            random_state: Random state for reproducibility
        """
        self.algorithms = algorithms or ['random_forest', 'xgboost', 'lightgbm']
        self.cv_folds = cv_folds
        self.scoring = scoring
        self.random_state = random_state
        self.results_ = {}
        self.best_model_ = None
    
    def compare_algorithms(self, 
                          X: pl.DataFrame, 
                          y: pl.Series,
                          algorithm_params: Optional[Dict[str, Dict]] = None) -> Dict[str, Dict]:
        """
        Compare multiple algorithms using cross-validation.
        
        Args:
            X: Feature matrix
            y: Target values
            algorithm_params: Dictionary mapping algorithm names to their parameters
        
        Returns:
            Dictionary with comparison results
        """
        algorithm_params = algorithm_params or {}
        results = {}
        
        for algorithm in self.algorithms:
            try:
                # Get parameters for this algorithm
                params = algorithm_params.get(algorithm, {})
                
                # Create and evaluate model
                model = PredictionModel(
                    algorithm=algorithm,
                    algorithm_params=params,
                    random_state=self.random_state
                )
                
                cv_results = model.cross_validate(
                    X, y, cv=self.cv_folds, scoring=self.scoring
                )
                
                results[algorithm] = {
                    'cv_score_mean': cv_results['test_score_mean'],
                    'cv_score_std': cv_results['test_score_std'],
                    'model': model
                }
                
            except Exception as e:
                import traceback
                error_details = f"Cross-validation failed: {str(e)}"
                print(f"Error in {algorithm}: {error_details}")
                traceback.print_exc()  # Print full traceback for debugging
                results[algorithm] = {
                    'error': error_details,
                    'cv_score_mean': float('-inf'),
                    'cv_score_std': float('inf')
                }
        
        self.results_ = results
        
        # Find best model (highest score for neg_mean_squared_error means lowest error)
        best_algorithm = max(results.keys(), 
                           key=lambda k: results[k].get('cv_score_mean', float('-inf')))
        
        if 'model' in results[best_algorithm]:
            self.best_model_ = results[best_algorithm]['model']
        
        return results
    
    def get_best_model(self) -> Optional[PredictionModel]:
        """
        Get the best performing model.
        
        Returns:
            Best PredictionModel instance, or None if no comparison has been run
        """
        return self.best_model_
    
    def get_results_summary(self) -> pl.DataFrame:
        """
        Get a summary of comparison results.
        
        Returns:
            DataFrame with algorithm comparison results
        """
        if not self.results_:
            return pl.DataFrame()
        
        summary_data = []
        for algorithm, results in self.results_.items():
            summary_data.append({
                'algorithm': algorithm,
                'cv_score_mean': results.get('cv_score_mean', np.nan),
                'cv_score_std': results.get('cv_score_std', np.nan),
                'error': results.get('error', None)
            })
        
        df = pl.DataFrame(summary_data)
        if not df.is_empty():
            df = df.sort('cv_score_mean', descending=True)
        
        return df

# Additional utility functions for model performance tracking

def create_model_comparison_report(models: Dict[str, PredictionModel], 
                                 X_test: pl.DataFrame, 
                                 y_test: pl.Series) -> pl.DataFrame:
    """
    Create a comprehensive comparison report for multiple models.
    
    Args:
        models: Dictionary mapping model names to PredictionModel instances
        X_test: Test feature matrix
        y_test: Test target values
    
    Returns:
        DataFrame with detailed comparison metrics
    """
    results = []
    
    for name, model in models.items():
        try:
            if not model.is_fitted_:
                continue
                
            # Get predictions and evaluation metrics
            predictions = model.predict(X_test)
            metrics = model.evaluate(X_test, y_test)
            
            # Get training metadata
            metadata = model.get_training_metadata()
            
            # Compile results
            result = {
                'model_name': name,
                'algorithm': model.algorithm,
                'n_features': metadata.get('n_features', 0),
                'training_samples': metadata.get('n_samples', 0),
                'mse': metrics['mse'],
                'mae': metrics['mae'],
                'r2': metrics['r2'],
                'rmse': metrics['rmse'],
                'prediction_mean': np.mean(predictions),
                'prediction_std': np.std(predictions),
                'training_date': metadata.get('training_date', 'Unknown')
            }
            
            results.append(result)
            
        except Exception as e:
            # Add error information
            results.append({
                'model_name': name,
                'algorithm': getattr(model, 'algorithm', 'Unknown'),
                'error': str(e)
            })
    
    return pl.DataFrame(results)


def track_model_performance(model: PredictionModel,
                          X_train: pl.DataFrame,
                          y_train: pl.Series,
                          X_val: pl.DataFrame,
                          y_val: pl.Series,
                          save_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Track comprehensive model performance metrics.
    
    Args:
        model: Fitted PredictionModel instance
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        save_path: Optional path to save performance report
    
    Returns:
        Dictionary with comprehensive performance metrics
    """
    if not model.is_fitted_:
        raise ModelError("Model must be fitted before tracking performance")
    
    # Training performance
    train_metrics = model.evaluate(X_train, y_train)
    train_predictions = model.predict(X_train)
    
    # Validation performance
    val_metrics = model.evaluate(X_val, y_val)
    val_predictions = model.predict(X_val)
    
    # Feature importance
    feature_importance = model.get_feature_importance()
    
    # Training metadata
    metadata = model.get_training_metadata()
    
    # Compile comprehensive report
    performance_report = {
        'model_info': {
            'algorithm': model.algorithm,
            'algorithm_params': model.algorithm_params,
            'scaler_type': model.scaler_type,
            'imputer_type': model.imputer_type,
            'random_state': model.random_state
        },
        'training_metrics': train_metrics,
        'validation_metrics': val_metrics,
        'training_metadata': metadata,
        'prediction_statistics': {
            'train_pred_mean': float(np.mean(train_predictions)),
            'train_pred_std': float(np.std(train_predictions)),
            'val_pred_mean': float(np.mean(val_predictions)),
            'val_pred_std': float(np.std(val_predictions)),
            'train_target_mean': float(np.mean(y_train)),
            'train_target_std': float(np.std(y_train)),
            'val_target_mean': float(np.mean(y_val)),
            'val_target_std': float(np.std(y_val))
        },
        'overfitting_indicators': {
            'mse_ratio': val_metrics['mse'] / train_metrics['mse'],
            'mae_ratio': val_metrics['mae'] / train_metrics['mae'],
            'r2_difference': train_metrics['r2'] - val_metrics['r2']
        }
    }
    
    # Add feature importance if available
    if feature_importance is not None:
        performance_report['feature_importance'] = {
            'top_10_features': feature_importance.head(10).to_dict(),
            'importance_concentration': float(feature_importance.head(5).sum() / feature_importance.sum())
        }
    
    # Save report if path provided
    if save_path:
        import json
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(performance_report, f, indent=2, default=str)
    
    return performance_report


def optimize_hyperparameters(algorithm: str,
                           X: pl.DataFrame,
                           y: pl.Series,
                           param_grid: Dict[str, List],
                           cv_folds: int = 5,
                           scoring: str = 'neg_mean_squared_error',
                           n_trials: int = 50,
                           random_state: int = 42) -> Tuple[PredictionModel, Dict[str, Any]]:
    """
    Optimize hyperparameters using Optuna.
    
    Args:
        algorithm: Algorithm name
        X: Feature matrix
        y: Target values
        param_grid: Dictionary with parameter ranges
        cv_folds: Number of CV folds
        scoring: Scoring metric
        n_trials: Number of optimization trials
        random_state: Random state
    
    Returns:
        Tuple of (best_model, optimization_results)
    """
    try:
        import optuna
        from sklearn.model_selection import cross_val_score, TimeSeriesSplit
        
        def objective(trial):
            # Sample parameters
            params = {}
            for param_name, param_range in param_grid.items():
                if isinstance(param_range[0], int):
                    params[param_name] = trial.suggest_int(param_name, param_range[0], param_range[1])
                elif isinstance(param_range[0], float):
                    params[param_name] = trial.suggest_float(param_name, param_range[0], param_range[1])
                else:
                    params[param_name] = trial.suggest_categorical(param_name, param_range)
            
            # Create and evaluate model
            model = PredictionModel(
                algorithm=algorithm,
                algorithm_params=params,
                random_state=random_state
            )
            
            # Cross-validation
            cv_splitter = TimeSeriesSplit(n_splits=cv_folds)
            X_processed = model._preprocess_features(X, fit=True)
            y_processed = model._preprocess_target(y)
            
            scores = cross_val_score(
                model.model, X_processed, y_processed,
                cv=cv_splitter, scoring=scoring
            )
            
            return scores.mean()
        
        # Run optimization
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        # Create best model
        best_model = PredictionModel(
            algorithm=algorithm,
            algorithm_params=study.best_params,
            random_state=random_state
        )
        
        optimization_results = {
            'best_params': study.best_params,
            'best_score': study.best_value,
            'n_trials': len(study.trials),
            'optimization_history': [(trial.number, trial.value) for trial in study.trials]
        }
        
        return best_model, optimization_results
        
    except ImportError:
        raise ModelError("Optuna is required for hyperparameter optimization. Install with: pip install optuna")
    except Exception as e:
        raise ModelError(f"Hyperparameter optimization failed: {e}")


def create_ensemble_model(models: List[PredictionModel], 
                         weights: Optional[List[float]] = None,
                         method: str = 'average') -> 'EnsembleModel':
    """
    Create an ensemble model from multiple trained models.
    
    Args:
        models: List of fitted PredictionModel instances
        weights: Optional weights for each model
        method: Ensemble method ('average', 'weighted_average')
    
    Returns:
        EnsembleModel instance
    """
    return EnsembleModel(models, weights, method)


class EnsembleModel:
    """
    Ensemble model that combines predictions from multiple PredictionModel instances.
    """
    
    def __init__(self, 
                 models: List[PredictionModel],
                 weights: Optional[List[float]] = None,
                 method: str = 'average'):
        """
        Initialize ensemble model.
        
        Args:
            models: List of fitted PredictionModel instances
            weights: Optional weights for each model
            method: Ensemble method ('average', 'weighted_average')
        """
        if not models:
            raise ValidationError("At least one model is required for ensemble")
        
        # Validate all models are fitted
        for i, model in enumerate(models):
            if not model.is_fitted_:
                raise ValidationError(f"Model {i} is not fitted")
        
        self.models = models
        self.method = method
        
        if weights is not None:
            if len(weights) != len(models):
                raise ValidationError("Number of weights must match number of models")
            self.weights = np.array(weights) / np.sum(weights)  # Normalize weights
        else:
            self.weights = np.ones(len(models)) / len(models)  # Equal weights
        
        self.is_fitted_ = True
    
    def predict(self, X: pl.DataFrame) -> np.ndarray:
        """
        Generate ensemble predictions.
        
        Args:
            X: Feature matrix
        
        Returns:
            Array of ensemble predictions
        """
        predictions = np.array([model.predict(X) for model in self.models])
        
        if self.method == 'average':
            return np.mean(predictions, axis=0)
        elif self.method == 'weighted_average':
            return np.average(predictions, axis=0, weights=self.weights)
        else:
            raise ValidationError(f"Unsupported ensemble method: {self.method}")
    
    def predict_with_confidence(self, X: pl.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate ensemble predictions with confidence estimates.
        
        Args:
            X: Feature matrix
        
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        predictions = np.array([model.predict(X) for model in self.models])
        ensemble_pred = np.average(predictions, axis=0, weights=self.weights)
        
        # Use prediction variance as confidence measure
        confidence = 1.0 / (1.0 + np.var(predictions, axis=0))
        
        return ensemble_pred, confidence
    
    def evaluate(self, X: pl.DataFrame, y: pl.Series) -> Dict[str, float]:
        """
        Evaluate ensemble performance.
        
        Args:
            X: Feature matrix
            y: True target values
        
        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(X)
        
        return {
            'mse': mean_squared_error(y, predictions),
            'mae': mean_absolute_error(y, predictions),
            'r2': r2_score(y, predictions),
            'rmse': np.sqrt(mean_squared_error(y, predictions))
        }
    
    def get_model_contributions(self, X: pl.DataFrame) -> pl.DataFrame:
        """
        Get individual model contributions to ensemble predictions.
        
        Args:
            X: Feature matrix
        
        Returns:
            DataFrame with individual model predictions and weights
        """
        predictions_data = {}
        
        for i, model in enumerate(self.models):
            predictions_data[f'model_{i}_{model.algorithm}'] = model.predict(X)
        
        predictions_data['ensemble'] = self.predict(X)
        predictions_data['weights'] = [self.weights] * len(X)
        
        return pl.DataFrame(predictions_data)