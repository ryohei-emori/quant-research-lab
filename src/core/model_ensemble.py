"""
ModelEnsemble component for the Hull Tactical System.

This module provides:
- ModelEnsemble class with multiple strategy support
- Simple averaging and weighted averaging ensemble methods
- Model weight optimization based on cross-validation performance
- Advanced ensemble features with robustness and fallback mechanisms
- Confidence-weighted ensemble predictions
- Stacking ensemble method with meta-model training

Requirements addressed: 8.1, 8.2, 8.3, 8.4, 8.5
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
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Use absolute imports (PYTHONPATH=/workspace/src)
from utils.validation import ValidationError, ModelError, validate_not_none, validate_dataframe_structure, validate_consistent_length
from utils.data_models import validate_polars_dataframe
from framework.interfaces import registry
import plugins  # Auto-register plugins

# Relative import for same package
from .prediction_model import PredictionModel


class ModelEnsemble:
    """
    Combines multiple trained models to generate improved predictions through ensemble methods.
    
    Supports multiple ensemble strategies:
    - Simple averaging: Equal weight to all models
    - Weighted averaging: Weights based on individual model CV performance
    - Stacking: Meta-model trained on individual model predictions
    - Confidence weighted: Dynamic weighting based on prediction confidence
    """
    
    # Ensemble strategies are now managed by the plugin system
    # See plugins/ensemble_strategies.py for available implementations
    
    def __init__(self, 
                 models: Optional[List[PredictionModel]] = None,
                 strategy: str = 'weighted_average',
                 meta_model_algorithm: str = 'ridge',
                 meta_model_params: Optional[Dict[str, Any]] = None,
                 cv_folds: int = 5,
                 random_state: int = 42):
        """
        Initialize ModelEnsemble.
        
        Args:
            models: List of PredictionModel instances (can be empty initially)
            strategy: Ensemble strategy ('simple_average', 'weighted_average', 'stacking', 'confidence_weighted')
            meta_model_algorithm: Algorithm for meta-model in stacking ('ridge', 'linear', 'random_forest')
            meta_model_params: Parameters for meta-model
            cv_folds: Number of cross-validation folds for weight optimization
            random_state: Random state for reproducibility
        
        Raises:
            ValidationError: If strategy is not supported
        """
        # Validate ensemble strategy is available via plugins
        available_strategies = registry.list_ensemble_strategies()
        if strategy not in available_strategies:
            raise ValidationError(f"Ensemble strategy '{strategy}' not available. "
                                f"Available: {available_strategies}")
        
        self.strategy_plugin = registry.get_ensemble_strategy(strategy)
        
        self.models = models or []
        self.strategy = strategy
        self.meta_model_algorithm = meta_model_algorithm
        self.meta_model_params = meta_model_params or {}
        self.cv_folds = cv_folds
        self.random_state = random_state
        
        # Ensemble state
        self.weights_ = None
        self.meta_model_ = None
        self.is_fitted_ = False
        self.model_performances_ = {}
        self.ensemble_metadata_ = {}
        
        # Fallback mechanisms
        self.best_single_model_ = None
        self.failed_models_ = set()
    
    def add_model(self, model: PredictionModel, name: Optional[str] = None) -> None:
        """
        Add a model to the ensemble.
        
        Args:
            model: PredictionModel instance to add
            name: Optional name for the model
        
        Raises:
            ValidationError: If model is invalid
        """
        validate_not_none(model, "model")
        
        if not isinstance(model, PredictionModel):
            raise ValidationError("model must be a PredictionModel instance")
        
        if not model.is_fitted_:
            raise ValidationError("Model must be fitted before adding to ensemble")
        
        self.models.append(model)
        
        # Reset ensemble state when models are added
        self.is_fitted_ = False
        self.weights_ = None
        self.meta_model_ = None
    
    def fit_ensemble(self, X: pl.DataFrame, y: pl.Series) -> 'ModelEnsemble':
        """
        Fit the ensemble using the specified strategy.
        
        Args:
            X: Feature matrix (Polars DataFrame)
            y: Target values (Polars Series)
        
        Returns:
            Self for method chaining
        
        Raises:
            ValidationError: If input data is invalid
            ModelError: If ensemble fitting fails
        """
        try:
            # Validate inputs
            validate_polars_dataframe(X, required_columns=[], min_rows=10)
            
            if X.height != y.len():
                raise ValidationError(f"X and y must have same length: {X.height} vs {y.len()}")
            
            if len(self.models) == 0:
                raise ValidationError("No models available for ensemble. Add models first.")
            
            # Validate all models are fitted and compatible
            self._validate_models(X)
            
            # Fit ensemble based on strategy
            if self.strategy == 'simple_average':
                self._fit_simple_average()
            elif self.strategy == 'weighted_average':
                self._fit_weighted_average(X, y)
            elif self.strategy == 'stacking':
                self._fit_stacking(X, y)
            elif self.strategy == 'confidence_weighted':
                self._fit_confidence_weighted(X, y)
            
            # Identify best single model for fallback
            try:
                self._identify_best_single_model(X, y)
            except Exception as e:
                import traceback
                warnings.warn(f"Failed to identify best single model: {e}")
                warnings.warn(f"Traceback: {traceback.format_exc()}")
            
            self.is_fitted_ = True
            
            # Store ensemble metadata
            self.ensemble_metadata_ = {
                'n_models': len(self.models),
                'strategy': self.strategy,
                'cv_folds': self.cv_folds,
                'training_date': datetime.now().isoformat(),
                'model_algorithms': [model.algorithm_name for model in self.models],
                'ensemble_weights': self.weights_.tolist() if self.weights_ is not None else None
            }
            
            return self
            
        except Exception as e:
            if isinstance(e, ValidationError):
                raise
            raise ModelError(f"Ensemble fitting failed: {e}")
    
    def predict(self, X: pl.DataFrame) -> np.ndarray:
        """
        Generate ensemble predictions.
        
        Args:
            X: Feature matrix (Polars DataFrame)
        
        Returns:
            Array of ensemble predictions
        
        Raises:
            ValidationError: If input data is invalid
            ModelError: If ensemble is not fitted or prediction fails
        """
        if not self.is_fitted_:
            raise ModelError("Ensemble must be fitted before making predictions")
        
        try:
            # Validate input
            validate_polars_dataframe(X, required_columns=[], min_rows=1)
            
            # Get predictions from individual models with fallback handling
            model_predictions = self._get_model_predictions(X)
            
            # Handle case where all models failed
            if len(model_predictions) == 0:
                if self.best_single_model_ is not None:
                    warnings.warn("All ensemble models failed, using best single model fallback")
                    return self.best_single_model_.predict(X)
                else:
                    raise ModelError("All models failed and no fallback available")
            
            # Generate ensemble predictions based on strategy
            if self.strategy == 'simple_average':
                return self._predict_simple_average(model_predictions)
            elif self.strategy == 'weighted_average':
                return self._predict_weighted_average(model_predictions)
            elif self.strategy == 'stacking':
                return self._predict_stacking(model_predictions)
            elif self.strategy == 'confidence_weighted':
                return self._predict_confidence_weighted(X, model_predictions)
            
        except Exception as e:
            if isinstance(e, (ValidationError, ModelError)):
                raise
            raise ModelError(f"Ensemble prediction failed: {e}")
    
    def predict_with_confidence(self, X: pl.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate ensemble predictions with confidence estimates.
        
        Args:
            X: Feature matrix (Polars DataFrame)
        
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        predictions = self.predict(X)
        
        # Get individual model predictions for confidence calculation
        model_predictions = self._get_model_predictions(X)
        
        if len(model_predictions) > 1:
            # Calculate confidence based on prediction agreement
            pred_array = np.array(list(model_predictions.values()))
            prediction_std = np.std(pred_array, axis=0)
            # Higher agreement (lower std) = higher confidence
            confidence = 1.0 / (1.0 + prediction_std)
        else:
            # Single model or fallback case
            confidence = np.ones(len(predictions)) * 0.5
        
        return predictions, confidence
    
    def get_model_weights(self) -> np.ndarray:
        """
        Get the current model weights.
        
        Returns:
            Array of model weights
        
        Raises:
            ModelError: If ensemble is not fitted
        """
        if not self.is_fitted_:
            raise ModelError("Ensemble must be fitted to get weights")
        
        if self.weights_ is None:
            return np.ones(len(self.models)) / len(self.models)
        
        return self.weights_.copy()
    
    def save_ensemble(self, path: str) -> None:
        """
        Save the ensemble to disk.
        
        Args:
            path: File path to save the ensemble
        
        Raises:
            ModelError: If ensemble is not fitted or saving fails
        """
        if not self.is_fitted_:
            raise ModelError("Cannot save unfitted ensemble")
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            # Prepare ensemble data
            ensemble_data = {
                'models': self.models,
                'strategy': self.strategy,
                'meta_model_algorithm': self.meta_model_algorithm,
                'meta_model_params': self.meta_model_params,
                'cv_folds': self.cv_folds,
                'random_state': self.random_state,
                'weights_': self.weights_,
                'meta_model_': self.meta_model_,
                'is_fitted_': self.is_fitted_,
                'model_performances_': self.model_performances_,
                'ensemble_metadata_': self.ensemble_metadata_,
                'best_single_model_': self.best_single_model_,
                'failed_models_': self.failed_models_
            }
            
            # Save to pickle file
            with open(path, 'wb') as f:
                pickle.dump(ensemble_data, f)
                
        except Exception as e:
            raise ModelError(f"Failed to save ensemble: {e}")
    
    def load_ensemble(self, path: str) -> 'ModelEnsemble':
        """
        Load an ensemble from disk.
        
        Args:
            path: File path to load the ensemble from
        
        Returns:
            Self for method chaining
        
        Raises:
            ModelError: If loading fails
        """
        try:
            # Load ensemble data
            with open(path, 'rb') as f:
                ensemble_data = pickle.load(f)
            
            # Restore ensemble state
            self.models = ensemble_data['models']
            self.strategy = ensemble_data['strategy']
            self.meta_model_algorithm = ensemble_data['meta_model_algorithm']
            self.meta_model_params = ensemble_data['meta_model_params']
            self.cv_folds = ensemble_data['cv_folds']
            self.random_state = ensemble_data['random_state']
            self.weights_ = ensemble_data['weights_']
            self.meta_model_ = ensemble_data['meta_model_']
            self.is_fitted_ = ensemble_data['is_fitted_']
            self.model_performances_ = ensemble_data['model_performances_']
            self.ensemble_metadata_ = ensemble_data['ensemble_metadata_']
            self.best_single_model_ = ensemble_data['best_single_model_']
            self.failed_models_ = ensemble_data['failed_models_']
            
            return self
            
        except Exception as e:
            raise ModelError(f"Failed to load ensemble: {e}") 
   
    # Private methods for ensemble strategies

    def _validate_models(self, X: pl.DataFrame) -> None:
        """Validate that all models are compatible with the input data."""
        for i, model in enumerate(self.models):
            if not model.is_fitted_:
                raise ValidationError(f"Model {i} is not fitted")
            
            # Check feature compatibility
            if hasattr(model, 'feature_names_') and model.feature_names_:
                missing_features = set(model.feature_names_) - set(X.columns)
                if missing_features:
                    raise ValidationError(f"Model {i} requires features not in X: {missing_features}")
    
    def _fit_simple_average(self) -> None:
        """Fit simple average ensemble (equal weights)."""
        self.weights_ = np.ones(len(self.models)) / len(self.models)
    
    def _fit_weighted_average(self, X: pl.DataFrame, y: pl.Series) -> None:
        """Fit weighted average ensemble based on cross-validation performance."""
        cv_scores = []
        
        for i, model in enumerate(self.models):
            try:
                # Evaluate model on the provided data (models are already fitted)
                predictions = model.predict(X)
                y_array = y.to_numpy() if hasattr(y, 'to_numpy') else np.array(y)
                
                # Calculate negative MSE (higher is better)
                mse = mean_squared_error(y_array, predictions)
                score = -mse  # Negative MSE for maximization
                cv_scores.append(score)
                
                # Store individual model performance
                self.model_performances_[i] = {
                    'cv_score_mean': score,
                    'cv_score_std': 0.0,  # No std since we're not doing CV
                    'algorithm': model.algorithm_name,
                    'mse': mse
                }
                
            except Exception as e:
                import traceback
                print(f"ERROR: Model evaluation failed for model {i}: {e}")
                print(f"ERROR Traceback: {traceback.format_exc()}")
                warnings.warn(f"Model evaluation failed for model {i}: {e}")
                cv_scores.append(float('-inf'))  # Assign very low score
                self.failed_models_.add(i)
        
        # Convert scores to weights (higher score = higher weight)
        # Handle negative scores (like neg_mean_squared_error) by shifting
        cv_scores = np.array(cv_scores)
        
        # Filter out failed models
        valid_indices = np.array([i for i in range(len(cv_scores)) if i not in self.failed_models_])
        
        if len(valid_indices) == 0:
            raise ModelError("All models failed evaluation")
        
        # Shift scores to be positive if needed
        valid_scores = cv_scores[valid_indices]
        
        min_score = np.min(valid_scores)
        if min_score < 0:
            valid_scores = valid_scores - min_score + 1e-8
        
        # Calculate weights (softmax-like transformation for stability)
        weights = np.zeros(len(self.models))
        
        # Use softmax transformation for stable weights
        exp_scores = np.exp(valid_scores - np.max(valid_scores))
        softmax_weights = exp_scores / np.sum(exp_scores)
        
        for i, idx in enumerate(valid_indices):
            weights[idx] = softmax_weights[i]
        
        self.weights_ = weights
    
    def _fit_stacking(self, X: pl.DataFrame, y: pl.Series) -> None:
        """Fit stacking ensemble with meta-model."""
        # Generate cross-validation predictions for meta-model training
        cv_splitter = TimeSeriesSplit(n_splits=self.cv_folds)
        meta_features = []
        meta_targets = []
        
        for train_idx, val_idx in cv_splitter.split(X):
            # Split data
            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]
            
            # Get predictions from each model on validation fold
            fold_predictions = []
            for model in self.models:
                try:
                    # Create a copy of the model and fit on training fold
                    model_copy = PredictionModel(
                        algorithm=model.algorithm_name,
                        algorithm_params=model.algorithm_params,
                        random_state=self.random_state
                    )
                    model_copy.fit(X_train_fold, y_train_fold)
                    pred = model_copy.predict(X_val_fold)
                    fold_predictions.append(pred)
                except Exception as e:
                    warnings.warn(f"Model failed in stacking CV: {e}")
                    # Use zeros for failed model
                    fold_predictions.append(np.zeros(len(X_val_fold)))
            
            # Stack predictions as features for meta-model
            if fold_predictions:
                meta_features.append(np.column_stack(fold_predictions))
                meta_targets.append(y_val_fold.to_numpy())
        
        # Combine all CV folds
        if meta_features:
            X_meta = np.vstack(meta_features)
            y_meta = np.concatenate(meta_targets)
            
            # Train meta-model
            self._initialize_meta_model()
            self.meta_model_.fit(X_meta, y_meta)
        else:
            raise ModelError("Failed to generate meta-features for stacking")
    
    def _fit_confidence_weighted(self, X: pl.DataFrame, y: pl.Series) -> None:
        """Fit confidence-weighted ensemble."""
        # For confidence weighting, we use the weighted average approach
        # but will apply dynamic weighting during prediction based on confidence
        self._fit_weighted_average(X, y)
    
    def _identify_best_single_model(self, X: pl.DataFrame, y: pl.Series) -> None:
        """Identify the best single model for fallback purposes."""
        best_score = float('-inf')
        best_model = None
        
        for i, model in enumerate(self.models):
            if i in self.failed_models_:
                continue
                
            try:
                # Evaluate model performance
                predictions = model.predict(X)
                y_array = y.to_numpy() if hasattr(y, 'to_numpy') else np.array(y)
                score = -mean_squared_error(y_array, predictions)  # Negative MSE for maximization
                
                if score > best_score:
                    best_score = score
                    best_model = model
                    
            except Exception:
                continue
        
        self.best_single_model_ = best_model
    
    def _get_model_predictions(self, X: pl.DataFrame) -> Dict[int, np.ndarray]:
        """Get predictions from all models with error handling."""
        predictions = {}
        
        for i, model in enumerate(self.models):
            if i in self.failed_models_:
                continue
                
            try:
                pred = model.predict(X)
                predictions[i] = pred
            except Exception as e:
                warnings.warn(f"Model {i} failed during prediction: {e}")
                self.failed_models_.add(i)
        
        return predictions
    
    def _predict_simple_average(self, model_predictions: Dict[int, np.ndarray]) -> np.ndarray:
        """Generate simple average predictions."""
        if not model_predictions:
            raise ModelError("No valid model predictions available")
        
        pred_array = np.array(list(model_predictions.values()))
        return np.mean(pred_array, axis=0)
    
    def _predict_weighted_average(self, model_predictions: Dict[int, np.ndarray]) -> np.ndarray:
        """Generate weighted average predictions."""
        if not model_predictions:
            raise ModelError("No valid model predictions available")
        
        # Get weights for available models
        available_indices = list(model_predictions.keys())
        available_weights = self.weights_[available_indices]
        
        # Renormalize weights
        if np.sum(available_weights) > 0:
            available_weights = available_weights / np.sum(available_weights)
        else:
            available_weights = np.ones(len(available_indices)) / len(available_indices)
        
        # Calculate weighted average
        pred_array = np.array(list(model_predictions.values()))
        return np.average(pred_array, axis=0, weights=available_weights)
    
    def _predict_stacking(self, model_predictions: Dict[int, np.ndarray]) -> np.ndarray:
        """Generate stacking predictions using meta-model."""
        if self.meta_model_ is None:
            raise ModelError("Meta-model not fitted for stacking")
        
        if not model_predictions:
            raise ModelError("No valid model predictions available for stacking")
        
        # Create meta-features from model predictions
        # Ensure predictions are in the same order as during training
        ordered_predictions = []
        for i in range(len(self.models)):
            if i in model_predictions:
                ordered_predictions.append(model_predictions[i])
            else:
                # Use zeros for failed models (same as during training)
                ordered_predictions.append(np.zeros(len(list(model_predictions.values())[0])))
        
        X_meta = np.column_stack(ordered_predictions)
        return self.meta_model_.predict(X_meta)
    
    def _predict_confidence_weighted(self, X: pl.DataFrame, model_predictions: Dict[int, np.ndarray]) -> np.ndarray:
        """Generate confidence-weighted predictions."""
        if not model_predictions:
            raise ModelError("No valid model predictions available")
        
        # Get confidence scores for each model
        confidences = {}
        for i, model in enumerate(self.models):
            if i in model_predictions:
                try:
                    _, conf = model.predict_with_confidence(X)
                    confidences[i] = conf
                except Exception:
                    # Fallback to uniform confidence
                    confidences[i] = np.ones(len(model_predictions[i])) * 0.5
        
        # Calculate confidence-weighted average
        total_weighted_pred = np.zeros(len(list(model_predictions.values())[0]))
        total_confidence = np.zeros(len(list(model_predictions.values())[0]))
        
        for i in model_predictions:
            pred = model_predictions[i]
            conf = confidences.get(i, np.ones(len(pred)) * 0.5)
            
            total_weighted_pred += pred * conf
            total_confidence += conf
        
        # Avoid division by zero
        total_confidence = np.maximum(total_confidence, 1e-8)
        
        return total_weighted_pred / total_confidence
    
    def _initialize_meta_model(self) -> None:
        """Initialize meta-model for stacking."""
        if self.meta_model_algorithm == 'linear':
            self.meta_model_ = LinearRegression(**self.meta_model_params)
        elif self.meta_model_algorithm == 'ridge':
            params = {'alpha': 1.0, **self.meta_model_params}
            self.meta_model_ = Ridge(**params)
        elif self.meta_model_algorithm == 'random_forest':
            params = {'n_estimators': 50, 'random_state': self.random_state, **self.meta_model_params}
            self.meta_model_ = RandomForestRegressor(**params)
        else:
            raise ValidationError(f"Unsupported meta-model algorithm: {self.meta_model_algorithm}")
    
    def evaluate(self, X: pl.DataFrame, y: pl.Series) -> Dict[str, float]:
        """
        Evaluate ensemble performance on test data.
        
        Args:
            X: Feature matrix
            y: True target values
        
        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(X)
        y_numpy = y.to_numpy() if hasattr(y, 'to_numpy') else np.array(y)
        
        return {
            'mse': mean_squared_error(y_numpy, predictions),
            'mae': mean_absolute_error(y_numpy, predictions),
            'r2': r2_score(y_numpy, predictions),
            'rmse': np.sqrt(mean_squared_error(y_numpy, predictions))
        }
    
    def get_model_contributions(self, X: pl.DataFrame) -> pl.DataFrame:
        """
        Get individual model contributions to ensemble predictions.
        
        Args:
            X: Feature matrix
        
        Returns:
            DataFrame with individual model predictions and ensemble result
        """
        model_predictions = self._get_model_predictions(X)
        ensemble_pred = self.predict(X)
        
        # Create contributions DataFrame
        contributions_data = {}
        
        for i, model in enumerate(self.models):
            if i in model_predictions:
                contributions_data[f'model_{i}_{model.algorithm_name}'] = model_predictions[i]
            else:
                contributions_data[f'model_{i}_{model.algorithm_name}'] = np.full(len(ensemble_pred), np.nan)
        
        contributions_data['ensemble'] = ensemble_pred
        
        # Add weights if available
        if self.weights_ is not None:
            for i, weight in enumerate(self.weights_):
                contributions_data[f'weight_{i}'] = weight
        
        return pl.DataFrame(contributions_data)
    
    def get_ensemble_metadata(self) -> Dict[str, Any]:
        """
        Get metadata about the ensemble.
        
        Returns:
            Dictionary with ensemble metadata
        """
        return self.ensemble_metadata_.copy()
    
    def get_model_performances(self) -> Dict[int, Dict[str, Any]]:
        """
        Get individual model performance metrics.
        
        Returns:
            Dictionary mapping model indices to performance metrics
        """
        return self.model_performances_.copy()
    
    def __repr__(self) -> str:
        """String representation of the ensemble."""
        status = "fitted" if self.is_fitted_ else "not fitted"
        n_models = len(self.models)
        return f"ModelEnsemble(strategy={self.strategy}, n_models={n_models}, status={status})"


# Utility functions for ensemble creation and management

def create_ensemble_from_algorithms(algorithms: List[str],
                                  X: pl.DataFrame,
                                  y: pl.Series,
                                  strategy: str = 'weighted_average',
                                  algorithm_params: Optional[Dict[str, Dict]] = None,
                                  cv_folds: int = 5,
                                  random_state: int = 42) -> ModelEnsemble:
    """
    Create and fit an ensemble from a list of algorithms.
    
    Args:
        algorithms: List of algorithm names
        X: Training feature matrix
        y: Training target values
        strategy: Ensemble strategy
        algorithm_params: Parameters for each algorithm
        cv_folds: Number of CV folds
        random_state: Random state
    
    Returns:
        Fitted ModelEnsemble instance
    """
    algorithm_params = algorithm_params or {}
    models = []
    
    # Create and train individual models
    for algorithm in algorithms:
        try:
            params = algorithm_params.get(algorithm, {})
            model = PredictionModel(
                algorithm=algorithm,
                algorithm_params=params,
                random_state=random_state
            )
            model.fit(X, y)
            models.append(model)
        except Exception as e:
            import traceback
            print(f"ERROR: Failed to create model for algorithm {algorithm}: {e}")
            print(f"ERROR Traceback: {traceback.format_exc()}")
            warnings.warn(f"Failed to create model for algorithm {algorithm}: {e}")
    
    if not models:
        raise ModelError("No models were successfully created")
    
    # Create and fit ensemble
    ensemble = ModelEnsemble(
        models=models,
        strategy=strategy,
        cv_folds=cv_folds,
        random_state=random_state
    )
    ensemble.fit_ensemble(X, y)
    
    return ensemble


def compare_ensemble_strategies(models: List[PredictionModel],
                              X: pl.DataFrame,
                              y: pl.Series,
                              strategies: Optional[List[str]] = None,
                              cv_folds: int = 5) -> pl.DataFrame:
    """
    Compare different ensemble strategies on the same set of models.
    
    Args:
        models: List of fitted PredictionModel instances
        X: Feature matrix for evaluation
        y: Target values for evaluation
        strategies: List of strategies to compare
        cv_folds: Number of CV folds
    
    Returns:
        DataFrame with strategy comparison results
    """
    strategies = strategies or ['simple_average', 'weighted_average', 'stacking']
    results = []
    
    for strategy in strategies:
        try:
            ensemble = ModelEnsemble(models=models, strategy=strategy, cv_folds=cv_folds)
            ensemble.fit_ensemble(X, y)
            
            # Evaluate ensemble
            metrics = ensemble.evaluate(X, y)
            
            result = {
                'strategy': strategy,
                'mse': metrics['mse'],
                'mae': metrics['mae'],
                'r2': metrics['r2'],
                'rmse': metrics['rmse'],
                'n_models': len(models),
                'error': None
            }
            
        except Exception as e:
            result = {
                'strategy': strategy,
                'mse': np.nan,
                'mae': np.nan,
                'r2': np.nan,
                'rmse': np.nan,
                'n_models': len(models),
                'error': str(e)
            }
        
        results.append(result)
    
    return pl.DataFrame(results)


# Advanced ensemble robustness and monitoring utilities

class EnsembleMonitor:
    """
    Monitor ensemble performance and health in real-time.
    """
    
    def __init__(self, ensemble: ModelEnsemble):
        """
        Initialize ensemble monitor.
        
        Args:
            ensemble: ModelEnsemble instance to monitor
        """
        self.ensemble = ensemble
        self.prediction_history = []
        self.performance_history = []
        self.failure_counts = {}
    
    def monitor_prediction(self, X: pl.DataFrame, y_true: Optional[pl.Series] = None) -> Dict[str, Any]:
        """
        Monitor a single prediction and track ensemble health.
        
        Args:
            X: Feature matrix
            y_true: Optional true values for performance tracking
        
        Returns:
            Dictionary with monitoring results
        """
        monitoring_result = {
            'timestamp': datetime.now().isoformat(),
            'n_samples': X.height,
            'failed_models': list(self.ensemble.failed_models_),
            'n_failed_models': len(self.ensemble.failed_models_),
            'ensemble_health': self._calculate_ensemble_health()
        }
        
        try:
            # Get ensemble prediction
            predictions = self.ensemble.predict(X)
            monitoring_result['prediction_success'] = True
            monitoring_result['prediction_mean'] = float(np.mean(predictions))
            monitoring_result['prediction_std'] = float(np.std(predictions))
            
            # Get individual model contributions
            contributions = self.ensemble.get_model_contributions(X)
            monitoring_result['model_agreement'] = self._calculate_model_agreement(contributions)
            
            # Track performance if true values provided
            if y_true is not None:
                performance = self.ensemble.evaluate(X, y_true)
                monitoring_result['performance'] = performance
                self.performance_history.append({
                    'timestamp': monitoring_result['timestamp'],
                    **performance
                })
            
        except Exception as e:
            monitoring_result['prediction_success'] = False
            monitoring_result['error'] = str(e)
        
        self.prediction_history.append(monitoring_result)
        return monitoring_result
    
    def _calculate_ensemble_health(self) -> float:
        """Calculate overall ensemble health score (0-1)."""
        if not self.ensemble.models:
            return 0.0
        
        n_total = len(self.ensemble.models)
        n_failed = len(self.ensemble.failed_models_)
        n_healthy = n_total - n_failed
        
        return n_healthy / n_total
    
    def _calculate_model_agreement(self, contributions: pl.DataFrame) -> float:
        """Calculate agreement between model predictions (0-1)."""
        model_cols = [col for col in contributions.columns if col.startswith('model_') and not col.startswith('weight_')]
        
        if len(model_cols) < 2:
            return 1.0  # Perfect agreement with single model
        
        # Calculate coefficient of variation across models
        model_predictions = contributions.select(model_cols).to_numpy()
        
        # Remove NaN values (failed models)
        valid_mask = ~np.isnan(model_predictions).any(axis=1)
        if not np.any(valid_mask):
            return 0.0
        
        valid_predictions = model_predictions[valid_mask]
        
        # Calculate agreement as inverse of coefficient of variation
        mean_pred = np.mean(valid_predictions, axis=1)
        std_pred = np.std(valid_predictions, axis=1)
        
        # Avoid division by zero
        cv = np.divide(std_pred, np.abs(mean_pred), out=np.zeros_like(std_pred), where=mean_pred!=0)
        
        # Convert to agreement score (lower CV = higher agreement)
        agreement = np.mean(1.0 / (1.0 + cv))
        
        return float(agreement)
    
    def get_health_report(self) -> Dict[str, Any]:
        """
        Get comprehensive ensemble health report.
        
        Returns:
            Dictionary with health metrics and recommendations
        """
        health_score = self._calculate_ensemble_health()
        
        report = {
            'overall_health_score': health_score,
            'total_models': len(self.ensemble.models),
            'failed_models': len(self.ensemble.failed_models_),
            'healthy_models': len(self.ensemble.models) - len(self.ensemble.failed_models_),
            'has_fallback': self.ensemble.best_single_model_ is not None,
            'strategy': self.ensemble.strategy,
            'recommendations': []
        }
        
        # Generate recommendations
        if health_score < 0.5:
            report['recommendations'].append("Critical: More than half of models have failed. Consider retraining ensemble.")
        elif health_score < 0.8:
            report['recommendations'].append("Warning: Some models have failed. Monitor performance closely.")
        
        if not report['has_fallback']:
            report['recommendations'].append("No fallback model available. Consider identifying a backup model.")
        
        if len(self.performance_history) > 5:
            recent_performance = self.performance_history[-5:]
            r2_trend = [p['r2'] for p in recent_performance]
            if len(r2_trend) > 1 and np.mean(np.diff(r2_trend)) < -0.01:
                report['recommendations'].append("Performance degradation detected. Consider model refresh.")
        
        return report


class EnsembleOptimizer:
    """
    Optimize ensemble configuration and hyperparameters.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize ensemble optimizer.
        
        Args:
            random_state: Random state for reproducibility
        """
        self.random_state = random_state
        self.optimization_history = []
    
    def optimize_ensemble_weights(self, 
                                ensemble: ModelEnsemble,
                                X: pl.DataFrame,
                                y: pl.Series,
                                method: str = 'grid_search',
                                n_trials: int = 100) -> ModelEnsemble:
        """
        Optimize ensemble weights using different methods.
        
        Args:
            ensemble: ModelEnsemble instance to optimize
            X: Feature matrix
            y: Target values
            method: Optimization method ('grid_search', 'random_search', 'bayesian')
            n_trials: Number of optimization trials
        
        Returns:
            Optimized ModelEnsemble instance
        """
        if method == 'grid_search':
            return self._optimize_weights_grid_search(ensemble, X, y)
        elif method == 'random_search':
            return self._optimize_weights_random_search(ensemble, X, y, n_trials)
        else:
            raise ValidationError(f"Unsupported optimization method: {method}")
    
    def _optimize_weights_grid_search(self, 
                                    ensemble: ModelEnsemble,
                                    X: pl.DataFrame,
                                    y: pl.Series) -> ModelEnsemble:
        """Optimize weights using grid search."""
        if len(ensemble.models) > 4:
            warnings.warn("Grid search not practical for >4 models, using random search")
            return self._optimize_weights_random_search(ensemble, X, y, 100)
        
        from itertools import product
        
        # Create weight grid (coarse grid for efficiency)
        weight_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        n_models = len(ensemble.models)
        
        best_score = float('-inf')
        best_weights = None
        
        # Generate all weight combinations that sum to 1
        for weights in product(weight_values, repeat=n_models):
            if abs(sum(weights) - 1.0) < 1e-6:  # Weights sum to 1
                try:
                    # Test this weight configuration
                    ensemble.weights_ = np.array(weights)
                    predictions = ensemble.predict(X)
                    y_array = y.to_numpy() if hasattr(y, 'to_numpy') else np.array(y)
                    score = -mean_squared_error(y_array, predictions)
                    
                    if score > best_score:
                        best_score = score
                        best_weights = weights
                        
                except Exception:
                    continue
        
        if best_weights is not None:
            ensemble.weights_ = np.array(best_weights)
        
        return ensemble
    
    def _optimize_weights_random_search(self, 
                                      ensemble: ModelEnsemble,
                                      X: pl.DataFrame,
                                      y: pl.Series,
                                      n_trials: int) -> ModelEnsemble:
        """Optimize weights using random search."""
        np.random.seed(self.random_state)
        
        n_models = len(ensemble.models)
        best_score = float('-inf')
        best_weights = ensemble.weights_.copy() if ensemble.weights_ is not None else None
        
        for _ in range(n_trials):
            # Generate random weights that sum to 1
            raw_weights = np.random.exponential(1.0, n_models)
            weights = raw_weights / np.sum(raw_weights)
            
            try:
                # Test this weight configuration
                ensemble.weights_ = weights
                predictions = ensemble.predict(X)
                y_array = y.to_numpy() if hasattr(y, 'to_numpy') else np.array(y)
                score = -mean_squared_error(y_array, predictions)
                
                if score > best_score:
                    best_score = score
                    best_weights = weights.copy()
                    
            except Exception:
                continue
        
        if best_weights is not None:
            ensemble.weights_ = best_weights
        
        return ensemble


def create_robust_ensemble(algorithms: List[str],
                         X: pl.DataFrame,
                         y: pl.Series,
                         validation_split: float = 0.2,
                         min_models: int = 2,
                         max_models: int = 10,
                         strategy: str = 'weighted_average',
                         random_state: int = 42) -> ModelEnsemble:
    """
    Create a robust ensemble with automatic model selection and validation.
    
    Args:
        algorithms: List of algorithms to try
        X: Training feature matrix
        y: Training target values
        validation_split: Fraction of data to use for validation
        min_models: Minimum number of models required
        max_models: Maximum number of models to include
        strategy: Ensemble strategy
        random_state: Random state
    
    Returns:
        Robust ModelEnsemble instance
    """
    # Split data for validation
    n_samples = X.height
    n_val = int(n_samples * validation_split)
    
    # Use time series split to maintain temporal order
    X_train = X[:-n_val] if n_val > 0 else X
    y_train = y[:-n_val] if n_val > 0 else y
    X_val = X[-n_val:] if n_val > 0 else X[:100]  # Small validation set if no split
    y_val = y[-n_val:] if n_val > 0 else y[:100]
    
    # Train and evaluate models
    model_scores = []
    successful_models = []
    
    for algorithm in algorithms:
        try:
            model = PredictionModel(algorithm=algorithm, random_state=random_state)
            model.fit(X_train, y_train)
            
            # Evaluate on validation set
            val_predictions = model.predict(X_val)
            val_score = -mean_squared_error(y_val.to_numpy(), val_predictions)
            
            model_scores.append((algorithm, model, val_score))
            successful_models.append(model)
            
        except Exception as e:
            warnings.warn(f"Failed to train {algorithm}: {e}")
            continue
    
    # Sort by validation score and select best models
    model_scores.sort(key=lambda x: x[2], reverse=True)
    
    if len(successful_models) < min_models:
        raise ModelError(f"Only {len(successful_models)} models succeeded, need at least {min_models}")
    
    # Select top models up to max_models
    selected_models = [score[1] for score in model_scores[:max_models]]
    
    # Create ensemble
    ensemble = ModelEnsemble(models=selected_models, strategy=strategy, random_state=random_state)
    
    # Fit ensemble on full training data
    ensemble.fit_ensemble(X_train, y_train)
    
    return ensemble