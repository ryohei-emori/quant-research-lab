"""
Ensemble strategy plugins implementing BaseEnsembleStrategy interface.
"""

from typing import Dict, Any, List
import numpy as np
import polars as pl
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score, TimeSeriesSplit

from framework.interfaces import BaseEnsembleStrategy


class SimpleAverageStrategy(BaseEnsembleStrategy):
    """Simple averaging ensemble strategy."""
    
    def get_name(self) -> str:
        return "simple_average"
    
    def fit(self, models: List, X: pl.DataFrame, y: pl.Series, **kwargs) -> None:
        """No fitting required for simple average."""
        self.weights = np.ones(len(models)) / len(models)
    
    def predict(self, models: List, X: pl.DataFrame, **kwargs) -> np.ndarray:
        """Generate simple average predictions."""
        predictions = np.array([model.predict(X) for model in models])
        return np.mean(predictions, axis=0)


class WeightedAverageStrategy(BaseEnsembleStrategy):
    """Weighted averaging based on cross-validation performance."""
    
    def get_name(self) -> str:
        return "weighted_average"
    
    def fit(self, models: List, X: pl.DataFrame, y: pl.Series, **kwargs) -> None:
        """Fit weights based on CV performance."""
        cv_folds = kwargs.get('cv_folds', 5)
        cv_scores = []
        
        for model in models:
            try:
                cv_result = model.cross_validate(X, y, cv=cv_folds)
                score = cv_result['test_score_mean']
                cv_scores.append(score)
            except Exception:
                cv_scores.append(float('-inf'))
        
        # Convert scores to weights (softmax transformation)
        cv_scores = np.array(cv_scores)
        valid_indices = cv_scores > float('-inf')
        
        if not np.any(valid_indices):
            self.weights = np.ones(len(models)) / len(models)
        else:
            weights = np.zeros(len(models))
            valid_scores = cv_scores[valid_indices]
            
            # Softmax transformation
            exp_scores = np.exp(valid_scores - np.max(valid_scores))
            softmax_weights = exp_scores / np.sum(exp_scores)
            
            weights[valid_indices] = softmax_weights
            self.weights = weights
    
    def predict(self, models: List, X: pl.DataFrame, **kwargs) -> np.ndarray:
        """Generate weighted average predictions."""
        predictions = np.array([model.predict(X) for model in models])
        return np.average(predictions, axis=0, weights=self.weights)


class StackingStrategy(BaseEnsembleStrategy):
    """Stacking ensemble with meta-model."""
    
    def get_name(self) -> str:
        return "stacking"
    
    def fit(self, models: List, X: pl.DataFrame, y: pl.Series, **kwargs) -> None:
        """Fit meta-model using cross-validation predictions."""
        cv_folds = kwargs.get('cv_folds', 5)
        meta_model_type = kwargs.get('meta_model_algorithm', 'ridge')
        
        # Generate cross-validation predictions for meta-model
        cv_splitter = TimeSeriesSplit(n_splits=cv_folds)
        meta_features = []
        meta_targets = []
        
        for train_idx, val_idx in cv_splitter.split(X):
            X_train_fold = X[train_idx]
            y_train_fold = y[train_idx]
            X_val_fold = X[val_idx]
            y_val_fold = y[val_idx]
            
            fold_predictions = []
            for model in models:
                try:
                    # Create temporary model copy
                    temp_model = type(model)(
                        algorithm=model.algorithm,
                        algorithm_params=model.algorithm_params
                    )
                    temp_model.fit(X_train_fold, y_train_fold)
                    pred = temp_model.predict(X_val_fold)
                    fold_predictions.append(pred)
                except Exception:
                    fold_predictions.append(np.zeros(len(X_val_fold)))
            
            if fold_predictions:
                meta_features.append(np.column_stack(fold_predictions))
                meta_targets.append(y_val_fold.to_numpy())
        
        # Train meta-model
        if meta_features:
            X_meta = np.vstack(meta_features)
            y_meta = np.concatenate(meta_targets)
            
            if meta_model_type == 'ridge':
                self.meta_model = Ridge(alpha=1.0)
            else:
                self.meta_model = Ridge(alpha=1.0)  # Default fallback
            
            self.meta_model.fit(X_meta, y_meta)
        else:
            raise ValueError("Failed to generate meta-features for stacking")
    
    def predict(self, models: List, X: pl.DataFrame, **kwargs) -> np.ndarray:
        """Generate stacking predictions using meta-model."""
        # Get base model predictions
        base_predictions = []
        for model in models:
            try:
                pred = model.predict(X)
                base_predictions.append(pred)
            except Exception:
                base_predictions.append(np.zeros(len(X)))
        
        # Create meta-features
        X_meta = np.column_stack(base_predictions)
        
        # Meta-model prediction
        return self.meta_model.predict(X_meta)


class BayesianAverageStrategy(BaseEnsembleStrategy):
    """Bayesian model averaging strategy."""
    
    def get_name(self) -> str:
        return "bayesian_average"
    
    def fit(self, models: List, X: pl.DataFrame, y: pl.Series, **kwargs) -> None:
        """Fit Bayesian weights based on model evidence."""
        # Simplified Bayesian approach using cross-validation likelihood
        cv_folds = kwargs.get('cv_folds', 5)
        log_likelihoods = []
        
        for model in models:
            try:
                cv_result = model.cross_validate(X, y, cv=cv_folds)
                # Convert MSE to log-likelihood (simplified)
                mse = -cv_result['test_score_mean']  # neg_mse to mse
                log_likelihood = -0.5 * np.log(2 * np.pi * mse) - 0.5
                log_likelihoods.append(log_likelihood)
            except Exception:
                log_likelihoods.append(float('-inf'))
        
        # Convert to Bayesian weights
        log_likelihoods = np.array(log_likelihoods)
        valid_indices = log_likelihoods > float('-inf')
        
        if not np.any(valid_indices):
            self.weights = np.ones(len(models)) / len(models)
        else:
            weights = np.zeros(len(models))
            valid_ll = log_likelihoods[valid_indices]
            
            # Softmax on log-likelihoods
            exp_ll = np.exp(valid_ll - np.max(valid_ll))
            bayesian_weights = exp_ll / np.sum(exp_ll)
            
            weights[valid_indices] = bayesian_weights
            self.weights = weights
    
    def predict(self, models: List, X: pl.DataFrame, **kwargs) -> np.ndarray:
        """Generate Bayesian average predictions."""
        predictions = np.array([model.predict(X) for model in models])
        return np.average(predictions, axis=0, weights=self.weights)


def register_ensemble_strategies():
    """Register all ensemble strategy plugins."""
    try:
        from ..framework.interfaces import registry
    except ImportError:
        # Fallback for direct execution
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from framework.interfaces import registry
    
    strategies = [
        SimpleAverageStrategy(),
        WeightedAverageStrategy(),
        StackingStrategy(),
        BayesianAverageStrategy()
    ]
    
    for strategy in strategies:
        registry.register_ensemble_strategy(strategy)