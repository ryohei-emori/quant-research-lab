"""
LeverageOptimizer component for the Hull Tactical System.

This module provides:
- LeverageOptimizer class with optimize method
- Position constraint enforcement (0-2 range)
- Sharpe ratio maximization optimization logic
- Optimizer persistence and risk management
- Configurable risk constraints and validation

Requirements addressed: 2.1, 2.2, 2.3, 2.4, 2.5
"""

import os
import pickle
import warnings
from typing import Dict, List, Optional, Union, Any, Tuple, Callable
from datetime import datetime
import numpy as np
import polars as pl
from scipy.optimize import minimize, Bounds
from scipy.stats import norm

# Use absolute imports (PYTHONPATH=/workspace/src)
from utils.validation import (
    ValidationError, ModelError, validate_inputs, validate_output,
    validate_leverage_range, validate_numeric_range, validate_not_none, 
    validate_not_empty, validate_consistent_length, LeverageConstraintError
)
from utils.data_models import Position, to_position
from framework.interfaces import registry
import plugins  # Auto-register plugins


class LeverageOptimizer:
    """
    Optimal leverage position calculator based on predictions.
    
    Calculates optimal leverage positions (0.0 to 2.0) based on forward return
    predictions to maximize volatility-adjusted Sharpe ratio with configurable
    risk constraints.
    """
    
    def __init__(self,
                 optimization_method: str = 'sharpe_ratio',
                 risk_free_rate: float = 0.02,
                 volatility_target: Optional[float] = None,
                 max_leverage: float = 2.0,
                 min_leverage: float = 0.0,
                 risk_aversion: float = 1.0,
                 transaction_cost: float = 0.0,
                 lookback_window: int = 252,
                 confidence_threshold: float = 0.0,
                 random_state: int = 42):
        """
        Initialize LeverageOptimizer.
        
        Args:
            optimization_method: Optimization method plugin to use
            risk_free_rate: Risk-free rate for Sharpe ratio calculation
            volatility_target: Target volatility level (if None, uses market volatility)
            max_leverage: Maximum allowed leverage (competition constraint: 2.0)
            min_leverage: Minimum allowed leverage (competition constraint: 0.0)
            risk_aversion: Risk aversion parameter (higher = more conservative)
            transaction_cost: Transaction cost per trade (as fraction)
            lookback_window: Window for volatility estimation (in periods)
            confidence_threshold: Minimum confidence required for non-zero positions
            random_state: Random state for reproducibility
        
        Raises:
            ValidationError: If parameters are invalid
        """
        # Validate parameters
        validate_numeric_range(risk_free_rate, min_val=-0.1, max_val=0.2, name="risk_free_rate")
        validate_leverage_range(max_leverage)
        validate_leverage_range(min_leverage)
        
        if min_leverage >= max_leverage:
            raise ValidationError("min_leverage must be less than max_leverage")
        
        validate_numeric_range(risk_aversion, min_val=0.1, max_val=10.0, name="risk_aversion")
        validate_numeric_range(transaction_cost, min_val=0.0, max_val=0.1, name="transaction_cost")
        
        if lookback_window < 10:
            raise ValidationError("lookback_window must be at least 10")
        
        # Validate optimization method is available via plugins
        available_optimizers = registry.list_optimizers()
        if optimization_method not in available_optimizers:
            raise ValidationError(f"Optimization method '{optimization_method}' not available. "
                                f"Available: {available_optimizers}")
        
        self.optimization_method = optimization_method
        self.optimizer_plugin = registry.get_optimizer(optimization_method)
        
        validate_numeric_range(confidence_threshold, min_val=0.0, max_val=1.0, name="confidence_threshold")
        
        self.risk_free_rate = risk_free_rate
        self.volatility_target = volatility_target
        self.max_leverage = max_leverage
        self.min_leverage = min_leverage
        self.risk_aversion = risk_aversion
        self.transaction_cost = transaction_cost
        self.lookback_window = lookback_window
        self.confidence_threshold = confidence_threshold
        self.random_state = random_state
        
        # Optimizer state
        self.is_fitted_ = False
        self.historical_volatility_ = None
        self.historical_returns_ = None
        self.optimization_history_ = []
        self.fitted_parameters_ = {}
        
        # Set random seed
        np.random.seed(random_state)
    
    # Validation moved to function body
    def optimize(self, 
                 predictions: np.ndarray,
                 confidence: Optional[np.ndarray] = None,
                 current_positions: Optional[np.ndarray] = None,
                 market_volatility: Optional[float] = None) -> np.ndarray:
        """
        Calculate optimal leverage positions based on predictions.
        
        Args:
            predictions: Array of forward return predictions
            confidence: Optional array of prediction confidence scores (0-1)
            current_positions: Optional array of current positions (for transaction costs)
            market_volatility: Optional market volatility estimate
        
        Returns:
            Array of optimal leverage positions (0.0 to 2.0)
        
        Raises:
            ValidationError: If input data is invalid
            LeverageConstraintError: If optimization fails to satisfy constraints
        """
        try:
            # Validate inputs
            validate_not_none(predictions, "predictions")
            validate_not_empty(predictions, "predictions")
            predictions = np.asarray(predictions)
            
            if confidence is not None:
                confidence = np.asarray(confidence)
                validate_consistent_length(predictions, confidence)
                # Validate confidence values are in valid range
                if np.any(confidence < 0.0) or np.any(confidence > 1.0):
                    raise ValidationError("All confidence values must be between 0.0 and 1.0")
            else:
                confidence = np.ones_like(predictions)
            
            if current_positions is not None:
                current_positions = np.asarray(current_positions)
                validate_consistent_length(predictions, current_positions)
                validate_leverage_range(current_positions)
            else:
                current_positions = np.zeros_like(predictions)
            
            # Estimate volatility if not provided
            if market_volatility is None:
                if self.historical_volatility_ is not None:
                    market_volatility = self.historical_volatility_
                else:
                    # Use a default volatility estimate
                    market_volatility = 0.15  # 15% annual volatility
            
            validate_numeric_range(market_volatility, min_val=0.001, max_val=2.0, 
                                 name="market_volatility")
            
            # Apply confidence threshold
            adjusted_predictions = predictions * (confidence >= self.confidence_threshold)
            
            # Calculate optimal positions using plugin
            optimal_positions = self.optimizer_plugin.optimize(
                adjusted_predictions,
                confidence=confidence,
                current_positions=current_positions,
                market_volatility=market_volatility,
                risk_free_rate=self.risk_free_rate,
                risk_aversion=self.risk_aversion,
                max_leverage=self.max_leverage,
                min_leverage=self.min_leverage,
                transaction_cost=self.transaction_cost
            )
            
            # Ensure constraints are satisfied
            optimal_positions = np.clip(optimal_positions, self.min_leverage, self.max_leverage)
            
            # Validate output
            validate_leverage_range(optimal_positions)
            
            # Store optimization history
            self.optimization_history_.append({
                'timestamp': datetime.now().isoformat(),
                'n_predictions': len(predictions),
                'mean_prediction': float(np.mean(predictions)),
                'mean_confidence': float(np.mean(confidence)),
                'mean_position': float(np.mean(optimal_positions)),
                'market_volatility': market_volatility
            })
            
            return optimal_positions
            
        except Exception as e:
            if isinstance(e, (ValidationError, LeverageConstraintError)):
                raise
            raise LeverageConstraintError(f"Optimization failed: {e}")
    
    def _calculate_optimal_positions(self,
                                   predictions: np.ndarray,
                                   confidence: np.ndarray,
                                   current_positions: np.ndarray,
                                   market_volatility: float) -> np.ndarray:
        """
        DEPRECATED: Calculate optimal positions using Sharpe ratio maximization.
        
        This method is deprecated. Optimization is now handled by plugins.
        Use the plugin system instead.
        
        Args:
            predictions: Adjusted return predictions
            confidence: Prediction confidence scores
            current_positions: Current leverage positions
            market_volatility: Market volatility estimate
        
        Returns:
            Array of optimal leverage positions
        """
        n_assets = len(predictions)
        optimal_positions = np.zeros(n_assets)
        
        for i in range(n_assets):
            if abs(predictions[i]) < 1e-8:  # Skip near-zero predictions
                optimal_positions[i] = 0.0
                continue
            
            # Single-asset optimization
            optimal_positions[i] = self._optimize_single_position(
                predictions[i], confidence[i], current_positions[i], market_volatility
            )
        
        return optimal_positions
    
    def _optimize_single_position(self,
                                prediction: float,
                                confidence: float,
                                current_position: float,
                                market_volatility: float) -> float:
        """
        Optimize leverage for a single asset.
        
        Args:
            prediction: Return prediction
            confidence: Prediction confidence
            current_position: Current leverage position
            market_volatility: Market volatility
        
        Returns:
            Optimal leverage position
        """
        # Objective function: negative Sharpe ratio (for minimization)
        def objective(leverage):
            leverage = leverage[0]  # scipy.optimize passes array
            
            # Expected return
            expected_return = leverage * prediction
            
            # Risk (volatility)
            portfolio_volatility = abs(leverage) * market_volatility
            
            # Sharpe ratio (with risk-free rate)
            if portfolio_volatility < 1e-8:
                return -1e8  # Avoid division by zero
            
            sharpe = (expected_return - self.risk_free_rate) / portfolio_volatility
            
            # Apply confidence adjustment
            adjusted_sharpe = sharpe * confidence
            
            # Apply risk aversion penalty
            risk_penalty = self.risk_aversion * (leverage ** 2)
            
            # Apply transaction cost penalty
            transaction_penalty = self.transaction_cost * abs(leverage - current_position)
            
            # Total objective (negative for minimization)
            return -(adjusted_sharpe - risk_penalty - transaction_penalty)
        
        # Constraints and bounds
        bounds = Bounds([self.min_leverage], [self.max_leverage])
        
        # Initial guess
        if prediction > 0:
            initial_guess = min(self.max_leverage, max(self.min_leverage, 
                                                     abs(prediction) / market_volatility))
        else:
            initial_guess = 0.0
        
        # Optimize
        try:
            result = minimize(
                objective,
                x0=[initial_guess],
                bounds=bounds,
                method='L-BFGS-B'
            )
            
            if result.success:
                return float(result.x[0])
            else:
                # Fallback to simple heuristic
                return self._heuristic_position(prediction, confidence, market_volatility)
                
        except Exception:
            # Fallback to simple heuristic
            return self._heuristic_position(prediction, confidence, market_volatility)
    
    def _heuristic_position(self, 
                           prediction: float, 
                           confidence: float, 
                           market_volatility: float) -> float:
        """
        Simple heuristic for position sizing when optimization fails.
        
        Args:
            prediction: Return prediction
            confidence: Prediction confidence
            market_volatility: Market volatility
        
        Returns:
            Heuristic leverage position
        """
        if abs(prediction) < 1e-8:
            return 0.0
        
        # Kelly criterion approximation with confidence adjustment
        kelly_fraction = (prediction - self.risk_free_rate) / (market_volatility ** 2)
        kelly_fraction *= confidence  # Adjust for confidence
        kelly_fraction /= self.risk_aversion  # Adjust for risk aversion
        
        # Clip to valid range
        return np.clip(kelly_fraction, self.min_leverage, self.max_leverage)
    
    # Validation moved to function body
    def fit_optimizer(self, historical_data: pl.DataFrame) -> 'LeverageOptimizer':
        """
        Fit optimizer parameters using historical data.
        
        Args:
            historical_data: DataFrame with columns ['returns', 'predictions', 'positions']
                           and optionally ['confidence', 'market_returns']
        
        Returns:
            Self for method chaining
        
        Raises:
            ValidationError: If historical data is invalid
            ModelError: If fitting fails
        """
        try:
            # Validate required columns
            required_columns = ['returns', 'predictions', 'positions']
            missing_columns = [col for col in required_columns if col not in historical_data.columns]
            if missing_columns:
                raise ValidationError(f"Missing required columns: {missing_columns}")
            
            if len(historical_data) < self.lookback_window:
                warnings.warn(f"Historical data has {len(historical_data)} rows, "
                            f"but lookback_window is {self.lookback_window}")
            
            # Extract data
            returns = historical_data['returns'].to_numpy()
            predictions = historical_data['predictions'].to_numpy()
            positions = historical_data['positions'].to_numpy()
            
            # Validate data
            validate_not_empty(returns, "returns")
            validate_consistent_length(returns, predictions, positions)
            validate_leverage_range(positions)
            
            # Calculate historical volatility
            self.historical_volatility_ = float(np.std(returns) * np.sqrt(252))  # Annualized
            
            # Store historical returns for reference
            self.historical_returns_ = returns[-self.lookback_window:].copy()
            
            # Fit risk parameters based on historical performance
            self._fit_risk_parameters(historical_data)
            
            self.is_fitted_ = True
            
            # Store fitting metadata
            self.fitted_parameters_ = {
                'fitting_date': datetime.now().isoformat(),
                'n_samples': len(historical_data),
                'historical_volatility': self.historical_volatility_,
                'mean_historical_return': float(np.mean(returns)),
                'sharpe_ratio': float(np.mean(returns) / np.std(returns)) if np.std(returns) > 0 else 0.0,
                'lookback_window': self.lookback_window
            }
            
            return self
            
        except Exception as e:
            if isinstance(e, ValidationError):
                raise
            raise ModelError(f"Optimizer fitting failed: {e}")
    
    def _fit_risk_parameters(self, historical_data: pl.DataFrame) -> None:
        """
        Fit risk parameters based on historical performance.
        
        Args:
            historical_data: Historical performance data
        """
        returns = historical_data['returns'].to_numpy()
        positions = historical_data['positions'].to_numpy()
        
        # Calculate realized Sharpe ratio
        if len(returns) > 1:
            realized_sharpe = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0.0
            
            # Adjust risk aversion based on realized performance
            if realized_sharpe > 1.0:
                # Good performance, can be less risk averse
                self.risk_aversion *= 0.9
            elif realized_sharpe < 0.5:
                # Poor performance, be more risk averse
                self.risk_aversion *= 1.1
            
            # Keep risk aversion in reasonable bounds
            self.risk_aversion = np.clip(self.risk_aversion, 0.1, 10.0)
        
        # Estimate transaction costs from position changes
        if len(positions) > 1:
            position_changes = np.abs(np.diff(positions))
            if len(position_changes) > 0:
                # Estimate implicit transaction costs
                estimated_cost = np.mean(position_changes) * 0.001  # 0.1% per unit change
                self.transaction_cost = max(self.transaction_cost, estimated_cost)  
  
    def save_optimizer(self, path: str) -> None:
        """
        Save the fitted optimizer to disk.
        
        Args:
            path: File path to save the optimizer
        
        Raises:
            ModelError: If optimizer is not fitted or saving fails
        """
        if not self.is_fitted_:
            raise ModelError("Cannot save unfitted optimizer")
        
        try:
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            # Prepare optimizer data
            optimizer_data = {
                'risk_free_rate': self.risk_free_rate,
                'volatility_target': self.volatility_target,
                'max_leverage': self.max_leverage,
                'min_leverage': self.min_leverage,
                'risk_aversion': self.risk_aversion,
                'transaction_cost': self.transaction_cost,
                'lookback_window': self.lookback_window,
                'confidence_threshold': self.confidence_threshold,
                'random_state': self.random_state,
                'is_fitted_': self.is_fitted_,
                'historical_volatility_': self.historical_volatility_,
                'historical_returns_': self.historical_returns_,
                'optimization_history_': self.optimization_history_,
                'fitted_parameters_': self.fitted_parameters_
            }
            
            # Save to pickle file
            with open(path, 'wb') as f:
                pickle.dump(optimizer_data, f)
                
        except Exception as e:
            raise ModelError(f"Failed to save optimizer: {e}")
    
    def load_optimizer(self, path: str) -> 'LeverageOptimizer':
        """
        Load a fitted optimizer from disk.
        
        Args:
            path: File path to load the optimizer from
        
        Returns:
            Self for method chaining
        
        Raises:
            ModelError: If loading fails
        """
        try:
            # Load optimizer data
            with open(path, 'rb') as f:
                optimizer_data = pickle.load(f)
            
            # Restore optimizer state
            self.risk_free_rate = optimizer_data['risk_free_rate']
            self.volatility_target = optimizer_data['volatility_target']
            self.max_leverage = optimizer_data['max_leverage']
            self.min_leverage = optimizer_data['min_leverage']
            self.risk_aversion = optimizer_data['risk_aversion']
            self.transaction_cost = optimizer_data['transaction_cost']
            self.lookback_window = optimizer_data['lookback_window']
            self.confidence_threshold = optimizer_data['confidence_threshold']
            self.random_state = optimizer_data['random_state']
            self.is_fitted_ = optimizer_data['is_fitted_']
            self.historical_volatility_ = optimizer_data['historical_volatility_']
            self.historical_returns_ = optimizer_data.get('historical_returns_')
            self.optimization_history_ = optimizer_data.get('optimization_history_', [])
            self.fitted_parameters_ = optimizer_data.get('fitted_parameters_', {})
            
            return self
            
        except Exception as e:
            raise ModelError(f"Failed to load optimizer: {e}")
    
    # Validation moved to function body
    def validate_positions(self, positions: Union[np.ndarray, List[float], pl.Series]) -> bool:
        """
        Validate that positions satisfy all constraints.
        
        Args:
            positions: Array of leverage positions to validate
        
        Returns:
            True if all positions are valid
        
        Raises:
            LeverageConstraintError: If any positions are invalid
        """
        try:
            validate_leverage_range(positions)
            return True
        except LeverageConstraintError:
            raise
        except Exception as e:
            raise LeverageConstraintError(f"Position validation failed: {e}")
    
    def get_optimization_history(self) -> List[Dict[str, Any]]:
        """
        Get history of optimization calls.
        
        Returns:
            List of optimization history records
        """
        return self.optimization_history_.copy()
    
    def get_fitted_parameters(self) -> Dict[str, Any]:
        """
        Get parameters fitted from historical data.
        
        Returns:
            Dictionary with fitted parameters and metadata
        """
        return self.fitted_parameters_.copy()
    
    def calculate_sharpe_ratio(self, 
                              positions: np.ndarray,
                              predictions: np.ndarray,
                              market_volatility: float) -> float:
        """
        Calculate expected Sharpe ratio for given positions and predictions.
        
        Args:
            positions: Array of leverage positions
            predictions: Array of return predictions
            market_volatility: Market volatility estimate
        
        Returns:
            Expected Sharpe ratio
        
        Raises:
            ValidationError: If inputs are invalid
        """
        validate_leverage_range(positions)
        validate_consistent_length(positions, predictions)
        validate_numeric_range(market_volatility, min_val=0.001, max_val=2.0,
                             name="market_volatility")
        
        # Calculate portfolio return and volatility
        portfolio_return = np.mean(positions * predictions)
        portfolio_volatility = np.sqrt(np.mean((positions * market_volatility) ** 2))
        
        if portfolio_volatility < 1e-8:
            return 0.0
        
        # Sharpe ratio
        sharpe = (portfolio_return - self.risk_free_rate) / portfolio_volatility
        
        return float(sharpe)
    
    def estimate_risk_metrics(self, 
                             positions: np.ndarray,
                             predictions: np.ndarray,
                             market_volatility: float,
                             confidence_level: float = 0.05) -> Dict[str, float]:
        """
        Estimate risk metrics for given positions.
        
        Args:
            positions: Array of leverage positions
            predictions: Array of return predictions
            market_volatility: Market volatility estimate
            confidence_level: Confidence level for VaR calculation (default 5%)
        
        Returns:
            Dictionary with risk metrics
        """
        validate_leverage_range(positions)
        validate_consistent_length(positions, predictions)
        validate_numeric_range(confidence_level, min_val=0.001, max_val=0.5,
                             name="confidence_level")
        
        # Portfolio metrics
        portfolio_return = np.mean(positions * predictions)
        portfolio_volatility = np.sqrt(np.mean((positions * market_volatility) ** 2))
        
        # Value at Risk (VaR) using normal approximation
        var = norm.ppf(confidence_level) * portfolio_volatility
        
        # Expected Shortfall (Conditional VaR)
        expected_shortfall = portfolio_volatility * norm.pdf(norm.ppf(confidence_level)) / confidence_level
        
        # Maximum leverage
        max_leverage_used = float(np.max(np.abs(positions)))
        
        # Leverage concentration (Herfindahl index)
        leverage_weights = np.abs(positions) / np.sum(np.abs(positions)) if np.sum(np.abs(positions)) > 0 else positions
        leverage_concentration = float(np.sum(leverage_weights ** 2))
        
        return {
            'expected_return': float(portfolio_return),
            'volatility': float(portfolio_volatility),
            'sharpe_ratio': self.calculate_sharpe_ratio(positions, predictions, market_volatility),
            'var_' + str(int(confidence_level * 100)) + 'pct': float(var),
            'expected_shortfall': float(expected_shortfall),
            'max_leverage': max_leverage_used,
            'leverage_concentration': leverage_concentration,
            'total_leverage': float(np.sum(np.abs(positions)))
        }
    
    def optimize_portfolio(self,
                          predictions: np.ndarray,
                          covariance_matrix: Optional[np.ndarray] = None,
                          confidence: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Optimize portfolio of multiple assets with correlation structure.
        
        Args:
            predictions: Array of return predictions for multiple assets
            covariance_matrix: Optional covariance matrix between assets
            confidence: Optional confidence scores for predictions
        
        Returns:
            Array of optimal leverage positions
        
        Note:
            This is an advanced method for multi-asset optimization.
            For single-asset optimization, use the optimize() method.
        """
        n_assets = len(predictions)
        
        if covariance_matrix is None:
            # Assume independent assets with equal volatility
            covariance_matrix = np.eye(n_assets) * (self.historical_volatility_ or 0.15) ** 2
        
        if confidence is None:
            confidence = np.ones(n_assets)
        
        validate_consistent_length(predictions, confidence)
        
        if covariance_matrix.shape != (n_assets, n_assets):
            raise ValidationError(f"Covariance matrix shape {covariance_matrix.shape} "
                                f"doesn't match number of assets {n_assets}")
        
        # Objective function for portfolio optimization
        def portfolio_objective(weights):
            # Expected return
            expected_return = np.dot(weights, predictions * confidence)
            
            # Portfolio variance
            portfolio_variance = np.dot(weights, np.dot(covariance_matrix, weights))
            portfolio_volatility = np.sqrt(portfolio_variance)
            
            if portfolio_volatility < 1e-8:
                return 1e8
            
            # Negative Sharpe ratio (for minimization)
            sharpe = (expected_return - self.risk_free_rate) / portfolio_volatility
            
            # Risk aversion penalty
            risk_penalty = self.risk_aversion * portfolio_variance
            
            return -(sharpe - risk_penalty)
        
        # Constraints and bounds
        bounds = Bounds([self.min_leverage] * n_assets, [self.max_leverage] * n_assets)
        
        # Initial guess: equal weight allocation
        initial_weights = np.ones(n_assets) * (self.max_leverage / n_assets)
        
        try:
            result = minimize(
                portfolio_objective,
                x0=initial_weights,
                bounds=bounds,
                method='L-BFGS-B'
            )
            
            if result.success:
                optimal_positions = result.x
            else:
                # Fallback to individual optimization
                optimal_positions = np.array([
                    self._optimize_single_position(pred, conf, 0.0, np.sqrt(covariance_matrix[i, i]))
                    for i, (pred, conf) in enumerate(zip(predictions, confidence))
                ])
        
        except Exception:
            # Fallback to individual optimization
            optimal_positions = np.array([
                self._optimize_single_position(pred, conf, 0.0, np.sqrt(covariance_matrix[i, i]))
                for i, (pred, conf) in enumerate(zip(predictions, confidence))
            ])
        
        # Ensure constraints
        optimal_positions = np.clip(optimal_positions, self.min_leverage, self.max_leverage)
        validate_leverage_range(optimal_positions)
        
        return optimal_positions
    
    def __repr__(self) -> str:
        """String representation of the optimizer."""
        status = "fitted" if self.is_fitted_ else "not fitted"
        return (f"LeverageOptimizer(risk_aversion={self.risk_aversion}, "
                f"max_leverage={self.max_leverage}, status={status})")


# Utility functions for position validation and risk management

def validate_position_constraints(positions: np.ndarray,
                                max_leverage: float = 2.0,
                                min_leverage: float = 0.0,
                                max_total_leverage: Optional[float] = None) -> None:
    """
    Comprehensive validation of position constraints.
    
    Args:
        positions: Array of leverage positions
        max_leverage: Maximum individual leverage
        min_leverage: Minimum individual leverage  
        max_total_leverage: Optional maximum total leverage across all positions
    
    Raises:
        LeverageConstraintError: If any constraints are violated
    """
    validate_leverage_range(positions)
    
    # Check individual position bounds
    if np.any(positions < min_leverage) or np.any(positions > max_leverage):
        raise LeverageConstraintError(
            f"Positions must be between {min_leverage} and {max_leverage}"
        )
    
    # Check total leverage constraint if specified
    if max_total_leverage is not None:
        total_leverage = np.sum(np.abs(positions))
        if total_leverage > max_total_leverage:
            raise LeverageConstraintError(
                f"Total leverage {total_leverage:.3f} exceeds maximum {max_total_leverage}"
            )


def calculate_position_statistics(positions: np.ndarray) -> Dict[str, float]:
    """
    Calculate descriptive statistics for position array.
    
    Args:
        positions: Array of leverage positions
    
    Returns:
        Dictionary with position statistics
    """
    validate_leverage_range(positions)
    
    return {
        'mean_position': float(np.mean(positions)),
        'std_position': float(np.std(positions)),
        'min_position': float(np.min(positions)),
        'max_position': float(np.max(positions)),
        'median_position': float(np.median(positions)),
        'total_leverage': float(np.sum(np.abs(positions))),
        'long_positions': int(np.sum(positions > 0)),
        'zero_positions': int(np.sum(positions == 0)),
        'short_positions': int(np.sum(positions < 0)),
        'position_concentration': float(np.sum(positions ** 2) / len(positions))
    }


def create_position_report(optimizer: LeverageOptimizer,
                          predictions: np.ndarray,
                          positions: np.ndarray,
                          market_volatility: float,
                          save_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Create comprehensive position analysis report.
    
    Args:
        optimizer: Fitted LeverageOptimizer instance
        predictions: Return predictions
        positions: Leverage positions
        market_volatility: Market volatility estimate
        save_path: Optional path to save report
    
    Returns:
        Dictionary with comprehensive position analysis
    """
    # Position statistics
    position_stats = calculate_position_statistics(positions)
    
    # Risk metrics
    risk_metrics = optimizer.estimate_risk_metrics(positions, predictions, market_volatility)
    
    # Optimization history
    opt_history = optimizer.get_optimization_history()
    
    # Fitted parameters
    fitted_params = optimizer.get_fitted_parameters()
    
    # Compile report
    report = {
        'position_statistics': position_stats,
        'risk_metrics': risk_metrics,
        'optimizer_parameters': {
            'risk_free_rate': optimizer.risk_free_rate,
            'risk_aversion': optimizer.risk_aversion,
            'max_leverage': optimizer.max_leverage,
            'min_leverage': optimizer.min_leverage,
            'transaction_cost': optimizer.transaction_cost,
            'confidence_threshold': optimizer.confidence_threshold
        },
        'fitted_parameters': fitted_params,
        'optimization_history_summary': {
            'n_optimizations': len(opt_history),
            'last_optimization': opt_history[-1] if opt_history else None
        },
        'validation_results': {
            'all_positions_valid': True,
            'constraint_violations': []
        }
    }
    
    # Validate positions and add any violations to report
    try:
        validate_position_constraints(positions, optimizer.max_leverage, optimizer.min_leverage)
    except LeverageConstraintError as e:
        report['validation_results']['all_positions_valid'] = False
        report['validation_results']['constraint_violations'].append(str(e))
    
    # Save report if path provided
    if save_path:
        import json
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
    
    return report