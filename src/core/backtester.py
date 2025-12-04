"""
BacktestSimulator component for the Hull Tactical System.

This module provides:
- BacktestSimulator class with dependency injection
- Time-series simulation engine for strategy evaluation
- Temporal ordering enforcement and look-ahead bias prevention
- Data handling and performance tracking
- Multiple strategy comparison functionality

Requirements addressed: 3.1, 3.2, 3.3, 3.4, 3.5
"""

import warnings
from typing import Dict, List, Optional, Union, Any, Tuple, Callable
from datetime import datetime
import numpy as np
import polars as pl

# Use absolute imports (PYTHONPATH=/workspace/src)
from utils.validation import (
    ValidationError, ModelError, validate_inputs, validate_not_none,
    validate_not_empty, validate_dataframe_structure, validate_consistent_length
)
from utils.data_models import MarketData, Prediction, Position, StrategyResult, to_strategy_result

from core.prediction_model import PredictionModel
from core.leverage_optimizer import LeverageOptimizer


class BacktestSimulator:
    """
    Time-series simulation engine for strategy evaluation.
    
    Evaluates trading strategies by combining prediction models and leverage
    optimizers over historical data with proper temporal ordering and 
    look-ahead bias prevention.
    """
    
    def __init__(self,
                 prediction_model: PredictionModel,
                 leverage_optimizer: LeverageOptimizer,
                 initial_lookback: int = 252,
                 rebalance_frequency: int = 1,
                 transaction_cost: float = 0.001,
                 slippage: float = 0.0005,
                 min_history_length: int = 50):
        """
        Initialize BacktestSimulator with dependency injection.
        
        Args:
            prediction_model: Fitted PredictionModel instance
            leverage_optimizer: Fitted LeverageOptimizer instance
            initial_lookback: Initial periods to skip for model warmup
            rebalance_frequency: Frequency of position rebalancing (in periods)
            transaction_cost: Transaction cost per trade (as fraction)
            slippage: Market impact slippage (as fraction)
            min_history_length: Minimum history required for predictions
        
        Raises:
            ValidationError: If components are not properly fitted
        """
        # Validate components
        if not hasattr(prediction_model, 'is_fitted_') or not prediction_model.is_fitted_:
            raise ValidationError("PredictionModel must be fitted before backtesting")
        
        if not hasattr(leverage_optimizer, 'is_fitted_') or not leverage_optimizer.is_fitted_:
            raise ValidationError("LeverageOptimizer must be fitted before backtesting")
        
        # Validate parameters
        if initial_lookback < 1:
            raise ValidationError("initial_lookback must be at least 1")
        if rebalance_frequency < 1:
            raise ValidationError("rebalance_frequency must be at least 1")
        if transaction_cost < 0 or transaction_cost > 0.1:
            raise ValidationError("transaction_cost must be between 0 and 0.1")
        if slippage < 0 or slippage > 0.01:
            raise ValidationError("slippage must be between 0 and 0.01")
        if min_history_length < 10:
            raise ValidationError("min_history_length must be at least 10")
        
        self.prediction_model = prediction_model
        self.leverage_optimizer = leverage_optimizer
        self.initial_lookback = initial_lookback
        self.rebalance_frequency = rebalance_frequency
        self.transaction_cost = transaction_cost
        self.slippage = slippage
        self.min_history_length = min_history_length
        
        # Simulation state
        self.simulation_results_ = None
        self.performance_metrics_ = None
        self.simulation_metadata_ = {}
    
    # Validation moved to function body
    def simulate(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Execute time-series simulation of the trading strategy.
        
        Args:
            data: DataFrame with columns ['timestamp', 'forward_returns', 'risk_free_rate']
                 and feature columns for prediction model
        
        Returns:
            DataFrame with simulation results including positions, returns, and metrics
        
        Raises:
            ValidationError: If input data is invalid
            ModelError: If simulation fails
        """
        try:
            # Validate input data structure
            required_columns = ['timestamp', 'forward_returns', 'risk_free_rate']
            validate_dataframe_structure(data, required_columns=required_columns, min_rows=self.initial_lookback + 10)
            
            # Ensure data is sorted by timestamp
            data = data.sort_values('timestamp').reset_index(drop=True)
            
            # Handle missing data
            data_clean = self.handle_missing_data(data)
            
            # Initialize simulation
            n_periods = len(data_clean)
            results = []
            
            # Get feature columns (exclude known non-feature columns)
            non_feature_cols = {'timestamp', 'forward_returns', 'risk_free_rate'}
            feature_columns = [col for col in data_clean.columns if col not in non_feature_cols]
            
            if not feature_columns:
                raise ValidationError("No feature columns found for prediction model")
            
            # Track positions for transaction costs
            current_position = 0.0
            
            # Simulation loop with temporal ordering enforcement
            for i in range(self.initial_lookback, n_periods):
                try:
                    # Enforce look-ahead bias prevention: only use data up to current period
                    historical_data = data_clean.iloc[:i].copy()
                    current_data = data_clean.iloc[i:i+1].copy()
                    
                    # Skip if insufficient history
                    if len(historical_data) < self.min_history_length:
                        continue
                    
                    # Generate prediction using only historical data
                    prediction = self._generate_prediction(historical_data, current_data, feature_columns)
                    
                    # Calculate optimal position (rebalance only at specified frequency)
                    if i % self.rebalance_frequency == 0 or i == self.initial_lookback:
                        new_position = self._calculate_position(prediction, current_position, historical_data)
                    else:
                        new_position = current_position  # Hold current position
                    
                    # Calculate strategy return with transaction costs
                    strategy_return = self.calculate_returns(
                        np.array([new_position]), 
                        np.array([current_data['forward_returns'].iloc[0]]),
                        current_position
                    )[0]
                    
                    # Create result record
                    result = to_strategy_result(
                        timestamp=current_data['timestamp'].iloc[0],
                        position=new_position,
                        strategy_return=strategy_return,
                        market_return=current_data['forward_returns'].iloc[0],
                        risk_free_rate=current_data['risk_free_rate'].iloc[0]
                    )
                    
                    results.append({
                        'timestamp': result.timestamp,
                        'position': result.position,
                        'strategy_return': result.strategy_return,
                        'market_return': result.market_return,
                        'risk_free_rate': result.risk_free_rate,
                        'prediction': prediction,
                        'transaction_cost': abs(new_position - current_position) * self.transaction_cost,
                        'period_index': i
                    })
                    
                    # Update current position
                    current_position = new_position
                    
                except Exception as e:
                    warnings.warn(f"Simulation error at period {i}: {e}")
                    continue
            
            if not results:
                raise ModelError("Simulation produced no valid results")
            
            # Convert results to DataFrame
            results_df = pl.DataFrame(results)
            
            # Calculate cumulative metrics
            results_df = self._calculate_cumulative_metrics(results_df)
            
            # Store simulation results
            self.simulation_results_ = results_df
            
            # Calculate performance metrics
            self.performance_metrics_ = self._calculate_performance_metrics(results_df)
            
            # Store simulation metadata
            self.simulation_metadata_ = {
                'simulation_date': datetime.now().isoformat(),
                'n_periods': len(results_df),
                'initial_lookback': self.initial_lookback,
                'rebalance_frequency': self.rebalance_frequency,
                'transaction_cost': self.transaction_cost,
                'slippage': self.slippage,
                'data_start': str(data_clean['timestamp'].iloc[0]),
                'data_end': str(data_clean['timestamp'].iloc[-1]),
                'simulation_start': str(results_df['timestamp'].iloc[0]),
                'simulation_end': str(results_df['timestamp'].iloc[-1])
            }
            
            return results_df
            
        except Exception as e:
            if isinstance(e, (ValidationError, ModelError)):
                raise
            raise ModelError(f"Simulation failed: {e}")
    
    def _generate_prediction(self, 
                           historical_data: pl.DataFrame, 
                           current_data: pl.DataFrame,
                           feature_columns: List[str]) -> float:
        """
        Generate prediction using only historical data to prevent look-ahead bias.
        
        Args:
            historical_data: Historical data for model training/updating
            current_data: Current period data for prediction
            feature_columns: List of feature column names
        
        Returns:
            Predicted forward return
        """
        # Extract features for current period
        current_features = current_data[feature_columns]
        
        # Generate prediction
        prediction = self.prediction_model.predict(current_features)[0]
        
        return float(prediction)
    
    def _calculate_position(self, 
                          prediction: float, 
                          current_position: float,
                          historical_data: pl.DataFrame) -> float:
        """
        Calculate optimal position using leverage optimizer.
        
        Args:
            prediction: Forward return prediction
            current_position: Current leverage position
            historical_data: Historical data for volatility estimation
        
        Returns:
            Optimal leverage position
        """
        # Estimate market volatility from historical data
        if len(historical_data) >= 20:
            recent_returns = historical_data['forward_returns'].tail(20)
            market_volatility = float(recent_returns.std() * np.sqrt(252))  # Annualized
        else:
            market_volatility = 0.15  # Default volatility
        
        # Calculate optimal position
        optimal_position = self.leverage_optimizer.optimize(
            predictions=np.array([prediction]),
            current_positions=np.array([current_position]),
            market_volatility=market_volatility
        )[0]
        
        return float(optimal_position)
    
    def handle_missing_data(self, data: pl.DataFrame) -> pl.DataFrame:
        """
        Handle missing data and data gaps in time series.
        
        Args:
            data: Input DataFrame with potential missing values
        
        Returns:
            DataFrame with missing data handled
        
        Raises:
            ValidationError: If too much data is missing
        """
        data_clean = data.copy()
        
        # Check for missing timestamps
        if data_clean['timestamp'].isnull().any():
            raise ValidationError("Missing timestamps are not allowed")
        
        # Handle missing forward returns
        if data_clean['forward_returns'].isnull().any():
            missing_returns = data_clean['forward_returns'].isnull().sum()
            total_rows = len(data_clean)
            
            if missing_returns / total_rows > 0.1:  # More than 10% missing
                raise ValidationError(f"Too many missing forward returns: {missing_returns}/{total_rows}")
            
            # Forward fill missing returns (conservative approach)
            data_clean['forward_returns'] = data_clean['forward_returns'].fillna(method='ffill')
            
            # If still missing at the beginning, use zero
            data_clean['forward_returns'] = data_clean['forward_returns'].fillna(0.0)
        
        # Handle missing risk-free rates
        if data_clean['risk_free_rate'].isnull().any():
            # Use median risk-free rate for missing values
            median_rf = data_clean['risk_free_rate'].median()
            data_clean['risk_free_rate'] = data_clean['risk_free_rate'].fillna(median_rf)
        
        # Handle missing feature values
        feature_columns = [col for col in data_clean.columns 
                          if col not in {'timestamp', 'forward_returns', 'risk_free_rate'}]
        
        for col in feature_columns:
            if data_clean[col].isnull().any():
                # Use forward fill then backward fill
                data_clean[col] = data_clean[col].fillna(method='ffill').fillna(method='bfill')
                
                # If still missing, use median
                if data_clean[col].isnull().any():
                    data_clean[col] = data_clean[col].fillna(data_clean[col].median())
        
        # Remove any rows that still have missing values
        initial_rows = len(data_clean)
        data_clean = data_clean.dropna()
        final_rows = len(data_clean)
        
        if final_rows < initial_rows:
            warnings.warn(f"Dropped {initial_rows - final_rows} rows with missing data")
        
        if len(data_clean) < self.min_history_length:
            raise ValidationError(f"Insufficient data after cleaning: {len(data_clean)} < {self.min_history_length}")
        
        return data_clean
    
    def calculate_returns(self, 
                         positions: np.ndarray, 
                         forward_returns: np.ndarray,
                         previous_position: Optional[float] = None) -> np.ndarray:
        """
        Calculate strategy returns including transaction costs and slippage.
        
        Args:
            positions: Array of leverage positions
            forward_returns: Array of forward market returns
            previous_position: Previous position for transaction cost calculation
        
        Returns:
            Array of strategy returns
        
        Raises:
            ValidationError: If inputs are invalid
        """
        validate_consistent_length(positions, forward_returns, 
                                 field_names=["positions", "forward_returns"])
        
        # Basic strategy returns (position * market return)
        strategy_returns = positions * forward_returns
        
        # Apply transaction costs if previous position is provided
        if previous_position is not None and len(positions) > 0:
            position_change = abs(positions[0] - previous_position)
            transaction_cost_impact = position_change * self.transaction_cost
            strategy_returns[0] -= transaction_cost_impact
        
        # Apply slippage (proportional to position size)
        slippage_impact = np.abs(positions) * self.slippage
        strategy_returns -= slippage_impact
        
        return strategy_returns
    
    def _calculate_cumulative_metrics(self, results_df: pl.DataFrame) -> pl.DataFrame:
        """
        Calculate cumulative performance metrics.
        
        Args:
            results_df: DataFrame with simulation results
        
        Returns:
            DataFrame with additional cumulative metrics
        """
        results_df = results_df.copy()
        
        # Cumulative returns
        results_df['cumulative_strategy_return'] = (1 + results_df['strategy_return']).cumprod() - 1
        results_df['cumulative_market_return'] = (1 + results_df['market_return']).cumprod() - 1
        
        # Rolling Sharpe ratio (20-period window)
        window = min(20, len(results_df))
        if window >= 5:
            excess_returns = results_df['strategy_return'] - results_df['risk_free_rate']
            rolling_sharpe = excess_returns.rolling(window=window).mean() / excess_returns.rolling(window=window).std()
            results_df['rolling_sharpe'] = rolling_sharpe
        else:
            results_df['rolling_sharpe'] = np.nan
        
        # Drawdown calculation
        cumulative_returns = 1 + results_df['cumulative_strategy_return']
        running_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - running_max) / running_max
        results_df['drawdown'] = drawdown
        
        # Rolling volatility (20-period window)
        if window >= 5:
            rolling_vol = results_df['strategy_return'].rolling(window=window).std() * np.sqrt(252)
            results_df['rolling_volatility'] = rolling_vol
        else:
            results_df['rolling_volatility'] = np.nan
        
        return results_df
    
    def _calculate_performance_metrics(self, results_df: pl.DataFrame) -> Dict[str, float]:
        """
        Calculate comprehensive performance metrics.
        
        Args:
            results_df: DataFrame with simulation results
        
        Returns:
            Dictionary with performance metrics
        """
        strategy_returns = results_df['strategy_return'].values
        market_returns = results_df['market_return'].values
        risk_free_rates = results_df['risk_free_rate'].values
        
        # Basic return metrics
        total_strategy_return = float((1 + results_df['strategy_return']).prod() - 1)
        total_market_return = float((1 + results_df['market_return']).prod() - 1)
        
        annualized_strategy_return = float((1 + total_strategy_return) ** (252 / len(results_df)) - 1)
        annualized_market_return = float((1 + total_market_return) ** (252 / len(results_df)) - 1)
        
        # Risk metrics
        strategy_volatility = float(np.std(strategy_returns) * np.sqrt(252))
        market_volatility = float(np.std(market_returns) * np.sqrt(252))
        
        # Sharpe ratio
        mean_excess_return = np.mean(strategy_returns - risk_free_rates)
        if np.std(strategy_returns) > 0:
            sharpe_ratio = float(mean_excess_return / np.std(strategy_returns) * np.sqrt(252))
        else:
            sharpe_ratio = 0.0
        
        # Maximum drawdown
        cumulative_returns = (1 + results_df['strategy_return']).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdowns = (cumulative_returns - running_max) / running_max
        max_drawdown = float(drawdowns.min())
        
        # Win rate
        win_rate = float(np.mean(strategy_returns > 0))
        
        # Information ratio (excess return vs market)
        excess_vs_market = strategy_returns - market_returns
        if np.std(excess_vs_market) > 0:
            information_ratio = float(np.mean(excess_vs_market) / np.std(excess_vs_market) * np.sqrt(252))
        else:
            information_ratio = 0.0
        
        # Calmar ratio (return / max drawdown)
        if abs(max_drawdown) > 1e-8:
            calmar_ratio = float(annualized_strategy_return / abs(max_drawdown))
        else:
            calmar_ratio = float('inf') if annualized_strategy_return > 0 else 0.0
        
        # Sortino ratio (downside deviation)
        downside_returns = strategy_returns[strategy_returns < 0]
        if len(downside_returns) > 0:
            downside_deviation = np.std(downside_returns) * np.sqrt(252)
            sortino_ratio = float(mean_excess_return / downside_deviation * np.sqrt(252))
        else:
            sortino_ratio = float('inf') if mean_excess_return > 0 else 0.0
        
        return {
            'total_strategy_return': total_strategy_return,
            'total_market_return': total_market_return,
            'annualized_strategy_return': annualized_strategy_return,
            'annualized_market_return': annualized_market_return,
            'strategy_volatility': strategy_volatility,
            'market_volatility': market_volatility,
            'sharpe_ratio': sharpe_ratio,
            'information_ratio': information_ratio,
            'calmar_ratio': calmar_ratio,
            'sortino_ratio': sortino_ratio,
            'max_drawdown': max_drawdown,
            'win_rate': win_rate,
            'n_periods': len(results_df),
            'avg_position': float(np.mean(results_df['position'])),
            'position_volatility': float(np.std(results_df['position'])),
            'total_transaction_costs': float(results_df['transaction_cost'].sum())
        }    

    def compare_strategies(self, strategies: List[Dict[str, Any]]) -> pl.DataFrame:
        """
        Compare multiple strategy configurations.
        
        Args:
            strategies: List of strategy dictionaries, each containing:
                       - 'name': Strategy name
                       - 'prediction_model': PredictionModel instance
                       - 'leverage_optimizer': LeverageOptimizer instance
                       - 'data': DataFrame with market data
                       - Optional: 'rebalance_frequency', 'transaction_cost', etc.
        
        Returns:
            DataFrame with strategy comparison results
        
        Raises:
            ValidationError: If strategy configurations are invalid
        """
        if not strategies:
            raise ValidationError("At least one strategy is required for comparison")
        
        comparison_results = []
        
        for i, strategy in enumerate(strategies):
            try:
                # Validate strategy configuration
                required_keys = ['name', 'prediction_model', 'leverage_optimizer', 'data']
                missing_keys = [key for key in required_keys if key not in strategy]
                if missing_keys:
                    raise ValidationError(f"Strategy {i} missing keys: {missing_keys}")
                
                # Create simulator for this strategy
                simulator = BacktestSimulator(
                    prediction_model=strategy['prediction_model'],
                    leverage_optimizer=strategy['leverage_optimizer'],
                    initial_lookback=strategy.get('initial_lookback', self.initial_lookback),
                    rebalance_frequency=strategy.get('rebalance_frequency', self.rebalance_frequency),
                    transaction_cost=strategy.get('transaction_cost', self.transaction_cost),
                    slippage=strategy.get('slippage', self.slippage),
                    min_history_length=strategy.get('min_history_length', self.min_history_length)
                )
                
                # Run simulation
                results = simulator.simulate(strategy['data'])
                performance = simulator.get_performance_metrics()
                
                # Compile results
                strategy_result = {
                    'strategy_name': strategy['name'],
                    'n_periods': len(results),
                    **performance
                }
                
                comparison_results.append(strategy_result)
                
            except Exception as e:
                # Add error information for failed strategies
                comparison_results.append({
                    'strategy_name': strategy.get('name', f'Strategy_{i}'),
                    'error': str(e),
                    'n_periods': 0,
                    'total_strategy_return': np.nan,
                    'sharpe_ratio': np.nan,
                    'max_drawdown': np.nan
                })
        
        # Convert to DataFrame and sort by Sharpe ratio
        comparison_df = pl.DataFrame(comparison_results)
        
        if not comparison_df.empty and 'sharpe_ratio' in comparison_df.columns:
            comparison_df = comparison_df.sort_values('sharpe_ratio', ascending=False, na_last=True)
        
        return comparison_df
    
    def get_simulation_results(self) -> Optional[pl.DataFrame]:
        """
        Get the most recent simulation results.
        
        Returns:
            DataFrame with simulation results, or None if no simulation has been run
        """
        return self.simulation_results_.copy() if self.simulation_results_ is not None else None
    
    def get_performance_metrics(self) -> Optional[Dict[str, float]]:
        """
        Get performance metrics from the most recent simulation.
        
        Returns:
            Dictionary with performance metrics, or None if no simulation has been run
        """
        return self.performance_metrics_.copy() if self.performance_metrics_ is not None else None
    
    def get_simulation_metadata(self) -> Dict[str, Any]:
        """
        Get metadata about the most recent simulation.
        
        Returns:
            Dictionary with simulation metadata
        """
        return self.simulation_metadata_.copy()
    
    def analyze_predictions_vs_returns(self) -> Optional[Dict[str, float]]:
        """
        Analyze the relationship between predictions and actual returns.
        
        Returns:
            Dictionary with prediction analysis metrics, or None if no simulation has been run
        """
        if self.simulation_results_ is None:
            return None
        
        predictions = self.simulation_results_['prediction'].values
        actual_returns = self.simulation_results_['market_return'].values
        
        # Correlation analysis
        correlation = float(np.corrcoef(predictions, actual_returns)[0, 1])
        
        # Directional accuracy
        pred_direction = np.sign(predictions)
        actual_direction = np.sign(actual_returns)
        directional_accuracy = float(np.mean(pred_direction == actual_direction))
        
        # Mean squared error
        mse = float(np.mean((predictions - actual_returns) ** 2))
        
        # Information coefficient (rank correlation)
        from scipy.stats import spearmanr
        ic, ic_pvalue = spearmanr(predictions, actual_returns)
        
        return {
            'prediction_correlation': correlation,
            'directional_accuracy': directional_accuracy,
            'prediction_mse': mse,
            'information_coefficient': float(ic),
            'ic_pvalue': float(ic_pvalue),
            'prediction_mean': float(np.mean(predictions)),
            'prediction_std': float(np.std(predictions)),
            'actual_return_mean': float(np.mean(actual_returns)),
            'actual_return_std': float(np.std(actual_returns))
        }
    
    def generate_performance_report(self, save_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate comprehensive performance report.
        
        Args:
            save_path: Optional path to save the report
        
        Returns:
            Dictionary with comprehensive performance analysis
        
        Raises:
            ModelError: If no simulation has been run
        """
        if self.simulation_results_ is None or self.performance_metrics_ is None:
            raise ModelError("No simulation results available. Run simulate() first.")
        
        # Get basic metrics
        performance_metrics = self.get_performance_metrics()
        simulation_metadata = self.get_simulation_metadata()
        prediction_analysis = self.analyze_predictions_vs_returns()
        
        # Additional analysis
        results_df = self.simulation_results_
        
        # Position analysis
        position_stats = {
            'avg_position': float(np.mean(results_df['position'])),
            'position_volatility': float(np.std(results_df['position'])),
            'max_position': float(np.max(results_df['position'])),
            'min_position': float(np.min(results_df['position'])),
            'position_turnover': float(np.mean(np.abs(np.diff(results_df['position'])))),
            'zero_position_pct': float(np.mean(results_df['position'] == 0) * 100)
        }
        
        # Risk analysis
        strategy_returns = results_df['strategy_return'].values
        risk_analysis = {
            'var_5pct': float(np.percentile(strategy_returns, 5)),
            'var_1pct': float(np.percentile(strategy_returns, 1)),
            'skewness': float(pl.Series(strategy_returns).skew()),
            'kurtosis': float(pl.Series(strategy_returns).kurtosis()),
            'worst_day': float(np.min(strategy_returns)),
            'best_day': float(np.max(strategy_returns))
        }
        
        # Compile comprehensive report
        report = {
            'simulation_metadata': simulation_metadata,
            'performance_metrics': performance_metrics,
            'prediction_analysis': prediction_analysis,
            'position_analysis': position_stats,
            'risk_analysis': risk_analysis,
            'model_info': {
                'prediction_model_algorithm': self.prediction_model.algorithm,
                'optimizer_risk_aversion': self.leverage_optimizer.risk_aversion,
                'optimizer_max_leverage': self.leverage_optimizer.max_leverage,
                'rebalance_frequency': self.rebalance_frequency,
                'transaction_cost': self.transaction_cost,
                'slippage': self.slippage
            }
        }
        
        # Save report if path provided
        if save_path:
            import json
            import os
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
        
        return report
    
    def __repr__(self) -> str:
        """String representation of the backtester."""
        model_algo = getattr(self.prediction_model, 'algorithm', 'Unknown')
        optimizer_status = "fitted" if getattr(self.leverage_optimizer, 'is_fitted_', False) else "not fitted"
        
        return (f"BacktestSimulator(prediction_model={model_algo}, "
                f"optimizer_status={optimizer_status}, "
                f"rebalance_freq={self.rebalance_frequency})")


# Utility functions for backtesting analysis

def create_backtest_comparison_report(simulators: Dict[str, BacktestSimulator],
                                    data: pl.DataFrame,
                                    save_path: Optional[str] = None) -> pl.DataFrame:
    """
    Create comprehensive comparison report for multiple backtesting strategies.
    
    Args:
        simulators: Dictionary mapping strategy names to BacktestSimulator instances
        data: Market data for backtesting
        save_path: Optional path to save the comparison report
    
    Returns:
        DataFrame with detailed comparison metrics
    """
    results = []
    
    for name, simulator in simulators.items():
        try:
            # Run simulation
            simulation_results = simulator.simulate(data)
            performance_metrics = simulator.get_performance_metrics()
            prediction_analysis = simulator.analyze_predictions_vs_returns()
            
            # Compile results
            result = {
                'strategy_name': name,
                'prediction_algorithm': simulator.prediction_model.algorithm,
                'optimizer_risk_aversion': simulator.leverage_optimizer.risk_aversion,
                'rebalance_frequency': simulator.rebalance_frequency,
                'n_periods': len(simulation_results),
                **performance_metrics
            }
            
            # Add prediction analysis if available
            if prediction_analysis:
                result.update({
                    'prediction_correlation': prediction_analysis['prediction_correlation'],
                    'directional_accuracy': prediction_analysis['directional_accuracy'],
                    'information_coefficient': prediction_analysis['information_coefficient']
                })
            
            results.append(result)
            
        except Exception as e:
            # Add error information
            results.append({
                'strategy_name': name,
                'error': str(e),
                'prediction_algorithm': getattr(simulator.prediction_model, 'algorithm', 'Unknown'),
                'n_periods': 0
            })
    
    comparison_df = pl.DataFrame(results)
    
    # Sort by Sharpe ratio if available
    if not comparison_df.empty and 'sharpe_ratio' in comparison_df.columns:
        comparison_df = comparison_df.sort_values('sharpe_ratio', ascending=False, na_last=True)
    
    # Save report if path provided
    if save_path:
        comparison_df.to_csv(save_path, index=False)
    
    return comparison_df


def analyze_backtest_stability(simulator: BacktestSimulator,
                              data: pl.DataFrame,
                              n_bootstrap: int = 100,
                              sample_fraction: float = 0.8) -> Dict[str, Any]:
    """
    Analyze stability of backtest results using bootstrap sampling.
    
    Args:
        simulator: BacktestSimulator instance
        data: Market data for backtesting
        n_bootstrap: Number of bootstrap samples
        sample_fraction: Fraction of data to use in each bootstrap sample
    
    Returns:
        Dictionary with stability analysis results
    """
    np.random.seed(42)  # For reproducibility
    
    bootstrap_results = []
    
    for i in range(n_bootstrap):
        try:
            # Bootstrap sample
            sample_size = int(len(data) * sample_fraction)
            sample_indices = np.random.choice(len(data), size=sample_size, replace=False)
            sample_indices = np.sort(sample_indices)  # Maintain temporal order
            sample_data = data.iloc[sample_indices].reset_index(drop=True)
            
            # Run simulation on bootstrap sample
            results = simulator.simulate(sample_data)
            performance = simulator.get_performance_metrics()
            
            bootstrap_results.append({
                'sample_id': i,
                'n_periods': len(results),
                'sharpe_ratio': performance['sharpe_ratio'],
                'total_return': performance['total_strategy_return'],
                'max_drawdown': performance['max_drawdown'],
                'volatility': performance['strategy_volatility']
            })
            
        except Exception as e:
            # Skip failed bootstrap samples
            continue
    
    if not bootstrap_results:
        return {'error': 'All bootstrap samples failed'}
    
    bootstrap_df = pl.DataFrame(bootstrap_results)
    
    # Calculate stability metrics
    stability_metrics = {}
    for metric in ['sharpe_ratio', 'total_return', 'max_drawdown', 'volatility']:
        if metric in bootstrap_df.columns:
            values = bootstrap_df[metric].dropna()
            stability_metrics[f'{metric}_mean'] = float(values.mean())
            stability_metrics[f'{metric}_std'] = float(values.std())
            stability_metrics[f'{metric}_min'] = float(values.min())
            stability_metrics[f'{metric}_max'] = float(values.max())
            stability_metrics[f'{metric}_5pct'] = float(values.quantile(0.05))
            stability_metrics[f'{metric}_95pct'] = float(values.quantile(0.95))
    
    return {
        'n_successful_samples': len(bootstrap_results),
        'n_total_samples': n_bootstrap,
        'success_rate': len(bootstrap_results) / n_bootstrap,
        'stability_metrics': stability_metrics,
        'bootstrap_results': bootstrap_df
    }


def validate_backtest_assumptions(data: pl.DataFrame,
                                prediction_model: PredictionModel,
                                leverage_optimizer: LeverageOptimizer) -> Dict[str, Any]:
    """
    Validate key assumptions for backtesting.
    
    Args:
        data: Market data for validation
        prediction_model: Fitted prediction model
        leverage_optimizer: Fitted leverage optimizer
    
    Returns:
        Dictionary with validation results and warnings
    """
    validation_results = {
        'warnings': [],
        'errors': [],
        'data_quality': {},
        'model_assumptions': {}
    }
    
    # Data quality checks
    try:
        # Check for sufficient data
        if len(data) < 252:  # Less than 1 year of daily data
            validation_results['warnings'].append(f"Limited data: {len(data)} periods (recommend >252)")
        
        # Check for data gaps
        if 'timestamp' in data.columns:
            data_sorted = data.sort_values('timestamp')
            time_diffs = pl.col().str.strptime(pl.Datetime)(data_sorted['timestamp']).diff()
            median_diff = time_diffs.median()
            large_gaps = time_diffs > median_diff * 3
            
            if large_gaps.sum() > 0:
                validation_results['warnings'].append(f"Found {large_gaps.sum()} large time gaps in data")
        
        # Check return distribution
        if 'forward_returns' in data.columns:
            returns = data['forward_returns'].dropna()
            
            # Check for extreme outliers
            q99 = returns.quantile(0.99)
            q1 = returns.quantile(0.01)
            extreme_returns = (returns > q99 * 3) | (returns < q1 * 3)
            
            if extreme_returns.sum() > 0:
                validation_results['warnings'].append(f"Found {extreme_returns.sum()} extreme return outliers")
            
            validation_results['data_quality']['return_skewness'] = float(returns.skew())
            validation_results['data_quality']['return_kurtosis'] = float(returns.kurtosis())
            validation_results['data_quality']['return_volatility'] = float(returns.std())
        
        # Model assumption checks
        if hasattr(prediction_model, 'training_metadata_'):
            training_meta = prediction_model.training_metadata_
            
            # Check if model was trained on similar data
            if 'n_features' in training_meta:
                feature_cols = [col for col in data.columns 
                              if col not in {'timestamp', 'forward_returns', 'risk_free_rate'}]
                
                if len(feature_cols) != training_meta['n_features']:
                    validation_results['warnings'].append(
                        f"Feature count mismatch: data has {len(feature_cols)}, "
                        f"model trained on {training_meta['n_features']}"
                    )
        
        # Optimizer assumption checks
        if hasattr(leverage_optimizer, 'fitted_parameters_'):
            fitted_params = leverage_optimizer.fitted_parameters_
            
            if 'historical_volatility' in fitted_params and 'forward_returns' in data.columns:
                current_vol = data['forward_returns'].std() * np.sqrt(252)
                fitted_vol = fitted_params['historical_volatility']
                
                vol_ratio = current_vol / fitted_vol if fitted_vol > 0 else float('inf')
                
                if vol_ratio > 2 or vol_ratio < 0.5:
                    validation_results['warnings'].append(
                        f"Volatility regime change: current={current_vol:.3f}, "
                        f"fitted={fitted_vol:.3f} (ratio={vol_ratio:.2f})"
                    )
        
    except Exception as e:
        validation_results['errors'].append(f"Validation error: {e}")
    
    return validation_results


class PerformanceTracker:
    """
    Advanced performance tracking utility for backtesting analysis.
    
    Provides real-time performance monitoring, risk metrics calculation,
    and comprehensive performance attribution analysis.
    """
    
    def __init__(self, 
                 benchmark_returns: Optional[pl.Series] = None,
                 risk_free_rate: float = 0.02):
        """
        Initialize PerformanceTracker.
        
        Args:
            benchmark_returns: Optional benchmark return series for comparison
            risk_free_rate: Risk-free rate for Sharpe ratio calculations
        """
        self.benchmark_returns = benchmark_returns
        self.risk_free_rate = risk_free_rate
        self.performance_history = []
        self.risk_metrics_history = []
    
    def track_period_performance(self, 
                               strategy_return: float,
                               position: float,
                               market_return: float,
                               timestamp: datetime,
                               prediction: Optional[float] = None) -> Dict[str, float]:
        """
        Track performance for a single period.
        
        Args:
            strategy_return: Strategy return for the period
            position: Leverage position taken
            market_return: Market return for the period
            timestamp: Period timestamp
            prediction: Optional prediction that led to the position
        
        Returns:
            Dictionary with period performance metrics
        """
        period_metrics = {
            'timestamp': timestamp,
            'strategy_return': strategy_return,
            'position': position,
            'market_return': market_return,
            'excess_return': strategy_return - market_return,
            'prediction': prediction
        }
        
        # Add benchmark comparison if available
        if self.benchmark_returns is not None:
            benchmark_return = self._get_benchmark_return(timestamp)
            if benchmark_return is not None:
                period_metrics['benchmark_return'] = benchmark_return
                period_metrics['alpha'] = strategy_return - benchmark_return
        
        self.performance_history.append(period_metrics)
        
        return period_metrics
    
    def calculate_rolling_metrics(self, window: int = 20) -> Dict[str, pl.Series]:
        """
        Calculate rolling performance metrics.
        
        Args:
            window: Rolling window size
        
        Returns:
            Dictionary with rolling metric series
        """
        if len(self.performance_history) < window:
            return {}
        
        df = pl.DataFrame(self.performance_history)
        
        rolling_metrics = {}
        
        # Rolling Sharpe ratio
        excess_returns = df['strategy_return'] - self.risk_free_rate / 252
        rolling_sharpe = (excess_returns.rolling(window).mean() / 
                         excess_returns.rolling(window).std() * np.sqrt(252))
        rolling_metrics['rolling_sharpe'] = rolling_sharpe
        
        # Rolling volatility
        rolling_vol = df['strategy_return'].rolling(window).std() * np.sqrt(252)
        rolling_metrics['rolling_volatility'] = rolling_vol
        
        # Rolling information ratio (vs market)
        excess_vs_market = df['excess_return']
        rolling_ir = (excess_vs_market.rolling(window).mean() / 
                     excess_vs_market.rolling(window).std() * np.sqrt(252))
        rolling_metrics['rolling_information_ratio'] = rolling_ir
        
        # Rolling maximum drawdown
        cumulative_returns = (1 + df['strategy_return']).cumprod()
        rolling_max = cumulative_returns.rolling(window, min_periods=1).max()
        rolling_dd = (cumulative_returns - rolling_max) / rolling_max
        rolling_metrics['rolling_max_drawdown'] = rolling_dd.rolling(window).min()
        
        return rolling_metrics
    
    def _get_benchmark_return(self, timestamp: datetime) -> Optional[float]:
        """Get benchmark return for a specific timestamp."""
        if self.benchmark_returns is None:
            return None
        
        # Find closest timestamp in benchmark
        try:
            if timestamp in self.benchmark_returns.index:
                return float(self.benchmark_returns.loc[timestamp])
            else:
                # Use nearest timestamp
                nearest_idx = self.benchmark_returns.index.get_loc(timestamp, method='nearest')
                return float(self.benchmark_returns.iloc[nearest_idx])
        except (KeyError, IndexError):
            return None
    
    def generate_attribution_analysis(self) -> Dict[str, Any]:
        """
        Generate performance attribution analysis.
        
        Returns:
            Dictionary with attribution analysis results
        """
        if not self.performance_history:
            return {}
        
        df = pl.DataFrame(self.performance_history)
        
        # Basic attribution
        total_strategy_return = (1 + df['strategy_return']).prod() - 1
        total_market_return = (1 + df['market_return']).prod() - 1
        total_alpha = total_strategy_return - total_market_return
        
        # Position-based attribution
        position_contribution = df['position'] * df['market_return']
        timing_contribution = df['strategy_return'] - position_contribution
        
        # Prediction accuracy analysis
        attribution = {
            'total_strategy_return': float(total_strategy_return),
            'total_market_return': float(total_market_return),
            'total_alpha': float(total_alpha),
            'position_contribution': float(position_contribution.sum()),
            'timing_contribution': float(timing_contribution.sum()),
            'avg_position': float(df['position'].mean()),
            'position_volatility': float(df['position'].std())
        }
        
        # Prediction analysis if available
        if 'prediction' in df.columns and df['prediction'].notna().any():
            predictions = df['prediction'].dropna()
            actual_returns = df.loc[predictions.index, 'market_return']
            
            attribution.update({
                'prediction_correlation': float(np.corrcoef(predictions, actual_returns)[0, 1]),
                'prediction_mse': float(np.mean((predictions - actual_returns) ** 2)),
                'directional_accuracy': float(np.mean(np.sign(predictions) == np.sign(actual_returns)))
            })
        
        return attribution
    
    def get_performance_summary(self) -> Dict[str, float]:
        """
        Get comprehensive performance summary.
        
        Returns:
            Dictionary with performance summary metrics
        """
        if not self.performance_history:
            return {}
        
        df = pl.DataFrame(self.performance_history)
        
        strategy_returns = df['strategy_return']
        
        # Basic metrics
        total_return = (1 + strategy_returns).prod() - 1
        annualized_return = (1 + total_return) ** (252 / len(df)) - 1
        volatility = strategy_returns.std() * np.sqrt(252)
        
        # Risk-adjusted metrics
        excess_returns = strategy_returns - self.risk_free_rate / 252
        sharpe_ratio = excess_returns.mean() / strategy_returns.std() * np.sqrt(252) if strategy_returns.std() > 0 else 0
        
        # Drawdown analysis
        cumulative_returns = (1 + strategy_returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        drawdowns = (cumulative_returns - running_max) / running_max
        max_drawdown = drawdowns.min()
        
        # Win rate and other metrics
        win_rate = (strategy_returns > 0).mean()
        
        return {
            'total_return': float(total_return),
            'annualized_return': float(annualized_return),
            'volatility': float(volatility),
            'sharpe_ratio': float(sharpe_ratio),
            'max_drawdown': float(max_drawdown),
            'win_rate': float(win_rate),
            'n_periods': len(df),
            'avg_daily_return': float(strategy_returns.mean()),
            'return_skewness': float(strategy_returns.skew()),
            'return_kurtosis': float(strategy_returns.kurtosis())
        }


class RiskMonitor:
    """
    Real-time risk monitoring for backtesting strategies.
    
    Monitors risk metrics and provides alerts when risk limits are exceeded.
    """
    
    def __init__(self,
                 max_drawdown_limit: float = -0.20,
                 volatility_limit: float = 0.30,
                 var_confidence: float = 0.05,
                 lookback_window: int = 20):
        """
        Initialize RiskMonitor.
        
        Args:
            max_drawdown_limit: Maximum allowed drawdown (negative value)
            volatility_limit: Maximum allowed annualized volatility
            var_confidence: Confidence level for VaR calculation
            lookback_window: Window for rolling risk calculations
        """
        self.max_drawdown_limit = max_drawdown_limit
        self.volatility_limit = volatility_limit
        self.var_confidence = var_confidence
        self.lookback_window = lookback_window
        
        self.returns_history = []
        self.risk_alerts = []
    
    def update_returns(self, strategy_return: float, timestamp: datetime) -> Dict[str, Any]:
        """
        Update returns history and check risk limits.
        
        Args:
            strategy_return: Latest strategy return
            timestamp: Return timestamp
        
        Returns:
            Dictionary with current risk metrics and any alerts
        """
        self.returns_history.append({
            'timestamp': timestamp,
            'return': strategy_return
        })
        
        # Keep only recent history
        if len(self.returns_history) > self.lookback_window * 5:
            self.returns_history = self.returns_history[-self.lookback_window * 5:]
        
        # Calculate current risk metrics
        risk_metrics = self._calculate_current_risk_metrics()
        
        # Check for risk limit breaches
        alerts = self._check_risk_limits(risk_metrics, timestamp)
        
        return {
            'risk_metrics': risk_metrics,
            'alerts': alerts,
            'timestamp': timestamp
        }
    
    def _calculate_current_risk_metrics(self) -> Dict[str, float]:
        """Calculate current risk metrics from returns history."""
        if len(self.returns_history) < 5:
            return {}
        
        returns = pl.Series([r['return'] for r in self.returns_history])
        
        # Current drawdown
        cumulative_returns = (1 + returns).cumprod()
        running_max = cumulative_returns.expanding().max()
        current_drawdown = ((cumulative_returns.iloc[-1] - running_max.iloc[-1]) / 
                           running_max.iloc[-1])
        
        # Rolling volatility
        if len(returns) >= self.lookback_window:
            rolling_vol = returns.tail(self.lookback_window).std() * np.sqrt(252)
        else:
            rolling_vol = returns.std() * np.sqrt(252)
        
        # Value at Risk
        if len(returns) >= 10:
            var = returns.quantile(self.var_confidence)
        else:
            var = np.nan
        
        return {
            'current_drawdown': float(current_drawdown),
            'rolling_volatility': float(rolling_vol),
            'value_at_risk': float(var),
            'current_return': float(returns.iloc[-1]),
            'cumulative_return': float(cumulative_returns.iloc[-1] - 1)
        }
    
    def _check_risk_limits(self, risk_metrics: Dict[str, float], timestamp: datetime) -> List[Dict[str, Any]]:
        """Check if any risk limits are breached."""
        alerts = []
        
        # Drawdown limit check
        if 'current_drawdown' in risk_metrics:
            if risk_metrics['current_drawdown'] < self.max_drawdown_limit:
                alert = {
                    'type': 'drawdown_breach',
                    'message': f"Drawdown {risk_metrics['current_drawdown']:.2%} exceeds limit {self.max_drawdown_limit:.2%}",
                    'severity': 'high',
                    'timestamp': timestamp,
                    'value': risk_metrics['current_drawdown'],
                    'limit': self.max_drawdown_limit
                }
                alerts.append(alert)
                self.risk_alerts.append(alert)
        
        # Volatility limit check
        if 'rolling_volatility' in risk_metrics:
            if risk_metrics['rolling_volatility'] > self.volatility_limit:
                alert = {
                    'type': 'volatility_breach',
                    'message': f"Volatility {risk_metrics['rolling_volatility']:.2%} exceeds limit {self.volatility_limit:.2%}",
                    'severity': 'medium',
                    'timestamp': timestamp,
                    'value': risk_metrics['rolling_volatility'],
                    'limit': self.volatility_limit
                }
                alerts.append(alert)
                self.risk_alerts.append(alert)
        
        return alerts
    
    def get_risk_summary(self) -> Dict[str, Any]:
        """Get comprehensive risk summary."""
        current_metrics = self._calculate_current_risk_metrics()
        
        return {
            'current_risk_metrics': current_metrics,
            'risk_limits': {
                'max_drawdown_limit': self.max_drawdown_limit,
                'volatility_limit': self.volatility_limit,
                'var_confidence': self.var_confidence
            },
            'total_alerts': len(self.risk_alerts),
            'recent_alerts': [alert for alert in self.risk_alerts 
                            if len(self.returns_history) - self.risk_alerts.index(alert) <= self.lookback_window],
            'n_periods_tracked': len(self.returns_history)
        }


def create_comprehensive_backtest_analysis(simulator: BacktestSimulator,
                                         data: pl.DataFrame,
                                         benchmark_data: Optional[pl.DataFrame] = None,
                                         save_directory: Optional[str] = None) -> Dict[str, Any]:
    """
    Create comprehensive backtesting analysis with all tracking components.
    
    Args:
        simulator: BacktestSimulator instance
        data: Market data for backtesting
        benchmark_data: Optional benchmark data for comparison
        save_directory: Optional directory to save analysis files
    
    Returns:
        Dictionary with comprehensive analysis results
    """
    # Run main simulation
    simulation_results = simulator.simulate(data)
    performance_metrics = simulator.get_performance_metrics()
    
    # Initialize tracking components
    benchmark_returns = None
    if benchmark_data is not None and 'returns' in benchmark_data.columns:
        benchmark_returns = benchmark_data.set_index('timestamp')['returns']
    
    performance_tracker = PerformanceTracker(
        benchmark_returns=benchmark_returns,
        risk_free_rate=simulator.leverage_optimizer.risk_free_rate
    )
    
    risk_monitor = RiskMonitor()
    
    # Track each period
    for _, row in simulation_results.iterrows():
        performance_tracker.track_period_performance(
            strategy_return=row['strategy_return'],
            position=row['position'],
            market_return=row['market_return'],
            timestamp=row['timestamp'],
            prediction=row.get('prediction')
        )
        
        risk_monitor.update_returns(
            strategy_return=row['strategy_return'],
            timestamp=row['timestamp']
        )
    
    # Generate comprehensive analysis
    analysis = {
        'simulation_results': simulation_results,
        'performance_metrics': performance_metrics,
        'attribution_analysis': performance_tracker.generate_attribution_analysis(),
        'performance_summary': performance_tracker.get_performance_summary(),
        'rolling_metrics': performance_tracker.calculate_rolling_metrics(),
        'risk_analysis': risk_monitor.get_risk_summary(),
        'prediction_analysis': simulator.analyze_predictions_vs_returns(),
        'simulation_metadata': simulator.get_simulation_metadata()
    }
    
    # Save analysis if directory provided
    if save_directory:
        import os
        import json
        
        os.makedirs(save_directory, exist_ok=True)
        
        # Save main results
        simulation_results.to_csv(os.path.join(save_directory, 'simulation_results.csv'), index=False)
        
        # Save analysis (excluding large DataFrames)
        analysis_summary = {k: v for k, v in analysis.items() 
                          if not isinstance(v, pl.DataFrame)}
        
        with open(os.path.join(save_directory, 'analysis_summary.json'), 'w') as f:
            json.dump(analysis_summary, f, indent=2, default=str)
        
        # Save rolling metrics if available
        if analysis['rolling_metrics']:
            rolling_df = pl.DataFrame(analysis['rolling_metrics'])
            rolling_df.to_csv(os.path.join(save_directory, 'rolling_metrics.csv'), index=False)
    
    return analysis