"""
SharpeScorer component for the Hull Tactical System.

This module implements the official competition scoring logic with:
- Exact competition Sharpe ratio calculation
- Volatility and return penalty calculations
- Input validation with meaningful error messages
- Batch scoring capabilities for multiple strategies
- Performance benchmarking utilities

The scorer follows the competition rules:
- Positions must be between 0.0 and 2.0
- Volatility penalty when strategy volatility > 1.2x market volatility
- Return penalty based on underperformance relative to market
"""

import numpy as np
import polars as pl
from typing import Union, List, Dict, Any, Optional, Tuple, Callable
import warnings
from dataclasses import dataclass

# Use absolute imports (PYTHONPATH=/workspace/src)
from utils.validation import ScoringError, ValidationError
from utils.data_models import validate_leverage_range


@dataclass
class ScoringResult:
    """Result of Sharpe scoring calculation."""
    
    sharpe_ratio: float
    volatility_penalty: float
    return_penalty: float
    final_score: float
    strategy_volatility: float
    market_volatility: float
    strategy_return: float
    market_return: float
    risk_free_rate: float
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary for easy serialization."""
        return {
            'sharpe_ratio': self.sharpe_ratio,
            'volatility_penalty': self.volatility_penalty,
            'return_penalty': self.return_penalty,
            'final_score': self.final_score,
            'strategy_volatility': self.strategy_volatility,
            'market_volatility': self.market_volatility,
            'strategy_return': self.strategy_return,
            'market_return': self.market_return,
            'risk_free_rate': self.risk_free_rate
        }


class SharpeScorer:
    """
    Official competition scoring implementation.
    
    Calculates volatility-adjusted Sharpe ratio with penalties according to
    the Kaggle Hull Tactical competition rules.
    """
    
    def __init__(self, 
                 volatility_threshold: float = 1.2,
                 volatility_penalty_factor: float = 0.1,
                 return_penalty_factor: float = 0.05,
                 annualization_factor: float = 252.0):
        """
        Initialize SharpeScorer with competition parameters.
        
        Args:
            volatility_threshold: Threshold for volatility penalty (default 1.2x market vol)
            volatility_penalty_factor: Penalty factor for excess volatility
            return_penalty_factor: Penalty factor for underperformance
            annualization_factor: Factor for annualizing returns/volatility (252 trading days)
        """
        self.volatility_threshold = volatility_threshold
        self.volatility_penalty_factor = volatility_penalty_factor
        self.return_penalty_factor = return_penalty_factor
        self.annualization_factor = annualization_factor
    
    def score(self, 
              strategy_returns: Union[pl.Series, np.ndarray, List[float]],
              market_returns: Union[pl.Series, np.ndarray, List[float]],
              risk_free_rate: Union[pl.Series, np.ndarray, List[float], float],
              positions: Optional[Union[pl.Series, np.ndarray, List[float]]] = None) -> ScoringResult:
        """
        Calculate volatility-adjusted Sharpe ratio with penalties.
        
        Args:
            strategy_returns: Strategy return series
            market_returns: Market return series
            risk_free_rate: Risk-free rate series or constant value
            positions: Optional position series for validation
        
        Returns:
            ScoringResult with detailed scoring breakdown
        
        Raises:
            ScoringError: If inputs are invalid or calculation fails
        """
        try:
            # Convert inputs to numpy arrays for consistent handling
            strategy_returns = self._to_numpy(strategy_returns, "strategy_returns")
            market_returns = self._to_numpy(market_returns, "market_returns")
            
            # Handle risk-free rate (can be constant or series)
            if isinstance(risk_free_rate, (int, float)):
                risk_free_rate = np.full(len(strategy_returns), risk_free_rate)
            else:
                risk_free_rate = self._to_numpy(risk_free_rate, "risk_free_rate")
            
            # Validate inputs
            self.validate_inputs(strategy_returns, market_returns, risk_free_rate, positions)
            
            # Calculate base metrics
            strategy_excess = strategy_returns - risk_free_rate
            market_excess = market_returns - risk_free_rate
            
            # Calculate annualized returns and volatilities
            strategy_return = float(np.mean(strategy_returns) * self.annualization_factor)
            market_return = float(np.mean(market_returns) * self.annualization_factor)
            avg_risk_free_rate = float(np.mean(risk_free_rate) * self.annualization_factor)
            
            strategy_volatility = float(np.std(strategy_returns) * np.sqrt(self.annualization_factor))
            market_volatility = float(np.std(market_returns) * np.sqrt(self.annualization_factor))
            
            # Calculate base Sharpe ratio
            if strategy_volatility == 0:
                raise ScoringError("Strategy returns have zero standard deviation - cannot calculate Sharpe ratio")
            
            sharpe_ratio = float(np.mean(strategy_excess) / np.std(strategy_returns) * np.sqrt(self.annualization_factor))
            
            # Calculate penalties
            volatility_penalty = self.calculate_volatility_penalty(strategy_volatility, market_volatility)
            return_penalty = self.calculate_return_penalty(strategy_return, market_return)
            
            # Calculate final score
            final_score = sharpe_ratio - volatility_penalty - return_penalty
            
            return ScoringResult(
                sharpe_ratio=sharpe_ratio,
                volatility_penalty=volatility_penalty,
                return_penalty=return_penalty,
                final_score=final_score,
                strategy_volatility=strategy_volatility,
                market_volatility=market_volatility,
                strategy_return=strategy_return,
                market_return=market_return,
                risk_free_rate=avg_risk_free_rate
            )
            
        except Exception as e:
            if isinstance(e, ScoringError):
                raise
            else:
                raise ScoringError(f"Scoring calculation failed: {e}")
    
    def calculate_volatility_penalty(self, strategy_vol: float, market_vol: float) -> float:
        """
        Calculate volatility penalty when strategy volatility exceeds threshold.
        
        Args:
            strategy_vol: Strategy volatility (annualized)
            market_vol: Market volatility (annualized)
        
        Returns:
            Volatility penalty value
        """
        if market_vol <= 0:
            warnings.warn("Market volatility is zero or negative, no volatility penalty applied")
            return 0.0
        
        volatility_ratio = strategy_vol / market_vol
        
        if volatility_ratio > self.volatility_threshold:
            excess_volatility = volatility_ratio - self.volatility_threshold
            penalty = excess_volatility * self.volatility_penalty_factor
            return float(penalty)
        
        return 0.0
    
    def calculate_return_penalty(self, strategy_return: float, market_return: float) -> float:
        """
        Calculate return penalty based on underperformance relative to market.
        
        Args:
            strategy_return: Strategy return (annualized)
            market_return: Market return (annualized)
        
        Returns:
            Return penalty value
        """
        if strategy_return < market_return:
            underperformance = market_return - strategy_return
            penalty = underperformance * self.return_penalty_factor
            return float(penalty)
        
        return 0.0
    
    def validate_inputs(self, 
                       strategy_returns: np.ndarray,
                       market_returns: np.ndarray,
                       risk_free_rate: np.ndarray,
                       positions: Optional[np.ndarray] = None) -> None:
        """
        Validate inputs for Sharpe ratio calculation with meaningful error messages.
        
        Args:
            strategy_returns: Strategy return array
            market_returns: Market return array
            risk_free_rate: Risk-free rate array
            positions: Optional position array for validation
        
        Raises:
            ScoringError: If inputs are invalid
        """
        try:
            # Check for None values
            if strategy_returns is None or market_returns is None or risk_free_rate is None:
                raise ScoringError("Input arrays cannot be None")
            
            # Check consistent lengths
            if len(strategy_returns) != len(market_returns) or len(strategy_returns) != len(risk_free_rate):
                raise ScoringError("All input arrays must have the same length")
            
            # Additional validation for positions if provided
            if positions is not None:
                validate_leverage_range(positions)
                
                if len(strategy_returns) != len(positions):
                    raise ScoringError("Strategy returns and positions must have the same length")
            
            # Check for minimum data requirements
            if len(strategy_returns) < 2:
                raise ScoringError("At least 2 data points required for scoring")
            
            # Check for NaN or infinite values
            for name, arr in [("strategy_returns", strategy_returns), ("market_returns", market_returns), ("risk_free_rate", risk_free_rate)]:
                if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
                    raise ScoringError(f"{name} contains NaN or infinite values")
            
            # Check for reasonable return ranges
            if np.any(np.abs(strategy_returns) > 1.0):
                warnings.warn("Strategy returns contain values > 100%, please verify data is in decimal format")
            
            if np.any(np.abs(market_returns) > 1.0):
                warnings.warn("Market returns contain values > 100%, please verify data is in decimal format")
                
        except ValidationError as e:
            raise ScoringError(f"Input validation failed: {e}")
    
    def _to_numpy(self, data: Union[pl.Series, np.ndarray, List[float]], name: str) -> np.ndarray:
        """
        Convert input data to numpy array with validation.
        
        Args:
            data: Input data
            name: Name for error messages
        
        Returns:
            numpy array
        """
        if isinstance(data, pl.Series):
            return data.to_numpy()
        elif isinstance(data, np.ndarray):
            return data
        elif isinstance(data, list):
            return np.array(data)
        else:
            raise ScoringError(f"{name} must be Polars Series, numpy array, or list")


class BatchSharpeScorer:
    """
    Batch scoring capabilities for multiple strategies.
    
    Supports optimization loops and parameter tuning with performance benchmarking.
    Provides utilities for large-scale strategy evaluation and comparison.
    """
    
    def __init__(self, scorer: Optional[SharpeScorer] = None):
        """
        Initialize batch scorer.
        
        Args:
            scorer: SharpeScorer instance (creates default if None)
        """
        self.scorer = scorer or SharpeScorer()
        self.benchmark_results: List[Dict[str, Any]] = []
        self.scoring_cache: Dict[str, ScoringResult] = {}
    
    def score_multiple_strategies(self,
                                 strategies: Dict[str, Dict[str, Union[pl.Series, np.ndarray]]],
                                 market_returns: Union[pl.Series, np.ndarray],
                                 risk_free_rate: Union[pl.Series, np.ndarray, float]) -> pl.DataFrame:
        """
        Score multiple strategies and return comparison DataFrame.
        
        Args:
            strategies: Dictionary mapping strategy names to their data
                       Each strategy should have 'returns' and optionally 'positions'
            market_returns: Market return series
            risk_free_rate: Risk-free rate series or constant
        
        Returns:
            DataFrame with scoring results for all strategies
        """
        results = []
        
        for strategy_name, strategy_data in strategies.items():
            try:
                strategy_returns = strategy_data['returns']
                positions = strategy_data.get('positions', None)
                
                result = self.scorer.score(
                    strategy_returns=strategy_returns,
                    market_returns=market_returns,
                    risk_free_rate=risk_free_rate,
                    positions=positions
                )
                
                result_dict = result.to_dict()
                result_dict['strategy_name'] = strategy_name
                result_dict['status'] = 'success'
                results.append(result_dict)
                
            except Exception as e:
                # Record failed strategies
                results.append({
                    'strategy_name': strategy_name,
                    'status': 'failed',
                    'error': str(e),
                    'final_score': np.nan,
                    'sharpe_ratio': np.nan,
                    'volatility_penalty': np.nan,
                    'return_penalty': np.nan
                })
        
        df = pl.DataFrame(results)
        
        # Sort by final score (descending)
        if 'final_score' in df.columns:
            df = df.sort('final_score', descending=True)
        
        return df
    
    def optimize_parameters(self,
                           strategy_returns: Union[pl.Series, np.ndarray],
                           market_returns: Union[pl.Series, np.ndarray],
                           risk_free_rate: Union[pl.Series, np.ndarray, float],
                           parameter_grid: Dict[str, List[float]]) -> Tuple[Dict[str, float], pl.DataFrame]:
        """
        Optimize scorer parameters using grid search.
        
        Args:
            strategy_returns: Strategy return series
            market_returns: Market return series
            risk_free_rate: Risk-free rate series or constant
            parameter_grid: Dictionary of parameter names to lists of values to try
        
        Returns:
            Tuple of (best_parameters, results_dataframe)
        """
        from itertools import product
        
        # Generate all parameter combinations
        param_names = list(parameter_grid.keys())
        param_values = list(parameter_grid.values())
        
        results = []
        best_score = -np.inf
        best_params = {}
        
        for param_combo in product(*param_values):
            params = dict(zip(param_names, param_combo))
            
            try:
                # Create scorer with these parameters
                scorer = SharpeScorer(**params)
                
                # Score the strategy
                result = scorer.score(
                    strategy_returns=strategy_returns,
                    market_returns=market_returns,
                    risk_free_rate=risk_free_rate
                )
                
                # Record results
                result_dict = result.to_dict()
                result_dict.update(params)
                result_dict['status'] = 'success'
                results.append(result_dict)
                
                # Track best parameters
                if result.final_score > best_score:
                    best_score = result.final_score
                    best_params = params.copy()
                    
            except Exception as e:
                # Record failed parameter combinations
                result_dict = params.copy()
                result_dict.update({
                    'status': 'failed',
                    'error': str(e),
                    'final_score': np.nan
                })
                results.append(result_dict)
        
        results_df = pl.DataFrame(results)
        results_df = results_df.sort('final_score', descending=True)
        
        return best_params, results_df
    
    def benchmark_performance(self,
                             strategy_returns: Union[pl.Series, np.ndarray],
                             market_returns: Union[pl.Series, np.ndarray],
                             risk_free_rate: Union[pl.Series, np.ndarray, float],
                             n_iterations: int = 100) -> Dict[str, float]:
        """
        Benchmark scoring performance for optimization loops.
        
        Args:
            strategy_returns: Strategy return series
            market_returns: Market return series
            risk_free_rate: Risk-free rate series or constant
            n_iterations: Number of scoring iterations to benchmark
        
        Returns:
            Dictionary with performance metrics
        """
        import time
        
        times = []
        
        for _ in range(n_iterations):
            start_time = time.time()
            
            try:
                self.scorer.score(
                    strategy_returns=strategy_returns,
                    market_returns=market_returns,
                    risk_free_rate=risk_free_rate
                )
                end_time = time.time()
                times.append(end_time - start_time)
                
            except Exception:
                # Skip failed iterations
                continue
        
        if not times:
            return {
                'mean_time': np.nan,
                'std_time': np.nan,
                'min_time': np.nan,
                'max_time': np.nan,
                'success_rate': 0.0
            }
        
        return {
            'mean_time': float(np.mean(times)),
            'std_time': float(np.std(times)),
            'min_time': float(np.min(times)),
            'max_time': float(np.max(times)),
            'success_rate': float(len(times) / n_iterations),
            'iterations_per_second': float(1.0 / np.mean(times)) if np.mean(times) > 0 else np.inf
        }
    
    def score_with_cache(self,
                        strategy_returns: Union[pl.Series, np.ndarray],
                        market_returns: Union[pl.Series, np.ndarray],
                        risk_free_rate: Union[pl.Series, np.ndarray, float],
                        cache_key: Optional[str] = None) -> ScoringResult:
        """
        Score strategy with caching for optimization loops.
        
        Args:
            strategy_returns: Strategy return series
            market_returns: Market return series
            risk_free_rate: Risk-free rate series or constant
            cache_key: Optional cache key (auto-generated if None)
        
        Returns:
            ScoringResult (from cache if available)
        """
        if cache_key is None:
            # Generate cache key from data hash
            import hashlib
            data_str = f"{hash(tuple(strategy_returns))}_{hash(tuple(market_returns))}"
            cache_key = hashlib.md5(data_str.encode()).hexdigest()[:16]
        
        if cache_key in self.scoring_cache:
            return self.scoring_cache[cache_key]
        
        result = self.scorer.score(strategy_returns, market_returns, risk_free_rate)
        self.scoring_cache[cache_key] = result
        return result
    
    def clear_cache(self) -> None:
        """Clear the scoring cache."""
        self.scoring_cache.clear()
    
    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        return {
            'cache_size': len(self.scoring_cache),
            'cache_memory_mb': sum(len(str(result)) for result in self.scoring_cache.values()) / (1024 * 1024)
        }
    
    def score_parameter_sweep(self,
                             base_strategy_returns: Union[pl.Series, np.ndarray],
                             market_returns: Union[pl.Series, np.ndarray],
                             risk_free_rate: Union[pl.Series, np.ndarray, float],
                             parameter_transforms: Dict[str, Callable],
                             parameter_ranges: Dict[str, np.ndarray]) -> pl.DataFrame:
        """
        Score strategies across parameter sweeps for optimization.
        
        Args:
            base_strategy_returns: Base strategy return series
            market_returns: Market return series
            risk_free_rate: Risk-free rate series or constant
            parameter_transforms: Functions to transform base returns given parameters
            parameter_ranges: Parameter values to sweep over
        
        Returns:
            DataFrame with scoring results across parameter space
        """
        from itertools import product
        
        results = []
        param_names = list(parameter_ranges.keys())
        param_values = list(parameter_ranges.values())
        
        for param_combo in product(*param_values):
            params = dict(zip(param_names, param_combo))
            
            try:
                # Transform strategy returns using parameters
                transformed_returns = base_strategy_returns.copy()
                for param_name, param_value in params.items():
                    if param_name in parameter_transforms:
                        transformed_returns = parameter_transforms[param_name](transformed_returns, param_value)
                
                # Score transformed strategy
                result = self.scorer.score(
                    strategy_returns=transformed_returns,
                    market_returns=market_returns,
                    risk_free_rate=risk_free_rate
                )
                
                result_dict = result.to_dict()
                result_dict.update(params)
                result_dict['status'] = 'success'
                results.append(result_dict)
                
            except Exception as e:
                result_dict = params.copy()
                result_dict.update({
                    'status': 'failed',
                    'error': str(e),
                    'final_score': np.nan
                })
                results.append(result_dict)
        
        df = pl.DataFrame(results)
        return df.sort('final_score', descending=True)
    
    def rolling_score_analysis(self,
                              strategy_returns: Union[pl.Series, np.ndarray],
                              market_returns: Union[pl.Series, np.ndarray],
                              risk_free_rate: Union[pl.Series, np.ndarray, float],
                              window_sizes: List[int] = [30, 60, 120, 252]) -> pl.DataFrame:
        """
        Analyze scoring stability across different time windows.
        
        Args:
            strategy_returns: Strategy return series
            market_returns: Market return series
            risk_free_rate: Risk-free rate series or constant
            window_sizes: List of window sizes to analyze
        
        Returns:
            DataFrame with rolling score analysis
        """
        strategy_returns = pl.Series(strategy_returns) if not isinstance(strategy_returns, pl.Series) else strategy_returns
        market_returns = pl.Series(market_returns) if not isinstance(market_returns, pl.Series) else market_returns
        
        if isinstance(risk_free_rate, (int, float)):
            risk_free_rate = pl.Series([risk_free_rate] * len(strategy_returns))
        else:
            risk_free_rate = pl.Series(risk_free_rate) if not isinstance(risk_free_rate, pl.Series) else risk_free_rate
        
        results = []
        
        for window_size in window_sizes:
            if window_size > len(strategy_returns):
                continue
                
            rolling_scores = []
            
            for i in range(window_size, len(strategy_returns) + 1):
                window_strategy = strategy_returns.iloc[i-window_size:i]
                window_market = market_returns.iloc[i-window_size:i]
                window_rf = risk_free_rate.iloc[i-window_size:i]
                
                try:
                    result = self.scorer.score(window_strategy, window_market, window_rf)
                    rolling_scores.append(result.final_score)
                except Exception:
                    rolling_scores.append(np.nan)
            
            if rolling_scores:
                results.append({
                    'window_size': window_size,
                    'mean_score': np.nanmean(rolling_scores),
                    'std_score': np.nanstd(rolling_scores),
                    'min_score': np.nanmin(rolling_scores),
                    'max_score': np.nanmax(rolling_scores),
                    'score_stability': 1.0 / (1.0 + np.nanstd(rolling_scores)) if np.nanstd(rolling_scores) > 0 else 1.0,
                    'n_windows': len([s for s in rolling_scores if not np.isnan(s)])
                })
        
        return pl.DataFrame(results)


# Convenience functions for common use cases

def calculate_sharpe_score(strategy_returns: Union[pl.Series, np.ndarray, List[float]],
                          market_returns: Union[pl.Series, np.ndarray, List[float]],
                          risk_free_rate: Union[pl.Series, np.ndarray, List[float], float] = 0.0,
                          positions: Optional[Union[pl.Series, np.ndarray, List[float]]] = None) -> float:
    """
    Convenience function to calculate Sharpe score with default parameters.
    
    Args:
        strategy_returns: Strategy return series
        market_returns: Market return series
        risk_free_rate: Risk-free rate series or constant (default 0.0)
        positions: Optional position series for validation
    
    Returns:
        Final Sharpe score with penalties
    """
    scorer = SharpeScorer()
    result = scorer.score(strategy_returns, market_returns, risk_free_rate, positions)
    return result.final_score


def compare_strategies(strategies: Dict[str, Dict[str, Union[pl.Series, np.ndarray]]],
                      market_returns: Union[pl.Series, np.ndarray],
                      risk_free_rate: Union[pl.Series, np.ndarray, float] = 0.0) -> pl.DataFrame:
    """
    Convenience function to compare multiple strategies.
    
    Args:
        strategies: Dictionary mapping strategy names to their data
        market_returns: Market return series
        risk_free_rate: Risk-free rate series or constant (default 0.0)
    
    Returns:
        DataFrame with comparison results sorted by final score
    """
    batch_scorer = BatchSharpeScorer()
    return batch_scorer.score_multiple_strategies(strategies, market_returns, risk_free_rate)