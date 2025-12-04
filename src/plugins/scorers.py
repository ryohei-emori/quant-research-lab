"""
Scoring method plugins implementing BaseScorer interface.
"""

from typing import Dict, Any
import numpy as np

from framework.interfaces import BaseScorer


class SharpeScorer(BaseScorer):
    """Sharpe ratio scoring plugin."""
    
    def get_name(self) -> str:
        return "sharpe"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'volatility_threshold': 1.2,
            'volatility_penalty_factor': 0.1,
            'return_penalty_factor': 0.05,
            'annualization_factor': 252.0
        }
    
    def score(self, strategy_returns: np.ndarray, 
              market_returns: np.ndarray,
              risk_free_rate: np.ndarray,
              positions: np.ndarray) -> Dict[str, float]:
        """Calculate Sharpe ratio based score."""
        
        # Calculate excess returns
        excess_returns = strategy_returns - risk_free_rate
        
        # Calculate Sharpe ratio
        if np.std(excess_returns) == 0:
            sharpe_ratio = 0.0
        else:
            sharpe_ratio = np.mean(excess_returns) / np.std(excess_returns) * np.sqrt(252)
        
        # Calculate additional metrics
        total_return = np.prod(1 + strategy_returns) - 1
        volatility = np.std(strategy_returns) * np.sqrt(252)
        max_drawdown = self._calculate_max_drawdown(strategy_returns)
        
        return {
            'final_score': sharpe_ratio,
            'sharpe_ratio': sharpe_ratio,
            'total_return': total_return,
            'volatility': volatility,
            'max_drawdown': max_drawdown
        }
    
    def _calculate_max_drawdown(self, returns: np.ndarray) -> float:
        """Calculate maximum drawdown."""
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        return np.min(drawdown)


class CalmarScorer(BaseScorer):
    """Calmar ratio scoring plugin."""
    
    def get_name(self) -> str:
        return "calmar"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'annualization_factor': 252.0,
            'min_drawdown': 0.01  # Minimum drawdown to avoid division by zero
        }
    
    def score(self, strategy_returns: np.ndarray, 
              market_returns: np.ndarray,
              risk_free_rate: np.ndarray,
              positions: np.ndarray) -> Dict[str, float]:
        """Calculate Calmar ratio based score."""
        
        # Calculate annualized return
        total_return = np.prod(1 + strategy_returns) - 1
        n_periods = len(strategy_returns)
        annualized_return = (1 + total_return) ** (252 / n_periods) - 1
        
        # Calculate maximum drawdown
        max_drawdown = abs(self._calculate_max_drawdown(strategy_returns))
        max_drawdown = max(max_drawdown, 0.01)  # Avoid division by zero
        
        # Calmar ratio
        calmar_ratio = annualized_return / max_drawdown
        
        return {
            'final_score': calmar_ratio,
            'calmar_ratio': calmar_ratio,
            'annualized_return': annualized_return,
            'max_drawdown': -max_drawdown,
            'total_return': total_return
        }
    
    def _calculate_max_drawdown(self, returns: np.ndarray) -> float:
        """Calculate maximum drawdown."""
        cumulative = np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(cumulative)
        drawdown = (cumulative - running_max) / running_max
        return np.min(drawdown)


class SortinoScorer(BaseScorer):
    """Sortino ratio scoring plugin."""
    
    def get_name(self) -> str:
        return "sortino"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'target_return': 0.0,
            'annualization_factor': 252.0
        }
    
    def score(self, strategy_returns: np.ndarray, 
              market_returns: np.ndarray,
              risk_free_rate: np.ndarray,
              positions: np.ndarray) -> Dict[str, float]:
        """Calculate Sortino ratio based score."""
        
        target_return = 0.0  # Can be configured
        excess_returns = strategy_returns - risk_free_rate
        
        # Calculate downside deviation
        downside_returns = excess_returns[excess_returns < target_return]
        if len(downside_returns) == 0:
            downside_deviation = 0.01  # Small value to avoid division by zero
        else:
            downside_deviation = np.std(downside_returns) * np.sqrt(252)
        
        # Sortino ratio
        mean_excess_return = np.mean(excess_returns) * 252
        sortino_ratio = mean_excess_return / downside_deviation
        
        return {
            'final_score': sortino_ratio,
            'sortino_ratio': sortino_ratio,
            'annualized_return': mean_excess_return,
            'downside_deviation': downside_deviation,
            'total_return': np.prod(1 + strategy_returns) - 1
        }


class InformationRatioScorer(BaseScorer):
    """Information ratio scoring plugin."""
    
    def get_name(self) -> str:
        return "information_ratio"
    
    def get_default_params(self) -> Dict[str, Any]:
        return {
            'annualization_factor': 252.0
        }
    
    def score(self, strategy_returns: np.ndarray, 
              market_returns: np.ndarray,
              risk_free_rate: np.ndarray,
              positions: np.ndarray) -> Dict[str, float]:
        """Calculate Information ratio based score."""
        
        # Calculate active returns (strategy vs market)
        active_returns = strategy_returns - market_returns
        
        # Information ratio
        if np.std(active_returns) == 0:
            information_ratio = 0.0
        else:
            information_ratio = np.mean(active_returns) / np.std(active_returns) * np.sqrt(252)
        
        # Additional metrics
        tracking_error = np.std(active_returns) * np.sqrt(252)
        alpha = np.mean(active_returns) * 252
        
        return {
            'final_score': information_ratio,
            'information_ratio': information_ratio,
            'alpha': alpha,
            'tracking_error': tracking_error,
            'total_return': np.prod(1 + strategy_returns) - 1
        }


def register_scorers():
    """Register all scorer plugins."""
    try:
        from ..framework.interfaces import registry
    except ImportError:
        # Fallback for direct execution
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from framework.interfaces import registry
    
    scorers = [
        SharpeScorer(),
        CalmarScorer(),
        SortinoScorer(),
        InformationRatioScorer()
    ]
    
    for scorer in scorers:
        registry.register_scorer(scorer)