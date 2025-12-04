"""
Feature transformation plugins implementing BaseFeatureTransform interface.
"""

from typing import List
import polars as pl
import numpy as np

from framework.interfaces import BaseFeatureTransform


class ReturnsTransform(BaseFeatureTransform):
    """Returns calculation transform."""
    
    def get_name(self) -> str:
        return "returns"
    
    def get_required_columns(self) -> List[str]:
        return ["close"]  # Assuming we have a close price column
    
    def transform(self, data: pl.DataFrame, **kwargs) -> pl.DataFrame:
        """Calculate various return features."""
        periods = kwargs.get('periods', [1, 5, 10, 20])
        
        features = data.clone()
        
        for period in periods:
            # Simple returns
            features = features.with_columns([
                (pl.col("close").pct_change(period)).alias(f"return_{period}d")
            ])
            
            # Log returns
            features = features.with_columns([
                (pl.col("close").log() - pl.col("close").log().shift(period)).alias(f"log_return_{period}d")
            ])
        
        return features


class VolatilityTransform(BaseFeatureTransform):
    """Volatility calculation transform."""
    
    def get_name(self) -> str:
        return "volatility"
    
    def get_required_columns(self) -> List[str]:
        return ["close"]
    
    def transform(self, data: pl.DataFrame, **kwargs) -> pl.DataFrame:
        """Calculate volatility features."""
        windows = kwargs.get('windows', [5, 10, 20, 60])
        
        features = data.clone()
        
        # Calculate returns first
        features = features.with_columns([
            pl.col("close").pct_change().alias("daily_return")
        ])
        
        for window in windows:
            # Rolling volatility
            features = features.with_columns([
                pl.col("daily_return").rolling_std(window).alias(f"volatility_{window}d")
            ])
            
            # Realized volatility (sum of squared returns)
            features = features.with_columns([
                (pl.col("daily_return") ** 2).rolling_sum(window).alias(f"realized_vol_{window}d")
            ])
        
        return features


class MomentumTransform(BaseFeatureTransform):
    """Momentum calculation transform."""
    
    def get_name(self) -> str:
        return "momentum"
    
    def get_required_columns(self) -> List[str]:
        return ["close"]
    
    def transform(self, data: pl.DataFrame, **kwargs) -> pl.DataFrame:
        """Calculate momentum features."""
        periods = kwargs.get('periods', [5, 10, 20, 60, 120])
        
        features = data.clone()
        
        for period in periods:
            # Price momentum
            features = features.with_columns([
                (pl.col("close") / pl.col("close").shift(period) - 1).alias(f"momentum_{period}d")
            ])
            
            # Moving average ratios
            features = features.with_columns([
                (pl.col("close") / pl.col("close").rolling_mean(period)).alias(f"ma_ratio_{period}d")
            ])
        
        return features


class TechnicalTransform(BaseFeatureTransform):
    """Technical indicators transform."""
    
    def get_name(self) -> str:
        return "technical"
    
    def get_required_columns(self) -> List[str]:
        return ["close", "high", "low", "volume"]
    
    def transform(self, data: pl.DataFrame, **kwargs) -> pl.DataFrame:
        """Calculate technical indicator features."""
        features = data.clone()
        
        # RSI (Relative Strength Index)
        rsi_period = kwargs.get('rsi_period', 14)
        features = self._calculate_rsi(features, rsi_period)
        
        # Bollinger Bands
        bb_period = kwargs.get('bb_period', 20)
        bb_std = kwargs.get('bb_std', 2)
        features = self._calculate_bollinger_bands(features, bb_period, bb_std)
        
        # MACD
        features = self._calculate_macd(features)
        
        return features
    
    def _calculate_rsi(self, data: pl.DataFrame, period: int) -> pl.DataFrame:
        """Calculate RSI indicator."""
        # Calculate price changes
        data = data.with_columns([
            pl.col("close").diff().alias("price_change")
        ])
        
        # Separate gains and losses
        data = data.with_columns([
            pl.when(pl.col("price_change") > 0).then(pl.col("price_change")).otherwise(0).alias("gain"),
            pl.when(pl.col("price_change") < 0).then(-pl.col("price_change")).otherwise(0).alias("loss")
        ])
        
        # Calculate average gains and losses
        data = data.with_columns([
            pl.col("gain").rolling_mean(period).alias("avg_gain"),
            pl.col("loss").rolling_mean(period).alias("avg_loss")
        ])
        
        # Calculate RSI
        data = data.with_columns([
            (100 - (100 / (1 + pl.col("avg_gain") / pl.col("avg_loss")))).alias(f"rsi_{period}")
        ])
        
        return data
    
    def _calculate_bollinger_bands(self, data: pl.DataFrame, period: int, std_dev: float) -> pl.DataFrame:
        """Calculate Bollinger Bands."""
        data = data.with_columns([
            pl.col("close").rolling_mean(period).alias(f"bb_middle_{period}"),
            pl.col("close").rolling_std(period).alias(f"bb_std_{period}")
        ])
        
        data = data.with_columns([
            (pl.col(f"bb_middle_{period}") + std_dev * pl.col(f"bb_std_{period}")).alias(f"bb_upper_{period}"),
            (pl.col(f"bb_middle_{period}") - std_dev * pl.col(f"bb_std_{period}")).alias(f"bb_lower_{period}")
        ])
        
        # Bollinger Band position
        data = data.with_columns([
            ((pl.col("close") - pl.col(f"bb_lower_{period}")) / 
             (pl.col(f"bb_upper_{period}") - pl.col(f"bb_lower_{period}"))).alias(f"bb_position_{period}")
        ])
        
        return data
    
    def _calculate_macd(self, data: pl.DataFrame) -> pl.DataFrame:
        """Calculate MACD indicator."""
        fast_period = 12
        slow_period = 26
        signal_period = 9
        
        # Calculate EMAs
        data = data.with_columns([
            pl.col("close").ewm_mean(span=fast_period).alias("ema_fast"),
            pl.col("close").ewm_mean(span=slow_period).alias("ema_slow")
        ])
        
        # Calculate MACD line
        data = data.with_columns([
            (pl.col("ema_fast") - pl.col("ema_slow")).alias("macd_line")
        ])
        
        # Calculate signal line
        data = data.with_columns([
            pl.col("macd_line").ewm_mean(span=signal_period).alias("macd_signal")
        ])
        
        # Calculate MACD histogram
        data = data.with_columns([
            (pl.col("macd_line") - pl.col("macd_signal")).alias("macd_histogram")
        ])
        
        return data


def register_transforms():
    """Register all transform plugins."""
    try:
        from ..framework.interfaces import registry
    except ImportError:
        # Fallback for direct execution
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
        from framework.interfaces import registry
    
    transforms = [
        ReturnsTransform(),
        VolatilityTransform(),
        MomentumTransform(),
        TechnicalTransform()
    ]
    
    for transform in transforms:
        registry.register_transform(transform)