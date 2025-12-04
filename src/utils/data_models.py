"""
Core data models and type definitions for the Hull Tactical System.

This module defines the primary data structures used throughout the system:
- MarketData: Raw market data with features and forward returns
- Prediction: Model predictions with confidence scores
- Position: Leverage positions with timestamp
- StrategyResult: Complete strategy evaluation results

All models include validation methods for data integrity.
Uses Polars for high-performance data operations.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Any, Union
from datetime import datetime
import polars as pl
import numpy as np

from utils.validation import ValidationError, DataIntegrityError


@dataclass
class MarketData:
    """Market data structure with features and forward returns."""
    
    timestamp: datetime
    features: Dict[str, float]
    forward_returns: Optional[float] = None
    risk_free_rate: float = 0.0
    
    def __post_init__(self):
        """Validate data integrity after initialization."""
        self.validate()
    
    def validate(self) -> None:
        """Validate market data integrity."""
        if not isinstance(self.timestamp, datetime):
            raise ValidationError("timestamp must be a datetime object")
        
        if not isinstance(self.features, dict):
            raise ValidationError("features must be a dictionary")
        
        if not self.features:
            raise ValidationError("features dictionary cannot be empty")
        
        # Validate all feature values are numeric
        for key, value in self.features.items():
            if not isinstance(value, (int, float, np.number)):
                raise ValidationError(f"Feature '{key}' must be numeric, got {type(value)}")
            if np.isnan(value) or np.isinf(value):
                raise ValidationError(f"Feature '{key}' contains invalid value: {value}")
        
        # Validate forward returns if provided
        if self.forward_returns is not None:
            if not isinstance(self.forward_returns, (int, float, np.number)):
                raise ValidationError("forward_returns must be numeric")
            if np.isnan(self.forward_returns) or np.isinf(self.forward_returns):
                raise ValidationError(f"forward_returns contains invalid value: {self.forward_returns}")
        
        # Validate risk-free rate
        if not isinstance(self.risk_free_rate, (int, float, np.number)):
            raise ValidationError("risk_free_rate must be numeric")
        if np.isnan(self.risk_free_rate) or np.isinf(self.risk_free_rate):
            raise ValidationError(f"risk_free_rate contains invalid value: {self.risk_free_rate}")


@dataclass
class Prediction:
    """Model prediction with timestamp and confidence."""
    
    timestamp: datetime
    predicted_return: float
    confidence: Optional[float] = None
    
    def __post_init__(self):
        """Validate prediction data after initialization."""
        self.validate()
    
    def validate(self) -> None:
        """Validate prediction data integrity."""
        if not isinstance(self.timestamp, datetime):
            raise ValidationError("timestamp must be a datetime object")
        
        if not isinstance(self.predicted_return, (int, float, np.number)):
            raise ValidationError("predicted_return must be numeric")
        if np.isnan(self.predicted_return) or np.isinf(self.predicted_return):
            raise ValidationError(f"predicted_return contains invalid value: {self.predicted_return}")
        
        if self.confidence is not None:
            if not isinstance(self.confidence, (int, float, np.number)):
                raise ValidationError("confidence must be numeric")
            if np.isnan(self.confidence) or np.isinf(self.confidence):
                raise ValidationError(f"confidence contains invalid value: {self.confidence}")
            if not (0.0 <= self.confidence <= 1.0):
                raise ValidationError(f"confidence must be between 0 and 1, got {self.confidence}")


@dataclass
class Position:
    """Leverage position with timestamp and validation."""
    
    timestamp: datetime
    leverage: float
    
    def __post_init__(self):
        """Validate position data after initialization."""
        self.validate()
    
    def validate(self) -> None:
        """Validate position data integrity."""
        if not isinstance(self.timestamp, datetime):
            raise ValidationError("timestamp must be a datetime object")
        
        if not isinstance(self.leverage, (int, float, np.number)):
            raise ValidationError("leverage must be numeric")
        if np.isnan(self.leverage) or np.isinf(self.leverage):
            raise ValidationError(f"leverage contains invalid value: {self.leverage}")
        
        # Enforce competition constraint: 0.0 <= leverage <= 2.0
        if not (0.0 <= self.leverage <= 2.0):
            raise ValidationError(f"leverage must be between 0.0 and 2.0, got {self.leverage}")


@dataclass
class StrategyResult:
    """Complete strategy evaluation result."""
    
    timestamp: datetime
    position: float
    strategy_return: float
    market_return: float
    risk_free_rate: float
    
    def __post_init__(self):
        """Validate strategy result data after initialization."""
        self.validate()
    
    def validate(self) -> None:
        """Validate strategy result data integrity."""
        if not isinstance(self.timestamp, datetime):
            raise ValidationError("timestamp must be a datetime object")
        
        # Validate position (same constraints as Position.leverage)
        if not isinstance(self.position, (int, float, np.number)):
            raise ValidationError("position must be numeric")
        if np.isnan(self.position) or np.isinf(self.position):
            raise ValidationError(f"position contains invalid value: {self.position}")
        if not (0.0 <= self.position <= 2.0):
            raise ValidationError(f"position must be between 0.0 and 2.0, got {self.position}")
        
        # Validate returns
        for field_name, value in [
            ("strategy_return", self.strategy_return),
            ("market_return", self.market_return),
            ("risk_free_rate", self.risk_free_rate)
        ]:
            if not isinstance(value, (int, float, np.number)):
                raise ValidationError(f"{field_name} must be numeric")
            if np.isnan(value) or np.isinf(value):
                raise ValidationError(f"{field_name} contains invalid value: {value}")


# Utility functions for data type conversions

def to_market_data(row: Union[Dict[str, Any]], 
                   feature_columns: list, 
                   timestamp_col: str = 'timestamp',
                   forward_returns_col: Optional[str] = 'forward_returns',
                   risk_free_rate_col: str = 'risk_free_rate') -> MarketData:
    """
    Convert a dictionary to MarketData object.
    
    Args:
        row: Data row as dictionary
        feature_columns: List of column names to use as features
        timestamp_col: Name of timestamp column
        forward_returns_col: Name of forward returns column (optional)
        risk_free_rate_col: Name of risk-free rate column
    
    Returns:
        MarketData object
    """
    data = row.copy()
    
    # Extract timestamp
    timestamp = data[timestamp_col]
    if isinstance(timestamp, str):
        timestamp = datetime.fromisoformat(timestamp)
    
    # Extract features
    features = {col: float(data[col]) for col in feature_columns if col in data}
    
    # Extract forward returns if available
    forward_returns = None
    if forward_returns_col and forward_returns_col in data:
        forward_returns = float(data[forward_returns_col])
    
    # Extract risk-free rate
    risk_free_rate = float(data.get(risk_free_rate_col, 0.0))
    
    return MarketData(
        timestamp=timestamp,
        features=features,
        forward_returns=forward_returns,
        risk_free_rate=risk_free_rate
    )


def to_prediction(timestamp: Union[str, datetime], 
                  predicted_return: float, 
                  confidence: Optional[float] = None) -> Prediction:
    """
    Convert raw values to Prediction object.
    
    Args:
        timestamp: Timestamp as string or datetime
        predicted_return: Predicted return value
        confidence: Optional confidence score
    
    Returns:
        Prediction object
    """
    if isinstance(timestamp, str):
        timestamp = datetime.fromisoformat(timestamp)
    
    return Prediction(
        timestamp=timestamp,
        predicted_return=float(predicted_return),
        confidence=float(confidence) if confidence is not None else None
    )


def to_position(timestamp: Union[str, datetime], 
                leverage: float) -> Position:
    """
    Convert raw values to Position object.
    
    Args:
        timestamp: Timestamp as string or datetime
        leverage: Leverage value (must be between 0.0 and 2.0)
    
    Returns:
        Position object
    """
    if isinstance(timestamp, str):
        timestamp = datetime.fromisoformat(timestamp)
    
    return Position(
        timestamp=timestamp,
        leverage=float(leverage)
    )


def to_strategy_result(timestamp: Union[str, datetime],
                       position: float,
                       strategy_return: float,
                       market_return: float,
                       risk_free_rate: float) -> StrategyResult:
    """
    Convert raw values to StrategyResult object.
    
    Args:
        timestamp: Timestamp as string or datetime
        position: Position/leverage value
        strategy_return: Strategy return
        market_return: Market return
        risk_free_rate: Risk-free rate
    
    Returns:
        StrategyResult object
    """
    if isinstance(timestamp, str):
        timestamp = datetime.fromisoformat(timestamp)
    
    return StrategyResult(
        timestamp=timestamp,
        position=float(position),
        strategy_return=float(strategy_return),
        market_return=float(market_return),
        risk_free_rate=float(risk_free_rate)
    )


def validate_dataframe_columns(df: pl.DataFrame, 
                               required_columns: list, 
                               optional_columns: Optional[list] = None) -> None:
    """
    Validate that a Polars DataFrame contains required columns.
    
    Args:
        df: Polars DataFrame to validate
        required_columns: List of required column names
        optional_columns: List of optional column names
    
    Raises:
        ValidationError: If required columns are missing
    """
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValidationError(f"Missing required columns: {missing_columns}")
    
    if optional_columns:
        available_optional = [col for col in optional_columns if col in df.columns]
        if not available_optional:
            raise ValidationError(f"At least one optional column required: {optional_columns}")


def convert_numeric_columns(df: pl.DataFrame, 
                            columns: list) -> pl.DataFrame:
    """
    Convert specified columns to numeric types in Polars DataFrame.
    
    Args:
        df: Polars DataFrame to convert
        columns: List of column names to convert
    
    Returns:
        DataFrame with converted columns
    """
    df_converted = df.clone()
    
    for col in columns:
        if col in df_converted.columns:
            try:
                df_converted = df_converted.with_columns(
                    pl.col(col).cast(pl.Float64, strict=False)
                )
            except Exception as e:
                raise ValidationError(f"Failed to convert column '{col}' to numeric: {e}")
    
    return df_converted


# Polars utility functions

def validate_polars_dataframe(df: pl.DataFrame, 
                             required_columns: list,
                             min_rows: int = 1,
                             field_name: str = "DataFrame") -> None:
    """
    Validate Polars DataFrame structure and content.
    
    Args:
        df: Polars DataFrame to validate
        required_columns: List of required column names
        min_rows: Minimum number of rows required
        field_name: Name of the field being validated
    
    Raises:
        ValidationError: If DataFrame structure is invalid
    """
    if df is None:
        raise ValidationError(f"{field_name} cannot be None")
    
    if not isinstance(df, pl.DataFrame):
        raise ValidationError(f"{field_name} must be a Polars DataFrame")
    
    # Check minimum rows
    if df.height < min_rows:
        raise ValidationError(f"{field_name} must have at least {min_rows} rows, got {df.height}")
    
    # Check required columns
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValidationError(f"{field_name} missing required columns: {missing_columns}")
    
    # Check for empty DataFrame
    if df.is_empty():
        raise ValidationError(f"{field_name} cannot be empty")


def validate_leverage_range(leverage: Union[float, np.ndarray, list]) -> None:
    """
    Validate that leverage values are within the competition constraint (0.0 to 2.0).
    
    Args:
        leverage: Single leverage value, array, or list of leverage values
    
    Raises:
        ValidationError: If any leverage value is outside [0.0, 2.0]
    """
    if isinstance(leverage, (list, np.ndarray)):
        leverage_array = np.asarray(leverage)
        
        # Check for NaN or infinite values
        if np.any(np.isnan(leverage_array)) or np.any(np.isinf(leverage_array)):
            raise ValidationError("Leverage values contain NaN or infinite values")
        
        # Check range constraints
        if np.any(leverage_array < 0.0) or np.any(leverage_array > 2.0):
            invalid_values = leverage_array[(leverage_array < 0.0) | (leverage_array > 2.0)]
            raise ValidationError(
                f"Leverage values must be between 0.0 and 2.0. "
                f"Found invalid values: {invalid_values[:5]}..."  # Show first 5 invalid values
            )
    else:
        # Single value validation
        if not isinstance(leverage, (int, float, np.number)):
            raise ValidationError(f"Leverage must be numeric, got {type(leverage)}")
        
        if np.isnan(leverage) or np.isinf(leverage):
            raise ValidationError(f"Leverage contains invalid value: {leverage}")
        
        if not (0.0 <= leverage <= 2.0):
            raise ValidationError(
                f"Leverage must be between 0.0 and 2.0, got {leverage}"
            )