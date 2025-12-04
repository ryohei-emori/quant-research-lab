"""
Validation utilities for the Hull Tactical System.

This module provides validation functions and custom exceptions used across the system.
"""

import polars as pl
import numpy as np
from typing import Any, Union, List, Optional


# Custom Exceptions
class HullTacticalError(Exception):
    """Base exception for all Hull Tactical System errors."""
    pass


class ValidationError(HullTacticalError):
    """Raised when input validation fails."""
    pass


class DataIntegrityError(HullTacticalError):
    """Raised when data integrity checks fail."""
    pass


class ModelError(HullTacticalError):
    """Raised when model operations fail."""
    pass


class ScoringError(HullTacticalError):
    """Raised when scoring operations fail."""
    pass


class ContainerError(HullTacticalError):
    """Raised when container operations fail."""
    pass


class LeverageConstraintError(HullTacticalError):
    """Raised when leverage constraints are violated."""
    pass


class TimeSeriesError(HullTacticalError):
    """Raised when time series operations fail."""
    pass


class ConfigurationError(HullTacticalError):
    """Raised when configuration is invalid."""
    pass


class PipelineError(HullTacticalError):
    """Raised when pipeline operations fail."""
    pass


def validate_not_none(value: Any, name: str = "value") -> None:
    """Validate that a value is not None."""
    if value is None:
        raise ValidationError(f"{name} cannot be None")


def validate_not_empty(value: Union[List, pl.DataFrame, pl.DataFrame, np.ndarray], name: str = "value") -> None:
    """Validate that a collection is not empty."""
    if hasattr(value, '__len__') and len(value) == 0:
        raise ValidationError(f"{name} cannot be empty")
    elif hasattr(value, 'empty') and value.empty:
        raise ValidationError(f"{name} cannot be empty")
    elif hasattr(value, 'is_empty') and value.is_empty():
        raise ValidationError(f"{name} cannot be empty")


def validate_inputs(*args, **kwargs) -> None:
    """Validate multiple inputs are not None."""
    for i, arg in enumerate(args):
        validate_not_none(arg, f"argument_{i}")
    
    for name, value in kwargs.items():
        validate_not_none(value, name)


def validate_inputs_decorator(**validators):
    """
    Decorator for validating function inputs.
    
    Args:
        **validators: Mapping of parameter names to validation functions
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            # Get function signature to map args to parameter names
            import inspect
            sig = inspect.signature(func)
            bound_args = sig.bind(*args, **kwargs)
            bound_args.apply_defaults()
            
            # Apply validators
            for param_name, validator in validators.items():
                if param_name in bound_args.arguments:
                    validator(bound_args.arguments[param_name], param_name)
            
            return func(*args, **kwargs)
        return wrapper
    return decorator


def validate_output_decorator(validator):
    """
    Decorator for validating function outputs.
    
    Args:
        validator: Validation function to apply to the output
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            validator(result)
            return result
        return wrapper
    return decorator


def validate_dataframe_structure(df: Union[pl.DataFrame, pl.DataFrame], 
                                required_columns: List[str],
                                name: str = "dataframe") -> None:
    """Validate dataframe has required columns."""
    validate_not_none(df, name)
    validate_not_empty(df, name)
    
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValidationError(f"{name} missing required columns: {missing_columns}")


def validate_consistent_length(*arrays) -> None:
    """Validate that arrays have consistent length."""
    if len(arrays) < 2:
        return
    
    lengths = [len(arr) for arr in arrays if arr is not None]
    if len(set(lengths)) > 1:
        raise ValidationError(f"Inconsistent array lengths: {lengths}")


def validate_leverage_range(leverage: Union[float, np.ndarray, list]) -> None:
    """Validate that leverage values are within the competition constraint (0.0 to 2.0)."""
    if isinstance(leverage, (list, np.ndarray)):
        leverage_array = np.array(leverage)
        if np.any(leverage_array < 0.0) or np.any(leverage_array > 2.0):
            raise LeverageConstraintError("Leverage must be between 0.0 and 2.0")
    else:
        if leverage < 0.0 or leverage > 2.0:
            raise LeverageConstraintError("Leverage must be between 0.0 and 2.0")


def validate_numeric_range(value: Union[float, int], 
                          min_val: Optional[float] = None,
                          max_val: Optional[float] = None,
                          name: str = "value") -> None:
    """Validate that a numeric value is within specified range."""
    validate_not_none(value, name)
    
    if not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be numeric, got {type(value)}")
    
    if min_val is not None and value < min_val:
        raise ValidationError(f"{name} must be >= {min_val}, got {value}")
    
    if max_val is not None and value > max_val:
        raise ValidationError(f"{name} must be <= {max_val}, got {value}")


def validate_output(output: Any, expected_type: type, name: str = "output") -> None:
    """Validate that output matches expected type."""
    validate_not_none(output, name)
    
    if not isinstance(output, expected_type):
        raise ValidationError(f"{name} must be {expected_type}, got {type(output)}")