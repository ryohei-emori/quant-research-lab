"""
Comprehensive error handling and logging utilities for the Hull Tactical System.

This module provides:
- Robust error handling across all components
- Logging and monitoring for debugging and optimization
- Health checks and system validation utilities
- Error recovery and graceful degradation mechanisms

Requirements addressed: 5.1
"""

import os
import sys
import traceback
import logging
import functools
import time
from typing import Dict, List, Optional, Any, Callable, Union, Tuple
from datetime import datetime, timedelta
from pathlib import Path
import json
import numpy as np
import polars as pl
from dataclasses import dataclass, field

from utils.validation import ValidationError, ModelError, ScoringError, ContainerError


@dataclass
class ErrorContext:
    """Context information for error tracking and debugging."""
    
    component: str
    operation: str
    timestamp: datetime
    error_type: str
    error_message: str
    stack_trace: str
    input_data_info: Dict[str, Any] = field(default_factory=dict)
    system_state: Dict[str, Any] = field(default_factory=dict)
    recovery_attempted: bool = False
    recovery_successful: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error context to dictionary for logging."""
        return {
            'component': self.component,
            'operation': self.operation,
            'timestamp': self.timestamp.isoformat(),
            'error_type': self.error_type,
            'error_message': self.error_message,
            'stack_trace': self.stack_trace,
            'input_data_info': self.input_data_info,
            'system_state': self.system_state,
            'recovery_attempted': self.recovery_attempted,
            'recovery_successful': self.recovery_successful
        }


class ErrorHandler:
    """
    Centralized error handling and recovery system.
    
    Provides consistent error handling, logging, and recovery mechanisms
    across all system components.
    """
    
    def __init__(self, 
                 log_file: str = "logs/errors.log",
                 max_retry_attempts: int = 3,
                 retry_delay: float = 1.0,
                 enable_recovery: bool = True):
        """
        Initialize error handler.
        
        Args:
            log_file: Path to error log file
            max_retry_attempts: Maximum number of retry attempts
            retry_delay: Delay between retry attempts (seconds)
            enable_recovery: Whether to attempt error recovery
        """
        self.log_file = log_file
        self.max_retry_attempts = max_retry_attempts
        self.retry_delay = retry_delay
        self.enable_recovery = enable_recovery
        
        # Error tracking
        self.error_history: List[ErrorContext] = []
        self.component_error_counts: Dict[str, int] = {}
        self.operation_error_counts: Dict[str, int] = {}
        
        # Recovery strategies
        self.recovery_strategies: Dict[str, Callable] = {}
        
        # Setup logging
        self._setup_error_logging()
        
        # Register default recovery strategies
        self._register_default_recovery_strategies()
    
    def _setup_error_logging(self) -> None:
        """Setup dedicated error logging."""
        os.makedirs(os.path.dirname(self.log_file), exist_ok=True)
        
        # Create error logger
        self.error_logger = logging.getLogger('hull_tactical_errors')
        self.error_logger.setLevel(logging.ERROR)
        
        # File handler for errors
        file_handler = logging.FileHandler(self.log_file)
        file_handler.setLevel(logging.ERROR)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        
        self.error_logger.addHandler(file_handler)
    
    def _register_default_recovery_strategies(self) -> None:
        """Register default error recovery strategies."""
        
        def data_validation_recovery(error_context: ErrorContext) -> bool:
            """Recovery strategy for data validation errors."""
            try:
                # Attempt to clean or impute missing data
                if 'missing_values' in error_context.error_message.lower():
                    return True  # Signal that recovery might be possible
                return False
            except Exception:
                return False
        
        def model_training_recovery(error_context: ErrorContext) -> bool:
            """Recovery strategy for model training errors."""
            try:
                # Attempt with simpler model parameters
                if 'convergence' in error_context.error_message.lower():
                    return True  # Signal that recovery with different params might work
                return False
            except Exception:
                return False
        
        def memory_error_recovery(error_context: ErrorContext) -> bool:
            """Recovery strategy for memory errors."""
            try:
                # Suggest batch processing or data reduction
                if 'memory' in error_context.error_message.lower():
                    return True
                return False
            except Exception:
                return False
        
        # Register strategies
        self.recovery_strategies.update({
            'ValidationError': data_validation_recovery,
            'ModelError': model_training_recovery,
            'MemoryError': memory_error_recovery
        })
    
    def register_recovery_strategy(self, error_type: str, strategy: Callable[[ErrorContext], bool]) -> None:
        """
        Register a custom error recovery strategy.
        
        Args:
            error_type: Type of error to handle
            strategy: Recovery function that returns True if recovery is possible
        """
        self.recovery_strategies[error_type] = strategy
    
    def handle_error(self, 
                    error: Exception,
                    component: str,
                    operation: str,
                    input_data: Optional[Any] = None,
                    system_state: Optional[Dict[str, Any]] = None) -> ErrorContext:
        """
        Handle an error with comprehensive logging and recovery attempts.
        
        Args:
            error: The exception that occurred
            component: Name of the component where error occurred
            operation: Name of the operation that failed
            input_data: Optional input data that caused the error
            system_state: Optional system state information
        
        Returns:
            ErrorContext with error details and recovery information
        """
        # Create error context
        error_context = ErrorContext(
            component=component,
            operation=operation,
            timestamp=datetime.now(),
            error_type=type(error).__name__,
            error_message=str(error),
            stack_trace=traceback.format_exc(),
            input_data_info=self._extract_data_info(input_data),
            system_state=system_state or {}
        )
        
        # Log error
        self._log_error(error_context)
        
        # Update error counts
        self.component_error_counts[component] = self.component_error_counts.get(component, 0) + 1
        self.operation_error_counts[operation] = self.operation_error_counts.get(operation, 0) + 1
        
        # Attempt recovery if enabled
        if self.enable_recovery:
            error_context.recovery_attempted = True
            error_context.recovery_successful = self._attempt_recovery(error_context)
        
        # Store error context
        self.error_history.append(error_context)
        
        return error_context
    
    def _extract_data_info(self, data: Any) -> Dict[str, Any]:
        """Extract relevant information from input data for logging."""
        if data is None:
            return {}
        
        try:
            if isinstance(data, pl.DataFrame):
                return {
                    'type': 'DataFrame',
                    'shape': data.shape,
                    'columns': list(data.columns),
                    'dtypes': {col: str(dtype) for col, dtype in zip(data.columns, data.dtypes)},
                    'memory_usage_mb': data.estimated_size() / 1024 / 1024,
                    'null_counts': {col: data[col].null_count() for col in data.columns}
                }
            elif isinstance(data, pl.Series):
                return {
                    'type': 'Series',
                    'length': len(data),
                    'dtype': str(data.dtype),
                    'null_count': data.null_count(),
                    'memory_usage_mb': data.memory_usage(deep=True) / 1024 / 1024
                }
            elif isinstance(data, np.ndarray):
                return {
                    'type': 'ndarray',
                    'shape': data.shape,
                    'dtype': str(data.dtype),
                    'memory_usage_mb': data.nbytes / 1024 / 1024
                }
            elif isinstance(data, (list, tuple)):
                return {
                    'type': type(data).__name__,
                    'length': len(data),
                    'sample_elements': str(data[:3]) if len(data) > 0 else 'empty'
                }
            else:
                return {
                    'type': type(data).__name__,
                    'string_representation': str(data)[:200]  # Truncate long strings
                }
        except Exception:
            return {'type': 'unknown', 'extraction_failed': True}
    
    def _log_error(self, error_context: ErrorContext) -> None:
        """Log error context to file and console."""
        error_dict = error_context.to_dict()
        
        # Log to error logger
        self.error_logger.error(json.dumps(error_dict, indent=2, default=str))
        
        # Also log to console for immediate visibility
        print(f"ERROR in {error_context.component}.{error_context.operation}: {error_context.error_message}")
    
    def _attempt_recovery(self, error_context: ErrorContext) -> bool:
        """Attempt to recover from error using registered strategies."""
        error_type = error_context.error_type
        
        if error_type in self.recovery_strategies:
            try:
                return self.recovery_strategies[error_type](error_context)
            except Exception as recovery_error:
                self.error_logger.error(f"Recovery strategy failed: {recovery_error}")
                return False
        
        return False
    
    def get_error_summary(self) -> Dict[str, Any]:
        """Get summary of error history and patterns."""
        if not self.error_history:
            return {'total_errors': 0}
        
        # Calculate error statistics
        recent_errors = [e for e in self.error_history 
                        if e.timestamp > datetime.now() - timedelta(hours=24)]
        
        error_types = {}
        for error in self.error_history:
            error_types[error.error_type] = error_types.get(error.error_type, 0) + 1
        
        return {
            'total_errors': len(self.error_history),
            'recent_errors_24h': len(recent_errors),
            'error_types': error_types,
            'component_error_counts': self.component_error_counts.copy(),
            'operation_error_counts': self.operation_error_counts.copy(),
            'recovery_success_rate': sum(1 for e in self.error_history if e.recovery_successful) / len(self.error_history),
            'most_recent_error': self.error_history[-1].to_dict() if self.error_history else None
        }
    
    def clear_error_history(self) -> None:
        """Clear error history and reset counters."""
        self.error_history.clear()
        self.component_error_counts.clear()
        self.operation_error_counts.clear()


def error_handler_decorator(error_handler: ErrorHandler, 
                           component: str, 
                           operation: Optional[str] = None,
                           reraise: bool = True,
                           default_return: Any = None):
    """
    Decorator for automatic error handling in functions.
    
    Args:
        error_handler: ErrorHandler instance
        component: Component name for error tracking
        operation: Operation name (uses function name if None)
        reraise: Whether to reraise the exception after handling
        default_return: Default return value if error occurs and reraise=False
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            op_name = operation or func.__name__
            
            try:
                return func(*args, **kwargs)
            except Exception as e:
                # Extract input data for context
                input_data = None
                if args:
                    input_data = args[0]  # First argument often contains main data
                
                # Handle error
                error_context = error_handler.handle_error(
                    error=e,
                    component=component,
                    operation=op_name,
                    input_data=input_data
                )
                
                if reraise:
                    raise
                else:
                    return default_return
        
        return wrapper
    return decorator


class HealthChecker:
    """
    System health monitoring and validation utilities.
    
    Provides comprehensive health checks for all system components
    and validates system state before critical operations.
    """
    
    def __init__(self):
        """Initialize health checker."""
        self.health_checks: Dict[str, Callable[[], Dict[str, Any]]] = {}
        self.health_history: List[Dict[str, Any]] = []
        
        # Register default health checks
        self._register_default_health_checks()
    
    def _register_default_health_checks(self) -> None:
        """Register default system health checks."""
        
        def memory_check() -> Dict[str, Any]:
            """Check system memory usage."""
            try:
                import psutil
                memory = psutil.virtual_memory()
                return {
                    'status': 'healthy' if memory.percent < 85 else 'warning' if memory.percent < 95 else 'critical',
                    'memory_percent': memory.percent,
                    'available_gb': memory.available / (1024**3),
                    'total_gb': memory.total / (1024**3)
                }
            except ImportError:
                return {'status': 'unknown', 'error': 'psutil not available'}
        
        def disk_check() -> Dict[str, Any]:
            """Check disk space."""
            try:
                import psutil
                disk = psutil.disk_usage('.')
                percent_used = (disk.used / disk.total) * 100
                return {
                    'status': 'healthy' if percent_used < 85 else 'warning' if percent_used < 95 else 'critical',
                    'disk_percent_used': percent_used,
                    'free_gb': disk.free / (1024**3),
                    'total_gb': disk.total / (1024**3)
                }
            except ImportError:
                return {'status': 'unknown', 'error': 'psutil not available'}
        
        def python_environment_check() -> Dict[str, Any]:
            """Check Python environment."""
            return {
                'status': 'healthy',
                'python_version': sys.version,
                'platform': sys.platform,
                'executable': sys.executable
            }
        
        # Register checks
        self.health_checks.update({
            'memory': memory_check,
            'disk': disk_check,
            'python_environment': python_environment_check
        })
    
    def register_health_check(self, name: str, check_func: Callable[[], Dict[str, Any]]) -> None:
        """
        Register a custom health check.
        
        Args:
            name: Name of the health check
            check_func: Function that returns health status dictionary
        """
        self.health_checks[name] = check_func
    
    def run_health_check(self, check_name: str) -> Dict[str, Any]:
        """
        Run a specific health check.
        
        Args:
            check_name: Name of the health check to run
        
        Returns:
            Dictionary with health check results
        """
        if check_name not in self.health_checks:
            return {'status': 'error', 'error': f'Health check {check_name} not found'}
        
        try:
            result = self.health_checks[check_name]()
            result['check_name'] = check_name
            result['timestamp'] = datetime.now().isoformat()
            return result
        except Exception as e:
            return {
                'check_name': check_name,
                'status': 'error',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
    
    def run_all_health_checks(self) -> Dict[str, Any]:
        """
        Run all registered health checks.
        
        Returns:
            Dictionary with all health check results
        """
        results = {}
        overall_status = 'healthy'
        
        for check_name in self.health_checks:
            result = self.run_health_check(check_name)
            results[check_name] = result
            
            # Update overall status
            if result.get('status') == 'critical':
                overall_status = 'critical'
            elif result.get('status') == 'warning' and overall_status != 'critical':
                overall_status = 'warning'
            elif result.get('status') == 'error' and overall_status == 'healthy':
                overall_status = 'error'
        
        health_report = {
            'overall_status': overall_status,
            'timestamp': datetime.now().isoformat(),
            'individual_checks': results,
            'summary': {
                'total_checks': len(results),
                'healthy_checks': sum(1 for r in results.values() if r.get('status') == 'healthy'),
                'warning_checks': sum(1 for r in results.values() if r.get('status') == 'warning'),
                'critical_checks': sum(1 for r in results.values() if r.get('status') == 'critical'),
                'error_checks': sum(1 for r in results.values() if r.get('status') == 'error')
            }
        }
        
        # Store in history
        self.health_history.append(health_report)
        
        return health_report
    
    def validate_component_health(self, component: Any, component_name: str) -> Dict[str, Any]:
        """
        Validate health of a specific component.
        
        Args:
            component: Component instance to validate
            component_name: Name of the component
        
        Returns:
            Dictionary with component health status
        """
        health_status = {
            'component_name': component_name,
            'timestamp': datetime.now().isoformat(),
            'status': 'healthy',
            'checks': {}
        }
        
        try:
            # Check if component exists
            if component is None:
                health_status['status'] = 'critical'
                health_status['checks']['existence'] = {'status': 'critical', 'error': 'Component is None'}
                return health_status
            
            health_status['checks']['existence'] = {'status': 'healthy'}
            
            # Check if component is fitted (for ML components)
            if hasattr(component, 'is_fitted_'):
                if component.is_fitted_:
                    health_status['checks']['fitted_status'] = {'status': 'healthy', 'fitted': True}
                else:
                    health_status['status'] = 'warning'
                    health_status['checks']['fitted_status'] = {'status': 'warning', 'fitted': False}
            
            # Check component-specific attributes
            if hasattr(component, 'validate'):
                try:
                    component.validate()
                    health_status['checks']['validation'] = {'status': 'healthy'}
                except Exception as e:
                    health_status['status'] = 'critical'
                    health_status['checks']['validation'] = {'status': 'critical', 'error': str(e)}
            
            # Check for required methods
            required_methods = []
            if component_name == 'prediction_model':
                required_methods = ['fit', 'predict', 'save_model', 'load_model']
            elif component_name == 'leverage_optimizer':
                required_methods = ['optimize', 'fit_optimizer', 'save_optimizer', 'load_optimizer']
            elif component_name == 'backtester':
                required_methods = ['simulate', 'calculate_returns']
            elif component_name == 'scorer':
                required_methods = ['score']
            
            missing_methods = [method for method in required_methods if not hasattr(component, method)]
            if missing_methods:
                health_status['status'] = 'critical'
                health_status['checks']['required_methods'] = {
                    'status': 'critical',
                    'missing_methods': missing_methods
                }
            else:
                health_status['checks']['required_methods'] = {'status': 'healthy'}
            
        except Exception as e:
            health_status['status'] = 'error'
            health_status['error'] = str(e)
        
        return health_status
    
    def get_health_history(self, hours: int = 24) -> List[Dict[str, Any]]:
        """
        Get health check history for the specified time period.
        
        Args:
            hours: Number of hours of history to return
        
        Returns:
            List of health check results
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        return [
            report for report in self.health_history
            if datetime.fromisoformat(report['timestamp']) > cutoff_time
        ]


class SystemValidator:
    """
    System validation utilities for ensuring proper system state.
    
    Validates system configuration, data integrity, and component compatibility
    before executing critical operations.
    """
    
    def __init__(self):
        """Initialize system validator."""
        self.validation_rules: Dict[str, Callable] = {}
        self._register_default_validation_rules()
    
    def _register_default_validation_rules(self) -> None:
        """Register default validation rules."""
        
        def validate_data_pipeline_compatibility(data: pl.DataFrame, 
                                               feature_engineering: Any,
                                               prediction_model: Any) -> Dict[str, Any]:
            """Validate compatibility between data and pipeline components."""
            issues = []
            
            # Check data columns
            if data.empty:
                issues.append("Data is empty")
            
            # Check feature engineering compatibility
            if feature_engineering and hasattr(feature_engineering, 'feature_names_'):
                expected_features = feature_engineering.feature_names_
                available_features = set(data.columns)
                missing_features = set(expected_features) - available_features
                if missing_features:
                    issues.append(f"Missing features: {missing_features}")
            
            # Check prediction model compatibility
            if prediction_model and hasattr(prediction_model, 'feature_names_'):
                expected_features = prediction_model.feature_names_
                available_features = set(data.columns)
                missing_features = set(expected_features) - available_features
                if missing_features:
                    issues.append(f"Model expects features not in data: {missing_features}")
            
            return {
                'valid': len(issues) == 0,
                'issues': issues
            }
        
        def validate_model_optimizer_compatibility(prediction_model: Any,
                                                 leverage_optimizer: Any) -> Dict[str, Any]:
            """Validate compatibility between prediction model and optimizer."""
            issues = []
            
            # Check if both components are fitted
            if hasattr(prediction_model, 'is_fitted_') and not prediction_model.is_fitted_:
                issues.append("Prediction model is not fitted")
            
            if hasattr(leverage_optimizer, 'is_fitted_') and not leverage_optimizer.is_fitted_:
                issues.append("Leverage optimizer is not fitted")
            
            # Check parameter compatibility
            if (hasattr(prediction_model, 'random_state') and 
                hasattr(leverage_optimizer, 'random_state')):
                if prediction_model.random_state != leverage_optimizer.random_state:
                    issues.append("Random states don't match between model and optimizer")
            
            return {
                'valid': len(issues) == 0,
                'issues': issues
            }
        
        # Register rules
        self.validation_rules.update({
            'data_pipeline_compatibility': validate_data_pipeline_compatibility,
            'model_optimizer_compatibility': validate_model_optimizer_compatibility
        })
    
    def register_validation_rule(self, name: str, rule_func: Callable) -> None:
        """
        Register a custom validation rule.
        
        Args:
            name: Name of the validation rule
            rule_func: Function that performs validation and returns result dict
        """
        self.validation_rules[name] = rule_func
    
    def validate_system_state(self, **components) -> Dict[str, Any]:
        """
        Validate overall system state using all registered rules.
        
        Args:
            **components: Named components to validate
        
        Returns:
            Dictionary with validation results
        """
        validation_results = {
            'overall_valid': True,
            'timestamp': datetime.now().isoformat(),
            'rule_results': {},
            'summary': {
                'total_rules': len(self.validation_rules),
                'passed_rules': 0,
                'failed_rules': 0,
                'total_issues': 0
            }
        }
        
        for rule_name, rule_func in self.validation_rules.items():
            try:
                # Get function signature to pass appropriate components
                import inspect
                sig = inspect.signature(rule_func)
                rule_kwargs = {
                    param: components.get(param)
                    for param in sig.parameters.keys()
                    if param in components
                }
                
                result = rule_func(**rule_kwargs)
                validation_results['rule_results'][rule_name] = result
                
                if result.get('valid', True):
                    validation_results['summary']['passed_rules'] += 1
                else:
                    validation_results['summary']['failed_rules'] += 1
                    validation_results['overall_valid'] = False
                    validation_results['summary']['total_issues'] += len(result.get('issues', []))
                
            except Exception as e:
                validation_results['rule_results'][rule_name] = {
                    'valid': False,
                    'error': str(e)
                }
                validation_results['summary']['failed_rules'] += 1
                validation_results['overall_valid'] = False
        
        return validation_results


# Utility functions for error handling and monitoring

def setup_global_error_handling(log_directory: str = "logs") -> ErrorHandler:
    """
    Setup global error handling for the entire system.
    
    Args:
        log_directory: Directory for log files
    
    Returns:
        Configured ErrorHandler instance
    """
    os.makedirs(log_directory, exist_ok=True)
    
    error_handler = ErrorHandler(
        log_file=os.path.join(log_directory, "errors.log"),
        max_retry_attempts=3,
        retry_delay=1.0,
        enable_recovery=True
    )
    
    return error_handler


def create_monitoring_dashboard(error_handler: ErrorHandler, 
                              health_checker: HealthChecker,
                              save_path: str = "logs/monitoring_dashboard.json") -> Dict[str, Any]:
    """
    Create a monitoring dashboard with system status.
    
    Args:
        error_handler: ErrorHandler instance
        health_checker: HealthChecker instance
        save_path: Path to save dashboard data
    
    Returns:
        Dictionary with dashboard data
    """
    dashboard_data = {
        'timestamp': datetime.now().isoformat(),
        'error_summary': error_handler.get_error_summary(),
        'health_status': health_checker.run_all_health_checks(),
        'system_info': {
            'python_version': sys.version,
            'platform': sys.platform,
            'working_directory': os.getcwd()
        }
    }
    
    # Save dashboard data
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w') as f:
        json.dump(dashboard_data, f, indent=2, default=str)
    
    return dashboard_data


def retry_with_backoff(max_attempts: int = 3, 
                      base_delay: float = 1.0, 
                      backoff_factor: float = 2.0,
                      exceptions: Tuple = (Exception,)):
    """
    Decorator for retrying functions with exponential backoff.
    
    Args:
        max_attempts: Maximum number of retry attempts
        base_delay: Base delay between attempts
        backoff_factor: Multiplier for delay on each retry
        exceptions: Tuple of exceptions to catch and retry
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_attempts - 1:
                        delay = base_delay * (backoff_factor ** attempt)
                        time.sleep(delay)
                    else:
                        raise last_exception
            
            return None  # Should never reach here
        
        return wrapper
    return decorator


def safe_execute(func: Callable, 
                *args, 
                default_return: Any = None,
                log_errors: bool = True,
                **kwargs) -> Tuple[Any, Optional[Exception]]:
    """
    Safely execute a function and return result with any exception.
    
    Args:
        func: Function to execute
        *args: Positional arguments for function
        default_return: Default return value if function fails
        log_errors: Whether to log errors
        **kwargs: Keyword arguments for function
    
    Returns:
        Tuple of (result, exception). Exception is None if successful.
    """
    try:
        result = func(*args, **kwargs)
        return result, None
    except Exception as e:
        if log_errors:
            logging.error(f"Safe execution failed for {func.__name__}: {e}")
        return default_return, e