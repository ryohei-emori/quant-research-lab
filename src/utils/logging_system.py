"""
Comprehensive logging and monitoring system for the Hull Tactical System.

This module provides:
- Structured logging with multiple output formats
- Performance monitoring and metrics collection
- Component-specific loggers with appropriate levels
- Log aggregation and analysis utilities
- Real-time monitoring capabilities

Requirements addressed: 5.1
"""

import os
import sys
import json
import logging
import logging.handlers
import time
import functools
from typing import Dict, List, Optional, Any, Union, Tuple
from typing import Dict, List, Optional, Any, Callable, Union
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import dataclass, field
import threading
from collections import defaultdict, deque
import polars as pl
import numpy as np


@dataclass
class PerformanceMetric:
    """Performance metric data structure."""
    
    component: str
    operation: str
    start_time: datetime
    end_time: datetime
    duration_seconds: float
    success: bool
    input_size: Optional[int] = None
    output_size: Optional[int] = None
    memory_usage_mb: Optional[float] = None
    additional_metrics: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for logging."""
        return {
            'component': self.component,
            'operation': self.operation,
            'start_time': self.start_time.isoformat(),
            'end_time': self.end_time.isoformat(),
            'duration_seconds': self.duration_seconds,
            'success': self.success,
            'input_size': self.input_size,
            'output_size': self.output_size,
            'memory_usage_mb': self.memory_usage_mb,
            'additional_metrics': self.additional_metrics
        }


class StructuredLogger:
    """
    Structured logging system with JSON output and multiple handlers.
    
    Provides consistent, structured logging across all system components
    with support for different log levels, formats, and outputs.
    """
    
    def __init__(self, 
                 name: str,
                 log_directory: str = "logs",
                 log_level: str = "INFO",
                 enable_console: bool = True,
                 enable_file: bool = True,
                 enable_json: bool = True,
                 max_file_size: int = 10 * 1024 * 1024,  # 10MB
                 backup_count: int = 5):
        """
        Initialize structured logger.
        
        Args:
            name: Logger name
            log_directory: Directory for log files
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            enable_console: Enable console output
            enable_file: Enable file output
            enable_json: Enable JSON structured logging
            max_file_size: Maximum size of log files before rotation
            backup_count: Number of backup files to keep
        """
        self.name = name
        self.log_directory = Path(log_directory)
        self.log_level = getattr(logging, log_level.upper())
        self.enable_console = enable_console
        self.enable_file = enable_file
        self.enable_json = enable_json
        self.max_file_size = max_file_size
        self.backup_count = backup_count
        
        # Create log directory
        self.log_directory.mkdir(parents=True, exist_ok=True)
        
        # Initialize logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(self.log_level)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Setup handlers
        self._setup_handlers()
        
        # Context information
        self.context: Dict[str, Any] = {}
    
    def _setup_handlers(self) -> None:
        """Setup logging handlers."""
        
        # Console handler
        if self.enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(self.log_level)
            
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(console_formatter)
            self.logger.addHandler(console_handler)
        
        # File handler with rotation
        if self.enable_file:
            file_path = self.log_directory / f"{self.name}.log"
            file_handler = logging.handlers.RotatingFileHandler(
                file_path,
                maxBytes=self.max_file_size,
                backupCount=self.backup_count
            )
            file_handler.setLevel(self.log_level)
            
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
        
        # JSON handler for structured logging
        if self.enable_json:
            json_path = self.log_directory / f"{self.name}_structured.jsonl"
            json_handler = logging.handlers.RotatingFileHandler(
                json_path,
                maxBytes=self.max_file_size,
                backupCount=self.backup_count
            )
            json_handler.setLevel(self.log_level)
            
            json_formatter = JsonFormatter()
            json_handler.setFormatter(json_formatter)
            self.logger.addHandler(json_handler)
    
    def set_context(self, **context) -> None:
        """Set context information to be included in all log messages."""
        self.context.update(context)
    
    def clear_context(self) -> None:
        """Clear context information."""
        self.context.clear()
    
    def _log_with_context(self, level: int, message: str, **extra) -> None:
        """Log message with context information."""
        # Combine context and extra information
        log_extra = {**self.context, **extra}
        
        # Create log record with extra information
        self.logger.log(level, message, extra=log_extra)
    
    def debug(self, message: str, **extra) -> None:
        """Log debug message."""
        self._log_with_context(logging.DEBUG, message, **extra)
    
    def info(self, message: str, **extra) -> None:
        """Log info message."""
        self._log_with_context(logging.INFO, message, **extra)
    
    def warning(self, message: str, **extra) -> None:
        """Log warning message."""
        self._log_with_context(logging.WARNING, message, **extra)
    
    def error(self, message: str, **extra) -> None:
        """Log error message."""
        self._log_with_context(logging.ERROR, message, **extra)
    
    def critical(self, message: str, **extra) -> None:
        """Log critical message."""
        self._log_with_context(logging.CRITICAL, message, **extra)
    
    def log_performance(self, metric: PerformanceMetric) -> None:
        """Log performance metric."""
        self.info(
            f"Performance: {metric.component}.{metric.operation} completed in {metric.duration_seconds:.4f}s",
            performance_metric=metric.to_dict()
        )
    
    def log_data_info(self, data: Any, operation: str, **extra) -> None:
        """Log information about data being processed."""
        data_info = self._extract_data_info(data)
        self.info(
            f"Data processing: {operation}",
            data_info=data_info,
            operation=operation,
            **extra
        )
    
    def _extract_data_info(self, data: Any) -> Dict[str, Any]:
        """Extract information about data for logging."""
        if data is None:
            return {'type': 'None'}
        
        try:
            if isinstance(data, pl.DataFrame):
                return {
                    'type': 'DataFrame',
                    'shape': (data.height, data.width),
                    'columns': list(data.columns),
                    'memory_usage_mb': data.estimated_size('mb'),
                    'dtypes': {col: str(dtype) for col, dtype in zip(data.columns, data.dtypes)},
                    'null_counts': {col: data[col].null_count() for col in data.columns}
                }
            elif isinstance(data, pl.Series):
                return {
                    'type': 'Series',
                    'length': data.len(),
                    'dtype': str(data.dtype),
                    'null_count': data.null_count(),
                    'memory_usage_mb': data.estimated_size('mb')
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
                    'length': len(data)
                }
            else:
                return {
                    'type': type(data).__name__,
                    'size_estimate': sys.getsizeof(data) / 1024 / 1024  # MB
                }
        except Exception:
            return {'type': 'unknown', 'extraction_failed': True}


class JsonFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_entry = {
            'timestamp': datetime.fromtimestamp(record.created).isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        # Add extra fields from record
        for key, value in record.__dict__.items():
            if key not in ['name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
                          'filename', 'module', 'lineno', 'funcName', 'created',
                          'msecs', 'relativeCreated', 'thread', 'threadName',
                          'processName', 'process', 'getMessage', 'exc_info',
                          'exc_text', 'stack_info']:
                log_entry[key] = value
        
        return json.dumps(log_entry, default=str)


class PerformanceMonitor:
    """
    Performance monitoring system for tracking operation metrics.
    
    Monitors execution time, memory usage, and other performance metrics
    across all system components.
    """
    
    def __init__(self, logger: Optional[StructuredLogger] = None):
        """
        Initialize performance monitor.
        
        Args:
            logger: Optional logger for performance metrics
        """
        self.logger = logger
        self.metrics: List[PerformanceMetric] = []
        self.active_operations: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        
        # Performance statistics
        self.component_stats: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    
    def start_operation(self, component: str, operation: str, **context) -> str:
        """
        Start monitoring an operation.
        
        Args:
            component: Component name
            operation: Operation name
            **context: Additional context information
        
        Returns:
            Operation ID for tracking
        """
        operation_id = f"{component}_{operation}_{int(time.time() * 1000000)}"
        
        with self._lock:
            self.active_operations[operation_id] = {
                'component': component,
                'operation': operation,
                'start_time': datetime.now(),
                'context': context
            }
        
        return operation_id
    
    def end_operation(self, 
                     operation_id: str, 
                     success: bool = True,
                     input_size: Optional[int] = None,
                     output_size: Optional[int] = None,
                     **additional_metrics) -> Optional[PerformanceMetric]:
        """
        End monitoring an operation and record metrics.
        
        Args:
            operation_id: Operation ID from start_operation
            success: Whether operation was successful
            input_size: Size of input data
            output_size: Size of output data
            **additional_metrics: Additional metrics to record
        
        Returns:
            PerformanceMetric object if operation was found
        """
        with self._lock:
            if operation_id not in self.active_operations:
                return None
            
            op_info = self.active_operations.pop(operation_id)
        
        end_time = datetime.now()
        duration = (end_time - op_info['start_time']).total_seconds()
        
        # Get memory usage if available
        memory_usage = None
        try:
            import psutil
            process = psutil.Process()
            memory_usage = process.memory_info().rss / 1024 / 1024  # MB
        except ImportError:
            pass
        
        # Create performance metric
        metric = PerformanceMetric(
            component=op_info['component'],
            operation=op_info['operation'],
            start_time=op_info['start_time'],
            end_time=end_time,
            duration_seconds=duration,
            success=success,
            input_size=input_size,
            output_size=output_size,
            memory_usage_mb=memory_usage,
            additional_metrics=additional_metrics
        )
        
        # Store metric
        self.metrics.append(metric)
        
        # Update component statistics
        self.component_stats[op_info['component']][op_info['operation']].append(duration)
        
        # Log metric if logger available
        if self.logger:
            self.logger.log_performance(metric)
        
        return metric
    
    def get_performance_summary(self, component: Optional[str] = None) -> Dict[str, Any]:
        """
        Get performance summary statistics.
        
        Args:
            component: Optional component name to filter by
        
        Returns:
            Dictionary with performance statistics
        """
        filtered_metrics = self.metrics
        if component:
            filtered_metrics = [m for m in self.metrics if m.component == component]
        
        if not filtered_metrics:
            return {'total_operations': 0}
        
        # Calculate statistics
        durations = [m.duration_seconds for m in filtered_metrics]
        success_rate = sum(1 for m in filtered_metrics if m.success) / len(filtered_metrics)
        
        # Component breakdown
        component_breakdown = {}
        for comp in set(m.component for m in filtered_metrics):
            comp_metrics = [m for m in filtered_metrics if m.component == comp]
            comp_durations = [m.duration_seconds for m in comp_metrics]
            
            component_breakdown[comp] = {
                'total_operations': len(comp_metrics),
                'success_rate': sum(1 for m in comp_metrics if m.success) / len(comp_metrics),
                'avg_duration': np.mean(comp_durations),
                'min_duration': np.min(comp_durations),
                'max_duration': np.max(comp_durations),
                'std_duration': np.std(comp_durations)
            }
        
        return {
            'total_operations': len(filtered_metrics),
            'success_rate': success_rate,
            'avg_duration': np.mean(durations),
            'min_duration': np.min(durations),
            'max_duration': np.max(durations),
            'std_duration': np.std(durations),
            'component_breakdown': component_breakdown,
            'time_range': {
                'start': min(m.start_time for m in filtered_metrics).isoformat(),
                'end': max(m.end_time for m in filtered_metrics).isoformat()
            }
        }
    
    def get_recent_metrics(self, hours: int = 1) -> List[PerformanceMetric]:
        """
        Get performance metrics from the last N hours.
        
        Args:
            hours: Number of hours to look back
        
        Returns:
            List of recent performance metrics
        """
        cutoff_time = datetime.now() - timedelta(hours=hours)
        return [m for m in self.metrics if m.start_time > cutoff_time]
    
    def clear_metrics(self) -> None:
        """Clear all stored metrics."""
        with self._lock:
            self.metrics.clear()
            self.component_stats.clear()


def performance_monitor_decorator(monitor: PerformanceMonitor, 
                                component: str, 
                                operation: Optional[str] = None):
    """
    Decorator for automatic performance monitoring.
    
    Args:
        monitor: PerformanceMonitor instance
        component: Component name
        operation: Operation name (uses function name if None)
    """
    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            op_name = operation or func.__name__
            
            # Extract input size if possible
            input_size = None
            if args and hasattr(args[0], '__len__'):
                try:
                    input_size = len(args[0])
                except (TypeError, AttributeError):
                    pass
            
            # Start monitoring
            op_id = monitor.start_operation(component, op_name)
            
            try:
                result = func(*args, **kwargs)
                
                # Extract output size if possible
                output_size = None
                if result is not None and hasattr(result, '__len__'):
                    try:
                        output_size = len(result)
                    except (TypeError, AttributeError):
                        pass
                
                # End monitoring with success
                monitor.end_operation(op_id, success=True, input_size=input_size, output_size=output_size)
                
                return result
                
            except Exception as e:
                # End monitoring with failure
                monitor.end_operation(op_id, success=False, input_size=input_size, error=str(e))
                raise
        
        return wrapper
    return decorator


class LogAggregator:
    """
    Log aggregation and analysis utilities.
    
    Provides tools for analyzing log files, extracting patterns,
    and generating reports from logged data.
    """
    
    def __init__(self, log_directory: str = "logs"):
        """
        Initialize log aggregator.
        
        Args:
            log_directory: Directory containing log files
        """
        self.log_directory = Path(log_directory)
    
    def parse_json_logs(self, log_file: str, hours: Optional[int] = None) -> pl.DataFrame:
        """
        Parse JSON log file into DataFrame.
        
        Args:
            log_file: Name of JSON log file
            hours: Optional number of hours to look back
        
        Returns:
            DataFrame with parsed log entries
        """
        log_path = self.log_directory / log_file
        
        if not log_path.exists():
            return pl.DataFrame()
        
        entries = []
        cutoff_time = None
        if hours:
            cutoff_time = datetime.now() - timedelta(hours=hours)
        
        try:
            with open(log_path, 'r') as f:
                for line in f:
                    try:
                        entry = json.loads(line.strip())
                        
                        # Filter by time if specified
                        if cutoff_time:
                            entry_time = datetime.fromisoformat(entry['timestamp'])
                            if entry_time < cutoff_time:
                                continue
                        
                        entries.append(entry)
                    except json.JSONDecodeError:
                        continue
        except FileNotFoundError:
            return pl.DataFrame()
        
        if not entries:
            return pl.DataFrame()
        
        df = pl.DataFrame(entries)
        df['timestamp'] = pl.col().str.strptime(pl.Datetime)(df['timestamp'])
        return df.sort_values('timestamp')
    
    def analyze_error_patterns(self, hours: int = 24) -> Dict[str, Any]:
        """
        Analyze error patterns from logs.
        
        Args:
            hours: Number of hours to analyze
        
        Returns:
            Dictionary with error analysis
        """
        # Parse error logs
        error_logs = []
        for log_file in self.log_directory.glob("*_structured.jsonl"):
            df = self.parse_json_logs(log_file.name, hours)
            if not df.empty:
                error_df = df[df['level'].isin(['ERROR', 'CRITICAL'])]
                error_logs.append(error_df)
        
        if not error_logs:
            return {'total_errors': 0}
        
        all_errors = pl.concat(error_logs, ignore_index=True)
        
        # Analyze patterns
        error_analysis = {
            'total_errors': len(all_errors),
            'error_by_level': all_errors['level'].value_counts().to_dict(),
            'error_by_logger': all_errors['logger'].value_counts().to_dict(),
            'error_by_hour': all_errors.set_index('timestamp').resample('H').size().to_dict(),
            'most_common_messages': all_errors['message'].value_counts().head(10).to_dict(),
            'time_range': {
                'start': all_errors['timestamp'].min().isoformat() if not all_errors.empty else None,
                'end': all_errors['timestamp'].max().isoformat() if not all_errors.empty else None
            }
        }
        
        return error_analysis
    
    def analyze_performance_trends(self, hours: int = 24) -> Dict[str, Any]:
        """
        Analyze performance trends from logs.
        
        Args:
            hours: Number of hours to analyze
        
        Returns:
            Dictionary with performance analysis
        """
        # Parse performance logs
        perf_logs = []
        for log_file in self.log_directory.glob("*_structured.jsonl"):
            df = self.parse_json_logs(log_file.name, hours)
            if not df.empty and 'performance_metric' in df.columns:
                perf_df = df[df['performance_metric'].notna()]
                perf_logs.append(perf_df)
        
        if not perf_logs:
            return {'total_operations': 0}
        
        all_perf = pl.concat(perf_logs, ignore_index=True)
        
        # Extract performance metrics
        perf_metrics = []
        for _, row in all_perf.iterrows():
            if isinstance(row['performance_metric'], dict):
                perf_metrics.append(row['performance_metric'])
        
        if not perf_metrics:
            return {'total_operations': 0}
        
        perf_df = pl.DataFrame(perf_metrics)
        
        # Analyze trends
        performance_analysis = {
            'total_operations': len(perf_df),
            'success_rate': perf_df['success'].mean() if 'success' in perf_df.columns else None,
            'avg_duration': perf_df['duration_seconds'].mean() if 'duration_seconds' in perf_df.columns else None,
            'duration_percentiles': perf_df['duration_seconds'].quantile([0.5, 0.9, 0.95, 0.99]).to_dict() if 'duration_seconds' in perf_df.columns else {},
            'operations_by_component': perf_df['component'].value_counts().to_dict() if 'component' in perf_df.columns else {},
            'slowest_operations': perf_df.nlargest(10, 'duration_seconds')[['component', 'operation', 'duration_seconds']].to_dict('records') if 'duration_seconds' in perf_df.columns else []
        }
        
        return performance_analysis
    
    def generate_log_report(self, hours: int = 24, save_path: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate comprehensive log analysis report.
        
        Args:
            hours: Number of hours to analyze
            save_path: Optional path to save report
        
        Returns:
            Dictionary with comprehensive log analysis
        """
        report = {
            'report_timestamp': datetime.now().isoformat(),
            'analysis_period_hours': hours,
            'error_analysis': self.analyze_error_patterns(hours),
            'performance_analysis': self.analyze_performance_trends(hours),
            'log_files_analyzed': [f.name for f in self.log_directory.glob("*.log*")]
        }
        
        # Save report if path provided
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w') as f:
                json.dump(report, f, indent=2, default=str)
        
        return report


# Utility functions for logging setup

def setup_component_logger(component_name: str, 
                          log_directory: str = "logs",
                          log_level: str = "INFO") -> StructuredLogger:
    """
    Setup a logger for a specific component.
    
    Args:
        component_name: Name of the component
        log_directory: Directory for log files
        log_level: Logging level
    
    Returns:
        Configured StructuredLogger instance
    """
    return StructuredLogger(
        name=component_name,
        log_directory=log_directory,
        log_level=log_level,
        enable_console=True,
        enable_file=True,
        enable_json=True
    )


def setup_system_monitoring(log_directory: str = "logs") -> Tuple[Dict[str, StructuredLogger], PerformanceMonitor]:
    """
    Setup comprehensive system monitoring.
    
    Args:
        log_directory: Directory for log files
    
    Returns:
        Tuple of (component_loggers, performance_monitor)
    """
    # Create loggers for each component
    components = [
        'pipeline',
        'feature_engineering', 
        'prediction_model',
        'leverage_optimizer',
        'backtester',
        'scorer'
    ]
    
    loggers = {}
    for component in components:
        loggers[component] = setup_component_logger(component, log_directory)
    
    # Create performance monitor
    performance_monitor = PerformanceMonitor(loggers['pipeline'])
    
    return loggers, performance_monitor


def create_monitoring_report(log_directory: str = "logs", 
                           hours: int = 24,
                           save_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Create comprehensive monitoring report.
    
    Args:
        log_directory: Directory containing log files
        hours: Number of hours to analyze
        save_path: Optional path to save report
    
    Returns:
        Dictionary with monitoring report
    """
    aggregator = LogAggregator(log_directory)
    return aggregator.generate_log_report(hours, save_path)