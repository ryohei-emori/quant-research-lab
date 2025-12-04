"""
Feature Engineering component for the Hull Tactical System.

This module provides systematic feature creation and management:
- FeatureEngineering class for feature creation and transformation
- Feature versioning and storage system
- Feature validation and quality checking functions
- Support for both batch and streaming feature computation

Requirements addressed: 7.1, 7.2, 7.5
"""

import os
import json
import hashlib
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Callable
import polars as pl
import numpy as np
from dataclasses import dataclass, asdict

# Use absolute imports (PYTHONPATH=/workspace/src)
from utils.validation import ValidationError, DataIntegrityError, validate_not_none
from utils.data_models import validate_polars_dataframe
from framework.interfaces import registry
import plugins  # Auto-register plugins


@dataclass
class FeatureMetadata:
    """Metadata for feature versions and schemas."""
    
    version: str
    created_at: datetime
    feature_names: List[str]
    feature_count: int
    row_count: int
    schema_hash: str
    description: Optional[str] = None
    source_columns: Optional[List[str]] = None
    transformations: Optional[List[str]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata to dictionary for JSON serialization."""
        data = asdict(self)
        data['created_at'] = self.created_at.isoformat()
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'FeatureMetadata':
        """Create metadata from dictionary."""
        data = data.copy()
        data['created_at'] = datetime.fromisoformat(data['created_at'])
        return cls(**data)


class FeatureEngineering:
    """
    Feature engineering component for systematic feature creation and management.
    
    Provides feature creation, versioning, storage, and validation capabilities
    with support for both batch and streaming computation.
    """
    
    def __init__(self, 
                 transformations: Optional[List[str]] = None,
                 feature_store_path: str = "data/features",
                 metadata_path: str = "data/features/metadata"):
        """
        Initialize FeatureEngineering component.
        
        Args:
            transformations: List of transformation plugins to use
            feature_store_path: Path to store feature files
            metadata_path: Path to store feature metadata
        """
        # Validate transformations are available via plugins
        self.transformations = transformations or ['returns', 'volatility']
        available_transforms = registry.list_transforms()
        
        for transform in self.transformations:
            if transform not in available_transforms:
                raise ValidationError(f"Transform '{transform}' not available. "
                                    f"Available: {available_transforms}")
        
        self.transform_plugins = [registry.get_transform(t) for t in self.transformations]
        
        self.feature_store_path = Path(feature_store_path)
        self.metadata_path = Path(metadata_path)
        
        # Create directories if they don't exist
        self.feature_store_path.mkdir(parents=True, exist_ok=True)
        self.metadata_path.mkdir(parents=True, exist_ok=True)
        
        # Registry of feature transformation functions
        self._transformations: Dict[str, Callable] = {}
        self._register_default_transformations()
    
    def _register_default_transformations(self) -> None:
        """Register default feature transformation functions."""
        
        def returns_features(df: pl.DataFrame) -> pl.DataFrame:
            """Create return-based features."""
            if 'close' not in df.columns:
                return pl.DataFrame()
            
            return df.select([
                pl.col('close').pct_change().alias('return_1d'),
                pl.col('close').pct_change(n=5).alias('return_5d'),
                pl.col('close').pct_change(n=20).alias('return_20d')
            ])
        
        def volatility_features(df: pl.DataFrame) -> pl.DataFrame:
            """Create volatility-based features."""
            if 'close' not in df.columns:
                return pl.DataFrame()
            
            return df.select([
                pl.col('close').pct_change().rolling_std(window_size=5).alias('volatility_5d'),
                pl.col('close').pct_change().rolling_std(window_size=20).alias('volatility_20d'),
                pl.col('close').pct_change().rolling_std(window_size=60).alias('volatility_60d')
            ])
        
        def momentum_features(df: pl.DataFrame) -> pl.DataFrame:
            """Create momentum-based features."""
            if 'close' not in df.columns:
                return pl.DataFrame()
            
            return df.select([
                pl.col('close').rolling_mean(window_size=5).alias('ma_5'),
                pl.col('close').rolling_mean(window_size=20).alias('ma_20'),
                pl.col('close').rolling_mean(window_size=60).alias('ma_60')
            ]).with_columns([
                (pl.col('close') / pl.col('ma_5')).alias('price_to_ma_5'),
                (pl.col('close') / pl.col('ma_20')).alias('price_to_ma_20'),
                (pl.col('close') / pl.col('ma_60')).alias('price_to_ma_60')
            ])
        
        def technical_features(df: pl.DataFrame) -> pl.DataFrame:
            """Create technical indicator features."""
            required_cols = ['high', 'low', 'close']
            if not all(col in df.columns for col in required_cols):
                return pl.DataFrame()
            
            # RSI approximation
            returns = df.select(pl.col('close').pct_change().alias('returns'))
            
            rsi_data = returns.with_columns([
                pl.when(pl.col('returns') > 0).then(pl.col('returns')).otherwise(0).alias('gains'),
                pl.when(pl.col('returns') < 0).then(-pl.col('returns')).otherwise(0).alias('losses')
            ]).with_columns([
                pl.col('gains').rolling_mean(window_size=14).alias('avg_gains'),
                pl.col('losses').rolling_mean(window_size=14).alias('avg_losses')
            ]).with_columns([
                (100 - (100 / (1 + pl.col('avg_gains') / pl.col('avg_losses')))).alias('rsi')
            ])
            
            # Bollinger Bands
            bb_data = df.select([
                pl.col('close').rolling_mean(window_size=20).alias('ma_20'),
                pl.col('close').rolling_std(window_size=20).alias('std_20'),
                pl.col('close')
            ]).with_columns([
                (pl.col('ma_20') + 2 * pl.col('std_20')).alias('bb_upper'),
                (pl.col('ma_20') - 2 * pl.col('std_20')).alias('bb_lower')
            ]).with_columns([
                ((pl.col('close') - pl.col('bb_lower')) / (pl.col('bb_upper') - pl.col('bb_lower'))).alias('bb_position')
            ])
            
            return pl.concat([rsi_data.select('rsi'), bb_data.select(['bb_upper', 'bb_lower', 'bb_position'])], how='horizontal')
        
        # Register transformations
        self._transformations.update({
            'returns': returns_features,
            'volatility': volatility_features,
            'momentum': momentum_features,
            'technical': technical_features
        })
    
    def register_transformation(self, name: str, func: Callable[[pl.DataFrame], pl.DataFrame]) -> None:
        """
        Register a custom feature transformation function.
        
        Args:
            name: Name of the transformation
            func: Function that takes DataFrame and returns DataFrame with new features
        """
        if not callable(func):
            raise ValidationError(f"Transformation function must be callable, got {type(func)}")
        
        self._transformations[name] = func
    
    def create_features(self, 
                       raw_data: pl.DataFrame,
                       transformations: Optional[List[str]] = None,
                       custom_transformations: Optional[Dict[str, Callable]] = None,
                       skip_validation: bool = False) -> pl.DataFrame:
        """
        Create features from raw market data.
        
        Args:
            raw_data: Raw market data Polars DataFrame
            transformations: List of transformation names to apply
            custom_transformations: Dictionary of custom transformation functions
        
        Returns:
            Polars DataFrame with engineered features
        
        Raises:
            ValidationError: If input data is invalid
            DataIntegrityError: If feature creation fails
        """
        # Validate input data
        if raw_data is None:
            raise ValidationError("raw_data cannot be None")
        validate_polars_dataframe(raw_data, [], min_rows=1, field_name="raw_data")
        
        if transformations is None:
            transformations = ['returns', 'volatility', 'momentum', 'technical']
        
        # Register any custom transformations temporarily
        if custom_transformations:
            for name, func in custom_transformations.items():
                self.register_transformation(name, func)
        
        try:
            # Start with a copy of the raw data
            features_df = raw_data.clone()
            
            # Apply each transformation
            for transform_name in transformations:
                if transform_name not in self._transformations:
                    raise ValidationError(f"Unknown transformation: {transform_name}")
                
                try:
                    transform_func = self._transformations[transform_name]
                    new_features = transform_func(raw_data)
                    
                    # Merge new features with existing ones
                    if not new_features.is_empty():
                        features_df = pl.concat([features_df, new_features], how='horizontal')
                
                except Exception as e:
                    raise DataIntegrityError(f"Failed to apply transformation '{transform_name}': {e}")
            
            # Validate created features (unless skipped)
            if not skip_validation:
                self.validate_features(features_df)
            else:
                print("Warning: Feature validation skipped")
            
            return features_df
        
        except Exception as e:
            raise DataIntegrityError(f"Feature creation failed: {e}")
    
    def validate_features(self, features: pl.DataFrame) -> bool:
        """
        Validate feature quality and completeness.
        
        Args:
            features: Polars DataFrame with features to validate
        
        Returns:
            True if features are valid
        
        Raises:
            ValidationError: If features are invalid
        """
        if features is None:
            raise ValidationError("features cannot be None")
        
        if not isinstance(features, pl.DataFrame):
            raise ValidationError("Features must be a Polars DataFrame")
        
        if features.is_empty():
            raise ValidationError("Features DataFrame cannot be empty")
        
        # Define metadata columns that should be excluded from feature validation
        metadata_columns = [
            'date', 'timestamp', 'risk_free_rate', 'forward_returns', 
            'target', 'row_id', 'time_id'
        ]
        
        # Get actual feature columns (exclude metadata)
        feature_columns = [col for col in features.columns if col not in metadata_columns]
        
        # Check for completely missing feature columns
        null_columns = []
        for col in feature_columns:
            if features[col].null_count() == features.height:
                null_columns.append(col)
        
        if null_columns:
            raise ValidationError(f"Feature columns contain completely null data: {null_columns}")
        
        # Check for excessive missing values (>50% missing) in feature columns only
        high_missing = []
        for col in feature_columns:
            null_pct = features[col].null_count() / features.height
            if null_pct > 0.5:
                high_missing.append(col)
        
        if high_missing:
            raise ValidationError(f"Feature columns have >50% missing values: {high_missing}")
        
        # Check for infinite values and constant features in feature columns only
        numeric_feature_cols = [col for col in feature_columns if features[col].dtype in [pl.Float32, pl.Float64, pl.Int32, pl.Int64]]
        
        for col in numeric_feature_cols:
            col_data = features[col].to_numpy()
            
            # Check for infinite values
            if np.any(np.isinf(col_data)):
                raise ValidationError(f"Feature '{col}' contains infinite values")
            
            # Check for constant features (no variation)
            # Since we're only checking feature columns now, warn about constants
            if len(np.unique(col_data[~np.isnan(col_data)])) <= 1:
                print(f"Warning: Feature '{col}' has no variation (constant values)")
        
        return True
    
    def _calculate_schema_hash(self, features: pl.DataFrame) -> str:
        """
        Calculate hash of feature schema for version tracking.
        
        Args:
            features: DataFrame with features
        
        Returns:
            SHA256 hash of the schema
        """
        # Create schema representation
        schema_info = {
            'columns': sorted(features.columns),
            'dtypes': {col: str(dtype) for col, dtype in zip(features.columns, features.dtypes)}
        }
        
        # Calculate hash
        schema_str = json.dumps(schema_info, sort_keys=True)
        return hashlib.sha256(schema_str.encode()).hexdigest()[:16]
    
    def _create_metadata(self, 
                        features: pl.DataFrame, 
                        version: str,
                        description: Optional[str] = None,
                        source_columns: Optional[List[str]] = None,
                        transformations: Optional[List[str]] = None) -> FeatureMetadata:
        """
        Create metadata for feature version.
        
        Args:
            features: DataFrame with features
            version: Version identifier
            description: Optional description
            source_columns: List of source column names
            transformations: List of applied transformations
        
        Returns:
            FeatureMetadata object
        """
        return FeatureMetadata(
            version=version,
            created_at=datetime.now(),
            feature_names=features.columns,
            feature_count=len(features.columns),
            row_count=len(features),
            schema_hash=self._calculate_schema_hash(features),
            description=description,
            source_columns=source_columns,
            transformations=transformations
        )
    
    def save_features(self, 
                     features: pl.DataFrame, 
                     version: str,
                     description: Optional[str] = None,
                     source_columns: Optional[List[str]] = None,
                     transformations: Optional[List[str]] = None,
                     format: str = 'parquet') -> str:
        """
        Save features to disk with versioning and metadata.
        
        Args:
            features: DataFrame with features to save
            version: Version identifier for the features
            description: Optional description of the features
            source_columns: List of source column names used to create features
            transformations: List of transformations applied
            format: File format ('parquet' or 'csv')
        
        Returns:
            Path to saved feature file
        
        Raises:
            ValidationError: If features are invalid
            IOError: If saving fails
        """
        # Validate features before saving
        self.validate_features(features)
        
        if not version:
            raise ValidationError("Version cannot be empty")
        
        # Create metadata
        metadata = self._create_metadata(
            features, version, description, source_columns, transformations
        )
        
        # Determine file paths
        if format.lower() == 'parquet':
            feature_file = self.feature_store_path / f"{version}_features.parquet"
        elif format.lower() == 'csv':
            feature_file = self.feature_store_path / f"{version}_features.csv"
        else:
            raise ValidationError(f"Unsupported format: {format}")
        
        metadata_file = self.metadata_path / f"{version}_metadata.json"
        
        try:
            # Save features
            if format.lower() == 'parquet':
                features.write_parquet(feature_file)
            else:
                features.write_csv(feature_file)
            
            # Save metadata
            with open(metadata_file, 'w') as f:
                json.dump(metadata.to_dict(), f, indent=2)
            
            return str(feature_file)
        
        except Exception as e:
            # Clean up partial files if save failed
            if feature_file.exists():
                feature_file.unlink()
            if metadata_file.exists():
                metadata_file.unlink()
            
            raise IOError(f"Failed to save features version '{version}': {e}")
    
    def load_features(self, version: str) -> pl.DataFrame:
        """
        Load features from disk by version.
        
        Args:
            version: Version identifier of features to load
        
        Returns:
            DataFrame with loaded features
        
        Raises:
            ValidationError: If version doesn't exist
            IOError: If loading fails
        """
        if not version:
            raise ValidationError("Version cannot be empty")
        
        # Try to find feature file (check both parquet and csv)
        parquet_file = self.feature_store_path / f"{version}_features.parquet"
        csv_file = self.feature_store_path / f"{version}_features.csv"
        
        feature_file = None
        if parquet_file.exists():
            feature_file = parquet_file
        elif csv_file.exists():
            feature_file = csv_file
        else:
            raise ValidationError(f"Features version '{version}' not found")
        
        try:
            # Load features
            if feature_file.suffix == '.parquet':
                features = pl.read_parquet(feature_file)
            else:
                features = pl.read_csv(feature_file)
            
            # Validate loaded features
            self.validate_features(features)
            
            return features
        
        except Exception as e:
            raise IOError(f"Failed to load features version '{version}': {e}")
    
    def load_metadata(self, version: str) -> FeatureMetadata:
        """
        Load feature metadata by version.
        
        Args:
            version: Version identifier
        
        Returns:
            FeatureMetadata object
        
        Raises:
            ValidationError: If version doesn't exist
            IOError: If loading fails
        """
        if not version:
            raise ValidationError("Version cannot be empty")
        
        metadata_file = self.metadata_path / f"{version}_metadata.json"
        
        if not metadata_file.exists():
            raise ValidationError(f"Metadata for version '{version}' not found")
        
        try:
            with open(metadata_file, 'r') as f:
                metadata_dict = json.load(f)
            
            return FeatureMetadata.from_dict(metadata_dict)
        
        except Exception as e:
            raise IOError(f"Failed to load metadata for version '{version}': {e}")
    
    def list_versions(self) -> List[str]:
        """
        List all available feature versions.
        
        Returns:
            List of version identifiers
        """
        versions = set()
        
        # Scan feature store for feature files
        for file_path in self.feature_store_path.glob("*_features.*"):
            version = file_path.stem.replace("_features", "")
            versions.add(version)
        
        return sorted(list(versions))
    
    def delete_version(self, version: str) -> None:
        """
        Delete a feature version and its metadata.
        
        Args:
            version: Version identifier to delete
        
        Raises:
            ValidationError: If version doesn't exist
            IOError: If deletion fails
        """
        if not version:
            raise ValidationError("Version cannot be empty")
        
        # Find all files for this version
        feature_files = list(self.feature_store_path.glob(f"{version}_features.*"))
        metadata_file = self.metadata_path / f"{version}_metadata.json"
        
        if not feature_files and not metadata_file.exists():
            raise ValidationError(f"Version '{version}' not found")
        
        try:
            # Delete feature files
            for file_path in feature_files:
                file_path.unlink()
            
            # Delete metadata file
            if metadata_file.exists():
                metadata_file.unlink()
        
        except Exception as e:
            raise IOError(f"Failed to delete version '{version}': {e}")
    
    def check_compatibility(self, version1: str, version2: str) -> Dict[str, Any]:
        """
        Check backward compatibility between two feature versions.
        
        Args:
            version1: First version identifier
            version2: Second version identifier
        
        Returns:
            Dictionary with compatibility information
        
        Raises:
            ValidationError: If versions don't exist
        """
        metadata1 = self.load_metadata(version1)
        metadata2 = self.load_metadata(version2)
        
        # Compare schemas
        common_features = set(metadata1.feature_names) & set(metadata2.feature_names)
        added_features = set(metadata2.feature_names) - set(metadata1.feature_names)
        removed_features = set(metadata1.feature_names) - set(metadata2.feature_names)
        
        compatibility = {
            'compatible': len(removed_features) == 0,  # Compatible if no features removed
            'schema_hash_match': metadata1.schema_hash == metadata2.schema_hash,
            'common_features': sorted(list(common_features)),
            'added_features': sorted(list(added_features)),
            'removed_features': sorted(list(removed_features)),
            'feature_count_change': metadata2.feature_count - metadata1.feature_count
        }
        
        return compatibility
    
    def get_version_info(self, version: str) -> Dict[str, Any]:
        """
        Get comprehensive information about a feature version.
        
        Args:
            version: Version identifier
        
        Returns:
            Dictionary with version information
        
        Raises:
            ValidationError: If version doesn't exist
        """
        metadata = self.load_metadata(version)
        
        # Check if feature file exists and get file info
        parquet_file = self.feature_store_path / f"{version}_features.parquet"
        csv_file = self.feature_store_path / f"{version}_features.csv"
        
        file_info = {}
        if parquet_file.exists():
            file_info = {
                'file_path': str(parquet_file),
                'file_size': parquet_file.stat().st_size,
                'format': 'parquet'
            }
        elif csv_file.exists():
            file_info = {
                'file_path': str(csv_file),
                'file_size': csv_file.stat().st_size,
                'format': 'csv'
            }
        
        return {
            'version': version,
            'metadata': metadata.to_dict(),
            'file_info': file_info
        }
    
    def create_streaming_features(self, 
                                 raw_data_row: Union[pl.Series, Dict[str, Any]],
                                 transformations: Optional[List[str]] = None,
                                 window_data: Optional[pl.DataFrame] = None) -> Dict[str, float]:
        """
        Create features for a single data point (streaming mode).
        
        Args:
            raw_data_row: Single row of raw data as Series or dict
            transformations: List of transformation names to apply
            window_data: Historical data window for rolling calculations
        
        Returns:
            Dictionary of feature name to value mappings
        
        Raises:
            ValidationError: If input data is invalid
        """
        if isinstance(raw_data_row, dict):
            raw_data_row = pl.Series(raw_data_row)
        
        validate_not_none(raw_data_row, "raw_data_row")
        
        if transformations is None:
            transformations = ['returns', 'volatility', 'momentum', 'technical']
        
        # Create a minimal DataFrame for transformation functions
        if window_data is not None:
            # Append current row to window data
            current_df = pl.concat([window_data, raw_data_row.to_frame().T], ignore_index=True)
        else:
            # Use only current row (limited features possible)
            current_df = raw_data_row.to_frame().T
        
        try:
            features = {}
            
            # Apply transformations and extract last row (current features)
            for transform_name in transformations:
                if transform_name not in self._transformations:
                    continue  # Skip unknown transformations in streaming mode
                
                try:
                    transform_func = self._transformations[transform_name]
                    transform_result = transform_func(current_df)
                    
                    if not transform_result.empty:
                        # Get features for the last row (current data point)
                        last_row = transform_result.iloc[-1]
                        for col, value in last_row.items():
                            if pl.is_not_null(value) and np.isfinite(value):
                                features[col] = float(value)
                
                except Exception:
                    # Skip failed transformations in streaming mode
                    continue
            
            return features
        
        except Exception as e:
            raise ValidationError(f"Streaming feature creation failed: {e}")


# Utility functions for feature engineering

def load_raw_data(file_path: str, 
                  date_column: str = 'date',
                  parse_dates: bool = True) -> pl.DataFrame:
    """
    Load raw market data from file.
    
    Args:
        file_path: Path to data file
        date_column: Name of date column
        parse_dates: Whether to parse dates
    
    Returns:
        DataFrame with loaded data
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Data file not found: {file_path}")
    
    try:
        if file_path.suffix.lower() == '.parquet':
            df = pl.read_parquet(file_path)
        elif file_path.suffix.lower() == '.csv':
            df = pl.read_csv(file_path)
        else:
            raise ValidationError(f"Unsupported file format: {file_path.suffix}")
        
        # Parse dates if requested
        if parse_dates and date_column in df.columns:
            df = df.with_columns([
                pl.col(date_column).str.strptime(pl.Datetime, format=None, strict=False).alias(date_column)
            ])
            # Note: Polars doesn't have set_index, but we can sort by date if needed
        
        return df
    
    except Exception as e:
        raise IOError(f"Failed to load data from {file_path}: {e}")


def create_feature_pipeline(transformations: List[str], 
                           custom_transformations: Optional[Dict[str, Callable]] = None) -> FeatureEngineering:
    """
    Create a configured FeatureEngineering pipeline.
    
    Args:
        transformations: List of default transformations to use
        custom_transformations: Optional custom transformation functions
    
    Returns:
        Configured FeatureEngineering instance
    """
    fe = FeatureEngineering()
    
    # Register custom transformations
    if custom_transformations:
        for name, func in custom_transformations.items():
            fe.register_transformation(name, func)
    
    return fe


def validate_feature_schema(features: pl.DataFrame, 
                           expected_columns: List[str],
                           allow_extra: bool = True) -> bool:
    """
    Validate that features match expected schema.
    
    Args:
        features: DataFrame with features
        expected_columns: List of expected column names
        allow_extra: Whether to allow extra columns beyond expected
    
    Returns:
        True if schema is valid
    
    Raises:
        ValidationError: If schema doesn't match
    """
    validate_not_none(features, "features")
    
    missing_columns = [col for col in expected_columns if col not in features.columns]
    if missing_columns:
        raise ValidationError(f"Missing expected columns: {missing_columns}")
    
    if not allow_extra:
        extra_columns = [col for col in features.columns if col not in expected_columns]
        if extra_columns:
            raise ValidationError(f"Unexpected columns found: {extra_columns}")
    
    return True