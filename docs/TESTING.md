# Hull Tactical System - Testing Guide

This document describes the comprehensive testing system for the Hull Tactical Market Prediction submission interface.

## Overview

The testing system provides local validation and simulation capabilities to ensure your submission works correctly before deploying to Kaggle. It includes:

- **Local Gateway Simulation**: Simulates the Kaggle inference server environment
- **Submission Format Validation**: Validates submission files against competition requirements
- **Performance Monitoring**: Tracks prediction latency and resource usage
- **Integration Testing**: Tests component integration and workflow

## Quick Start

### Run All Tests

```bash
# Run comprehensive testing
./scripts/run_local_tests.sh
```

### Run Specific Tests

```bash
# Run only validation tests
python3 scripts/test_submission_system.py --skip-gateway --skip-integration

# Run only gateway simulation tests
python3 scripts/test_submission_system.py --skip-validation --skip-integration

# Run only integration tests
python3 scripts/test_submission_system.py --skip-validation --skip-gateway
```

## Testing Components

### 1. Local Gateway Simulation (`src/local_gateway.py`)

Simulates the Kaggle inference server environment for local testing.

**Features:**
- Mock prediction requests with configurable batch sizes
- Performance monitoring (latency, memory usage)
- Timeout and resource limit enforcement
- Stress testing capabilities
- Batch processing simulation

**Usage:**
```python
from src.local_gateway import LocalGatewaySimulator

# Initialize simulator
simulator = LocalGatewaySimulator(
    test_data_path="data/test.csv",
    timeout_seconds=300,
    enable_monitoring=True
)

# Register your prediction function
simulator.register_prediction_function(your_predict_function)

# Run simulation
result = simulator.simulate_prediction_request(batch_size=1000)
```

### 2. Submission Validator (`src/submission_validator.py`)

Validates submission files for format compliance and content quality.

**Validation Checks:**
- Required columns (`row_id`, `target`)
- Data types and formats
- Value ranges (0.0 ≤ target ≤ 2.0)
- Missing and infinite values
- File size limits
- Cross-validation with test data

**Usage:**
```python
from src.submission_validator import validate_submission_format

# Quick validation
result = validate_submission_format("submission.csv", strict=True)

# Detailed validation with test data cross-check
result = validate_submission_format(
    "submission.csv", 
    test_data_path="test.csv"
)
```

### 3. Comprehensive Testing Script (`scripts/test_submission_system.py`)

Orchestrates all testing components for end-to-end validation.

**Test Scenarios:**
- Basic functionality testing
- Batch size performance analysis
- Stress testing with multiple requests
- Integration testing between components
- Mock prediction pipeline validation

## Test Reports

The testing system generates detailed reports in JSON format:

### Validation Report (`validation_report.json`)
```json
{
  "timestamp": "2024-01-01T12:00:00",
  "submissions": {
    "submission.csv": {
      "all_valid": true,
      "errors": [],
      "warnings": [],
      "format_checks": {...},
      "content_checks": {...}
    }
  },
  "summary": {
    "total_submissions": 1,
    "valid_submissions": 1,
    "validation_pass_rate": 1.0
  },
  "recommendations": [...]
}
```

### Gateway Performance Report (`gateway_performance.json`)
```json
{
  "summary": {
    "total_requests": 10,
    "successful_requests": 10,
    "success_rate": 1.0,
    "avg_response_time": 2.5,
    "timeout_rate": 0.0
  },
  "performance_over_time": [...],
  "recommendations": [...]
}
```

### Final Test Report (`final_test_report.json`)
```json
{
  "summary": {
    "validation_tests_passed": true,
    "gateway_tests_passed": true,
    "integration_tests_passed": true,
    "overall_success": true,
    "ready_for_deployment": true
  },
  "recommendations": [
    "System appears ready for Kaggle submission",
    "Train and save actual models before deployment"
  ]
}
```

## Testing Your Submission

### 1. Prepare Your Environment

Ensure you have the required dependencies:
```bash
pip install pandas numpy scipy polars scikit-learn
```

### 2. Test Submission Format

Create and validate a submission file:
```python
from src.submission_validator import create_submission_template, validate_submission_format

# Create template
template = create_submission_template(
    row_ids=range(1000),
    default_target=1.0,
    save_path="my_submission.csv"
)

# Validate
result = validate_submission_format("my_submission.csv")
print(f"Valid: {result['all_valid']}")
```

### 3. Test Prediction Function

Test your prediction function with the local gateway:
```python
from src.local_gateway import run_comprehensive_validation

# Your prediction function
def my_predict_function(test_df, sample_prediction_df):
    # Your prediction logic here
    predictions = your_model.predict(test_df)
    return pd.DataFrame({
        'row_id': test_df['row_id'],
        'target': predictions
    })

# Run comprehensive validation
results = run_comprehensive_validation(
    prediction_function=my_predict_function,
    test_data_path="data/test.csv",
    models_path="models/",
    report_path="validation_report.json"
)
```

### 4. Performance Testing

Test performance characteristics:
```python
from src.local_gateway import LocalGatewaySimulator

simulator = LocalGatewaySimulator("data/test.csv")
simulator.register_prediction_function(my_predict_function)

# Batch size testing
batch_results = simulator.run_batch_simulation(
    batch_sizes=[100, 500, 1000, 2000],
    n_trials=3
)

# Stress testing
stress_results = simulator.run_stress_test(
    duration_minutes=5,
    requests_per_minute=10
)
```

## Common Issues and Solutions

### Validation Failures

**Issue**: "Found X target values outside [0.0, 2.0] range"
**Solution**: Ensure all predictions are clipped to valid range:
```python
predictions = np.clip(predictions, 0.0, 2.0)
```

**Issue**: "Found X missing values in target column"
**Solution**: Handle missing predictions:
```python
predictions = np.nan_to_num(predictions, nan=1.0)
```

### Performance Issues

**Issue**: Prediction timeout
**Solution**: Optimize model inference or reduce batch size

**Issue**: High memory usage
**Solution**: Use more efficient data structures or batch processing

### Integration Issues

**Issue**: Model loading failures
**Solution**: Ensure models are saved correctly and paths are valid

**Issue**: Feature preprocessing errors
**Solution**: Validate feature engineering pipeline with test data

## Best Practices

### 1. Test Early and Often
- Run validation tests during development
- Test with different data sizes and formats
- Validate performance regularly

### 2. Use Realistic Test Data
- Create test data that matches competition format
- Include edge cases and boundary conditions
- Test with various batch sizes

### 3. Monitor Performance
- Track prediction latency over time
- Monitor memory usage patterns
- Test under stress conditions

### 4. Validate Thoroughly
- Check submission format compliance
- Validate prediction ranges and constraints
- Cross-validate with test data when available

### 5. Document Issues
- Keep track of validation failures
- Document performance characteristics
- Note any workarounds or limitations

## Troubleshooting

### Common Error Messages

**"Prediction model not found"**
- Ensure model files exist in the models/ directory
- Check file paths and naming conventions

**"Feature preprocessing failed"**
- Validate input data format
- Check for missing or invalid feature columns

**"Timeout exceeded"**
- Optimize prediction pipeline
- Consider reducing batch size or model complexity

**"Memory limit exceeded"**
- Use more efficient data processing
- Implement batch processing for large datasets

### Getting Help

1. Check the test reports for detailed error information
2. Review the validation warnings and recommendations
3. Ensure all dependencies are installed correctly
4. Verify that your prediction function matches the expected interface

## Integration with Kaggle

The testing system is designed to closely simulate the Kaggle environment:

- **Timeout Limits**: Tests enforce 5-minute prediction limits
- **Memory Constraints**: Monitors memory usage patterns
- **Format Requirements**: Validates exact submission format
- **Performance Characteristics**: Tests realistic batch sizes

After passing all local tests, your submission should work correctly in the Kaggle environment.