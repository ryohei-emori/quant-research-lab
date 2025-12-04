# Generalized Hull Tactical Competition System

A high-performance, containerized research platform for building and backtesting trading strategies, using the Kaggle Hull Tactical Market Prediction competition as a reference dataset.
Powered by Polars for fast, scalable feature engineering and model training, the system is designed to be reusable across a wide range of market prediction problems.

## Project Structure

```
hulltact/
├── 📁 data/                           # Raw and processed data
│   ├── features/                      # Processed features by version (Parquet format)
│   ├── train.csv                      # Raw training data (add manually)
│   └── test.csv                       # Raw test data (add manually)
├── 📁 models/                         # Trained models and metadata
│   └── metadata/                      # Model configurations and versioning
├── 📁 src/                           # Core source code (Polars-optimized)
│   ├── __init__.py                   # Package initialization
│   ├── validation.py                 # Validation utilities and custom exceptions
│   ├── data_models.py               # Core data structures with validation
│   ├── feature_engineering.py       # High-performance feature creation
│   ├── prediction_model.py          # ML models with multiple algorithms
│   ├── leverage_optimizer.py        # Position optimization (0-2 range)
│   ├── backtester.py               # Time-series simulation engine
│   ├── scorer.py                   # Official competition scoring
│   ├── pipeline.py                 # End-to-end integrated pipeline
│   ├── error_handling.py           # Comprehensive error handling
│   └── logging_system.py           # Advanced logging and monitoring
├── 📁 notebooks/                     # Jupyter notebooks for research
│   ├── experiments.ipynb           # Complete experiment workflow (MAIN)
│   ├── train_model.ipynb           # Model training example
│   ├── backtest.ipynb              # Backtesting example
│   └── submission.ipynb            # Submission example
├── 📁 examples/                      # Usage examples and demos
│   ├── scorer_integration_example.py
│   └── pipeline_integration_example.py
├── 📁 config/                        # Configuration management
│   └── example_config.json         # Sample pipeline configuration
├── 📁 docs/                          # Comprehensive documentation
│   ├── INTEGRATION.md              # System integration guide
│   └── TESTING.md                  # Testing strategies
├── 📁 docker/                        # Container configurations
│   ├── Dockerfile.dev              # Development environment
│   └── Dockerfile.prod             # Production/submission environment
├── 📄 requirements.txt               # Python dependencies
├── 📄 requirements-prod.txt          # Production dependencies
├── 📄 docker-compose.yml            # Multi-container orchestration
└── 📄 README.md                     # This file
```

## Quick Start

### 🚀 Running Experiments with Real Data

1. **Download Competition Data:**
   ```bash
   bash tools/download_data.sh
   ```

2. **Run Complete Experiment:**
   ```bash
   jupyter lab notebooks/experiments.ipynb
   ```
   
   The `experiments.ipynb` notebook provides a complete workflow:
   - Data loading and validation
   - Feature engineering
   - Ensemble model training
   - Backtesting and evaluation
   - Submission generation
   
   Results are saved to `models/experiments/exp_YYYYMMDD_HHMMSS/`

### Development Environment

1. **Start development environment:**
   ```bash
   docker-compose up dev
   ```

2. **Access Jupyter Lab:**
   Open http://localhost:8888 in your browser

3. **Stop environment:**
   ```bash
   docker-compose down
   ```

### Production Environment

1. **Build and run production container:**
   ```bash
   docker-compose --profile production up prod
   ```

### Local Development (without Docker)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set Python path:**
   ```bash
   export PYTHONPATH=$PWD/src
   ```

3. **Start Jupyter Lab:**
   ```bash
   jupyter lab
   ```

## 🚀 System Components

### Component Workflow & Data Flow

```mermaid
flowchart LR
    RawData[("📥 Raw Data<br/>CSV/Parquet")]
    
    subgraph Pipeline["🔄 Pipeline"]
        Config["⚙️ Config"]
        Factory["🏭 Factory"]
    end
    
    subgraph Core["🎯 Core Processing"]
        FE["🔧 Feature<br/>Engineering"]
        PM["🤖 Prediction<br/>Model"]
        Ensemble["🎯 Model<br/>Ensemble"]
        LO["⚖️ Leverage<br/>Optimizer"]
        BT["📊 Backtest<br/>Simulator"]
        Scorer["🎯 Sharpe<br/>Scorer"]
    end
    
    subgraph Plugins["🔌 Plugins"]
        direction TB
        AlgoP["Algorithms"]
        TransP["Transforms"]
        EnsP["Ensemble"]
        OptP["Optimizers"]
        ScoreP["Scorers"]
    end
    
    subgraph Infra["🛡️ Infrastructure"]
        direction TB
        Logger["📝 Logger"]
        ErrH["🛡️ Error<br/>Handler"]
        Valid["🔍 Validator"]
    end
    
    Output[("📤 Output<br/>Features/Models<br/>Results/Logs")]
    
    RawData --> Config
    Config --> Factory
    Factory --> FE
    
    FE --> PM
    FE --> Ensemble
    PM --> Ensemble
    Ensemble --> LO
    LO --> BT
    BT --> Scorer
    Scorer --> Output
    
    Factory -.-> Plugins
    FE -.-> TransP
    PM -.-> AlgoP
    Ensemble -.-> EnsP
    LO -.-> OptP
    Scorer -.-> ScoreP
    
    Core -.-> Logger
    Core -.-> ErrH
    Core -.-> Valid
    
    classDef inputStyle fill:#e1f5ff,stroke:#01579b,stroke-width:3px
    classDef pipelineStyle fill:#fff3e0,stroke:#e65100,stroke-width:2px
    classDef coreStyle fill:#f3e5f5,stroke:#4a148c,stroke-width:2px
    classDef infraStyle fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px
    classDef pluginStyle fill:#fff9c4,stroke:#f57f17,stroke-width:2px
    classDef outputStyle fill:#fce4ec,stroke:#880e4f,stroke-width:3px
    
    class RawData inputStyle
    class Config,Factory pipelineStyle
    class FE,PM,Ensemble,LO,BT,Scorer coreStyle
    class Logger,ErrH,Valid infraStyle
    class AlgoP,TransP,EnsP,OptP,ScoreP pluginStyle
    class Output outputStyle
```


### 🏎️ Performance Features
- **Polars Integration**: All data processing uses Polars for 10x+ speed improvements over Pandas
- **Memory Efficiency**: Optimized memory usage with lazy evaluation and streaming
- **Parallel Processing**: Built-in parallelization for feature engineering and model training
- **Caching**: Intelligent caching of features, models, and intermediate results

## Data Requirements

Place your competition data files in the `data/` directory:
- `data/train.csv` - Training dataset from Kaggle
- `data/test.csv` - Test dataset from Kaggle

## 🔄 Development Workflow

### Research & Development
1. **📊 Data Exploration**: Use `notebooks/` for initial data analysis
2. **🔧 Feature Engineering**: Create and version features with `FeatureEngineering`
3. **🤖 Model Development**: Train and validate models with `PredictionModel`
4. **⚖️ Strategy Optimization**: Develop leverage strategies with `LeverageOptimizer`
5. **📈 Backtesting**: Evaluate performance with `BacktestSimulator`
6. **🎯 Scoring**: Validate with official competition scoring

### Production Pipeline
1. **⚙️ Configuration**: Set up pipeline parameters in `config/`
2. **🚀 Execution**: Run integrated pipeline with monitoring
3. **📝 Logging**: Monitor performance and debug with structured logs
4. **🔍 Validation**: Health checks and system validation
5. **📦 Submission**: Generate Kaggle-ready predictions

### Performance Optimization
- **Polars**: All data operations use Polars for maximum speed
- **Caching**: Feature and model caching for faster iterations
- **Monitoring**: Built-in performance tracking and bottleneck identification
- **Parallel**: Multi-core processing for feature engineering and training

## 🐳 Container Features

### Development Environment
```bash
docker-compose up dev
# Access Jupyter Lab at http://localhost:8888
```
- **Full Environment**: Jupyter Lab, all dependencies, development tools
- **Volume Mounting**: Live code editing with persistent data
- **Port Forwarding**: Access notebooks and services
- **GPU Support**: CUDA-enabled for model training (configure as needed)

### Production Environment
```bash
docker-compose --profile production up prod
```
- **Minimal Image**: Optimized for Kaggle submission environment
- **Fast Startup**: Pre-built models and cached dependencies
- **Resource Efficient**: Minimal memory and CPU footprint
- **Kaggle Compatible**: Matches competition runtime environment

### Key Benefits
- **Reproducibility**: Consistent environment across development and production
- **Isolation**: Clean separation of dependencies and configurations
- **Scalability**: Easy horizontal scaling for batch processing
- **Portability**: Run anywhere Docker is supported

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone and setup
git clone <repository>
cd hull_tactical_competition

# Install dependencies
pip install -r requirements.txt

# Or use Docker (recommended)
docker-compose up dev
```

### 2. Pipeline Execution

```python
from src.pipeline import HullTacticalPipeline

# Initialize with configuration
pipeline = HullTacticalPipeline('config/example_config.json')

# Run health check
health = pipeline.run_health_check()
print(f"System Status: {health['overall_status']}")

# Execute complete pipeline (Polars-optimized)
results = pipeline.run_full_pipeline('data/train.csv')

# View results
print(f"Final Score: {results['scoring_results']['final_score']:.4f}")
print(f"Sharpe Ratio: {results['scoring_results']['sharpe_ratio']:.4f}")
print(f"Execution Time: {results['execution_metadata']['execution_time_seconds']:.2f}s")
```

### 3. Component Usage

```python
# Individual component usage
from src import FeatureEngineering, PredictionModel, ModelEnsemble, LeverageOptimizer
import polars as pl

# Load data with Polars
data = pl.read_csv('data/train.csv')

# Feature engineering
fe = FeatureEngineering()
features = fe.create_features(data, transformations=['returns', 'volatility', 'momentum'])

# Single model training
model = PredictionModel(algorithm='xgboost')
model.fit(features.select(pl.exclude('forward_returns')), features['forward_returns'])

# Ensemble model training (recommended for better performance)
from src.model_ensemble import create_ensemble_from_algorithms

ensemble = create_ensemble_from_algorithms(
    algorithms=['random_forest', 'xgboost', 'lightgbm'],
    X=features.select(pl.exclude('forward_returns')),
    y=features['forward_returns'],
    strategy='weighted_average'  # or 'simple_average', 'stacking', 'confidence_weighted'
)

# Position optimization
optimizer = LeverageOptimizer(risk_aversion=1.5)
predictions = ensemble.predict(features.select(pl.exclude('forward_returns')))
positions = optimizer.optimize(predictions)
```

### 4. Ensemble Model Usage

```python
# Advanced ensemble model usage
from src.model_ensemble import ModelEnsemble, compare_ensemble_strategies
from src.prediction_model import PredictionModel

# Train individual models
models = []
algorithms = ['random_forest', 'xgboost', 'lightgbm', 'ridge']

for algorithm in algorithms:
    model = PredictionModel(algorithm=algorithm)
    model.fit(X_train, y_train)
    models.append(model)

# Create ensemble with different strategies
ensemble_strategies = {
    'simple_average': ModelEnsemble(models=models, strategy='simple_average'),
    'weighted_average': ModelEnsemble(models=models, strategy='weighted_average'),
    'stacking': ModelEnsemble(models=models, strategy='stacking', meta_model_algorithm='ridge'),
    'confidence_weighted': ModelEnsemble(models=models, strategy='confidence_weighted')
}

# Fit ensembles
for name, ensemble in ensemble_strategies.items():
    ensemble.fit_ensemble(X_train, y_train)
    print(f"{name} ensemble fitted")

# Compare ensemble performance
comparison = compare_ensemble_strategies(
    models=models,
    X=X_val,
    y=y_val,
    strategies=['simple_average', 'weighted_average', 'stacking']
)
print(comparison)

# Use best ensemble for predictions
best_ensemble = ensemble_strategies['weighted_average']  # or choose based on comparison
predictions = best_ensemble.predict(X_test)
confidence_scores = best_ensemble.predict_with_confidence(X_test)[1]

# Save ensemble for submission
best_ensemble.save_ensemble('models/ensemble_model_final.pkl')
```

### 5. Example Execution

```bash
# Run integration example
python3 examples/pipeline_integration_example.py

# Check outputs
ls logs/          # Structured logs with performance metrics
ls results/       # Pipeline results and model artifacts
ls data/features/ # Versioned feature files
ls models/        # Trained models including ensembles
```

## 📚 Documentation

- **[📖 Integration Guide](docs/INTEGRATION.md)**: Complete system integration and API documentation
- **[🧪 Testing Guide](docs/TESTING.md)**: Testing strategies and validation approaches
- **[⚙️ Configuration](config/example_config.json)**: Pipeline configuration options and examples
- **[📓 Notebooks](notebooks/)**: Interactive examples for research and development

### 🎯 Ensemble Configuration

The pipeline supports advanced ensemble models through configuration:

```json
{
  "ensemble_model": {
    "enabled": true,
    "algorithms": ["random_forest", "xgboost", "lightgbm"],
    "strategy": "weighted_average",
    "meta_model_algorithm": "ridge",
    "cv_folds": 5,
    "min_models": 2,
    "max_models": 5
  }
}
```

**Ensemble Strategies:**
- `simple_average`: Equal weight to all models
- `weighted_average`: Weights based on cross-validation performance
- `stacking`: Meta-model trained on individual predictions
- `confidence_weighted`: Dynamic weighting based on prediction confidence

## 🎯 Key Features

### Competition-Ready
- ✅ **Official Scoring**: Exact implementation of competition scoring function
- ✅ **Constraint Compliance**: Automatic 0-2 leverage range enforcement
- ✅ **Bias Prevention**: Look-ahead bias prevention in backtesting
- ✅ **Kaggle Integration**: Ready-to-submit notebook interface

### High Performance
- ⚡ **Polars Integration**: 10x+ faster data processing than Pandas
- 🚀 **Parallel Processing**: Multi-core feature engineering and training
- 💾 **Memory Efficient**: Optimized memory usage with lazy evaluation
- 📊 **Streaming**: Handle large datasets with streaming processing

### Advanced ML Features
- 🎯 **Ensemble Methods**: Multiple ensemble strategies (averaging, stacking, confidence-weighted)
- 🤖 **Multi-Algorithm**: Support for Random Forest, XGBoost, LightGBM, Linear models
- 🔄 **Auto-Optimization**: Automatic weight optimization based on cross-validation
- 🛡️ **Robustness**: Fallback mechanisms and error recovery for model failures
- 📊 **Performance Monitoring**: Real-time ensemble health checks and model contribution tracking

### Production Ready
- 🛡️ **Error Handling**: Comprehensive error recovery and graceful degradation
- 📝 **Monitoring**: Real-time performance monitoring and health checks
- 🔧 **Configuration**: Flexible configuration management with validation
- 🐳 **Containerized**: Docker-based development and deployment

## 🚀 Getting Started

1. **Setup Environment**:
   ```bash
   git clone <repository>
   cd hull_tactical_competition
   pip install -r requirements.txt
   ```

2. **Add Competition Data**:
   ```bash
   # Place your Kaggle data files
   cp train.csv data/
   cp test.csv data/
   ```

3. **Run Example**:
   ```bash
   python3 examples/pipeline_integration_example.py
   ```

4. **Develop Strategy**:
   - Customize configuration in `config/`
   - Develop features in `notebooks/`
   - Train models with the integrated pipeline
   - Submit predictions to Kaggle

## 🤝 Contributing

This system is designed for the Kaggle Hull Tactical competition. The modular architecture makes it easy to:
- Add new feature engineering techniques
- Integrate additional ML algorithms
- Implement custom optimization strategies
- Extend monitoring and logging capabilities