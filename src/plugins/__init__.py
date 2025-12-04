"""
Plugin system initialization.
Automatically discovers and registers all available plugins.
"""

def register_all_plugins():
    """Register all available plugins."""
    try:
        from .algorithms import register_algorithms
        register_algorithms()
    except ImportError as e:
        print(f"Warning: Could not register algorithms: {e}")
    
    try:
        from .optimizers import register_optimizers
        register_optimizers()
    except ImportError as e:
        print(f"Warning: Could not register optimizers: {e}")
    
    try:
        from .ensemble_strategies import register_ensemble_strategies
        register_ensemble_strategies()
    except ImportError as e:
        print(f"Warning: Could not register ensemble strategies: {e}")
    
    try:
        from .transforms import register_transforms
        register_transforms()
    except ImportError as e:
        print(f"Warning: Could not register transforms: {e}")
    
    try:
        from .scorers import register_scorers
        register_scorers()
    except ImportError as e:
        print(f"Warning: Could not register scorers: {e}")

# Auto-register on import
register_all_plugins()