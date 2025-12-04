#!/usr/bin/env python3
"""Create complete experiments.ipynb"""
import json

# Load current notebook
with open('notebooks/experiments.ipynb', 'r') as f:
    nb = json.load(f)

# Define all remaining cells
remaining_cells = [
    # Feature Engineering Section
    {"cell_type": "markdown", "metadata": {}, "source": ["## 3. Feature Engineering"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "print(\"🔧 Feature Engineering\")\n",
        "feature_engineering = FeatureEngineering(\n",
        "    transformations=EXPERIMENT_CONFIG[\"feature_engineering\"][\"transformations\"]\n",
        ")\n",
        "features = feature_engineering.create_features(train_data)\n",
        "features_path = Path(EXPERIMENT_CONFIG[\"data\"][\"features_path\"])\n",
        "features_path.parent.mkdir(parents=True, exist_ok=True)\n",
        "features.write_parquet(features_path)\n",
        "print(f\"✅ Features saved: {features_path}\")"
    ]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "target_col = 'forward_returns' if 'forward_returns' in features.columns else 'target'\n",
        "clean_features = features.filter(pl.col(target_col).is_not_null())\n",
        "exclude_cols = ['row_id', 'time_id', 'date', 'timestamp', target_col, 'risk_free_rate']\n",
        "feature_cols = [c for c in clean_features.columns if c not in exclude_cols]\n",
        "X = clean_features.select(feature_cols).fill_null(0)\n",
        "y = clean_features[target_col]\n",
        "print(f\"✅ Training data: X={X.shape}, y={len(y)}\")"
    ]},
    
    # Model Training Section
    {"cell_type": "markdown", "metadata": {}, "source": ["## 4. Model Training"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "print(\"🚀 Initializing Pipeline\")\n",
        "pipeline = HullTacticalPipeline(EXPERIMENT_CONFIG)\n",
        "pipeline._initialize_components()\n",
        "print(f\"✅ Pipeline initialized\")"
    ]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "if EXPERIMENT_CONFIG[\"ensemble_model\"][\"enabled\"]:\n",
        "    print(\"🤖 Training Ensemble Model\")\n",
        "    ensemble_data = clean_features.select(feature_cols + [target_col])\n",
        "    ensemble_model = pipeline.train_ensemble_model(ensemble_data, target_col)\n",
        "    if ensemble_model:\n",
        "        ensemble_predictions = ensemble_model.predict(X)\n",
        "        from sklearn.metrics import mean_squared_error, r2_score\n",
        "        print(f\"MSE: {mean_squared_error(y.to_numpy(), ensemble_predictions):.6f}\")\n",
        "        print(f\"R²: {r2_score(y.to_numpy(), ensemble_predictions):.6f}\")\n",
        "else:\n",
        "    ensemble_model = None"
    ]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "if ensemble_model:\n",
        "    ensemble_path = EXPERIMENT_DIR / \"ensemble_model.pkl\"\n",
        "    ensemble_model.save_ensemble(str(ensemble_path))\n",
        "optimizer_path = EXPERIMENT_DIR / \"leverage_optimizer.pkl\"\n",
        "pipeline.leverage_optimizer.save_optimizer(str(optimizer_path))\n",
        "print(\"💾 Models saved\")"
    ]},
    
    # Backtesting Section
    {"cell_type": "markdown", "metadata": {}, "source": ["## 5. Backtesting"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "print(\"📊 Backtesting\")\n",
        "predictions = ensemble_model.predict(X) if ensemble_model else pipeline.prediction_model.predict(X)\n",
        "positions = pipeline.leverage_optimizer.optimize(predictions)\n",
        "actual_returns = y.to_numpy()\n",
        "strategy_returns = positions[:-1] * actual_returns[1:]\n",
        "market_returns = actual_returns[1:]\n",
        "strategy_cumret = np.cumprod(1 + strategy_returns)\n",
        "market_cumret = np.cumprod(1 + market_returns)\n",
        "print(f\"Strategy return: {(strategy_cumret[-1]-1):.2%}\")\n",
        "print(f\"Market return: {(market_cumret[-1]-1):.2%}\")"
    ]},
    
    # Scoring Section
    {"cell_type": "markdown", "metadata": {}, "source": ["## 6. Scoring & Evaluation"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "print(\"🎯 Performance Evaluation\")\n",
        "risk_free_rate = 0.02 / 252\n",
        "sharpe_ratio = (np.mean(strategy_returns - risk_free_rate) / np.std(strategy_returns)) * np.sqrt(252)\n",
        "running_max = np.maximum.accumulate(strategy_cumret)\n",
        "drawdown = (running_max - strategy_cumret) / running_max\n",
        "max_drawdown = np.max(drawdown)\n",
        "print(f\"Sharpe Ratio: {sharpe_ratio:.4f}\")\n",
        "print(f\"Max Drawdown: {max_drawdown:.2%}\")"
    ]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "metrics = {\n",
        "    \"sharpe_ratio\": float(sharpe_ratio),\n",
        "    \"max_drawdown\": float(max_drawdown),\n",
        "    \"total_return\": float(strategy_cumret[-1] - 1)\n",
        "}\n",
        "with open(EXPERIMENT_DIR / \"metrics.json\", \"w\") as f:\n",
        "    json.dump(metrics, f, indent=2)\n",
        "print(\"💾 Metrics saved\")"
    ]},
    
    # Submission Section
    {"cell_type": "markdown", "metadata": {}, "source": ["## 7. Submission Generation"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "test_path = Path(EXPERIMENT_CONFIG[\"data\"][\"test_path\"])\n",
        "if test_path.exists():\n",
        "    print(\"📥 Loading test data\")\n",
        "    test_data = pl.read_csv(test_path)\n",
        "    test_features = feature_engineering.create_features(test_data)\n",
        "    test_X = test_features.select(feature_cols).fill_null(0)\n",
        "    test_predictions = ensemble_model.predict(test_X) if ensemble_model else pipeline.prediction_model.predict(test_X)\n",
        "    test_positions = pipeline.leverage_optimizer.optimize(test_predictions)\n",
        "    test_positions = np.clip(test_positions, 0.0, 2.0)\n",
        "    submission = pl.DataFrame({'row_id': test_data.get_column('row_id') if 'row_id' in test_data.columns else range(len(test_positions)), 'target': test_positions})\n",
        "    submission.write_csv(EXPERIMENT_DIR / \"submission.csv\")\n",
        "    print(f\"💾 Submission saved\")\n",
        "else:\n",
        "    print(\"⏭️ No test data\")"
    ]},
    
    # Summary
    {"cell_type": "markdown", "metadata": {}, "source": ["## 8. Experiment Summary"]},
    {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": [
        "print(\"=\" * 60)\n",
        "print(\"📊 EXPERIMENT SUMMARY\")\n",
        "print(\"=\" * 60)\n",
        "print(f\"Experiment: {EXPERIMENT_CONFIG['experiment_name']}\")\n",
        "print(f\"Directory: {EXPERIMENT_DIR}\")\n",
        "print(f\"Sharpe Ratio: {sharpe_ratio:.4f}\")\n",
        "print(f\"Max Drawdown: {max_drawdown:.2%}\")\n",
        "print(f\"Total Return: {(strategy_cumret[-1]-1):.2%}\")\n",
        "print(\"\\nSaved Files:\")\n",
        "for file in sorted(EXPERIMENT_DIR.glob(\"*\")):\n",
        "    print(f\"  - {file.name}\")\n",
        "print(\"=\" * 60)\n",
        "print(\"✅ Experiment completed!\")"
    ]}
]

# Add all remaining cells
nb['cells'].extend(remaining_cells)

# Save
with open('notebooks/experiments.ipynb', 'w') as f:
    json.dump(nb, f, indent=1)

print(f"✅ Complete notebook created with {len(nb['cells'])} cells")
