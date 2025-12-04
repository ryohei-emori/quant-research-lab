#!/bin/bash
# Hull Tactical Market Prediction データダウンロードスクリプト

set -e

echo "=================================================="
echo "Hull Tactical Market Prediction Data Download"
echo "=================================================="

# Kaggle APIの確認
if ! command -v kaggle &> /dev/null; then
    echo "❌ Error: Kaggle CLI is not installed"
    echo "Install with: pip install kaggle"
    exit 1
fi

# Kaggle認証の確認
if [ ! -f ~/.kaggle/kaggle.json ]; then
    echo "❌ Error: Kaggle API credentials not found"
    echo "Please setup your Kaggle API token at ~/.kaggle/kaggle.json"
    echo "See: https://github.com/Kaggle/kaggle-api#api-credentials"
    exit 1
fi

# データディレクトリの作成
mkdir -p data

echo ""
echo "📥 Downloading competition data..."
kaggle competitions download -c hull-tactical-market-prediction -p data/

echo ""
echo "📦 Extracting data..."
cd data
unzip -o hull-tactical-market-prediction.zip
rm hull-tactical-market-prediction.zip
cd ..

echo ""
echo "✅ Download complete!"
echo ""
echo "📊 Downloaded files:"
ls -lh data/*.csv 2>/dev/null || echo "No CSV files found"

echo ""
echo "=================================================="
echo "Data is ready in the data/ directory"
echo "=================================================="
