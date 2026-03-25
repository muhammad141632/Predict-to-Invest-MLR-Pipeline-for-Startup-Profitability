# MLR Project - Startup Profitability Prediction

A Multiple Linear Regression (MLR) project that predicts startup profitability based on spending across R&D, Administration, and Marketing departments, along with the startup's location (State).

## Project Structure

```
MLR/
├── Dataset/
│   └── 50_startups_dataset.csv    # 50 startups data
├── notebook/
│   └── 02_MLR_Project.ipynb       # Jupyter notebook version
├── src/
│   ├── __init__.py                # Package exports
│   ├── data_loader.py             # Data loading & preprocessing
│   ├── eda.py                     # Exploratory data analysis
│   ├── model.py                   # Model training & prediction
│   └── evaluation.py              # Metrics & visualization
├── main.py                        # Entry point script
├── pyproject.toml                 # Project dependencies
├── .env                           # Environment variables
└── README.md                      # This file
```

## Features

- **Data Loading**: Load and inspect CSV datasets
- **Exploratory Data Analysis**: Correlation heatmaps, pairplots, distributions
- **Preprocessing**: One-hot encoding for categorical variables
- **Model Training**: Multiple Linear Regression using scikit-learn
- **Evaluation**: R², MAE, MSE, RMSE metrics
- **Visualization**: Actual vs Predicted plots, residual analysis, feature importance
- **Prediction**: Predict profit for new startups

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Clone the repository
git clone <repository-url>
cd MLR

# Install dependencies
uv sync
```

## Usage

### Run the complete pipeline

```bash
uv run python main.py
```

### Use as a module

```python
from src import (
    load_dataset,
    train_linear_regression,
    split_data,
    calculate_metrics
)

# Load data
df = load_dataset('Dataset/50_startups_dataset.csv')

# Preprocess
df_encoded = encode_categorical(df, 'State')
X, y = separate_features_target(df_encoded, 'Profit')

# Split and train
X_train, X_test, y_train, y_test = split_data(X, y)
model = train_linear_regression(X_train, y_train)

# Evaluate
y_pred = predict(model, X_test)
metrics = calculate_metrics(y_test, y_pred)
```

## Dataset

The dataset contains 50 startup records with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| R&D Spend | Float | Money spent on Research & Development |
| Administration | Float | Money spent on Administration |
| Marketing Spend | Float | Money spent on Marketing |
| State | String | Location: California, Pakistan, Istanbul |
| Profit | Float | Target variable - startup profit |

## Model Performance

The trained model achieves:
- **R² Score**: ~0.90 (explains 90% of variance)
- **RMSE**: ~$9,000
- **Key Insight**: R&D Spend has the highest impact on profit

## Configuration

Copy `.env.example` to `.env` and customize:

```bash
cp .env.example .env
```

## Requirements

- Python 3.11+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- jupyter (for notebook)

## License

MIT License
