"""Model evaluation module for MLR project."""

import pandas as pd
import numpy as np
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Calculate regression evaluation metrics.

    Args:
        y_true: Actual target values.
        y_pred: Predicted target values.

    Returns:
        Dictionary with R2, MAE, MSE, RMSE.
    """
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)

    return {
        'r2': r2,
        'mae': mae,
        'mse': mse,
        'rmse': rmse
    }


def print_metrics(metrics: dict) -> None:
    """Print evaluation metrics in a formatted table.

    Args:
        metrics: Dictionary with evaluation metrics.
    """
    print("=" * 40)
    print("  MODEL EVALUATION METRICS")
    print("=" * 40)
    print(f"  R2 Score : {metrics['r2']:.4f}")
    print(f"  MAE      : ${metrics['mae']:,.2f}")
    print(f"  MSE      : ${metrics['mse']:,.2f}")
    print(f"  RMSE     : ${metrics['rmse']:,.2f}")
    print("=" * 40)


def plot_actual_vs_predicted(y_test: np.ndarray, y_pred: np.ndarray) -> None:
    """Plot actual vs predicted values scatter plot.

    Args:
        y_test: Actual target values.
        y_pred: Predicted target values.
    """
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, edgecolors='k', s=80)
    line_range = [y_test.min(), y_test.max()]
    plt.plot(line_range, line_range, 'r--', linewidth=2, label='Perfect Prediction')
    plt.xlabel('Actual Profit ($)')
    plt.ylabel('Predicted Profit ($)')
    plt.title('Actual vs Predicted Startup Profit')
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_residual_distribution(y_test: np.ndarray, y_pred: np.ndarray) -> None:
    """Plot distribution of residuals.

    Args:
        y_test: Actual target values.
        y_pred: Predicted target values.
    """
    residuals = y_test - y_pred

    plt.figure(figsize=(8, 4))
    sns.histplot(residuals, kde=True, bins=10)
    plt.axvline(x=0, color='red', linestyle='--')
    plt.title('Distribution of Residuals')
    plt.xlabel('Residual (Actual - Predicted)')
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, feature_names: list) -> None:
    """Plot feature importance based on model coefficients.

    Args:
        model: Trained LinearRegression model.
        feature_names: List of feature names.
    """
    importance = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': model.coef_
    }).sort_values('Coefficient', key=abs, ascending=True)

    plt.figure(figsize=(8, 5))
    plt.barh(importance['Feature'], importance['Coefficient'])
    plt.xlabel('Coefficient Value')
    plt.title('Feature Importance (MLR Coefficients)')
    plt.tight_layout()
    plt.show()
