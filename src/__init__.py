"""MLR Project - Multiple Linear Regression for Startup Profitability."""

from .data_loader import (
    load_dataset,
    inspect_data,
    check_missing_values,
    encode_categorical,
    separate_features_target
)
from .eda import (
    plot_correlation_heatmap,
    plot_pairplot,
    plot_target_distribution,
    plot_categorical_distribution
)
from .model import (
    split_data,
    train_linear_regression,
    get_model_coefficients,
    predict,
    predict_new_startup
)
from .evaluation import (
    calculate_metrics,
    print_metrics,
    plot_actual_vs_predicted,
    plot_residual_distribution,
    plot_feature_importance
)

__all__ = [
    # Data loader
    'load_dataset',
    'inspect_data',
    'check_missing_values',
    'encode_categorical',
    'separate_features_target',
    # EDA
    'plot_correlation_heatmap',
    'plot_pairplot',
    'plot_target_distribution',
    'plot_categorical_distribution',
    # Model
    'split_data',
    'train_linear_regression',
    'get_model_coefficients',
    'predict',
    'predict_new_startup',
    # Evaluation
    'calculate_metrics',
    'print_metrics',
    'plot_actual_vs_predicted',
    'plot_residual_distribution',
    'plot_feature_importance',
]
