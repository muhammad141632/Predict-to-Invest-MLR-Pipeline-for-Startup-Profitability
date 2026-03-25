"""Main entry point for the MLR Project.

Multiple Linear Regression Pipeline for Startup Profitability Prediction.
"""

import warnings
warnings.filterwarnings('ignore')

import pandas as pd

from src.data_loader import (
    load_dataset,
    check_missing_values,
    encode_categorical,
    separate_features_target
)
from src.eda import (
    plot_correlation_heatmap,
    plot_pairplot,
    plot_target_distribution,
    plot_categorical_distribution
)
from src.model import (
    split_data,
    train_linear_regression,
    get_model_coefficients,
    predict,
    predict_new_startup
)
from src.evaluation import (
    calculate_metrics,
    print_metrics,
    plot_actual_vs_predicted,
    plot_residual_distribution,
    plot_feature_importance
)


def main():
    """Run the complete MLR pipeline."""
    print("=" * 60)
    print("  MLR Project: Predict to Invest - Startup Profitability")
    print("=" * 60)

    # Step 1: Load dataset
    print("\n[Step 1] Loading dataset...")
    df = load_dataset('Dataset/50_startups_dataset.csv')
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")

    # Step 2: Inspect data
    print("\n[Step 2] Inspecting data...")
    print(df.head())
    print("\nData types and null values:")
    df.info()

    # Step 3: EDA
    print("\n[Step 3] Exploratory Data Analysis...")

    # Check missing values
    print("\nMissing values:")
    missing = check_missing_values(df)
    print(missing)

    # Visualizations
    print("\nGenerating correlation heatmap...")
    plot_correlation_heatmap(df)

    print("\nGenerating pairplot...")
    plot_pairplot(df, hue_col='State')

    print("\nPlotting target distribution...")
    plot_target_distribution(df, 'Profit')

    print("\nPlotting state distribution...")
    plot_categorical_distribution(df, 'State')

    # Step 4: Preprocessing
    print("\n[Step 4] Preprocessing data...")
    df_encoded = encode_categorical(df, 'State')
    print("One-hot encoding complete.")
    print(df_encoded.head())

    X, y = separate_features_target(df_encoded, 'Profit')
    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # Step 5: Train/Test Split
    print("\n[Step 5] Splitting data...")
    X_train, X_test, y_train, y_test = split_data(X, y)

    # Step 6: Train model
    print("\n[Step 6] Training Multiple Linear Regression model...")
    model = train_linear_regression(X_train, y_train)

    # Display coefficients
    print("\nModel coefficients:")
    get_model_coefficients(model, X.columns.tolist())

    # Step 7: Predictions
    print("\n[Step 7] Making predictions on test set...")
    y_pred = predict(model, X_test)

    # Comparison DataFrame
    comparison = pd.DataFrame({
        'Actual Profit': y_test.values,
        'Predicted Profit': y_pred,
        'Difference': y_test.values - y_pred
    })
    print("\nActual vs Predicted comparison:")
    print(comparison)

    # Step 8: Evaluation
    print("\n[Step 8] Evaluating model...")
    metrics = calculate_metrics(y_test, y_pred)
    print_metrics(metrics)

    # Step 9: Visualizations
    print("\n[Step 9] Generating evaluation plots...")
    print("Actual vs Predicted plot:")
    plot_actual_vs_predicted(y_test, y_pred)

    print("\nResidual distribution plot:")
    plot_residual_distribution(y_test, y_pred)

    # Step 10: Feature importance
    print("\n[Step 10] Feature importance analysis...")
    plot_feature_importance(model, X.columns.tolist())

    # Step 11: Predict for new startup
    print("\n[Step 11] Predicting for a new startup...")

    # Determine state columns from encoded data
    state_cols = [col for col in X.columns if col.startswith('State_')]
    state_values = {col: 0 for col in state_cols}

    # Example: Startup from Pakistan
    if 'State_Pakistan' in state_values:
        state_values['State_Pakistan'] = 1

    predicted_profit = predict_new_startup(
        model=model,
        X_columns=X.columns.tolist(),
        rd_spend=160000,
        admin_spend=130000,
        marketing_spend=300000,
        state_values=state_values
    )
    print(f"\nPredicted Profit for new startup: ${predicted_profit:,.2f}")

    # Final summary
    print("\n" + "=" * 60)
    print("  Pipeline Complete!")
    print("=" * 60)
    print(f"\nKey Findings:")
    print(f"  - R² Score: {metrics['r2']:.4f}")
    print(f"  - Best feature: {X.columns[0]} (highest coefficient)")
    print(f"  - Model ready for investment predictions")


if __name__ == "__main__":
    main()
