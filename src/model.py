"""Model training and prediction module for MLR project."""

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import pandas as pd


def split_data(X: pd.DataFrame, y: pd.Series,
               test_size: float = 0.2,
               random_state: int = 42) -> tuple:
    """Split data into training and test sets.

    Args:
        X: Features DataFrame.
        y: Target Series.
        test_size: Proportion of data for test set.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set:     {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test


def train_linear_regression(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    """Train a Multiple Linear Regression model.

    Args:
        X_train: Training features.
        y_train: Training target.

    Returns:
        Trained LinearRegression model.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Model trained successfully!")
    return model


def get_model_coefficients(model: LinearRegression, feature_names: list) -> None:
    """Print model coefficients and intercept.

    Args:
        model: Trained LinearRegression model.
        feature_names: List of feature names.
    """
    print(f"Intercept: {model.intercept_:.2f}")
    print("\nFeature Coefficients:")
    for feature, coef in zip(feature_names, model.coef_):
        print(f"  {feature:25s} -> {coef:>12.2f}")


def predict(model: LinearRegression, X: pd.DataFrame) -> pd.Series:
    """Generate predictions using the trained model.

    Args:
        model: Trained LinearRegression model.
        X: Features DataFrame for prediction.

    Returns:
        Series of predicted values.
    """
    return model.predict(X)


def predict_new_startup(model: LinearRegression, X_columns: list,
                        rd_spend: float, admin_spend: float,
                        marketing_spend: float,
                        state_values: dict) -> float:
    """Predict profit for a new startup.

    Args:
        model: Trained LinearRegression model.
        X_columns: List of feature column names from training.
        rd_spend: R&D spending amount.
        admin_spend: Administration spending amount.
        marketing_spend: Marketing spending amount.
        state_values: Dictionary with state one-hot encoded values.

    Returns:
        Predicted profit value.
    """
    # Create a new startup with same column structure as training data
    new_startup = pd.DataFrame([{col: 0 for col in X_columns}])
    new_startup['R&D Spend'] = rd_spend
    new_startup['Administration'] = admin_spend
    new_startup['Marketing Spend'] = marketing_spend

    for state, value in state_values.items():
        new_startup[state] = value

    predicted_profit = model.predict(new_startup)
    return predicted_profit[0]
