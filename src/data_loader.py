"""Data loading and preprocessing module for MLR project."""

import pandas as pd
import numpy as np


def load_dataset(filepath: str) -> pd.DataFrame:
    """Load the startups dataset from CSV file.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with startup data.
    """
    df = pd.read_csv(filepath)
    return df


def inspect_data(df: pd.DataFrame) -> dict:
    """Return basic dataset information.

    Args:
        df: Input DataFrame.

    Returns:
        Dictionary with shape, columns, info, and description.
    """
    return {
        'shape': df.shape,
        'columns': list(df.columns),
        'info': df.info(),
        'describe': df.describe()
    }


def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """Check for missing values in the dataset.

    Args:
        df: Input DataFrame.

    Returns:
        Series with count of null values per column.
    """
    return df.isnull().sum()


def encode_categorical(df: pd.DataFrame, categorical_col: str) -> pd.DataFrame:
    """One-hot encode categorical columns.

    Args:
        df: Input DataFrame.
        categorical_col: Name of the categorical column to encode.

    Returns:
        DataFrame with encoded categorical column.
    """
    return pd.get_dummies(df, columns=[categorical_col], drop_first=True)


def separate_features_target(df: pd.DataFrame, target_col: str) -> tuple:
    """Separate features and target variable.

    Args:
        df: Input DataFrame.
        target_col: Name of the target column.

    Returns:
        Tuple of (features DataFrame, target Series).
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    return X, y
