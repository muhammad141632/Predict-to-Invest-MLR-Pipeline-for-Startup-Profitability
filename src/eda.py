"""Exploratory Data Analysis module for MLR project."""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation_heatmap(df: pd.DataFrame, figsize: tuple = (8, 6)) -> None:
    """Plot correlation heatmap for numerical features.

    Args:
        df: Input DataFrame.
        figsize: Figure size tuple.
    """
    plt.figure(figsize=figsize)
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f')
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()
    plt.show()


def plot_pairplot(df: pd.DataFrame, hue_col: str) -> None:
    """Plot pairwise relationships between features.

    Args:
        df: Input DataFrame.
        hue_col: Column to use for coloring (e.g., 'State').
    """
    sns.pairplot(df, hue=hue_col, diag_kind='kde')
    plt.show()


def plot_target_distribution(df: pd.DataFrame, target_col: str) -> None:
    """Plot distribution of the target variable.

    Args:
        df: Input DataFrame.
        target_col: Name of the target column.
    """
    plt.figure(figsize=(8, 4))
    sns.histplot(df[target_col], kde=True, bins=15)
    plt.title(f'Distribution of {target_col}')
    plt.show()


def plot_categorical_distribution(df: pd.DataFrame, categorical_col: str) -> None:
    """Plot distribution of categorical variable.

    Args:
        df: Input DataFrame.
        categorical_col: Name of the categorical column.
    """
    print(f"{categorical_col} distribution:")
    print(df[categorical_col].value_counts())

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=categorical_col)
    plt.title(f'{categorical_col} Distribution')
    plt.show()
