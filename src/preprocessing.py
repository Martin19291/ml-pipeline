import pandas as pd
import numpy as np


def handle_missing_values(df):
    """Fill or drop missing values based on column type."""
    df = df.copy()

    # columns where NA means "none" (no feature)
    none_cols = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu',
                 'GarageType', 'GarageFinish', 'GarageQual', 'GarageCond',
                 'BsmtQual', 'BsmtCond', 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2',
                 'MasVnrType']

    for col in none_cols:
        if col in df.columns:
            df[col] = df[col].fillna('None')

    # numerical columns - fill with 0 where NA means "none"
    zero_cols = ['GarageYrBlt', 'GarageArea', 'GarageCars',
                 'BsmtFinSF1', 'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
                 'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea']

    for col in zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # LotFrontage - fill with median by Neighborhood
    if 'LotFrontage' in df.columns and df['LotFrontage'].isnull().sum() > 0:
        df['LotFrontage'] = df.groupby('Neighborhood')['LotFrontage'].transform(
            lambda x: x.fillna(x.median())
        )

    # fill remaining numerical with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    # fill remaining categorical with mode
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def remove_outliers(df, column='SalePrice', z_threshold=3):
    """Remove rows where the target variable is an extreme outlier."""
    if column not in df.columns:
        return df

    mean = df[column].mean()
    std = df[column].std()
    z_scores = np.abs((df[column] - mean) / std)
    before = len(df)
    df = df[z_scores < z_threshold]
    removed = before - len(df)
    if removed > 0:
        print(f"Removed {removed} outliers from {column}")
    return df


def preprocess(df):
    """Run the full preprocessing pipeline."""
    print(f"Before preprocessing: {df.shape}")

    # drop Id column if present
    if 'Id' in df.columns:
        df = df.drop('Id', axis=1)

    df = handle_missing_values(df)
    df = remove_outliers(df)

    remaining_missing = df.isnull().sum().sum()
    print(f"After preprocessing: {df.shape}")
    print(f"Remaining missing values: {remaining_missing}")

    return df


if __name__ == "__main__":
    from .data_loader import load_csv
    import os

    raw_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "train.csv")
    df = load_csv(raw_path)
    df = preprocess(df)
    print("\nSample:")
    print(df.head())
