import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def create_features(df):
    """Create new features from existing ones."""
    df = df.copy()

    # total square footage
    df['TotalSF'] = df['TotalBsmtSF'] + df['1stFlrSF'] + df['2ndFlrSF']

    # total bathrooms
    df['TotalBath'] = df['FullBath'] + 0.5 * df['HalfBath'] + df['BsmtFullBath'] + 0.5 * df['BsmtHalfBath']

    # house age at sale
    df['HouseAge'] = df['YrSold'] - df['YearBuilt']

    # remodel age
    df['RemodAge'] = df['YrSold'] - df['YearRemodAdd']

    # has garage
    df['HasGarage'] = (df['GarageArea'] > 0).astype(int)

    # has basement
    df['HasBasement'] = (df['TotalBsmtSF'] > 0).astype(int)

    # has pool
    df['HasPool'] = (df['PoolArea'] > 0).astype(int)

    print(f"Created {7} new features")
    return df


def encode_categoricals(df):
    """Encode categorical variables using one-hot encoding."""
    # separate target if present
    target = None
    if 'SalePrice' in df.columns:
        target = df['SalePrice']
        df = df.drop('SalePrice', axis=1)

    # identify categorical columns
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    print(f"Encoding {len(cat_cols)} categorical columns")

    # one-hot encode
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # add target back
    if target is not None:
        df['SalePrice'] = target

    print(f"Shape after encoding: {df.shape}")
    return df


def prepare_features(df):
    """Full feature preparation pipeline."""
    df = create_features(df)
    df = encode_categoricals(df)
    return df


if __name__ == "__main__":
    from .data_loader import load_csv
    from .preprocessing import preprocess
    import os

    raw_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "train.csv")
    df = load_csv(raw_path)
    df = preprocess(df)
    df = prepare_features(df)
    print(f"\nFinal shape: {df.shape}")
    print(f"Columns: {list(df.columns[:10])}...")
