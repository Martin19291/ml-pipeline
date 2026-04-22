import pandas as pd
import sqlite3
import os


def load_csv(filepath):
    """Load the raw CSV file into a pandas DataFrame."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Data file not found: {filepath}")
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from {filepath}")
    return df


def save_to_sqlite(df, db_path, table_name="houses"):
    """Save DataFrame to SQLite database."""
    conn = sqlite3.connect(db_path)
    df.to_sql(table_name, conn, if_exists="replace", index=False)
    conn.close()
    print(f"Saved {len(df)} rows to {db_path} (table: {table_name})")


def load_from_sqlite(db_path, table_name="houses"):
    """Load data from SQLite database."""
    conn = sqlite3.connect(db_path)
    df = pd.read_sql(f"SELECT * FROM {table_name}", conn)
    conn.close()
    return df


def get_summary_stats(db_path):
    """Run SQL queries to get summary statistics."""
    conn = sqlite3.connect(db_path)

    # average price by neighborhood
    avg_price = pd.read_sql("""
        SELECT Neighborhood,
               COUNT(*) as count,
               ROUND(AVG(SalePrice), 0) as avg_price,
               MIN(SalePrice) as min_price,
               MAX(SalePrice) as max_price
        FROM houses
        GROUP BY Neighborhood
        ORDER BY avg_price DESC
    """, conn)

    # price distribution by overall quality
    quality_stats = pd.read_sql("""
        SELECT OverallQual,
               COUNT(*) as count,
               ROUND(AVG(SalePrice), 0) as avg_price,
               ROUND(AVG(GrLivArea), 0) as avg_area
        FROM houses
        GROUP BY OverallQual
        ORDER BY OverallQual
    """, conn)

    # building type breakdown
    bldg_type = pd.read_sql("""
        SELECT BldgType,
               COUNT(*) as count,
               ROUND(AVG(SalePrice), 0) as avg_price
        FROM houses
        GROUP BY BldgType
        ORDER BY count DESC
    """, conn)

    conn.close()
    return avg_price, quality_stats, bldg_type


if __name__ == "__main__":
    # quick test
    raw_path = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "train.csv")
    db_path = os.path.join(os.path.dirname(__file__), "..", "data", "houses.db")

    df = load_csv(raw_path)
    save_to_sqlite(df, db_path)

    avg_price, quality_stats, bldg_type = get_summary_stats(db_path)
    print("\nAvg price by neighborhood (top 5):")
    print(avg_price.head())
    print("\nPrice by quality:")
    print(quality_stats)
