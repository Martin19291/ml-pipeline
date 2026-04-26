import matplotlib
matplotlib.use('Agg')

"""
House Price Prediction Pipeline

Runs the full ML pipeline:
1. Load data from CSV into SQLite
2. Preprocess (handle missing values, remove outliers)
3. Feature engineering
4. Train models (Linear Regression, Random Forest)
5. Evaluate and compare
6. Generate visualizations
"""

import os
from src.data_loader import load_csv, save_to_sqlite, get_summary_stats
from src.preprocessing import preprocess
from src.features import prepare_features
from src.train import split_data, scale_features, train_linear_regression, train_random_forest
from src.evaluate import evaluate_model, compare_models, get_feature_importance
from src.visualize import plot_predictions, plot_residuals, plot_feature_importance, plot_model_comparison


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    raw_path = os.path.join(base_dir, "data", "raw", "train.csv")
    db_path = os.path.join(base_dir, "data", "houses.db")

    # 1. Load data
    print("=" * 50)
    print("Step 1: Loading data")
    print("=" * 50)
    df = load_csv(raw_path)
    save_to_sqlite(df, db_path)

    # show some SQL stats
    avg_price, quality_stats, _ = get_summary_stats(db_path)
    print("\nAverage price by neighborhood (top 5):")
    print(avg_price.head().to_string(index=False))

    # 2. Preprocess
    print("\n" + "=" * 50)
    print("Step 2: Preprocessing")
    print("=" * 50)
    df = preprocess(df)

    # 3. Feature engineering
    print("\n" + "=" * 50)
    print("Step 3: Feature Engineering")
    print("=" * 50)
    df = prepare_features(df)

    # 4. Split and train
    print("\n" + "=" * 50)
    print("Step 4: Training Models")
    print("=" * 50)
    X_train, X_test, y_train, y_test = split_data(df)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Linear Regression
    lr_model = train_linear_regression(X_train_scaled, y_train)
    lr_results = evaluate_model(lr_model, X_test_scaled, y_test, "Linear Regression")

    # Random Forest (doesn't need scaling)
    rf_model = train_random_forest(X_train, y_train)
    rf_results = evaluate_model(rf_model, X_test, y_test, "Random Forest")

    # 5. Compare
    print("\n" + "=" * 50)
    print("Step 5: Model Comparison")
    print("=" * 50)
    compare_models([lr_results, rf_results])

    # Feature importance
    top_features = get_feature_importance(rf_model, X_train.columns.tolist())

    # 6. Visualizations
    print("\n" + "=" * 50)
    print("Step 6: Generating Visualizations")
    print("=" * 50)
    plot_predictions(y_test, rf_results['y_pred'], "Random Forest", "rf_predictions.png")
    plot_residuals(y_test, rf_results['y_pred'], "Random Forest", "rf_residuals.png")
    plot_feature_importance(top_features, "feature_importance.png")
    plot_model_comparison([lr_results, rf_results], "model_comparison.png")

    print("\nDone! Check outputs/figures/ for plots.")


if __name__ == "__main__":
    main()
