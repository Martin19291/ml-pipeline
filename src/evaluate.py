import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error


def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Evaluate a model and print metrics."""
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n{model_name} Results:")
    print(f"  RMSE: ${rmse:,.0f}")
    print(f"  MAE:  ${mae:,.0f}")
    print(f"  R2:   {r2:.4f}")

    return {
        'model_name': model_name,
        'rmse': rmse,
        'mae': mae,
        'r2': r2,
        'y_pred': y_pred
    }


def compare_models(results):
    """Print a comparison table of model results."""
    print("\n" + "=" * 50)
    print("Model Comparison")
    print("=" * 50)
    print(f"{'Model':<25} {'RMSE':>10} {'R2':>8}")
    print("-" * 50)
    for r in results:
        print(f"{r['model_name']:<25} ${r['rmse']:>9,.0f} {r['r2']:>8.4f}")
    print("=" * 50)

    best = min(results, key=lambda x: x['rmse'])
    print(f"\nBest model: {best['model_name']} (RMSE: ${best['rmse']:,.0f})")


def get_feature_importance(model, feature_names, top_n=15):
    """Get top N important features from a tree-based model."""
    if not hasattr(model, 'feature_importances_'):
        print("Model doesn't have feature_importances_")
        return None

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    top_features = []
    for i in indices:
        top_features.append({
            'feature': feature_names[i],
            'importance': importances[i]
        })

    print(f"\nTop {top_n} Features:")
    for f in top_features:
        print(f"  {f['feature']:<30} {f['importance']:.4f}")

    return top_features
