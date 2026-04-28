import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'figures')


def plot_predictions(y_test, y_pred, model_name, filename=None):
    """Plot predicted vs actual values."""
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.scatter(y_test, y_pred, alpha=0.3, s=15)

    # perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)

    ax.set_xlabel('Actual Price')
    ax.set_ylabel('Predicted Price')
    ax.set_title(f'{model_name}: Predicted vs Actual')

    plt.tight_layout()
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=100, bbox_inches='tight')
    plt.close()


def plot_residuals(y_test, y_pred, model_name, filename=None):
    """Plot residual distribution."""
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.3, s=15)
    axes[0].axhline(y=0, color='r', linestyle='--')
    axes[0].set_xlabel('Predicted Price')
    axes[0].set_ylabel('Residual')
    axes[0].set_title(f'{model_name}: Residuals')

    axes[1].hist(residuals, bins=40, edgecolor='black')
    axes[1].set_xlabel('Residual')
    axes[1].set_ylabel('Count')
    axes[1].set_title('Residual Distribution')

    plt.tight_layout()
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=100, bbox_inches='tight')
    plt.close()


def plot_feature_importance(features, filename=None):
    """Plot feature importance bar chart."""
    names = [f['feature'] for f in features]
    values = [f['importance'] for f in features]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(names)), values)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlabel('Importance')
    ax.set_title('Top Feature Importances')
    ax.invert_yaxis()

    plt.tight_layout()
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=100, bbox_inches='tight')
    plt.close()


def plot_model_comparison(results, filename=None):
    """Plot model comparison bar chart."""
    names = [r['model_name'] for r in results]
    rmse_values = [r['rmse'] for r in results]
    r2_values = [r['r2'] for r in results]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(names, rmse_values, color=['#4c72b0', '#55a868'])
    axes[0].set_ylabel('RMSE ($)')
    axes[0].set_title('RMSE Comparison')

    axes[1].bar(names, r2_values, color=['#4c72b0', '#55a868'])
    axes[1].set_ylabel('R2 Score')
    axes[1].set_title('R2 Comparison')
    axes[1].set_ylim(0, 1)

    plt.tight_layout()
    if filename:
        plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=100, bbox_inches='tight')
    plt.close()
