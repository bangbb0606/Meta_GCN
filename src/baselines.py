"""
Simpler baseline model comparison.

Runs several non-graph machine-learning baselines (Logistic Regression,
k-Nearest Neighbours, Support Vector Machine, Random Forest and Gradient
Boosting) using the *identical* stratified k-fold splits and leakage-free
preprocessing (log1p fitted on the training fold only + RobustScaler) as the
Meta-GCN pipeline. This makes the comparison directly fair: the baselines see
exactly the same training/validation partitions and the same feature values,
the only difference being that they do not exploit the graph structure.

This module is deliberately torch-free so it can be run (and tested) in
isolation, and it is also invoked from ``src.train`` after the GCN CV loop.
"""

import os
import numpy as np
import pandas as pd

from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, precision_recall_curve, auc)

# Metric display order for figures/tables.
METRIC_ORDER = ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc', 'auc_pr']


def _log1p_on_train(train_X, val_X):
    """Feature-wise log1p fitted on the training fold only (leakage-free).

    Mirrors ``src.train.apply_log1p_based_on_train`` but is duplicated here so
    this module keeps zero torch dependency.
    """
    train_log = train_X.copy()
    val_log = val_X.copy()
    for col in range(train_X.shape[1]):
        if np.all(train_X[:, col] >= 0):
            train_log[:, col] = np.log1p(np.clip(train_X[:, col], 0, None))
            val_log[:, col] = np.log1p(np.clip(val_X[:, col], 0, None))
    return train_log, val_log


def _baseline_models(seed):
    return {
        'Logistic Regression': LogisticRegression(C=1.0, max_iter=2000, random_state=seed),
        'k-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
        'Support Vector Machine': SVC(C=1.0, kernel='rbf', probability=True, random_state=seed),
        'Random Forest': RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=500, learning_rate=0.05,
                                                        random_state=seed),
    }


def _fold_metrics(y_true, y_pred, y_proba, is_binary):
    avg = 'binary' if is_binary else 'weighted'
    m = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=avg, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=avg, zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average=avg, zero_division=0),
    }
    if is_binary and y_proba is not None:
        try:
            m['auc_roc'] = roc_auc_score(y_true, y_proba[:, 1])
            p, r, _ = precision_recall_curve(y_true, y_proba[:, 1])
            m['auc_pr'] = auc(r, p)
        except Exception:
            m['auc_roc'] = 0.0
            m['auc_pr'] = 0.0
    return m


def run_baselines(X, y, config, fold_indices, seed=42):
    """Run simpler baselines on the given stratified CV splits.

    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Raw node features (before log1p / scaling).
    y : np.ndarray of shape (n_samples,)
        Integer class labels.
    config : dict
        Parsed ``config.yaml``.
    fold_indices : iterable of (train_idx, val_idx)
        Exactly the splits produced by the GCN's StratifiedKFold, so the two
        comparisons share identical partitions.
    seed : int
        Random seed for the stochastic models.

    Returns
    -------
    summary_long : pd.DataFrame
        Columns: model, metric, mean, std (one row per model × metric).
    per_fold_df : pd.DataFrame
        Columns: model, fold, and one column per metric.
    rf_importances : np.ndarray of shape (n_folds, n_features)
        Random Forest Gini feature importances (for cross-model stability).
    """
    models = _baseline_models(seed)
    is_binary = len(np.unique(y)) == 2
    results_dir = config['paths']['results_dir']
    os.makedirs(results_dir, exist_ok=True)

    per_fold_rows = []
    rf_importances = []

    for fold, (train_idx, val_idx) in enumerate(fold_indices):
        train_X_raw, val_X_raw = X[train_idx], X[val_idx]
        train_X_log, val_X_log = _log1p_on_train(train_X_raw, val_X_raw)

        scaler = RobustScaler()
        train_X = scaler.fit_transform(train_X_log)
        val_X = scaler.transform(val_X_log)

        y_train, y_val = y[train_idx], y[val_idx]

        for name, model in models.items():
            model.fit(train_X, y_train)
            pred = model.predict(val_X)
            proba = model.predict_proba(val_X) if hasattr(model, 'predict_proba') else None
            row = _fold_metrics(y_val, pred, proba, is_binary)
            row.update({'fold': fold + 1, 'model': name})
            per_fold_rows.append(row)

            if name == 'Random Forest':
                rf_importances.append(model.feature_importances_)

    per_fold_df = pd.DataFrame(per_fold_rows)
    metric_cols = [c for c in per_fold_df.columns if c not in ('fold', 'model')]

    # Build the long-format summary (model, metric, mean, std).
    summary_long = per_fold_df.groupby('model')[metric_cols].agg(['mean', 'std'])
    summary_long.columns = ['_'.join(c).strip() for c in summary_long.columns]
    summary_long = summary_long.reset_index()
    summary_long = pd.melt(
        summary_long,
        id_vars=['model'],
        value_vars=[f'{m}_mean' for m in metric_cols] + [f'{m}_std' for m in metric_cols],
        var_name='metric_stat',
        value_name='value',
    )
    summary_long['metric'] = summary_long['metric_stat'].str.replace('_mean$|_std$', '', regex=True)
    summary_long['stat'] = summary_long['metric_stat'].str.endswith('std').map({True: 'std', False: 'mean'})
    summary_long = summary_long.pivot_table(index=['model', 'metric'], columns='stat', values='value').reset_index()
    summary_long = summary_long.rename(columns={'mean': 'mean', 'std': 'std'}).round(4)

    # Persist both per-fold and summary tables.
    per_fold_df.to_excel(os.path.join(results_dir, 'baseline_cv_metrics.xlsx'), index=False)
    summary_long.to_excel(os.path.join(results_dir, 'baseline_cv_summary.xlsx'), index=False)
    print(f"Baseline comparison saved to: {os.path.join(results_dir, 'baseline_cv_metrics.xlsx')}")

    rf_importances = np.array(rf_importances) if rf_importances else np.empty((0, X.shape[1]))
    return summary_long, per_fold_df, rf_importances


def gcn_summary_long(fold_metrics):
    """Convert the GCN per-fold metric records into the same long format.

    Parameters
    ----------
    fold_metrics : list of dict
        The ``fold_metrics`` list accumulated in ``train_model_with_cv``.

    Returns
    -------
    pd.DataFrame with columns model, metric, mean, std.
    """
    df = pd.DataFrame(fold_metrics)
    metric_cols = [c for c in df.columns if c != 'fold']
    summary = df[metric_cols].agg(['mean', 'std']).round(4).reset_index()
    summary = summary.rename(columns={'index': 'stat'})
    summary = pd.melt(summary, id_vars=['stat'], var_name='metric', value_name='value')
    summary = summary.pivot_table(index='metric', columns='stat', values='value').reset_index()
    summary['model'] = 'Meta-GCN (ours)'
    return summary[['model', 'metric', 'mean', 'std']]


def plot_model_comparison(gcn_summary, baseline_summary, config):
    """Grouped bar chart of mean metric (+/- std) for Meta-GCN vs baselines."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    results_dir = config['paths']['results_dir']
    os.makedirs(results_dir, exist_ok=True)

    combined = pd.concat([gcn_summary, baseline_summary], ignore_index=True)
    combined = combined[combined['metric'].isin(METRIC_ORDER)]

    model_order = ['Meta-GCN (ours)'] + list(baseline_summary['model'].unique())
    metric_labels = {
        'accuracy': 'Accuracy', 'precision': 'Precision', 'recall': 'Recall',
        'f1_score': 'F1', 'auc_roc': 'ROC-AUC', 'auc_pr': 'PR-AUC',
    }
    combined['metric_label'] = combined['metric'].map(metric_labels)

    n_metrics = combined['metric_label'].nunique()
    fig, axes = plt.subplots(1, n_metrics, figsize=(4.2 * n_metrics, 5), sharey=False)
    if n_metrics == 1:
        axes = [axes]

    for ax, (metric, label) in zip(axes, list(metric_labels.items())):
        sub = combined[combined['metric'] == metric]
        sub = sub.set_index('model').loc[[m for m in model_order if m in sub['model'].unique()]].reset_index()
        bars = ax.bar(
            sub['model'], sub['mean'],
            yerr=sub['std'],
            capsize=4, alpha=0.9, color='#2E86AB',
        )
        bars[0].set_color('#A23B72')  # highlight Meta-GCN
        ax.set_title(label, fontweight='bold')
        ax.set_ylim(0, min(1.05, max(sub['mean'] + sub['std']) * 1.25 + 0.05))
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub['model'], rotation=45, ha='right', fontsize=9)
        ax.grid(axis='y', alpha=0.3)

    fig.suptitle('Model Comparison (stratified 5-fold CV, mean ± std)', fontweight='bold', y=1.02)
    fig.tight_layout()
    out_path = os.path.join(results_dir, 'model_comparison.png')
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Model comparison figure saved to: {out_path}")

    # Also write a single combined table for the manuscript.
    combined = combined.drop(columns=['metric_label'])
    combined.to_excel(os.path.join(results_dir, 'model_comparison_summary.xlsx'), index=False)
    return combined
