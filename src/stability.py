"""
Feature / pollutant importance stability evaluation.

Addresses the reviewer request: before claiming the identified pollutants are
reliable regional indicators, quantify how stable the importance rankings are
across the cross-validation folds.

Two levels are evaluated:

1. *Descriptor-level* feature importance (gradient-based, one vector per fold)
   -> pairwise Spearman rank correlation + per-feature mean/std/rank.

2. *Pollutant-level* importance (the "regional indicators"). Each fold scores
   every pollutant on the full graph, so the ranking is directly comparable
   across folds -> pairwise Spearman + top-k Jaccard overlap.

This module is torch-free: it consumes already-computed importance arrays /
DataFrames so it can be unit-tested in isolation and stays independent of the
graph backend.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _pairwise_spearman(matrix, nan_policy='omit'):
    """Mean and std of the pairwise Spearman rank correlation between rows.

    Parameters
    ----------
    matrix : np.ndarray of shape (n_folds, n_items)
        One importance vector per fold.

    Returns
    -------
    (mean_rho, std_rho, rhos) where ``rhos`` holds every upper-triangle value.
    """
    matrix = np.asarray(matrix, dtype=float)
    n = matrix.shape[0]
    rhos = []
    for i in range(n):
        for j in range(i + 1, n):
            rho, _ = spearmanr(matrix[i], matrix[j], nan_policy=nan_policy)
            rhos.append(rho)
    rhos = np.array(rhos) if rhos else np.array([np.nan])
    return float(np.nanmean(rhos)), float(np.nanstd(rhos)), rhos


def _topk_jaccard(name_sets_list, k):
    """Average pairwise Jaccard index of the top-k items across folds."""
    sets = [set(s[:k]) for s in name_sets_list]
    vals = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            inter = len(sets[i] & sets[j])
            union = len(sets[i] | sets[j])
            vals.append(inter / union if union > 0 else 0.0)
    return float(np.mean(vals)) if vals else float('nan')


def feature_importance_stability(all_importances, feature_names, config):
    """Descriptor-level feature importance stability across folds.

    Parameters
    ----------
    all_importances : list/array of shape (n_folds, n_features)
    feature_names : list of str

    Returns
    -------
    dict with keys ``mean_spearman``, ``std_spearman`` and ``df`` (per-feature).
    """
    results_dir = config['paths']['results_dir']
    os.makedirs(results_dir, exist_ok=True)

    imp = np.asarray(all_importances, dtype=float)
    n_folds, n_feat = imp.shape

    mean_rho, std_rho, _ = _pairwise_spearman(imp)

    # Per-feature statistics.
    ranks = np.argsort(np.argsort(-imp, axis=1), axis=1) + 1  # 1 == most important
    df = pd.DataFrame({
        'Feature': list(feature_names),
        'Mean Importance': imp.mean(axis=0),
        'Std Importance': imp.std(axis=0),
        'Mean Rank': ranks.mean(axis=0),
        'Std Rank': ranks.std(axis=0),
    })
    df['CV'] = df['Std Importance'] / (df['Mean Importance'].abs() + 1e-12)
    df = df.sort_values('Mean Rank').reset_index(drop=True)

    # Spearman correlation matrix across folds.
    corr_mat = pd.DataFrame(
        [[spearmanr(imp[i], imp[j]).correlation for j in range(n_folds)] for i in range(n_folds)],
        index=[f'Fold {i + 1}' for i in range(n_folds)],
        columns=[f'Fold {j + 1}' for j in range(n_folds)],
    )

    with pd.ExcelWriter(os.path.join(results_dir, 'feature_importance_stability.xlsx')) as writer:
        pd.DataFrame({
            'Mean pairwise Spearman (rank)': [mean_rho],
            'Std pairwise Spearman': [std_rho],
        }).to_excel(writer, sheet_name='Summary', index=False)
        df.to_excel(writer, sheet_name='PerFeature', index=False)
        corr_mat.to_excel(writer, sheet_name='SpearmanMatrix')

    _plot_feature_stability(df, corr_mat, mean_rho, results_dir)
    print(f"Feature importance stability saved to: "
          f"{os.path.join(results_dir, 'feature_importance_stability.xlsx')}")

    return {'mean_spearman': mean_rho, 'std_spearman': std_rho, 'df': df}


def _plot_feature_stability(df, corr_mat, mean_rho, results_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # Left: mean importance with per-feature error bars.
    ax = axes[0]
    order = df.sort_values('Mean Importance', ascending=True)
    ax.barh(order['Feature'], order['Mean Importance'],
            xerr=order['Std Importance'], capsize=3, color='#2E86AB', alpha=0.85)
    ax.set_xlabel('Mean Gradient Importance')
    ax.set_title('Feature Importance (mean ± std across folds)', fontweight='bold')

    # Right: fold-to-fold rank correlation heatmap.
    ax = axes[1]
    sns.heatmap(corr_mat, annot=True, fmt='.2f', cmap='YlOrRd_r', vmin=-1, vmax=1,
                square=True, cbar_kws={'label': 'Spearman ρ'}, ax=ax)
    ax.set_title(f'Rank stability (mean ρ = {mean_rho:.3f})', fontweight='bold')

    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'feature_importance_stability.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def node_importance_stability(node_dfs, config, score_col='Score', top_k=(10, 20, 30)):
    """Pollutant (node) importance stability across folds.

    Parameters
    ----------
    node_dfs : list of pd.DataFrame, one per fold
        Each must contain at least ``'Pollutant Name'`` and ``score_col``.
        The frames are expected to cover *all* pollutants (full-graph scoring),
        so the same pollutant appears in every fold.
    score_col : str
        Column holding the importance score.
    top_k : tuple of int
        Sizes at which to evaluate top-k set overlap (Jaccard).

    Returns
    -------
    dict with ``mean_spearman``, ``std_spearman``, ``topk_jaccard`` and the
    per-pollutant averaged DataFrame.
    """
    results_dir = config['paths']['results_dir']
    os.makedirs(results_dir, exist_ok=True)

    # Align every fold onto a common pollutant axis (union of names).
    all_names = []
    for df in node_dfs:
        all_names.extend(df['Pollutant Name'].tolist())
    names = list(dict.fromkeys(all_names))

    score_matrix = np.full((len(node_dfs), len(names)), np.nan)
    for i, df in enumerate(node_dfs):
        lookup = dict(zip(df['Pollutant Name'], df[score_col]))
        score_matrix[i] = [lookup.get(n, np.nan) for n in names]

    mean_rho, std_rho, _ = _pairwise_spearman(score_matrix)

    # Top-k overlap across folds.
    ranked_names = []
    for i in range(len(node_dfs)):
        order = np.argsort(score_matrix[i])[::-1]
        ranked_names.append([names[j] for j in order if not np.isnan(score_matrix[i, j])])
    topk_jaccard = {k: _topk_jaccard(ranked_names, k) for k in top_k}

    # Per-pollutant averaged ranking.
    ranks = np.array([
        np.argsort(np.argsort(-score_matrix[i])) for i in range(len(node_dfs))
    ], dtype=float) + 1  # 1 == most important
    per_pollutant = pd.DataFrame({
        'Pollutant Name': names,
        'Mean Score': np.nanmean(score_matrix, axis=0),
        'Std Score': np.nanstd(score_matrix, axis=0),
        'Mean Rank': np.nanmean(ranks, axis=0),
        'Std Rank': np.nanstd(ranks, axis=0),
    }).sort_values('Mean Rank').reset_index(drop=True)

    # Attach the majority label if available.
    if 'Label' in node_dfs[0].columns:
        label_lookup = {}
        for df in node_dfs:
            for _, row in df.iterrows():
                label_lookup.setdefault(row['Pollutant Name'], []).append(row['Label'])
        per_pollutant['Label'] = per_pollutant['Pollutant Name'].map(
            lambda n: pd.Series(label_lookup.get(n, [np.nan])).mode()[0]
            if n in label_lookup else np.nan)

    # Persist.
    corr_mat = pd.DataFrame(
        [[spearmanr(score_matrix[i], score_matrix[j], nan_policy='omit').correlation
          for j in range(len(node_dfs))] for i in range(len(node_dfs))],
        index=[f'Fold {i + 1}' for i in range(len(node_dfs))],
        columns=[f'Fold {j + 1}' for j in range(len(node_dfs))],
    )
    with pd.ExcelWriter(os.path.join(results_dir, 'pollutant_importance_stability.xlsx')) as writer:
        pd.DataFrame({
            'Mean pairwise Spearman (rank)': [mean_rho],
            'Std pairwise Spearman': [std_rho],
            **{f'Top-{k} Jaccard': [v] for k, v in topk_jaccard.items()},
        }).to_excel(writer, sheet_name='Summary', index=False)
        per_pollutant.to_excel(writer, sheet_name='PerPollutant', index=False)
        corr_mat.to_excel(writer, sheet_name='SpearmanMatrix')

    _plot_node_stability(per_pollutant, corr_mat, mean_rho, topk_jaccard, results_dir)
    print(f"Pollutant importance stability saved to: "
          f"{os.path.join(results_dir, 'pollutant_importance_stability.xlsx')}")

    return {
        'mean_spearman': mean_rho,
        'std_spearman': std_rho,
        'topk_jaccard': topk_jaccard,
        'per_pollutant': per_pollutant,
    }


def _plot_node_stability(per_pollutant, corr_mat, mean_rho, topk_jaccard, results_dir):
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Left: top pollutants by mean rank (+- std across folds).
    ax = axes[0]
    top = per_pollutant.sort_values('Mean Rank', ascending=True).head(25).iloc[::-1]
    colors = ['#2E86AB' if (pd.isna(l) or l == 0) else '#A23B72' for l in top['Label']] \
        if 'Label' in top.columns else '#2E86AB'
    ax.barh(top['Pollutant Name'], top['Mean Rank'], xerr=top['Std Rank'], capsize=3,
            color=colors, alpha=0.85)
    ax.set_xlabel('Mean Rank (1 = most important)')
    ax.invert_xaxis()  # smaller rank = more important, shown to the right
    ax.set_title('Top pollutants — mean rank across folds', fontweight='bold')

    # Right: fold-to-fold Spearman heatmap.
    ax = axes[1]
    sns.heatmap(corr_mat, annot=True, fmt='.2f', cmap='YlOrRd_r', vmin=-1, vmax=1,
                square=True, cbar_kws={'label': 'Spearman ρ'}, ax=ax)
    title = f'Rank stability (mean ρ = {mean_rho:.3f})'
    if topk_jaccard:
        title += '\n' + ', '.join(f'Top-{k} J={v:.2f}' for k, v in topk_jaccard.items())
    ax.set_title(title, fontweight='bold')

    fig.tight_layout()
    fig.savefig(os.path.join(results_dir, 'pollutant_importance_stability.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def cross_model_feature_agreement(gcn_importances, rf_importances, feature_names, config):
    """Agreement between Meta-GCN gradient importance and Random Forest Gini
    importance (a simpler, independent model), as extra evidence of stability.

    Parameters
    ----------
    gcn_importances : array (n_folds, n_features)
    rf_importances : array (n_folds, n_features)
    """
    results_dir = config['paths']['results_dir']
    os.makedirs(results_dir, exist_ok=True)

    gcn = np.asarray(gcn_importances, dtype=float)
    rf = np.asarray(rf_importances, dtype=float)

    if gcn.ndim != 2 or rf.ndim != 2 or gcn.shape != rf.shape:
        print("Skipping cross-model agreement: shapes do not match.")
        return None

    # Per-fold agreement.
    per_fold_rho = [spearmanr(gcn[i], rf[i]).correlation for i in range(gcn.shape[0])]
    # Agreement between fold-averaged importance vectors.
    avg_rho, _ = spearmanr(gcn.mean(axis=0), rf.mean(axis=0))

    df = pd.DataFrame({
        'Feature': list(feature_names),
        'Mean GCN Gradient Importance': gcn.mean(axis=0),
        'Mean RF Gini Importance': rf.mean(axis=0),
    })
    df['GCN Rank'] = df['Mean GCN Gradient Importance'].rank(ascending=False)
    df['RF Rank'] = df['Mean RF Gini Importance'].rank(ascending=False)
    df.to_excel(os.path.join(results_dir, 'feature_importance_cross_model.xlsx'), index=False)

    summary = pd.DataFrame({
        'Mean per-fold Spearman (GCN vs RF)': [float(np.mean(per_fold_rho))],
        'Spearman of fold-averaged vectors': [float(avg_rho)],
    })
    summary.to_excel(os.path.join(results_dir, 'feature_importance_cross_model_summary.xlsx'), index=False)
    print(f"Cross-model feature importance agreement saved to: "
          f"{os.path.join(results_dir, 'feature_importance_cross_model.xlsx')}")
    return {'per_fold_rho': per_fold_rho, 'avg_rho': float(avg_rho)}
