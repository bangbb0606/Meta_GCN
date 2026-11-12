import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, precision_recall_curve

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 14
plt.rcParams['axes.titlesize'] = 22
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14
plt.rcParams['legend.fontsize'] = 14
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['grid.linewidth'] = 0.8
plt.rcParams['grid.alpha'] = 0.3

COLORS = {
    'primary': '#2E86AB', 'secondary': '#A23B72', 'accent1': '#F18F01',
    'accent2': '#C73E1D', 'accent3': '#3F88C5', 'neutral4': '#6C757D'
}
TSNE_PALETTE = sns.color_palette("Set1", 2)
CMAP_HEATMAP = 'YlOrRd_r'


def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def _get_val_data(data):
    val_idx = torch.where(data.val_mask)[0].cpu().numpy()
    pollutant_names = [data.idx_to_pollutant[i] for i in val_idx]
    y_val = data.y[val_idx].cpu().numpy()
    return val_idx, pollutant_names, y_val


def _save_importance_results(df, method_name, config, title, fold=None):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)

    if fold:
        excel_path = os.path.join(results_dir, f'node_importance_{method_name}_fold_{fold}.xlsx')
        img_path = os.path.join(results_dir, f'node_importance_{method_name}_fold_{fold}.png')
    else:
        excel_path = os.path.join(results_dir, f'node_importance_{method_name}.xlsx')
        img_path = os.path.join(results_dir, f'node_importance_{method_name}.png')

    df.to_excel(excel_path, index=False)
    print(f"  - {title} data saved to: {excel_path}")

    plot_df = df.sort_values(by='Score', ascending=True).tail(50)
    fig, ax = plt.subplots(figsize=(12, 12))
    bars = ax.barh(plot_df['Pollutant Name'], plot_df['Score'], color=COLORS['accent1'], alpha=0.85, height=0.7)
    for i, bar in enumerate(bars):
        row = plot_df.iloc[i]
        bar.set_color(COLORS['primary'] if row['Label'] == 0 else COLORS['secondary'])

    fold_title = f" (Fold {fold})" if fold else ""
    ax.set_title(f'{title} (Top 50){fold_title}', fontsize=24, fontweight='bold', pad=20, color=COLORS['primary'])
    ax.set_xlabel('Importance Score', fontsize=18, fontweight='bold')
    ax.set_ylabel('Pollutant Name', fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    plt.tight_layout()
    plt.savefig(img_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  - {title} figure saved to: {img_path}")


def plot_confusion_matrix(y_true, y_pred, class_names, config, fold=None):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Sample Count'})
    plt.xlabel('Predicted Label', fontsize=18)
    plt.ylabel('True Label', fontsize=18)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    if len(class_names) == 2:
        tn, fp, fn, tp = cm.ravel()
        plt.text(0.5, -0.15, f'TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}', transform=plt.gca().transAxes, ha='center',
                 fontsize=14)
    title = f'Confusion Matrix (Binary) (Fold {fold})' if fold else 'Confusion Matrix (Binary)'
    plt.title(title, fontsize=22, fontweight='bold', pad=20, color=COLORS['primary'])
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f'confusion_matrix_fold_{fold}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curve(y_true, y_pred_proba, config, fold=None):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)
    if len(np.unique(y_true)) != 2:
        return
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, color=COLORS['primary'], lw=3, label=f'ROC (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate', fontsize=18)
    plt.ylabel('True Positive Rate', fontsize=18)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title(f'ROC Curve (Binary) (Fold {fold})' if fold else 'ROC Curve (Binary)', fontsize=22, fontweight='bold',
              color=COLORS['primary'])
    plt.legend(loc="lower right", fontsize=14)
    plt.savefig(os.path.join(results_dir, f'roc_curve_fold_{fold}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_pr_curve(y_true, y_pred_proba, config, fold=None):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)
    if len(np.unique(y_true)) != 2:
        return
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba[:, 1])
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(10, 8))
    plt.plot(recall, precision, color=COLORS['secondary'], lw=3, label=f'PR (AUC = {pr_auc:.4f})')
    plt.xlabel('Recall', fontsize=18)
    plt.ylabel('Precision', fontsize=18)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title(f'Precision-Recall Curve (Binary) (Fold {fold})' if fold else 'Precision-Recall Curve (Binary)',
              fontsize=22, fontweight='bold', color=COLORS['secondary'])
    plt.legend(loc="lower left", fontsize=14)
    plt.savefig(os.path.join(results_dir, f'pr_curve_fold_{fold}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_pollutant_clustering(embeddings, data, config, fold=None):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)
    val_idx = torch.where(data.val_mask)[0].cpu().numpy()
    embeddings_val = embeddings[val_idx].cpu().numpy()
    y_val = data.y[val_idx].cpu().numpy()

    perplexity_val = min(10, embeddings_val.shape[0] - 1)
    embeddings_2d = TSNE(n_components=2, random_state=42, perplexity=perplexity_val,
                         learning_rate='auto', init='pca').fit_transform(embeddings_val)

    plt.figure(figsize=(12, 10))
    unique_labels = np.unique(y_val)
    if len(unique_labels) == 2:
        colors = [TSNE_PALETTE[0] if i == 0 else TSNE_PALETTE[1] for i in y_val]
        scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=colors, s=120, alpha=0.85,
                              edgecolors='black', linewidth=0.8)
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor=TSNE_PALETTE[0], label='Class 0'),
                           Patch(facecolor=TSNE_PALETTE[1], label='Class 1')]
        plt.legend(handles=legend_elements, fontsize=14)
    else:
        scatter = plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c=y_val, cmap='viridis',
                              s=120, alpha=0.85, edgecolors='black', linewidth=0.8)
        plt.colorbar(scatter, label='Label')

    title = f'Pollutant Embedding Clustering (t-SNE, Validation Set, Fold {fold})' if fold else 'Pollutant Embedding Clustering (t-SNE, Validation Set)'
    plt.title(title, fontsize=22, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('t-SNE Dimension 1', fontsize=18)
    plt.ylabel('t-SNE Dimension 2', fontsize=18)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    if fold:
        path = os.path.join(results_dir, f'pollutant_clustering_tsne_fold_{fold}.png')
    else:
        path = os.path.join(results_dir, 'pollutant_clustering_tsne.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_feature_importance(model, data, config, fold=None):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)
    model.eval()
    data.x.requires_grad_(True)
    out, _ = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.val_mask], data.y[data.val_mask])
    loss.backward()
    importances = data.x.grad.abs().mean(dim=0).cpu().numpy()
    model.zero_grad()
    data.x.grad = None

    if fold:
        excel_path = os.path.join(results_dir, f'feature_importance_data_fold_{fold}.xlsx')
        img_path = os.path.join(results_dir, f'feature_importance_fold_{fold}.png')
    else:
        excel_path = os.path.join(results_dir, 'feature_importance_data.xlsx')
        img_path = os.path.join(results_dir, 'feature_importance.png')

    pd.DataFrame({'Feature Name': data.feature_names, 'Importance Score': importances}).to_excel(excel_path,
                                                                                                 index=False)

    plt.figure(figsize=(12, 10))
    plt.barh(data.feature_names, importances, color=COLORS['primary'])
    title = f'Feature Importance Analysis (Validation Set, Fold {fold})' if fold else 'Feature Importance Analysis (Validation Set)'
    plt.title(title, fontsize=22, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('Importance Score', fontsize=18)
    plt.ylabel('Feature Name', fontsize=18)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()
    plt.savefig(img_path, dpi=300, bbox_inches='tight')
    plt.close()
    return importances


def plot_node_importance_variance(embeddings, data, config, fold=None):
    val_idx, names, y_val = _get_val_data(data)
    scores = np.var(embeddings[val_idx].cpu().numpy(), axis=1)
    df = pd.DataFrame({'Pollutant Name': names, 'Score': scores, 'Label': y_val})
    _save_importance_results(df, 'variance', config, 'Embedding Variance', fold)
    return df


def plot_node_importance_magnitude(embeddings, data, config, fold=None):
    val_idx, names, y_val = _get_val_data(data)
    scores = np.linalg.norm(embeddings[val_idx].cpu().numpy(), axis=1)
    df = pd.DataFrame({'Pollutant Name': names, 'Score': scores, 'Label': y_val})
    _save_importance_results(df, 'magnitude', config, 'Embedding Magnitude', fold)
    return df


def plot_node_importance_gradient(model, data, config, fold=None):
    val_idx, names, y_val = _get_val_data(data)
    model.eval()
    data.x.requires_grad_(True)
    out, _ = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.val_mask], data.y[data.val_mask])
    loss.backward()
    scores = torch.norm(data.x.grad, dim=1).cpu().numpy()[val_idx]
    model.zero_grad()
    data.x.grad = None
    df = pd.DataFrame({'Pollutant Name': names, 'Score': scores, 'Label': y_val})
    _save_importance_results(df, 'gradient', config, 'Gradient-based', fold)
    return df


def plot_node_importance_perturbation(model, data, config, fold=None):
    val_idx, names, y_val = _get_val_data(data)
    model.eval()
    original_x = data.x.clone()
    with torch.no_grad():
        out_orig, _ = model(original_x, data.edge_index)
        prob_orig = F.softmax(out_orig, dim=1)[val_idx].cpu().numpy()
    noise_scale = 0.5
    perturbed_x = original_x.clone()
    perturbed_x[val_idx] += torch.randn_like(perturbed_x[val_idx]) * noise_scale
    with torch.no_grad():
        out_pert, _ = model(perturbed_x, data.edge_index)
        prob_pert = F.softmax(out_pert, dim=1)[val_idx].cpu().numpy()
    scores = np.mean(np.abs(prob_orig - prob_pert), axis=1)
    df = pd.DataFrame({'Pollutant Name': names, 'Score': scores, 'Label': y_val})
    _save_importance_results(df, 'perturbation', config, 'Feature Perturbation', fold)
    return df


def plot_node_importance_pagerank(data, config, fold=None):
    val_idx, names, y_val = _get_val_data(data)
    num_nodes = data.num_nodes
    adj = torch.zeros((num_nodes, num_nodes))
    adj[data.edge_index[0], data.edge_index[1]] = 1.0
    adj = adj + adj.T
    adj = torch.clamp(adj, max=1.0)
    deg = adj.sum(dim=1).clamp(min=1e-8)
    norm_adj = adj / deg[:, None]
    damping = 0.85
    pagerank = torch.ones(num_nodes) / num_nodes
    for _ in range(50):
        pagerank = (1 - damping) / num_nodes + damping * norm_adj.T @ pagerank
    scores = pagerank[val_idx].cpu().numpy()
    df = pd.DataFrame({'Pollutant Name': names, 'Score': scores, 'Label': y_val})
    _save_importance_results(df, 'pagerank', config, 'PageRank Structural', fold)
    return df


def plot_node_importance_boundary(embeddings, data, config, fold=None):
    val_idx, names, y_val = _get_val_data(data)
    emb = embeddings.cpu().numpy()
    y = data.y.cpu().numpy()
    class0_center = emb[y == 0].mean(axis=0)
    class1_center = emb[y == 1].mean(axis=0)
    emb_val = emb[val_idx]
    dist0 = np.linalg.norm(emb_val - class0_center, axis=1)
    dist1 = np.linalg.norm(emb_val - class1_center, axis=1)
    scores = 1.0 / (np.abs(dist0 - dist1) + 1e-8)
    df = pd.DataFrame({'Pollutant Name': names, 'Score': scores, 'Label': y_val})
    _save_importance_results(df, 'boundary', config, 'Class Boundary Distance', fold)
    return df


def plot_combined_node_importance(model, embeddings, data, config, fold=None):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)

    methods = {
        'Variance': plot_node_importance_variance(embeddings, data, config, fold),
        'Magnitude': plot_node_importance_magnitude(embeddings, data, config, fold),
        'Gradient': plot_node_importance_gradient(model, data, config, fold),
        'Perturbation': plot_node_importance_perturbation(model, data, config, fold),
        'PageRank': plot_node_importance_pagerank(data, config, fold),
        'Boundary': plot_node_importance_boundary(embeddings, data, config, fold)
    }

    combined_df = methods['Variance'][['Pollutant Name', 'Label']].copy()
    for name, df in methods.items():
        rank = df['Score'].rank(ascending=False)
        combined_df[name] = 1 - (rank - 1) / (len(rank) - 1)

    weights = {
        'Boundary': 0.45,
        'Perturbation': 0.30,
        'Gradient': 0.20,
        'Magnitude': 0.05,
        'Variance': 0.00,
        'PageRank': 0.00
    }
    active_methods = [m for m in methods.keys() if weights.get(m, 0) > 0]
    combined_df['Discriminative Score'] = sum(combined_df[m] * weights[m] for m in active_methods)
    combined_df['General Score'] = combined_df[list(methods.keys())].mean(axis=1)
    combined_df = combined_df.sort_values(by='Discriminative Score', ascending=False).reset_index(drop=True)
    combined_df['Combined Importance Score'] = combined_df['Discriminative Score']
    combined_df['Score'] = combined_df['Combined Importance Score']

    if fold:
        excel_path = os.path.join(results_dir, f'combined_node_importance_fold_{fold}.xlsx')
        img_path = os.path.join(results_dir, f'combined_node_importance_fold_{fold}.png')
    else:
        excel_path = os.path.join(results_dir, 'combined_node_importance.xlsx')
        img_path = os.path.join(results_dir, 'combined_node_importance.png')

    combined_df.to_excel(excel_path, index=False)
    print(f"Combined importance data (fold {fold}) saved to: {excel_path}")

    plot_df = combined_df.sort_values(by='Combined Importance Score', ascending=True).tail(50)
    fig, ax = plt.subplots(figsize=(12, 12))
    bars = ax.barh(plot_df['Pollutant Name'], plot_df['Combined Importance Score'], color=COLORS['accent1'], alpha=0.85,
                   height=0.7)
    for i, bar in enumerate(bars):
        row = plot_df.iloc[i]
        bar.set_color(COLORS['primary'] if row['Label'] == 0 else COLORS['secondary'])

    fold_title = f" (Fold {fold})" if fold else ""
    ax.set_title(f'Pollutant Combined Importance (Discriminative-Weighted){fold_title} (Top 50)',
                 fontsize=24, fontweight='bold', pad=20, color=COLORS['primary'])
    ax.set_xlabel('Weighted Score (0-1)', fontsize=18, fontweight='bold')
    ax.set_ylabel('Pollutant Name', fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    plt.tight_layout()
    plt.savefig(img_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Combined importance figure (fold {fold}) saved to: {img_path}")

    top_30_df = combined_df.head(30).copy()
    heatmap_df = top_30_df[list(methods.keys()) + ['Combined Importance Score']].copy()
    heatmap_df['Pollutant'] = top_30_df['Pollutant Name']
    heatmap_df = heatmap_df.set_index('Pollutant')

    if fold:
        heatmap_path = os.path.join(results_dir, f'method_comparison_heatmap_fold_{fold}.png')
    else:
        heatmap_path = os.path.join(results_dir, 'method_comparison_heatmap.png')

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(heatmap_df, annot=True, fmt=".2f", cmap='YlOrRd_r', linewidths=0.5, ax=ax,
                cbar_kws={'label': 'Normalized Rank Score'})
    fold_title = f" (Fold {fold})" if fold else ""
    ax.set_title(f'Node Importance Multi-method Comparison{fold_title} (Top 30)',
                 fontsize=22, fontweight='bold', pad=20, color=COLORS['primary'])
    ax.set_ylabel('Pollutant Name', fontsize=18, fontweight='bold')
    ax.set_xlabel('Evaluation Method', fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Method comparison heatmap (fold {fold}) saved to: {heatmap_path}")

    return combined_df


def plot_pollutant_region_heatmap(model, data, config, fold=None):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)
    model.eval()
    with torch.no_grad():
        out, _ = model(data.x, data.edge_index)
        probabilities = F.softmax(out, dim=1).cpu().numpy()
    val_idx = torch.where(data.val_mask)[0].cpu().numpy()
    region_names = [data.idx_to_region[i] for i in range(probabilities.shape[1])]
    top_indices = val_idx[np.argsort(np.max(probabilities[val_idx], axis=1))[-30:]]
    top_pollutant_names = [data.idx_to_pollutant[idx] for idx in top_indices]
    top_probabilities = probabilities[top_indices, :]

    plt.figure(figsize=(12, 14))
    im = plt.imshow(top_probabilities, cmap=CMAP_HEATMAP, aspect='auto', vmin=0, vmax=1)
    plt.xticks(range(len(region_names)), region_names, rotation=45, ha='right', fontsize=14)
    plt.yticks(range(len(top_indices)), top_pollutant_names, fontsize=14)
    plt.colorbar(im, label='Predicted Probability')

    fold_title = f" (Fold {fold})" if fold else ""
    plt.title(f'Pollutant-Region Association Heatmap (Validation Set Top30){fold_title}',
              fontsize=22, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('Region', fontsize=18)
    plt.ylabel('Pollutant', fontsize=18)
    plt.tight_layout()

    if fold:
        path = os.path.join(results_dir, f'pollutant_region_heatmap_fold_{fold}.png')
    else:
        path = os.path.join(results_dir, 'pollutant_region_heatmap.png')
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


def save_average_feature_importance(all_importances, feature_names, config):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)
    avg_importance = np.mean(all_importances, axis=0)
    df = pd.DataFrame({'Feature Name': feature_names, 'Average Importance': avg_importance})
    df = df.sort_values(by='Average Importance', ascending=False)
    df.to_excel(os.path.join(results_dir, 'average_feature_importance.xlsx'), index=False)

    plt.figure(figsize=(12, 10))
    plt.barh(df['Feature Name'], df['Average Importance'], color=COLORS['primary'])
    plt.title('Average Feature Importance (Across Folds)', fontsize=22, fontweight='bold', color=COLORS['primary'])
    plt.xlabel('Average Importance Score', fontsize=18)
    plt.ylabel('Feature Name', fontsize=18)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'average_feature_importance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Average feature importance saved to: {os.path.join(results_dir, 'average_feature_importance.xlsx')}")


def save_average_node_importance(all_node_dfs, method_name, config):
    results_dir = config['paths']['results_dir']
    ensure_dir(results_dir)
    concat_df = pd.concat(all_node_dfs, ignore_index=True)
    avg_df = concat_df.groupby('Pollutant Name').agg({
        'Score': 'mean',
        'Label': lambda x: x.mode()[0]
    }).reset_index()
    avg_df = avg_df.sort_values(by='Score', ascending=False)

    excel_path = os.path.join(results_dir, f'average_node_importance_{method_name}.xlsx')
    avg_df.to_excel(excel_path, index=False)

    plot_df = avg_df.sort_values(by='Score', ascending=True).tail(50)
    fig, ax = plt.subplots(figsize=(12, 12))
    bars = ax.barh(plot_df['Pollutant Name'], plot_df['Score'], color=COLORS['accent1'], alpha=0.85, height=0.7)
    for i, bar in enumerate(bars):
        row = plot_df.iloc[i]
        bar.set_color(COLORS['primary'] if row['Label'] == 0 else COLORS['secondary'])

    ax.set_title(f'Average {method_name.capitalize()} Importance (Top 50, Across Folds)',
                 fontsize=24, fontweight='bold', pad=20, color=COLORS['primary'])
    ax.set_xlabel('Average Importance Score', fontsize=18, fontweight='bold')
    ax.set_ylabel('Pollutant Name', fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=14)
    plt.tight_layout()
    img_path = os.path.join(results_dir, f'average_node_importance_{method_name}.png')
    plt.savefig(img_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Average {method_name} node importance saved to: {excel_path}")


def run_all_analyses(model, data, config, y_true=None, y_pred=None, fold=None):

    if y_true is not None and y_pred is not None:
        class_names = [data.idx_to_region[i] for i in range(len(data.region_to_idx))]
        plot_confusion_matrix(y_true, y_pred, class_names, config, fold)
        if len(class_names) == 2:
            pred_proba = model.predict_proba(data.x, data.edge_index)
            val_idx = torch.where(data.val_mask)[0].cpu().numpy()
            plot_roc_curve(y_true, pred_proba[val_idx], config, fold)
            plot_pr_curve(y_true, pred_proba[val_idx], config, fold)

    model.eval()
    with torch.no_grad():
        _, embeddings = model(data.x, data.edge_index)

    plot_pollutant_clustering(embeddings, data, config, fold)
    imp = plot_feature_importance(model, data, config, fold)

    node_dfs = {}
    node_dfs['variance'] = plot_node_importance_variance(embeddings, data, config, fold)
    node_dfs['magnitude'] = plot_node_importance_magnitude(embeddings, data, config, fold)
    node_dfs['gradient'] = plot_node_importance_gradient(model, data, config, fold)
    node_dfs['perturbation'] = plot_node_importance_perturbation(model, data, config, fold)
    node_dfs['pagerank'] = plot_node_importance_pagerank(data, config, fold)
    node_dfs['boundary'] = plot_node_importance_boundary(embeddings, data, config, fold)

    combined_df = plot_combined_node_importance(model, embeddings, data, config, fold)
    node_dfs['combined'] = combined_df
    plot_pollutant_region_heatmap(model, data, config, fold)

    return {
        'feature_importance': imp,
        'node_dfs': node_dfs
    }


def compute_full_node_importance(model, data, config):
    """Node (pollutant) importance over the *full* graph, mapped to global names.

    Unlike the per-fold helpers above (which only rank the validation nodes and
    therefore place each pollutant in exactly one fold), this function scores
    every node in ``data`` (which, in the CV loop, contains all train+val nodes).
    That means every pollutant receives a score in every fold, which is what
    makes a cross-fold *stability* analysis possible (see ``src.stability``).

    Returns a DataFrame with columns ``Pollutant Name``, ``Label``, one column
    per method and the weighted ``Score`` (the discriminative score).
    """
    dev = data.x.device
    num_nodes = data.num_nodes
    names = [data.idx_to_pollutant[i] for i in range(num_nodes)]
    y = data.y.cpu().numpy()

    model.eval()
    with torch.no_grad():
        _, embeddings = model(data.x, data.edge_index)
    emb = embeddings.cpu().numpy()

    magnitude = np.linalg.norm(emb, axis=1)
    variance = np.var(emb, axis=1)

    # Gradient-based importance over all nodes (loss still defined on val_mask).
    data.x.requires_grad_(True)
    out, _ = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.val_mask], data.y[data.val_mask])
    loss.backward()
    gradient = torch.norm(data.x.grad, dim=1).cpu().numpy()
    model.zero_grad()
    data.x.grad = None
    data.x.requires_grad_(False)

    # Perturbation importance (fixed-seed noise for reproducibility).
    original_x = data.x.clone()
    with torch.no_grad():
        out_orig, _ = model(original_x, data.edge_index)
        prob_orig = F.softmax(out_orig, dim=1).cpu().numpy()
    g = torch.Generator(device=dev).manual_seed(0)
    noise = torch.randn(original_x.shape, device=dev, generator=g) * 0.5
    perturbed_x = original_x + noise
    with torch.no_grad():
        out_pert, _ = model(perturbed_x, data.edge_index)
        prob_pert = F.softmax(out_pert, dim=1).cpu().numpy()
    perturbation = np.mean(np.abs(prob_orig - prob_pert), axis=1)

    # PageRank on the symmetrised adjacency (device-agnostic).
    adj = torch.zeros((num_nodes, num_nodes), device=dev)
    adj[data.edge_index[0], data.edge_index[1]] = 1.0
    adj = adj + adj.T
    adj = torch.clamp(adj, max=1.0)
    deg = adj.sum(dim=1).clamp(min=1e-8)
    norm_adj = adj / deg[:, None]
    damping = 0.85
    pagerank = torch.ones(num_nodes, device=dev) / num_nodes
    for _ in range(50):
        pagerank = (1 - damping) / num_nodes + damping * norm_adj.T @ pagerank
    pagerank = pagerank.cpu().numpy()

    # Class-boundary distance (requires binary labels).
    if len(np.unique(y)) == 2:
        class0_center = emb[y == 0].mean(axis=0)
        class1_center = emb[y == 1].mean(axis=0)
        dist0 = np.linalg.norm(emb - class0_center, axis=1)
        dist1 = np.linalg.norm(emb - class1_center, axis=1)
        boundary = 1.0 / (np.abs(dist0 - dist1) + 1e-8)
    else:
        boundary = np.zeros(num_nodes)

    methods = {
        'Variance': variance,
        'Magnitude': magnitude,
        'Gradient': gradient,
        'Perturbation': perturbation,
        'PageRank': pagerank,
        'Boundary': boundary,
    }

    df = pd.DataFrame({'Pollutant Name': names, 'Label': y})
    for name, scores in methods.items():
        rank = pd.Series(scores).rank(ascending=False)
        df[name] = 1 - (rank - 1) / (len(rank) - 1)

    weights = {
        'Boundary': 0.45,
        'Perturbation': 0.30,
        'Gradient': 0.20,
        'Magnitude': 0.05,
        'Variance': 0.00,
        'PageRank': 0.00,
    }
    active_methods = [m for m in methods.keys() if weights.get(m, 0) > 0]
    df['Score'] = sum(df[m] * weights[m] for m in active_methods)
    df = df.sort_values('Score', ascending=False).reset_index(drop=True)
    return df