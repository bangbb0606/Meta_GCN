import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, auc, \
    precision_recall_curve
from src.analysis import run_all_analyses, save_average_feature_importance, save_average_node_importance, \
    compute_full_node_importance
from src.metrics import MetricsTracker, calculate_final_metrics, save_final_metrics
from src.graph_constructor import GraphConstructor
from src.baselines import run_baselines, gcn_summary_long, plot_model_comparison
from src.stability import feature_importance_stability, node_importance_stability, cross_model_feature_agreement
import torch_geometric.data
import os
import pandas as pd


def apply_log1p_based_on_train(train_X, val_X):
    """
    For each feature, if all values in the training set are non-negative,
    apply log1p to both training and validation sets for that feature.
    """
    train_log = train_X.copy()
    val_log = val_X.copy()
    for col in range(train_X.shape[1]):
        if np.all(train_X[:, col] >= 0):
            # clip to 0 first so a negative validation outlier (outside the
            # training range) does not turn log1p into NaN
            train_log[:, col] = np.log1p(np.clip(train_X[:, col], 0, None))
            val_log[:, col] = np.log1p(np.clip(val_X[:, col], 0, None))
        # otherwise keep unchanged
    return train_log, val_log


def build_inductive_val_edges(X_train: np.ndarray, X_val: np.ndarray, config):
    """
    No edges between validation nodes.
    """
    strategy = config['graph'].get('construction_strategy', 'knn')
    n_train = X_train.shape[0]
    n_val = X_val.shape[0]
    edges = []

    if strategy == "knn":
        gamma = 1.0 / X_train.shape[1]
        sim = rbf_kernel(X_val, X_train, gamma=gamma)
        k = min(config['graph'].get('k_neighbors', 5), max(3, int(n_train ** 0.5)))
        if k > n_train:
            print(f"Warning: k={k} > n_train={n_train}, setting k=n_train")
            k = n_train

        for val_local_idx in range(n_val):
            topk_train_idx = np.argsort(sim[val_local_idx])[-k:]
            for tr_idx in topk_train_idx:
                global_val_idx = n_train + val_local_idx
                edges.append([tr_idx, global_val_idx])
                edges.append([global_val_idx, tr_idx])

    elif strategy == "correlation":
        from scipy.stats import pearsonr
        threshold = config['graph'].get('correlation_threshold', 0.7)
        for val_local_idx in range(n_val):
            xv = X_val[val_local_idx]
            for tr_idx in range(n_train):
                xt = X_train[tr_idx]
                corr, _ = pearsonr(xv, xt)
                if abs(corr) > threshold:
                    global_val_idx = n_train + val_local_idx
                    edges.append([tr_idx, global_val_idx])
                    edges.append([global_val_idx, tr_idx])

    if len(edges) == 0:
        edge_index = torch.tensor([[], []], dtype=torch.long)
    else:
        edge_index = torch.tensor(edges).T.contiguous()
        edge_index = torch.unique(edge_index, dim=1)
    return edge_index


def train_and_validate(model, train_data, val_data, config, fold=None, val_mask=None):
    assert val_mask is not None and val_mask.sum() > 0, "val_mask is empty or None."

    device = next(model.parameters()).device

    optimizer = torch.optim.AdamW(model.parameters(), lr=config['training']['learning_rate'],
                                  weight_decay=config['training']['weight_decay'])
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config['training']['learning_rate'] * 10,
        total_steps=config['training']['epochs'],
        pct_start=0.3
    )

    metrics_tracker = MetricsTracker(config, len(train_data.region_to_idx))
    best_val_loss = float('inf')
    patience_counter = 0

    train_y = train_data.y.cpu().numpy()
    class_counts = np.bincount(train_y, minlength=len(train_data.region_to_idx))
    class_weights = torch.tensor(1.0 / class_counts, dtype=torch.float).to(device)
    class_weights = class_weights / class_weights.sum() * len(class_counts)

    for epoch in range(1, config['training']['epochs'] + 1):
        model.train()
        optimizer.zero_grad()
        out, _ = model(train_data.x, train_data.edge_index)
        loss = F.cross_entropy(out, train_data.y, weight=class_weights, label_smoothing=0.1)
        loss.backward()
        optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_out, _ = model(val_data.x, val_data.edge_index)
            val_out_masked = val_out[val_mask]
            val_y_masked = val_data.y[val_mask]
            val_loss = F.cross_entropy(val_out_masked, val_y_masked)
            pred = val_out_masked.argmax(dim=1)
            pred_proba = F.softmax(val_out_masked, dim=1)

        metrics_tracker.update(epoch, loss.item(), val_loss.item(),
                               val_y_masked.cpu().numpy(),
                               pred.cpu().numpy(),
                               pred_proba.cpu().numpy())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(config['paths']['results_dir'], f'best_model_fold_{fold}.pth'))
        else:
            patience_counter += 1
            if patience_counter >= config['training']['patience']:
                print(f"Early stopping triggered at epoch {epoch}")
                break

        if epoch % 10 == 0:
            acc = (pred == val_y_masked).sum().item() / pred.shape[0]
            current_lr = optimizer.param_groups[0]['lr']
            print(
                f'Fold {fold}, Epoch: {epoch:03d}, Train Loss: {loss.item():.4f}, Val Loss: {val_loss.item():.4f}, Val Acc: {acc:.4f}, LR: {current_lr:.6f}')

    metrics_tracker.save_to_excel(fold)

    # Reload the best checkpoint (lowest validation loss) and re-run inference
    # so the returned predictions match the saved model, not the last epoch.
    best_path = os.path.join(config['paths']['results_dir'], f'best_model_fold_{fold}.pth')
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()
    with torch.no_grad():
        val_out, _ = model(val_data.x, val_data.edge_index)
        val_out_masked = val_out[val_mask]
        pred = val_out_masked.argmax(dim=1)
        pred_proba = F.softmax(val_out_masked, dim=1)
        val_y_masked = val_data.y[val_mask]

    pred_np = pred.cpu().numpy()
    proba_np = pred_proba.cpu().numpy()
    y_true_np = val_y_masked.cpu().numpy()
    return pred_np, proba_np, y_true_np


def train_model_with_cv(model_class, data, config):
    k_folds = config['training'].get('k_folds', 5)
    device = torch.device('cuda' if torch.cuda.is_available() and config['training']['use_cuda'] else 'cpu')

    skf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
    all_y_true, all_y_pred, all_y_pred_proba = [], [], []
    fold_metrics = []

    full_y = data.y.cpu().numpy()
    full_x = data.x.cpu().numpy()

    graph_constructor = GraphConstructor(config)

    all_feature_importances = []
    all_node_dfs_map = {method: [] for method in
                        ['variance', 'magnitude', 'gradient', 'perturbation', 'pagerank', 'boundary', 'combined']}
    all_full_node_dfs = []

    splits = list(skf.split(full_x, full_y))
    for fold, (train_idx, val_idx) in enumerate(splits):
        print(f"\n{'=' * 20} Fold {fold + 1}/{k_folds} {'=' * 20}")

        # log1p
        train_X_raw = full_x[train_idx]
        val_X_raw = full_x[val_idx]
        train_X_log, val_X_log = apply_log1p_based_on_train(train_X_raw, val_X_raw)

        # RobustScaler
        scaler = RobustScaler()
        train_X = scaler.fit_transform(train_X_log)
        val_X = scaler.transform(val_X_log)

        # Training
        train_edge_index = graph_constructor.build_edges(train_X)
        train_data = torch_geometric.data.Data(
            x=torch.tensor(train_X, dtype=torch.float).to(device),
            y=torch.tensor(full_y[train_idx], dtype=torch.long).to(device),
            edge_index=train_edge_index.to(device)
        )
        train_data.region_to_idx = data.region_to_idx
        train_data.idx_to_region = data.idx_to_region
        train_data.feature_names = data.feature_names
        # Node order here is train_idx (0..n_train-1): map back to original row names.
        train_data.idx_to_pollutant = {i: data.idx_to_pollutant[int(train_idx[i])] for i in range(len(train_idx))}

        # Validation
        val_graph_x = np.vstack([train_X, val_X])
        val_graph_y = np.hstack([full_y[train_idx], full_y[val_idx]])
        inductive_edge_index = build_inductive_val_edges(train_X, val_X, config)

        val_data = torch_geometric.data.Data(
            x=torch.tensor(val_graph_x, dtype=torch.float).to(device),
            y=torch.tensor(val_graph_y, dtype=torch.long).to(device),
            edge_index=inductive_edge_index.to(device)
        )
        val_data.region_to_idx = data.region_to_idx
        val_data.idx_to_region = data.idx_to_region
        val_data.feature_names = data.feature_names
        # val_data node order is [train_idx..., val_idx...]: map each position to
        # its original row name, otherwise the "identified pollutants" would be
        # labelled with the wrong compound names.
        val_orig_idx = np.concatenate([train_idx, val_idx])
        val_data.idx_to_pollutant = {i: data.idx_to_pollutant[int(val_orig_idx[i])] for i in range(len(val_orig_idx))}

        n_train_nodes = len(train_idx)
        n_val_nodes = len(val_idx)
        val_mask = torch.tensor([False] * n_train_nodes + [True] * n_val_nodes, dtype=torch.bool).to(device)
        val_data.val_mask = val_mask

        # Create model
        model = model_class(
            input_dim=data.num_features,
            hidden_dim=config['model']['hidden_dim'],
            embedding_dim=config['model']['embedding_dim'],
            output_dim=len(data.region_to_idx),
            num_layers=config['model']['num_layers'],
            dropout=config['model']['dropout']
        ).to(device)

        # Train and get validation set predictions
        fold_preds, fold_preds_proba, val_labels = train_and_validate(
            model, train_data, val_data, config, fold + 1, val_mask
        )

        val_labels_from_data = val_data.y[val_mask].cpu().numpy()
        assert np.array_equal(val_labels, val_labels_from_data), "Label mismatch"

        all_y_true.extend(val_labels)
        all_y_pred.extend(fold_preds)
        all_y_pred_proba.append(fold_preds_proba)

        is_binary = (len(np.unique(val_labels)) == 2)
        avg_mode = 'binary' if is_binary else 'weighted'
        acc = accuracy_score(val_labels, fold_preds)
        prec = precision_score(val_labels, fold_preds, average=avg_mode, zero_division=0)
        rec = recall_score(val_labels, fold_preds, average=avg_mode, zero_division=0)
        f1 = f1_score(val_labels, fold_preds, average=avg_mode, zero_division=0)
        fold_met = {'fold': fold + 1, 'accuracy': acc, 'precision': prec, 'recall': rec, 'f1_score': f1}
        if is_binary:
            try:
                auc_roc = roc_auc_score(val_labels, fold_preds_proba[:, 1])
                precision_vals, recall_vals, _ = precision_recall_curve(val_labels, fold_preds_proba[:, 1])
                auc_pr = auc(recall_vals, precision_vals)
                fold_met['auc_roc'] = auc_roc
                fold_met['auc_pr'] = auc_pr
            except Exception as e:
                print(f"Warning: failed for fold {fold + 1}: {e}")
                fold_met['auc_roc'] = 0.0
                fold_met['auc_pr'] = 0.0
        fold_metrics.append(fold_met)

        # Run analyses
        fold_results = run_all_analyses(model, val_data, config, val_labels, fold_preds, fold + 1)

        all_feature_importances.append(fold_results['feature_importance'])
        for method, df in fold_results['node_dfs'].items():
            all_node_dfs_map[method].append(df)

        # Full-graph node importance (every pollutant scored every fold) for the
        # cross-fold stability evaluation of the "regional indicators".
        all_full_node_dfs.append(compute_full_node_importance(model, val_data, config))

    class_names = [data.idx_to_region[i] for i in range(len(data.region_to_idx))]
    all_y_pred_proba_np = np.vstack(all_y_pred_proba)
    final_metrics = calculate_final_metrics(all_y_true, all_y_pred, all_y_pred_proba_np)
    save_final_metrics(final_metrics, config, all_y_true, all_y_pred, class_names, all_y_pred_proba_np)

    # Save
    df_fold_metrics = pd.DataFrame(fold_metrics)
    summary = df_fold_metrics.drop(columns=['fold']).agg(['mean', 'std']).round(4)
    summary.insert(0, 'metric', summary.index)
    summary_path = os.path.join(config['paths']['results_dir'], 'cv_summary.xlsx')
    with pd.ExcelWriter(summary_path) as writer:
        df_fold_metrics.to_excel(writer, sheet_name='PerFold', index=False)
        summary.to_excel(writer, sheet_name='MeanStd', index=False)

    save_average_feature_importance(all_feature_importances, data.feature_names, config)

    for method, dfs in all_node_dfs_map.items():
        if dfs:
            save_average_node_importance(dfs, method, config)

    # ------------------------------------------------------------------
    # Reviewer response: (1) baseline comparison, (2) importance stability.
    # ------------------------------------------------------------------
    analysis_cfg = config.get('analysis', {})
    baseline_seed = analysis_cfg.get('baseline_seed', 42)
    stability_top_k = tuple(analysis_cfg.get('stability_top_k', [10, 20, 30]))

    # (1) Simpler non-graph baselines with identical CV splits & preprocessing.
    baseline_summary, baseline_per_fold, rf_importances = run_baselines(
        full_x, full_y, config, splits, seed=baseline_seed)
    plot_model_comparison(gcn_summary_long(fold_metrics), baseline_summary, config)

    # (2a) Descriptor-level feature importance stability across folds.
    feature_importance_stability(all_feature_importances, data.feature_names, config)

    # (2b) Pollutant (regional indicator) importance stability across folds.
    if len(all_full_node_dfs) >= 2:
        node_importance_stability(all_full_node_dfs, config, top_k=stability_top_k)

    # (2c) Cross-model agreement (GCN gradient vs Random Forest Gini).
    rf_importances = np.asarray(rf_importances)
    if rf_importances.ndim == 2 and rf_importances.shape[0] == len(all_feature_importances):
        cross_model_feature_agreement(
            np.asarray(all_feature_importances), rf_importances, data.feature_names, config)