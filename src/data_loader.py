import torch
import pandas as pd
import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
import torch_geometric.data

def load_data(config):
    data_dir = config['paths']['data_dir']
    dataset_filename = config['paths']['dataset_filename']
    data_path = os.path.join(data_dir, dataset_filename)

    if not os.path.exists(data_path):
        print(f"Error: Data file '{data_path}' does not exist.")
        return None

    try:
        df = pd.read_csv(data_path)
        print(f"Successfully loaded dataset: {data_path}")
    except Exception as e:
        print(f"Failed to load dataset: {e}")
        return None

    feature_cols = config['data']['feature_cols']
    target_col = config['data']['target_col']
    derive_features = config['data'].get('derive_features', True)

    # Keep only feature columns present in the CSV.
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        print(f"Warning: feature columns {missing_cols} not found in the dataset; skipping them.")
        feature_cols = [c for c in feature_cols if c in df.columns]
    if not feature_cols:
        print("Error: no valid feature columns remain after filtering.")
        return None

    df_features = df[feature_cols].copy()
    df_features = df_features.fillna(0)

    # Derived features
    if derive_features:
        if 'Con_avg' in feature_cols and 'Con_total' in feature_cols:
            df_features['Con_avg_ratio'] = df_features['Con_avg'] / (df_features['Con_total'] + 1e-8)
        if 'Con_total' in feature_cols and 'Num_sample' in feature_cols:
            df_features['Con_per_sample'] = df_features['Con_total'] / (df_features['Num_sample'] + 1e-8)
        if 'Con_med' in feature_cols and 'Con_avg' in feature_cols:
            df_features['Con_med_avg_ratio'] = df_features['Con_med'] / (df_features['Con_avg'] + 1e-8)
        # Note: Con_med_log and Fre_log are not generated here; they will be transformed per-fold

    new_feature_cols = list(df_features.columns)
    X_raw = df_features.values

    # Target encoding
    y_raw = df[target_col].values
    if y_raw.dtype == 'object' or not pd.api.types.is_numeric_dtype(y_raw):
        le = LabelEncoder()
        y = le.fit_transform(y_raw)
        label_map = {i: label for i, label in enumerate(le.classes_)}
    else:
        y = y_raw.astype(int)
        label_map = {i: str(i) for i in sorted(pd.unique(y))}

    x = torch.tensor(X_raw, dtype=torch.float)
    y = torch.tensor(y, dtype=torch.long)

    data = torch_geometric.data.Data(x=x, y=y)

    if 'Name' in df.columns:
        data.idx_to_pollutant = {i: name for i, name in enumerate(df['Name'].values)}
    else:
        data.idx_to_pollutant = {i: f'Pollutant_{i}' for i in range(len(y))}

    data.idx_to_region = label_map
    data.region_to_idx = {v: k for k, v in label_map.items()}
    data.num_nodes = x.shape[0]
    data.num_features = x.shape[1]
    data.num_classes = len(label_map)
    data.feature_names = new_feature_cols

    return data