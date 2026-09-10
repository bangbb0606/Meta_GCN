import pandas as pd
import os
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, \
    classification_report, roc_auc_score, precision_recall_curve, auc

class MetricsTracker:
    def __init__(self, config, num_classes):
        self.config = config
        self.num_classes = num_classes
        self.metrics_history = {
            'epoch': [], 'train_loss': [], 'val_loss': [], 'val_acc': [],
            'val_precision': [], 'val_recall': [], 'val_f1': []
        }
        if num_classes == 2:
            self.metrics_history['val_auc'] = []

    def update(self, epoch, train_loss, val_loss, y_true, y_pred, y_pred_proba=None):
        self.metrics_history['epoch'].append(epoch)
        self.metrics_history['train_loss'].append(train_loss)
        self.metrics_history['val_loss'].append(val_loss)
        self.metrics_history['val_acc'].append(accuracy_score(y_true, y_pred))
        avg_mode = 'binary' if self.num_classes == 2 else 'weighted'
        self.metrics_history['val_precision'].append(precision_score(y_true, y_pred, average=avg_mode, zero_division=0))
        self.metrics_history['val_recall'].append(recall_score(y_true, y_pred, average=avg_mode, zero_division=0))
        self.metrics_history['val_f1'].append(f1_score(y_true, y_pred, average=avg_mode, zero_division=0))

        if self.num_classes == 2 and y_pred_proba is not None:
            try:
                auc_score = roc_auc_score(y_true, y_pred_proba[:, 1])
                self.metrics_history['val_auc'].append(auc_score)
            except Exception:
                self.metrics_history['val_auc'].append(0.0)

    def save_to_excel(self, fold=None):
        results_dir = self.config['paths']['results_dir']
        os.makedirs(results_dir, exist_ok=True)
        base_filename = 'training_metrics'
        if fold:
            base_filename += f'_fold_{fold}'
        df = pd.DataFrame(self.metrics_history)
        output_path = os.path.join(results_dir, f'{base_filename}.xlsx')
        df.to_excel(output_path, index=False)
        print(f"Training metrics saved to: {output_path}")

def calculate_final_metrics(all_y_true, all_y_pred, all_y_pred_proba=None):
    is_binary = len(np.unique(all_y_true)) == 2
    avg_mode = 'binary' if is_binary else 'weighted'
    metrics = {
        'accuracy': accuracy_score(all_y_true, all_y_pred),
        'precision': precision_score(all_y_true, all_y_pred, average=avg_mode, zero_division=0),
        'recall': recall_score(all_y_true, all_y_pred, average=avg_mode, zero_division=0),
        'f1_score': f1_score(all_y_true, all_y_pred, average=avg_mode, zero_division=0)
    }
    if is_binary and all_y_pred_proba is not None:
        try:
            metrics['auc_roc'] = roc_auc_score(all_y_true, all_y_pred_proba[:, 1])
            precision, recall, _ = precision_recall_curve(all_y_true, all_y_pred_proba[:, 1])
            metrics['auc_pr'] = auc(recall, precision)
        except Exception:
            metrics['auc_roc'] = 0.0
            metrics['auc_pr'] = 0.0
    return metrics

def calculate_classwise_metrics(y_true, y_pred, class_names):
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    class_metrics = pd.DataFrame({
        'ClassName': class_names,
        'Precision': [report[c]['precision'] for c in class_names],
        'Recall': [report[c]['recall'] for c in class_names],
        'F1': [report[c]['f1-score'] for c in class_names],
        'Support': [report[c]['support'] for c in class_names]
    })
    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=[f'True_{c}' for c in class_names], columns=[f'Pred_{c}' for c in class_names])
    return class_metrics, cm_df

def save_final_metrics(final_metrics, config, all_y_true, all_y_pred, class_names, all_y_pred_proba=None):
    results_dir = config['paths']['results_dir']
    os.makedirs(results_dir, exist_ok=True)
    df = pd.DataFrame([final_metrics])
    output_path = os.path.join(results_dir, 'final_cv_metrics.xlsx')
    df.to_excel(output_path, index=False)

    class_metrics, cm_df = calculate_classwise_metrics(all_y_true, all_y_pred, class_names)
    class_metrics.to_excel(os.path.join(results_dir, 'classwise_metrics.xlsx'), index=False)
    cm_df.to_excel(os.path.join(results_dir, 'confusion_matrix_details.xlsx'), index=True)

    print(f"\nCross-validation final metrics saved to: {output_path}")
    print("-" * 50)
    print("Cross-validation final results:")
    for metric, value in final_metrics.items():
        print(f"{metric.upper()}: {value:.4f}")
    print("-" * 50)