"""
GMCF-MDA v2: Evaluation metrics with optimal threshold search.
"""

import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    accuracy_score, precision_score, recall_score,
    matthews_corrcoef, confusion_matrix, precision_recall_curve
)


def find_optimal_threshold(y_true, probs, metric='f1'):
    """
    Search for the probability threshold that maximizes F1
    using the precision-recall curve.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    # Compute F1 at each threshold
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_f1 = f1_scores[best_idx]
    return best_threshold, best_f1


def compute_metrics(y_true, y_pred, probs):
    """Compute all classification metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics = {
        'AUC': roc_auc_score(y_true, probs),
        'AUPR': average_precision_score(y_true, probs),
        'Accuracy': accuracy_score(y_true, y_pred),
        'F1': f1_score(y_true, y_pred),
        'Recall': recall_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred),
        'Specificity': tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        'MCC': matthews_corrcoef(y_true, y_pred),
        'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn,
    }
    return metrics


def compute_metrics_with_optimal_threshold(y_true, probs):
    """
    Compute metrics using the F1-optimal threshold instead of fixed 0.5.
    Returns (metrics_dict, optimal_threshold).
    """
    opt_thr, _ = find_optimal_threshold(y_true, probs)
    y_pred = (probs >= opt_thr).astype(int)
    metrics = compute_metrics(y_true, y_pred, probs)
    metrics['Threshold'] = opt_thr
    return metrics, opt_thr


def print_metrics(metrics, header="Results"):
    print(f"\n{'='*55}")
    print(f"  {header}")
    print(f"{'='*55}")
    for key in ['AUC', 'AUPR', 'Accuracy', 'F1', 'Recall',
                'Precision', 'Specificity', 'MCC']:
        print(f"  {key:14s}: {metrics[key]:.5f}")
    if 'Threshold' in metrics:
        print(f"  {'Threshold':14s}: {metrics['Threshold']:.4f}")
    print(f"  TP={metrics['TP']}  TN={metrics['TN']}  "
          f"FP={metrics['FP']}  FN={metrics['FN']}")
    print(f"{'='*55}")


def save_metrics(metrics, filepath, header="Results"):
    with open(filepath, 'w') as f:
        f.write(f"{header}\n{'='*55}\n")
        for key in ['AUC', 'AUPR', 'Accuracy', 'F1', 'Recall',
                    'Precision', 'Specificity', 'MCC']:
            f.write(f"  {key:14s}: {metrics[key]:.5f}\n")
        if 'Threshold' in metrics:
            f.write(f"  {'Threshold':14s}: {metrics['Threshold']:.4f}\n")
        f.write(f"  TP={metrics['TP']}  TN={metrics['TN']}  "
                f"FP={metrics['FP']}  FN={metrics['FN']}\n")
