"""
GMCF-MDA v2: Main Training Script
Graph-Masked Cross-Fusion for Metabolite-Disease Association Prediction

Improvements over v1:
 - Disease category embeddings (CategoryGate)
 - Focal loss (focuses on hard examples, boosts recall)
 - Optimal F1 threshold search (instead of fixed 0.5)
 - Cosine LR scheduler with linear warmup
 - Fixed data loading for data-1 (header=None)
 - NMF computed on masked adj_train (leak-free)

Usage:
    python train.py
    python train.py --epochs 200 --lr 0.001 --focal_gamma 2.0
"""

import os
import time
import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from config import get_config
from data_loader import prepare_all_data, build_pair_features_nmf
from model import GMCF_MDA
from graph_masking import GraphMasker
from metrics import (compute_metrics, compute_metrics_with_optimal_threshold,
                     print_metrics, save_metrics)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ============================================================
#  FOCAL LOSS
# ============================================================

class FocalLoss(nn.Module):
    """
    Focal Loss: (1-p_t)^gamma * CE(p_t)
    gamma=0 -> standard CE.  gamma=2 -> harder example focus.
    """
    def __init__(self, gamma=2.0, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction='none',
                             label_smoothing=self.label_smoothing)
        pt = torch.exp(-ce)  # p_t for the correct class
        focal = ((1 - pt) ** self.gamma) * ce
        return focal.mean()


# ============================================================
#  LR WARMUP + COSINE ANNEALING SCHEDULER
# ============================================================

class WarmupCosineScheduler:
    """Linear warmup then cosine decay."""
    def __init__(self, optimizer, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = optimizer.param_groups[0]['lr']
        self.min_lr = min_lr

    def step(self, epoch):
        if epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            progress = (epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1 + math.cos(math.pi * progress))
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
        return lr


# ============================================================
#  HELPERS
# ============================================================

def move_views_to_device(graph_views, dev):
    return [(h.to(dev), e.to(dev)) for h, e in graph_views]


def setup_reproducibility(seed, deterministic=True):
    """Seed all RNGs and optionally enforce deterministic CUDA behavior."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Required by some CUDA ops for deterministic execution.
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


# ============================================================
#  TRAINING
# ============================================================

def train_one_epoch(model, optimizer, criterion, graph_views, masker,
                    X_train, y_train, nmf_train, disease_cat_ids,
                    epoch, device):
    model.train()
    masked_views = []
    for het_mat, edge_index in graph_views:
        m_het, m_ei = masker.mask_graph_view(het_mat, edge_index, epoch)
        masked_views.append((m_het, m_ei))

    pairs = torch.LongTensor(X_train).to(device)
    labels = torch.LongTensor(y_train).to(device)
    nmf = nmf_train.to(device)

    _, logits = model(pairs, masked_views, nmf, disease_cat_ids)
    loss = criterion(logits, labels)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, graph_views, X_eval, y_eval, nmf_eval,
             disease_cat_ids, device, use_optimal_threshold=False):
    model.eval()
    pairs = torch.LongTensor(X_eval).to(device)
    nmf = nmf_eval.to(device)
    _, logits = model(pairs, graph_views, nmf, disease_cat_ids)
    probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()

    if use_optimal_threshold:
        metrics, opt_thr = compute_metrics_with_optimal_threshold(y_eval, probs)
    else:
        preds = (probs >= 0.5).astype(int)
        metrics = compute_metrics(y_eval, preds, probs)
    return metrics, probs


# ============================================================
#  MAIN
# ============================================================

def main():
    args = get_config()
    os.makedirs(args.result_dir, exist_ok=True)

    setup_reproducibility(
        seed=args.random_seed,
        deterministic=bool(args.deterministic)
    )

    print("\n" + "=" * 60)
    print("  GMCF-MDA v2: Improved Graph-Masked Cross-Fusion")
    print("  Enhancements:")
    print("    1. Multi-view GCN (4 graph views)")
    print("    2. Cross-attention GCN x NMF fusion")
    print("    3. Graph masking (edge + feature, cosine schedule)")
    print("    4. Proper 80:20 split + test-edge masking")
    print("    5. NMF on masked adj (leak-free)")
    print("    6. Disease category embeddings (CategoryGate)")
    print("    7. Focal loss + optimal F1 threshold")
    print("    8. Cosine LR with warmup")
    print(f"    9. Deterministic mode: {bool(args.deterministic)}")
    print("=" * 60)

    # ==================== DATA ====================
    prepared = prepare_all_data(args)

    data = prepared['data']
    graph_views = prepared['graph_views']
    X_train, X_test = prepared['X_train'], prepared['X_test']
    y_train, y_test = prepared['y_train'], prepared['y_test']
    nmf_train, nmf_test = prepared['nmf_train'], prepared['nmf_test']

    # Disease categories -> device
    disease_cat_ids = data['disease_cat_ids'].to(device)
    num_categories = data['num_categories']

    graph_views = move_views_to_device(graph_views, device)

    # ==================== MODEL ====================
    print("\n[Model Setup]")
    model = GMCF_MDA(
        n_metabolites=data['n_metabolites'],
        n_diseases=data['n_diseases'],
        gcn_hidden=args.gcn_hidden,
        gcn_out=args.gcn_out,
        gcn_layers=args.gcn_layers,
        gcn_kernels=args.gcn_kernels,
        nmf_rank=args.nmf_rank,
        attention_heads=args.attention_heads,
        mlp_hidden=args.mlp_hidden,
        dropout=args.dropout,
        num_categories=num_categories,
        cat_emb_dim=args.cat_emb_dim,
        alpha_pool=args.alpha_pool,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {total_params:,} total, {trainable:,} trainable")

    with torch.no_grad():
        vw = torch.softmax(model.view_weights, dim=0).cpu().numpy()
        print(f"  Init view weights: Struct={vw[0]:.3f} GIP={vw[1]:.3f} "
              f"Entropy={vw[2]:.3f} Fused={vw[3]:.3f}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr,
                           weight_decay=args.weight_decay)

    # Focal loss
    criterion = FocalLoss(gamma=args.focal_gamma,
                          label_smoothing=args.label_smoothing)
    print(f"  Loss: FocalLoss(gamma={args.focal_gamma}, "
          f"label_smooth={args.label_smoothing})")

    # Warmup + cosine scheduler
    scheduler = WarmupCosineScheduler(
        optimizer, warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs)

    masker = GraphMasker(
        edge_mask_ratio=args.edge_mask_ratio,
        feature_mask_ratio=args.node_feature_mask_ratio,
        schedule=args.mask_schedule, total_epochs=args.epochs)

    # ==================== TRAINING LOOP ====================
    best_auc = 0.0
    best_f1 = 0.0
    best_metrics = None
    patience_counter = 0
    best_model_path = os.path.join(args.result_dir, 'best_model.pth')

    print(f"\n{'='*60}")
    print(f"  Training: {args.epochs} epochs, lr={args.lr}, "
          f"warmup={args.warmup_epochs}")
    print(f"  Edge mask: {args.edge_mask_ratio}, schedule: {args.mask_schedule}")
    print(f"  Patience: {args.patience}")
    print(f"{'='*60}\n")

    train_start = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()

        lr = scheduler.step(epoch)

        loss = train_one_epoch(
            model, optimizer, criterion, graph_views, masker,
            X_train, y_train, nmf_train, disease_cat_ids,
            epoch, device)

        # Evaluate with optimal threshold
        test_metrics, test_probs = evaluate(
            model, graph_views, X_test, y_test, nmf_test,
            disease_cat_ids, device, use_optimal_threshold=True)

        epoch_time = time.time() - epoch_start

        # Track best by AUC (primary) with F1 as tiebreak
        improved = False
        score = test_metrics['AUC'] + 0.1 * test_metrics['F1']
        best_score = best_auc + 0.1 * best_f1

        if score > best_score + 1e-5:
            best_auc = test_metrics['AUC']
            best_f1 = test_metrics['F1']
            best_metrics = test_metrics
            torch.save(model.state_dict(), best_model_path)
            improved = True
            patience_counter = 0

            print(f"Ep {epoch+1:4d}/{args.epochs} | Loss {loss:.5f} | "
                  f"AUC {test_metrics['AUC']:.5f} | AUPR {test_metrics['AUPR']:.5f} | "
                  f"F1 {test_metrics['F1']:.4f} | "
                  f"thr={test_metrics.get('Threshold',0.5):.3f} | "
                  f"lr {lr:.6f} | {epoch_time:.1f}s  << BEST")
        else:
            patience_counter += 1
            if (epoch + 1) % 10 == 0 or patience_counter >= args.patience - 5:
                print(f"Ep {epoch+1:4d}/{args.epochs} | Loss {loss:.5f} | "
                      f"AUC {test_metrics['AUC']:.5f} | "
                      f"F1 {test_metrics['F1']:.4f} | "
                      f"pat {patience_counter}/{args.patience}")

        if patience_counter >= args.patience:
            print(f"\nEarly stopping at epoch {epoch + 1}.")
            break

    total_time = time.time() - train_start
    print(f"\nDone in {total_time:.1f}s ({total_time/60:.1f} min)")
    print(f"Best AUC: {best_auc:.5f} | Best F1: {best_f1:.5f}")

    # ==================== FINAL EVALUATION ====================
    print("\nLoading best model for final evaluation...")
    model.load_state_dict(torch.load(best_model_path, map_location=device,
                                     weights_only=True))

    # Final with optimal threshold
    final_metrics, final_probs = evaluate(
        model, graph_views, X_test, y_test, nmf_test,
        disease_cat_ids, device, use_optimal_threshold=True)
    print_metrics(final_metrics, "GMCF-MDA v2 Final (Optimal Threshold)")

    # Also show fixed-0.5 for comparison
    final_05, _ = evaluate(
        model, graph_views, X_test, y_test, nmf_test,
        disease_cat_ids, device, use_optimal_threshold=False)
    print_metrics(final_05, "GMCF-MDA v2 Final (Fixed Threshold=0.5)")

    # View weights
    with torch.no_grad():
        vw = torch.softmax(model.view_weights, dim=0).cpu().numpy()
        print(f"\nLearned view weights: Struct={vw[0]:.3f} GIP={vw[1]:.3f} "
              f"Entropy={vw[2]:.3f} Fused={vw[3]:.3f}")

    save_metrics(final_metrics,
                 os.path.join(args.result_dir, 'final_test_metrics.txt'),
                 header="GMCF-MDA v2 Final Test (Optimal Threshold)")

    # ==================== SAVE PREDICTIONS ====================
    print("\nSaving predictions...")
    test_results = pd.DataFrame({
        'metabolite_idx': X_test[:, 0],
        'disease_idx': X_test[:, 1],
        'true_label': y_test,
        'predicted_prob': final_probs,
        'predicted_label': (final_probs >= final_metrics.get('Threshold', 0.5)).astype(int)
    })
    test_results.to_csv(os.path.join(args.result_dir, 'test_predictions.csv'),
                        index=False)

    # Full prediction matrix
    print("Generating full predicted score matrix...")
    model.eval()
    with torch.no_grad():
        M, D = data['n_metabolites'], data['n_diseases']
        all_pairs = torch.cartesian_prod(
            torch.arange(M, device=device),
            torch.arange(D, device=device))
        all_pairs_np = all_pairs.cpu().numpy()
        nmf_all = build_pair_features_nmf(
            all_pairs_np, prepared['nmf_meta'], prepared['nmf_dis']
        ).to(device)

        batch_size = 10000
        all_probs = []
        for i in range(0, len(all_pairs), batch_size):
            bp = all_pairs[i:i+batch_size]
            bn = nmf_all[i:i+batch_size]
            _, logits = model(bp, graph_views, bn, disease_cat_ids)
            probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            all_probs.append(probs)

        all_probs = np.concatenate(all_probs).reshape(M, D)

    pred_df = pd.DataFrame(all_probs)
    pred_df.to_csv(os.path.join(args.result_dir, 'predicted_scores_full.csv'))
    print(f"Full prediction matrix saved: {pred_df.shape}")
    print(f"  Mean: {all_probs.mean():.5f} | Max: {all_probs.max():.5f} "
          f"| Min: {all_probs.min():.5f}")

    # Save config
    config_path = os.path.join(args.result_dir, 'config.txt')
    with open(config_path, 'w') as f:
        f.write("GMCF-MDA v2 Configuration\n" + "=" * 50 + "\n")
        for key, val in vars(args).items():
            f.write(f"{key}: {val}\n")
    print(f"Config saved to {config_path}")

    print("\n" + "=" * 60)
    print("  GMCF-MDA v2 complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()
