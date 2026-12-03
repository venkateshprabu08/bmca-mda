"""
GMCF-MDA v2: Graph masking for training augmentation.
"""

import torch
import math


class GraphMasker:
    """
    Performs edge masking + node feature masking during training.
    Supports constant / linear / cosine schedules for the mask ratio.
    """

    def __init__(self, edge_mask_ratio=0.1, feature_mask_ratio=0.05,
                 schedule='cosine', total_epochs=200):
        self.base_edge_ratio = edge_mask_ratio
        self.base_feat_ratio = feature_mask_ratio
        self.schedule = schedule
        self.total_epochs = total_epochs

    def _get_ratio(self, base, epoch):
        if self.schedule == 'constant':
            return base
        progress = epoch / max(self.total_epochs, 1)
        if self.schedule == 'linear':
            return base * progress
        # cosine: ramp from 0 to base
        return base * 0.5 * (1 - math.cos(math.pi * progress))

    def mask_graph_view(self, het_matrix, edge_index, epoch):
        edge_ratio = self._get_ratio(self.base_edge_ratio, epoch)
        feat_ratio = self._get_ratio(self.base_feat_ratio, epoch)

        # Edge masking
        n_edges = edge_index.shape[1]
        n_mask = int(n_edges * edge_ratio)
        if n_mask > 0:
            keep = torch.ones(n_edges, dtype=torch.bool,
                              device=edge_index.device)
            drop_idx = torch.randperm(n_edges, device=edge_index.device)[:n_mask]
            keep[drop_idx] = False
            edge_index = edge_index[:, keep]

        # Feature masking (zero-out random entries)
        het_masked = het_matrix.clone()
        if feat_ratio > 0:
            mask = torch.rand_like(het_masked) < feat_ratio
            het_masked[mask] = 0.0

        return het_masked, edge_index
