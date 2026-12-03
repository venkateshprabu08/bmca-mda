"""
GMCF-MDA v2 Model Architecture
Graph-Masked Cross-Fusion for Metabolite-Disease Association Prediction

Improvements over v1:
 - Disease CategoryGate (from GCMDA): injects learned category embeddings
   into disease node representations via gated residual addition.
 - All other components retained: Multi-Kernel GCN, Adaptive Layer Pool,
   Cross-Attention Fusion, NMF branch.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import remove_self_loops


# ============================================================
#  1. MULTI-KERNEL GCN
# ============================================================

class MultiKernelGCN(nn.Module):
    def __init__(self, n_kernels, in_channels, out_channels):
        super().__init__()
        self.kernels = nn.ModuleList([
            GCNConv(in_channels, out_channels) for _ in range(n_kernels)
        ])

    def forward(self, x, edge_index):
        out = None
        for gcn in self.kernels:
            h = F.relu(gcn(x, edge_index))
            out = h if out is None else out + h
        return out


# ============================================================
#  2. ADAPTIVE LAYER POOLING
# ============================================================

class AdaptiveLayerPool(nn.Module):
    def __init__(self, in_channels, alpha=0.9):
        super().__init__()
        self.alpha = alpha
        self.linear_score = nn.Linear(in_channels, 1)
        self.gcn_score = GCNConv(in_channels, 1, add_self_loops=False)

    def forward(self, x, edge_index):
        edge_index_clean, _ = remove_self_loops(edge_index)
        return (self.alpha * self.linear_score(x) +
                (1 - self.alpha) * self.gcn_score(x, edge_index_clean))


# ============================================================
#  3. SINGLE-VIEW ENCODER
# ============================================================

class ViewEncoder(nn.Module):
    def __init__(self, n_nodes, n_hidden, n_out, n_layers=3,
                 n_kernels=2, dropout=0.3, alpha=0.9):
        super().__init__()
        self.dropout = dropout

        self.layers = nn.ModuleList()
        self.layers.append(MultiKernelGCN(n_kernels, n_nodes, n_hidden))
        for _ in range(n_layers - 2):
            self.layers.append(MultiKernelGCN(n_kernels, n_hidden, n_hidden))
        self.layers.append(MultiKernelGCN(n_kernels, n_hidden, n_out))

        self.pool = AdaptiveLayerPool(n_out, alpha=alpha)
        self.proj_first = (nn.Linear(n_hidden, n_out)
                           if n_hidden != n_out else nn.Identity())

    def forward(self, x, edge_index):
        layer_outputs = []
        h = F.dropout(x, p=self.dropout, training=self.training)
        for layer in self.layers:
            h = layer(h, edge_index)
            h = F.dropout(h, p=self.dropout, training=self.training)
            layer_outputs.append(h)

        # Project lower layers to n_out if needed
        if (len(layer_outputs) > 1 and
                layer_outputs[0].shape[-1] != layer_outputs[-1].shape[-1]):
            for i in range(len(layer_outputs) - 1):
                if layer_outputs[i].shape[-1] != layer_outputs[-1].shape[-1]:
                    layer_outputs[i] = self.proj_first(layer_outputs[i])

        weights = [self.pool(lo, edge_index) for lo in layer_outputs]
        w_stack = torch.softmax(torch.cat(weights, dim=-1), dim=-1)

        node_features = sum(
            w_stack[:, i:i+1] * layer_outputs[i]
            for i in range(len(layer_outputs))
        )
        return node_features


# ============================================================
#  4. DISEASE CATEGORY GATE (from GCMDA)
# ============================================================

class CategoryGate(nn.Module):
    """
    Gated residual: blends a learned category embedding into
    GCN disease embeddings.
      gate = sigmoid(W[gcn || cat] + b)
      output = gcn + gate * cat_proj
    """
    def __init__(self, nhid):
        super().__init__()
        self.gate_layer = nn.Linear(nhid * 2, nhid)

    def forward(self, gcn_feat, cat_feat):
        gate = torch.sigmoid(
            self.gate_layer(torch.cat([gcn_feat, cat_feat], dim=-1)))
        return gcn_feat + gate * cat_feat


# ============================================================
#  5. CROSS-ATTENTION FUSION
# ============================================================

class CrossAttentionFusion(nn.Module):
    def __init__(self, gcn_dim, nmf_dim, n_heads=4, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = gcn_dim // n_heads
        assert gcn_dim % n_heads == 0

        self.nmf_proj = nn.Sequential(
            nn.Linear(nmf_dim, gcn_dim), nn.ReLU(), nn.Dropout(dropout))

        self.q_proj = nn.Linear(gcn_dim, gcn_dim)
        self.k_proj = nn.Linear(gcn_dim, gcn_dim)
        self.v_proj = nn.Linear(gcn_dim, gcn_dim)

        self.q_proj_rev = nn.Linear(gcn_dim, gcn_dim)
        self.k_proj_rev = nn.Linear(gcn_dim, gcn_dim)
        self.v_proj_rev = nn.Linear(gcn_dim, gcn_dim)

        self.gate = nn.Sequential(nn.Linear(gcn_dim * 2, gcn_dim), nn.Sigmoid())
        self.out_proj = nn.Sequential(
            nn.LayerNorm(gcn_dim), nn.Linear(gcn_dim, gcn_dim),
            nn.ReLU(), nn.Dropout(dropout))

    def _attention(self, q, k, v):
        B, H, D = q.shape[0], self.n_heads, self.head_dim
        q = q.view(B, H, D).unsqueeze(2)
        k = k.view(B, H, D).unsqueeze(2)
        v = v.view(B, H, D).unsqueeze(2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, v).squeeze(2).reshape(B, -1)

    def forward(self, gcn_features, nmf_features):
        nmf_proj = self.nmf_proj(nmf_features)
        # GCN -> NMF attention
        a1 = self._attention(
            self.q_proj(gcn_features), self.k_proj(nmf_proj),
            self.v_proj(nmf_proj))
        # NMF -> GCN attention
        a2 = self._attention(
            self.q_proj_rev(nmf_proj), self.k_proj_rev(gcn_features),
            self.v_proj_rev(gcn_features))
        gate = self.gate(torch.cat([a1, a2], dim=-1))
        fused = gate * a1 + (1 - gate) * a2
        return self.out_proj(fused + gcn_features)


# ============================================================
#  6. MAIN MODEL: GMCF-MDA
# ============================================================

class GMCF_MDA(nn.Module):
    """
    Architecture:
      1. 4x ViewEncoder (multi-kernel GCN) with learnable view weights
      2. Disease CategoryGate (new in v2)
      3. NMF branch (dense layers)
      4. Cross-attention fusion (GCN x NMF)
      5. MLP classifier -> 2-class output
    """

    def __init__(self, n_metabolites, n_diseases, gcn_hidden=128,
                 gcn_out=96, gcn_layers=3, gcn_kernels=2, nmf_rank=90,
                 attention_heads=4, mlp_hidden=128, dropout=0.3,
                 num_categories=12, cat_emb_dim=16, alpha_pool=0.9):
        super().__init__()

        self.n_metabolites = n_metabolites
        self.n_diseases = n_diseases
        self.total_nodes = n_metabolites + n_diseases
        self.gcn_out = gcn_out
        self.nmf_dim = 2 * nmf_rank

        # -- Multi-view GCN encoders (4 views)
        self.view_encoders = nn.ModuleList([
            ViewEncoder(self.total_nodes, gcn_hidden, gcn_out,
                        n_layers=gcn_layers, n_kernels=gcn_kernels,
                        dropout=dropout, alpha=alpha_pool)
            for _ in range(4)
        ])
        self.view_weights = nn.Parameter(torch.ones(4) / 4)

        # -- Disease category embedding (GCMDA-inspired)
        self.cat_embedding = nn.Embedding(num_categories, cat_emb_dim)
        nn.init.xavier_uniform_(self.cat_embedding.weight)
        self.cat_proj = nn.Sequential(
            nn.Linear(cat_emb_dim, gcn_out), nn.ReLU())
        self.cat_gate = CategoryGate(gcn_out)

        # -- NMF branch
        self.nmf_branch = nn.Sequential(
            nn.Linear(self.nmf_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout))

        # -- Cross-attention fusion
        self.cross_attention = CrossAttentionFusion(
            gcn_dim=gcn_out, nmf_dim=64,
            n_heads=attention_heads, dropout=dropout)

        # -- MLP classifier
        self.classifier = nn.Sequential(
            nn.Linear(gcn_out, mlp_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(mlp_hidden, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 2))

    def get_node_embeddings(self, graph_views):
        view_outputs = []
        for i, (het_mat, edge_index) in enumerate(graph_views):
            view_outputs.append(self.view_encoders[i](het_mat, edge_index))
        weights = torch.softmax(self.view_weights, dim=0)
        return sum(weights[i] * view_outputs[i] for i in range(len(view_outputs)))

    def forward(self, pairs, graph_views, nmf_features, disease_cat_ids):
        """
        Args:
            pairs:           (B, 2) LongTensor
            graph_views:     list of (het_matrix, edge_index)
            nmf_features:    (B, 2*nmf_rank) FloatTensor
            disease_cat_ids: (D,) LongTensor -- category IDs for all diseases
        """
        # 1. Node embeddings from multi-view GCN
        node_features = self.get_node_embeddings(graph_views)

        # 2. Split into metabolite / disease embeddings
        meta_emb = node_features[:self.n_metabolites]  # (M, gcn_out)
        dis_emb = node_features[self.n_metabolites:]   # (D, gcn_out)

        # 3. Inject disease category embeddings via gated residual
        cat_vec = self.cat_embedding(disease_cat_ids)  # (D, cat_emb_dim)
        cat_proj = self.cat_proj(cat_vec)              # (D, gcn_out)
        dis_enhanced = self.cat_gate(dis_emb, cat_proj)  # (D, gcn_out)

        # 4. Pair embeddings (element-wise product)
        pair_meta = meta_emb[pairs[:, 0]]                  # (B, gcn_out)
        pair_dis = dis_enhanced[pairs[:, 1]]                # (B, gcn_out)
        gcn_pair_emb = pair_meta * pair_dis                 # (B, gcn_out)

        # 5. NMF branch
        nmf_emb = self.nmf_branch(nmf_features)

        # 6. Cross-attention fusion
        fused = self.cross_attention(gcn_pair_emb, nmf_emb)

        # 7. Classification
        logits = self.classifier(fused)

        return fused, logits
