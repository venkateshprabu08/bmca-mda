"""
GMCF-MDA v2: Configuration and hyperparameters.
Graph-Masked Cross-Fusion for Metabolite-Disease Association Prediction
"""

import argparse


def get_config():
    parser = argparse.ArgumentParser(
        description="GMCF-MDA v2: Graph-Masked Cross-Fusion for MDA Prediction"
    )

    # -- Data paths
    parser.add_argument('--data_dir', type=str,
                        default='../data/',
                        help='Path to the dataset folder')
    parser.add_argument('--category_csv', type=str,
                        default='../data/disease_category.csv',
                        help='Path to disease_category.csv')
    parser.add_argument('--result_dir', type=str,
                        default='results/',
                        help='Path to save results')

    # -- Data splitting
    parser.add_argument('--test_size', type=float, default=0.20)
    parser.add_argument('--random_seed', type=int, default=1234)
    parser.add_argument('--negative_ratio', type=float, default=1.0)

    # -- Model architecture
    parser.add_argument('--gcn_hidden', type=int, default=192)
    parser.add_argument('--gcn_out', type=int, default=128)
    parser.add_argument('--gcn_layers', type=int, default=3)
    parser.add_argument('--gcn_kernels', type=int, default=3)
    parser.add_argument('--nmf_rank', type=int, default=120)
    parser.add_argument('--nmf_iters', type=int, default=1500)
    parser.add_argument('--attention_heads', type=int, default=4)
    parser.add_argument('--mlp_hidden', type=int, default=192)
    parser.add_argument('--dropout', type=float, default=0.2)

    # -- Disease category embedding
    parser.add_argument('--cat_emb_dim', type=int, default=32,
                        help='Disease category embedding dimension')

    # -- Adaptive layer pooling
    parser.add_argument('--alpha_pool', type=float, default=0.5,
                        help='Alpha blending factor in adaptive layer pooling (0-1)')

    # -- Graph masking
    parser.add_argument('--edge_mask_ratio', type=float, default=0.1)
    parser.add_argument('--node_feature_mask_ratio', type=float, default=0.05)
    parser.add_argument('--mask_schedule', type=str, default='cosine',
                        choices=['constant', 'linear', 'cosine'])

    # -- Training
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.0008)
    parser.add_argument('--weight_decay', type=float, default=5e-5)
    parser.add_argument('--patience', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=0)
    parser.add_argument('--focal_gamma', type=float, default=1.5,
                        help='Focal loss gamma (0 = standard CE)')
    parser.add_argument('--label_smoothing', type=float, default=0.03,
                        help='Label smoothing factor')
    parser.add_argument('--warmup_epochs', type=int, default=8,
                        help='Linear warmup epochs')
    parser.add_argument('--deterministic', type=int, default=1,
                        choices=[0, 1],
                        help='1 = enforce deterministic run setup, 0 = allow non-deterministic kernels')

    # -- Similarity threshold
    parser.add_argument('--sim_threshold', type=float, default=0.3)

    args = parser.parse_args()
    return args
