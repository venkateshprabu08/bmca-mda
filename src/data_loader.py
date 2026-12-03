"""
GMCF-MDA v2: Data loading, similarity fusion, NMF, disease categories,
and preprocessing pipeline.

KEY FIXES (v2):
 - NMF computed AFTER train-test split + edge masking (leak-free)
 - data-1 CSVs loaded with header=None (correct 2262x216 shape)
 - Disease category mapping from GCMDA's disease_category.csv
"""

import gzip
import os
import random
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split


# ============================================================
#  1. LOAD RAW DATA
# ============================================================

def _has_header(csv_path):
    """Heuristic: if first cell of first line is numeric, there's no header."""
    opener = gzip.open if csv_path.endswith('.gz') else open
    with opener(csv_path, 'rt') as f:
        first_val = f.readline().split(',')[0].strip()
    try:
        float(first_val)
        return False       # first cell is numeric -> no header row
    except ValueError:
        return True        # first cell is text -> has header


def _load_matrix(csv_path):
    """Load a CSV as a numpy float32 matrix, auto-detecting whether it has
    row/column headers or is a raw numeric matrix."""
    if csv_path.endswith('.npy'):
        return np.load(csv_path).astype(np.float32)

    has_hdr = _has_header(csv_path)
    if has_hdr:
        df = pd.read_csv(csv_path, index_col=0)
    else:
        df = pd.read_csv(csv_path, header=None)
    return df.to_numpy().astype(np.float32)


def _pick(data_dir, *candidates):
    """Return the first existing file path from candidates."""
    for name in candidates:
        path = os.path.join(data_dir, name)
        for candidate in (path, path + '.gz'):   # the repo ships the data gzipped
            if os.path.exists(candidate):
                return candidate
    raise FileNotFoundError(f"None of {candidates} found in {data_dir}")


def load_data(data_dir):
    """
    Load association matrix + 6 similarity matrices.
    Auto-detects file names (data-1 vs original DCMDA datasets)
    and whether CSVs have headers.
    """
    data = {}

    # Association matrix
    adj_path = os.path.join(data_dir, 'M_D.csv')
    data['adj'] = _load_matrix(adj_path)
    M, D = data['adj'].shape
    data['n_metabolites'] = M
    data['n_diseases'] = D

    print(f"Association matrix: {M} metabolites x {D} diseases")
    print(f"Known associations: {int(data['adj'].sum())}")

    # Metabolite similarities
    data['meta_gip'] = _load_matrix(
        _pick(data_dir, 'metabolite_GIP_similarity.csv'))
    data['meta_entropy'] = _load_matrix(
        _pick(data_dir,
              'metabolite_information_entropy_similarity.csv',
              'metabolites_information_entropy_similarity.csv'))
    data['meta_structure'] = _load_matrix(
        _pick(data_dir,
              'metabolite_similarity.csv',
              'metabolites_structure_similarity.csv'))

    # Disease similarities
    data['dis_semantic'] = _load_matrix(
        _pick(data_dir, 'disease_semantic_similarity.csv'))
    data['dis_gip'] = _load_matrix(
        _pick(data_dir, 'disease_GIP_similarity.csv'))
    data['dis_entropy'] = _load_matrix(
        _pick(data_dir,
              'disease_information_entropy_similarity.csv',
              'disease _information_entropy_similarity .csv'))

    # Pre-computed fusion (optional, only in original DCMDA datasets)
    for key, npy_name, csv_name in [
        ('meta_fused', 'm_fusion_sim.npy', 'm_fusion_sim2.csv'),
        ('dis_fused',  'd_fusion_sim.npy', 'd_fusion_sim2.csv'),
    ]:
        npy = os.path.join(data_dir, npy_name)
        csv = os.path.join(data_dir, csv_name)
        if os.path.exists(npy):
            data[key] = np.load(npy).astype(np.float32)
            print(f"  Loaded {key} from .npy: {data[key].shape}")
        elif os.path.exists(csv):
            data[key] = _load_matrix(csv)
            print(f"  Loaded {key} from CSV: {data[key].shape}")

    # Validate shapes
    assert data['meta_gip'].shape == (M, M), f"meta_gip: {data['meta_gip'].shape}"
    assert data['meta_entropy'].shape == (M, M)
    assert data['meta_structure'].shape == (M, M)
    assert data['dis_gip'].shape == (D, D)
    assert data['dis_semantic'].shape == (D, D)
    assert data['dis_entropy'].shape == (D, D)
    print(f"  All 6 similarity matrices loaded and validated.")
    return data


# ============================================================
#  2. DISEASE CATEGORY MAPPING
# ============================================================

def load_disease_categories(category_csv, n_diseases):
    """
    Build a disease-index -> category-id mapping using disease_category.csv.
    The CSV lists 216 diseases across 12 categories in the SAME positional
    order as the columns of the association matrix.

    Returns:
        cat_ids: LongTensor (n_diseases,) with category indices 0..11
        num_categories: int
        cat_names: list of category labels per disease
    """
    df = pd.read_csv(category_csv)
    categories = df['Category'].tolist()
    cat_to_id = {c: i for i, c in enumerate(categories)}

    # Flatten diseases in CSV order = column order of adj
    ordered_diseases = []
    ordered_cat_ids = []
    for _, row in df.iterrows():
        cid = cat_to_id[row['Category']]
        diseases = [d.strip() for d in row['Diseases'].split(';')]
        for d in diseases:
            ordered_diseases.append(d)
            ordered_cat_ids.append(cid)

    if len(ordered_cat_ids) != n_diseases:
        print(f"  WARNING: category CSV has {len(ordered_cat_ids)} diseases "
              f"but adj has {n_diseases}. Using min.")
        n = min(len(ordered_cat_ids), n_diseases)
        ordered_cat_ids = ordered_cat_ids[:n]
        # Pad with 0 if adj has more diseases
        while len(ordered_cat_ids) < n_diseases:
            ordered_cat_ids.append(0)

    num_categories = len(categories)
    cat_ids = torch.LongTensor(ordered_cat_ids)

    # Print distribution
    from collections import Counter
    dist = Counter(ordered_cat_ids[:n_diseases])
    print(f"  {num_categories} disease categories loaded:")
    for cid in range(num_categories):
        print(f"    [{cid:2d}] {categories[cid][:50]:50s} : {dist.get(cid,0)} diseases")

    return cat_ids, num_categories, ordered_diseases


# ============================================================
#  3. FUSED SIMILARITY
# ============================================================

def compute_fused_similarity(sim1, sim2, sim3):
    """Element-wise mean of three similarity matrices."""
    return ((sim1 + sim2 + sim3) / 3.0).astype(np.float32)


# ============================================================
#  4. NMF FEATURE EXTRACTION
# ============================================================

def get_nmf_features(association, rank=90, lam=0.001, n_iters=1000):
    """
    NMF: A ~= U x V.
    MUST receive the masked adj_train to prevent leakage.
    """
    m, n = association.shape
    np.random.seed(42)
    U = np.random.rand(m, rank).astype(np.float64) / 100 + 0.001
    V = np.random.rand(rank, n).astype(np.float64) / 100 + 0.001
    W = association.astype(np.float64)
    A = association.astype(np.float64)

    for _ in range(n_iters):
        upper_u = (W * A) @ V.T
        lower_u = (W * (U @ V)) @ V.T + (lam / 2) * np.ones_like(U)
        lower_u = np.maximum(lower_u, 1e-10)
        U = U * (upper_u / lower_u)

        upper_v = U.T @ (W * A)
        lower_v = U.T @ (W * (U @ V)) + (lam / 2) * np.ones_like(V)
        lower_v = np.maximum(lower_v, 1e-10)
        V = V * (upper_v / lower_v)

    print(f"  NMF done: metabolite features {U.shape}, disease features {V.T.shape}")
    return U.astype(np.float32), V.T.astype(np.float32)


# ============================================================
#  5. SAMPLES + SPLIT
# ============================================================

def generate_samples(association, negative_ratio=1.0, seed=1234):
    positives, negatives = [], []
    for i in range(association.shape[0]):
        for j in range(association.shape[1]):
            if association[i, j] == 1:
                positives.append([i, j])
            else:
                negatives.append([i, j])

    n_pos = len(positives)
    n_neg = int(n_pos * negative_ratio)
    random.seed(seed)
    neg_sampled = random.sample(negatives, min(n_neg, len(negatives)))

    all_samples = positives + neg_sampled
    all_labels = np.array([1]*n_pos + [0]*len(neg_sampled), dtype=np.int64)

    indices = list(range(len(all_samples)))
    random.shuffle(indices)
    all_samples = np.array(all_samples, dtype=np.int64)[indices]
    all_labels = all_labels[indices]

    print(f"  Samples: {n_pos} pos + {len(neg_sampled)} neg = {len(all_samples)}")
    return all_samples, all_labels


def split_data(samples, labels, test_size=0.2, seed=1234):
    X_train, X_test, y_train, y_test = train_test_split(
        samples, labels, test_size=test_size,
        random_state=seed, stratify=labels
    )
    print(f"  Train: {len(X_train)} ({int(y_train.sum())} pos) | "
          f"Test: {len(X_test)} ({int(y_test.sum())} pos)")
    return X_train, X_test, y_train, y_test


# ============================================================
#  6. GRAPH CONSTRUCTION
# ============================================================

def build_heterogeneous_matrix(meta_sim, dis_sim, adj, n_meta, n_dis):
    total = n_meta + n_dis
    H = np.zeros((total, total), dtype=np.float32)
    H[:n_meta, :n_meta] = meta_sim
    H[:n_meta, n_meta:] = adj
    H[n_meta:, :n_meta] = adj.T
    H[n_meta:, n_meta:] = dis_sim
    return H


def mask_test_edges(adj, test_positive_pairs):
    adj_masked = adj.copy()
    count = 0
    for pair in test_positive_pairs:
        if adj_masked[pair[0], pair[1]] == 1:
            adj_masked[pair[0], pair[1]] = 0
            count += 1
    print(f"  Masked {count} test-positive edges: {int(adj.sum())} -> {int(adj_masked.sum())}")
    return adj_masked


def similarity_to_edge_index(matrix, threshold=0.3):
    rows, cols = np.where(matrix >= threshold)
    return torch.LongTensor(np.vstack([rows, cols]))


def build_graph_views(data, adj_train, args):
    M, D = data['n_metabolites'], data['n_diseases']
    thr = args.sim_threshold
    views = []

    # View 1: Structure / Semantic
    H1 = build_heterogeneous_matrix(
        data['meta_structure'], data['dis_semantic'], adj_train, M, D)
    ei1 = similarity_to_edge_index(H1, thr)
    views.append((torch.FloatTensor(H1), ei1))
    print(f"    View 1 (Structure/Semantic): {ei1.shape[1]} edges")

    # View 2: GIP
    H2 = build_heterogeneous_matrix(
        data['meta_gip'], data['dis_gip'], adj_train, M, D)
    ei2 = similarity_to_edge_index(H2, thr)
    views.append((torch.FloatTensor(H2), ei2))
    print(f"    View 2 (GIP): {ei2.shape[1]} edges")

    # View 3: Entropy
    H3 = build_heterogeneous_matrix(
        data['meta_entropy'], data['dis_entropy'], adj_train, M, D)
    ei3 = similarity_to_edge_index(H3, thr)
    views.append((torch.FloatTensor(H3), ei3))
    print(f"    View 3 (Entropy): {ei3.shape[1]} edges")

    # View 4: Fused (pre-computed or mean)
    if 'meta_fused' in data and 'dis_fused' in data:
        mf, df_ = data['meta_fused'], data['dis_fused']
        tag = "Fused-SNF"
    else:
        mf = compute_fused_similarity(
            data['meta_structure'], data['meta_gip'], data['meta_entropy'])
        df_ = compute_fused_similarity(
            data['dis_semantic'], data['dis_gip'], data['dis_entropy'])
        tag = "Fused-mean"
    H4 = build_heterogeneous_matrix(mf, df_, adj_train, M, D)
    ei4 = similarity_to_edge_index(H4, thr)
    views.append((torch.FloatTensor(H4), ei4))
    print(f"    View 4 ({tag}): {ei4.shape[1]} edges")

    return views


# ============================================================
#  7. NMF PAIR FEATURES
# ============================================================

def build_pair_features_nmf(samples, nmf_meta, nmf_dis):
    N = len(samples)
    rank = nmf_meta.shape[1]
    features = np.zeros((N, 2 * rank), dtype=np.float32)
    for i in range(N):
        features[i, :rank] = nmf_meta[samples[i, 0]]
        features[i, rank:] = nmf_dis[samples[i, 1]]
    return torch.FloatTensor(features)


# ============================================================
#  8. FULL PIPELINE (leak-free)
# ============================================================

def prepare_all_data(args):
    """
    Pipeline order (leak-free):
      1. Load raw CSVs
      2. Load disease categories
      3. Generate samples + 80/20 split
      4. Mask test edges -> adj_train
      5. NMF on adj_train (no leakage)
      6. Build multi-view graphs
      7. Build NMF pair features
    """
    print("=" * 60)
    print("  GMCF-MDA v2 Data Pipeline (leak-free + categories)")
    print("=" * 60)

    # 1. Load raw data
    print("\n[1] Loading data...")
    data = load_data(args.data_dir)

    # 2. Disease categories
    print("\n[2] Loading disease categories...")
    cat_ids, num_categories, _ = load_disease_categories(
        args.category_csv, data['n_diseases'])
    data['disease_cat_ids'] = cat_ids
    data['num_categories'] = num_categories

    # 3. Samples + split
    print("\n[3] Generating samples & splitting...")
    samples, labels = generate_samples(
        data['adj'], negative_ratio=args.negative_ratio, seed=args.random_seed)
    X_train, X_test, y_train, y_test = split_data(
        samples, labels, test_size=args.test_size, seed=args.random_seed)

    # 4. Mask test edges
    print("\n[4] Masking test-positive edges...")
    test_pos_pairs = X_test[y_test == 1]
    adj_train = mask_test_edges(data['adj'], test_pos_pairs)

    # 5. NMF on masked adj (leak-free)
    print("\n[5] NMF on masked adj_train (leak-free)...")
    nmf_meta, nmf_dis = get_nmf_features(
        adj_train, rank=args.nmf_rank, n_iters=args.nmf_iters)

    # 6. Multi-view graphs
    print("\n[6] Building multi-view heterogeneous graphs...")
    graph_views = build_graph_views(data, adj_train, args)

    # 7. NMF pair features
    print("\n[7] Building NMF pair features...")
    nmf_train = build_pair_features_nmf(X_train, nmf_meta, nmf_dis)
    nmf_test = build_pair_features_nmf(X_test, nmf_meta, nmf_dis)

    prepared = {
        'data': data,
        'nmf_meta': nmf_meta, 'nmf_dis': nmf_dis,
        'graph_views': graph_views,
        'X_train': X_train, 'X_test': X_test,
        'y_train': y_train, 'y_test': y_test,
        'nmf_train': nmf_train, 'nmf_test': nmf_test,
        'adj_train': adj_train,
    }
    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)
    return prepared
