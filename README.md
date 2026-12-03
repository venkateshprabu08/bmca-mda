# BMCA-MDA: Bidirectional Multi-view Cross-Attention for Metabolite-Disease Association

A deep learning model that predicts which metabolites are linked to which diseases. It learns from four graph views of metabolite and disease similarity. It fuses graph features with matrix-factorisation features through bidirectional cross-attention, and it is evaluated on a strict, leak-free train/test split.

> **Final-year project**, B.E. Computer Science and Engineering, Mepco Schlenk Engineering College, Sivakasi (2026)
> **Team:** Venkatesh Prabu P and Arjun B R · **Guide:** Dr S Amutha
> **Status:** manuscript submitted, under review

![BMCA-MDA architecture: data processing, feature extraction, feature fusion](docs/architecture.png)

## Results

Evaluated on a held-out 20% test set (stratified 80:20 split). The test associations are masked out of the graphs **and** out of the matrix factorisation, so the model never sees them while training.

| Metric | Value |
|---|---|
| AUC | **0.983** |
| AUPR | **0.984** |
| F1 | 0.938 |
| Accuracy | 0.938 |
| Precision | 0.936 |
| Recall | 0.939 |
| MCC | 0.875 |

Full numbers, the configuration and per-pair predictions are in [`results/`](results/). The run is seeded and deterministic (`--random_seed 1234 --deterministic 1`).

## What's new compared with earlier models

BMCA-MDA builds on two published models, DCMDA and GCMDA, and adds the parts marked **new**.

| | DCMDA | GCMDA | **BMCA-MDA** |
|---|---|---|---|
| Graph views | 1 (fused) | 3 | **4: structure/semantic, GIP, entropy, fused** |
| Graph encoder | GAT autoencoder | multi-kernel GCN | multi-kernel GCN + adaptive layer pooling + learnt view weights |
| Matrix factorisation (NMF) features | yes, computed before the split (leaks test data) | no | **yes, computed on training data only** |
| Disease categories | no | yes (CategoryGate) | yes (CategoryGate) |
| Feature fusion | attention | element-wise product | **bidirectional, gated cross-attention** |
| Evaluation | cross-validation only | 80:20 split | 80:20 stratified split, test edges masked from graphs **and** NMF |
| Training extras | none | early stopping | **edge + feature masking (cosine schedule), focal loss, label smoothing, warmup + cosine LR, best-F1 threshold** |
| Framework | TensorFlow 1.x | PyTorch + PyG | PyTorch + PyG |

## How it works

1. **Data processing.** A 2,262 × 216 metabolite-disease association matrix (4,536 known links, from HMDB) plus six similarity matrices: three for metabolites (chemical structure, Gaussian interaction profile, information entropy) and three for diseases (MeSH semantic, GIP, entropy). They form a multi-view heterogeneous graph.
2. **Feature extraction.**
   - A multi-kernel GCN encodes each of the four graph views. A learnt softmax weighting fuses the views.
   - A CategoryGate mixes each disease's category (12 groups, e.g. cancers, cardiovascular) into its embedding.
   - Separately, NMF on the *training* associations gives latent metabolite and disease factors.
3. **Feature fusion.** Two cross-attention blocks (GCN→NMF and NMF→GCN, 4 heads each) are combined by a learnt gate. An MLP then scores each metabolite-disease pair.

## Run it

Needs Python 3.9+. A GPU helps but isn't required.

```bash
pip install torch            # pick the CUDA build for your GPU from pytorch.org
pip install -r requirements.txt
cd src
python train.py              # reads ../data/, writes ../results/
```

Useful options: `--epochs`, `--lr`, `--gcn_layers`, `--nmf_rank`, `--attention_heads`, `--edge_mask_ratio`, `--focal_gamma`. Run `python train.py --help` for the full list. The values behind the reported results are in [`results/config.txt`](results/config.txt).

**Outputs** (in `results/`):
- `final_test_metrics.txt`
- `test_predictions.csv`
- `predicted_scores_full.csv`: the full 2,262 × 216 score matrix, for ranking new candidate links
- `best_model.pth`
- `config.txt`

The model checkpoint and full score matrix aren't committed because of their size. Re-running `train.py` recreates them.

## Repository layout

```
src/             model, data pipeline, training and metrics
  config.py        all hyperparameters (command-line options)
  data_loader.py   leak-free pipeline: load, split, mask, NMF, graph views
  model.py         multi-kernel GCN, CategoryGate, cross-attention fusion
  graph_masking.py edge and feature masking with a schedule
  metrics.py       AUC, AUPR, F1, MCC and the best-F1 threshold search
  train.py         training loop, early stopping, evaluation, outputs
preprocessing/   scripts that built the similarity matrices from HMDB and MeSH
data/            the ready-to-use dataset (gzipped CSVs; read directly)
results/         metrics, configuration and test predictions of the reported run
docs/            architecture figure
```

The preprocessing scripts expect the raw HMDB and MeSH downloads in a `raw/` folder. You don't need them to train: `data/` already holds their output.

## Data and credits

- Metabolite-disease associations and metabolite data: [HMDB](https://hmdb.ca). Disease descriptors: [MeSH](https://www.nlm.nih.gov/mesh/) (U.S. National Library of Medicine).
- The 12 disease categories come from GCMDA.
- Builds on **DCMDA** (Chen et al., dual-network cross-learning for metabolite-disease association) and **GCMDA**. Please cite those works alongside this one.

## Citation

The paper is under review. Until it's published, please cite this repository:

```
Venkatesh Prabu P, Arjun B R, Amutha S. BMCA-MDA: Bidirectional Multi-view Cross-Attention
for Metabolite-Disease Association. Mepco Schlenk Engineering College, 2026.
https://github.com/venkateshprabu08/bmca-mda
```
