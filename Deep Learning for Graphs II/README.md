# Deep Learning for Graphs II (Lab 6)

This folder contains my work for **Deep Learning for Graphs (1/2)**.  
The lab covers:
- **Unsupervised node embeddings** with **DeepWalk** (Skip-gram on random walks)
- **Node classification** using embeddings + Logistic Regression
- A **GCN-style** Graph Neural Network for supervised node classification
- Visualization of learned representations (Karate + Cora + t-SNE)

## Folder contents

```
Deep Learning for Graphs II/
├── data/
├── part1/
├── part2/
├── Deep Learning for Graphs Lab Assignment.pdf
└── Selim Lali Lab - my answers.pdf
```

## Setup

### 1) Activate the shared environment

```bash
conda activate altegrad-lab4
```

### 2) Install extra dependency for this lab

```bash
pip install gensim
```

## How to reproduce the results

### Part 1 — DeepWalk (random walks → Skip-gram)

Expected outputs:
- DeepWalk node embeddings (e.g., 128-dim)
- 2D visualization of frequent nodes (French web sample)
- Karate node classification accuracy using embeddings + Logistic Regression
- Comparison vs Laplacian eigenvectors baseline

Run (choose the entrypoint that exists in `part1/`):
```bash
cd part1
python visualization.py          # French web embedding + plot
python karate_classification.py  # Karate: embeddings + logistic regression
```

If your filenames differ, look for scripts referenced in the handout (e.g., `deepwalk.py`, `visualization.py`).

### Part 2 — Graph Neural Network (GCN-style)

Expected outputs:
- Karate: node classification accuracy with identity features, then with constant features
- Cora: extraction of hidden representations, 2D projection (t-SNE) and visualization

Run (choose the entrypoint that exists in `part2/`):
```bash
cd ../part2
python gnn_karate.py
python gnn_cora.py
```

## Notes & tips

- Scripts often assume relative paths (e.g., to `data/`). Run them from this lab folder.
- DeepWalk is stochastic: results can slightly vary run-to-run unless you fix seeds.
- If you get a SciPy sparse / dense mismatch error:
  - check whether the adjacency normalization returns a sparse matrix,
  - and whether the downstream code expects sparse vs dense tensors.
