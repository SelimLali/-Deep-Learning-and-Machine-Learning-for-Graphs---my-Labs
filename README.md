# Deep Learning and Machine Learning for Graphs — My Labs

This repository contains my completed lab work for the **ALTEGRAD / Advanced Learning for Text & Graph Data** labs on graph mining and graph deep learning.

## Repository structure

```
Deep Learning and Machine Learning for Graphs - my Labs/
├── Machine Learning for Graphs I/
├── Deep Learning for Graphs II/
└── Graph Generative models - GNN/
```

Each lab folder contains:
- the **official lab handout** (`*.pdf`),
- the **starter / completed code** (typically split in `part1/`, `part2/`, `part3/`),
- the **data** folder used by the code (when applicable),
- my **answer sheet** (`Selim Lali Lab - my answers.pdf`).

## Environment (recommended)

These labs are designed to run in the same conda environment (created for Lab 4), and extended as needed.

### 1) Create and activate the environment

```bash
conda create -n altegrad-lab4 python=3.9
conda activate altegrad-lab4
```

### 2) Install dependencies

- For **Machine Learning for Graphs I**, install from the requirements file shipped with that lab (located in `Machine Learning for Graphs I/RequirementsFiles/`). Example:

```bash
pip install -r "Machine Learning for Graphs I/RequirementsFiles/lab4-requirements.txt"
```

- For **Deep Learning for Graphs II**, you may need to add `gensim`:

```bash
pip install gensim
```

> Notes:
> - Requirements files may differ depending on your CUDA version (especially for **PyTorch Geometric**).
> - If PyG installation fails, follow the fallback approach in the lab handout: install a compatible PyTorch first, then install PyG + optional deps, then install the remaining packages.

## How to reproduce results (high level)

- **Machine Learning for Graphs I**
  - Part 1: real-world network analysis (CA-HepTh collaboration network)
  - Part 2: community detection (spectral clustering) + modularity evaluation
  - Part 3: graph kernels + SVM classification + GraKeL experiments
  - See `Machine Learning for Graphs I/README.md`

- **Deep Learning for Graphs II**
  - Node embeddings with **DeepWalk** (French web + Karate)
  - Supervised **GCN-style** node classification (Karate + Cora visualization)
  - See `Deep Learning for Graphs II/README.md`

- **Graph Generative models - GNN**
  - **Graph Attention Network (GAT)** on Karate
  - **Variational Graph Autoencoder (VGAE)** trained on SBM graphs + generation
  - See `Graph Generative models - GNN/README.md`

## Common troubleshooting

- **PyTorch Geometric install issues**:
  - Ensure your Python / Torch / CUDA versions are compatible.
  - Prefer installing PyG from the official installation instructions matching your Torch/CUDA.
- **Different working directories**:
  - Most scripts assume they are run from *their lab folder* (so relative paths resolve).
  - If you get “file not found”, `cd` into the relevant lab folder first.
- **Reproducibility**:
  - If scripts expose a random seed, set it for deterministic results.
  - If not, expect small run-to-run variation (especially for DeepWalk and neural models).

---

If you want, you can add a short “Results summary” section at the top of each lab README (final scores / accuracies / modularity), once you decide which numbers to report.
