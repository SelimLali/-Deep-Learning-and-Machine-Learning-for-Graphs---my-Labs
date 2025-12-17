# Graph Generative Models — GNN (Lab 7)

This folder contains my work for **Deep Learning for Graphs (2/2)**, focusing on:
- **Graph Attention Networks (GAT)** on the Karate graph (node classification + attention visualization)
- **Variational Graph Autoencoders (VGAE)** trained on stochastic block model (SBM) graphs
  + graph generation by sampling latent vectors

## Folder contents

```
Graph Generative models - GNN/
├── data/
├── graph generative models Lab Assignment.pdf
├── part1/
├── part_2/
└── Selim Lali Lab - my answers.pdf
```

## Setup

Activate the same environment as previous labs:

```bash
conda activate altegrad-lab4
```

(If needed) ensure PyTorch + NetworkX are installed in the environment.

## How to reproduce the results

### Part 1 — Graph Attention Network (Karate)

Expected outputs:
- training logs and final accuracy on Karate node classification
- extracted attention coefficients
- visualization where edge widths represent attention strength

Run (choose the entrypoint that exists in `part1/`):
```bash
cd part1
python gnn_karate.py
```

To reproduce the attention visualization:
- ensure the model returns attention scores from (at least) the second attention layer,
- convert the attention tensor to NumPy for plotting,
- build a directed version of the Karate graph (two directed edges per undirected edge).

### Part 2 — Variational Graph Autoencoder (SBM graphs)

Expected outputs:
- training of a VGAE on a dataset of SBM graphs
- sampling latent vectors `z ~ N(0, I)`
- decoding and visualizing a few generated graphs

Run (typical entrypoint mentioned in the handout):
```bash
cd ../part_2
python main.py
```

## Notes & tips

- Graph generation is stochastic; set seeds if you need stable visuals.
- If you hit shape errors in the decoder, check:
  - the output dimension of the final projection layer (`n^2`),
  - the `reshape` into `n x n`,
  - the symmetrization step `(T + T^T)/2` before applying sigmoid.
- If training is unstable, reduce learning rate or increase dropout in the MLP decoder.
