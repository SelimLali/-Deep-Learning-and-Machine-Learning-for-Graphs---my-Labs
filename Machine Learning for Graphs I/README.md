# Machine Learning for Graphs I (Lab 4)

This folder contains my work for **Lab session 4: Machine Learning for Graphs** (ALTEGRAD).  
The lab covers:
1) **Real-world graph analysis** (CA-HepTh collaboration network)  
2) **Community detection** (spectral clustering) + **modularity** evaluation  
3) **Graph classification** with **graph kernels** (Shortest-Path, Graphlet) + **SVM**, and GraKeL kernels

## Folder contents

```
Machine Learning for Graphs I/
├── datasets/
├── introduction_networkx.ipynb
├── ML for graphs Lab assignment.pdf
├── part1/
├── part2/
├── part3/
├── RequirementsFiles/
└── Selim Lali Lab - my answers.pdf
```

## Setup

### 1) Create / activate conda env

```bash
conda create -n altegrad-lab4 python=3.9
conda activate altegrad-lab4
```

### 2) Install dependencies

From this folder, install the lab requirements:

```bash
pip install -r RequirementsFiles/lab4-requirements.txt
```

> If you have CUDA, you may have multiple `lab4-requirements*.txt` files. Pick the one matching your setup.

## How to reproduce the results

> The lab is split into 3 parts (`part1/`, `part2/`, `part3/`).  
> Each part is designed to run independently once dependencies are installed.

### A) (Optional) Warm-up: NetworkX intro notebook

```bash
jupyter notebook introduction_networkx.ipynb
```

### B) Part 1 — Real-world graph analysis (CA-HepTh)

Typical outputs:
- number of nodes / edges
- connected components + giant connected component statistics
- any plots / stats required by the tasks

How to run (choose the entrypoint that exists in `part1/`):
```bash
cd part1
python main.py
# or
python part1.py
```

If the CA-HepTh file is required, make sure it is located where the script expects it
(often inside `datasets/`), and run scripts from this lab folder so relative paths resolve.

### C) Part 2 — Spectral clustering + modularity

Typical outputs:
- spectral clustering assignments (k=50)
- modularity score for spectral clustering vs random clustering

Run (choose the entrypoint that exists in `part2/`):
```bash
cd ../part2
python main.py
```

### D) Part 3 — Graph kernels + SVM + GraKeL

Typical outputs:
- kernel matrices `K_train`, `K_test` (Shortest-Path + Graphlet)
- SVM accuracies for each kernel
- WL subtree kernel experiments with GraKeL

Run (choose the entrypoint that exists in `part3/`):
```bash
cd ../part3
python main.py
```

## Notes

- Many computations can take time (kernel matrices, repeated sampling of graphlets).
- If you want faster iterations, reduce:
  - number of sampled graphlets (`n_samples`),
  - number of graphs used during debugging,
  - k-means restarts / clustering size during quick tests.
