"""
Deep Learning on Graphs - ALTEGRAD - Nov 2025
Selim-Antoine Lali
"""

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigs
from scipy.sparse import diags, eye

import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import accuracy_score
from deepwalk import deepwalk


# Loads the karate network
G = nx.read_weighted_edgelist('../data/karate.edgelist', delimiter=' ', nodetype=int, create_using=nx.Graph())
print("Number of nodes:", G.number_of_nodes())
print("Number of edges:", G.number_of_edges())

n = G.number_of_nodes()

# Loads the class labels
class_labels = np.loadtxt('../data/karate_labels.txt', delimiter=',', dtype=np.int32)
idx_to_class_label = dict()
for i in range(class_labels.shape[0]):
    idx_to_class_label[class_labels[i,0]] = class_labels[i,1]

y = list()
for node in G.nodes():
    y.append(idx_to_class_label[node])

y = np.array(y)


############## Task 5
# Visualizes the karate network

##################
# your code here #
plt.figure(figsize=(8, 6))

node_colors = ["tab:blue" if idx_to_class_label[node] == 0 else "tab:orange" for node in G.nodes()]

pos = nx.spring_layout(G, seed=0)
nx.draw_networkx(G, pos=pos, node_color=node_colors, with_labels=True, node_size=400, font_size=9)
plt.title("Karate club network (colored by class)")
plt.axis("off")
plt.show()
##################


############## Task 6
# Extracts a set of random walks from the karate network and feeds them to the Skipgram model
n_dim = 128
n_walks = 10
walk_length = 20

# your code here
model = deepwalk(G, num_walks=n_walks, walk_length=walk_length, n_dim=n_dim)

embeddings = np.zeros((n, n_dim))
for i, node in enumerate(G.nodes()):
    embeddings[i, :] = model.wv[str(node)]

idx = np.random.RandomState(seed=42).permutation(n)
idx_train = idx[:int(0.8*n)]
idx_test = idx[int(0.8*n):]

X_train = embeddings[idx_train,:]
X_test = embeddings[idx_test,:]

y_train = y[idx_train]
y_test = y[idx_test]


############## Task 7
# Trains a logistic regression classifier and use it to make predictions
clf = LogisticRegression(max_iter=1000, solver="lbfgs")
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy (DeepWalk embeddings + Logistic Regression): {acc:.6f}")


############## Task 8
# Generates spectral embeddings from the random-walk normalized graph Laplacian L_rw = I - D^{-1}A
# and compares classification accuracy vs DeepWalk embeddings.

nodes = list(G.nodes())
n = len(nodes)

A = nx.adjacency_matrix(G, nodelist=nodes)

deg = np.array(A.sum(axis=1)).flatten()
deg_inv = np.zeros_like(deg, dtype=float)
mask = deg > 0
deg_inv[mask] = 1.0 / deg[mask]
D_inv = diags(deg_inv)


L_rw = eye(n, format="csr") - D_inv @ A # Random-walk normalized Graph Laplacian

eigvals, eigvecs = eigs(L_rw, k=2, which="SR")
spectral_embeddings = eigvecs.real

X_train_spec = spectral_embeddings[idx_train, :]
X_test_spec  = spectral_embeddings[idx_test, :]

clf_spec = LogisticRegression(max_iter=1000, solver="lbfgs")
clf_spec.fit(X_train_spec, y_train)
y_pred_spec = clf_spec.predict(X_test_spec)
acc_spec = accuracy_score(y_test, y_pred_spec)

print(f"Test accuracy (Spectral embeddings (2 dims) + Logistic Regression): {acc_spec:.6f}")