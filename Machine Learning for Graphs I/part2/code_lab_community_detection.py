"""
Graph Mining - ALTEGRAD - Nov 2025
Selim-Antoine Lali
"""

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigs
from scipy.sparse import diags, eye
from random import randint
from sklearn.cluster import KMeans


############## Task 3
# Perform spectral clustering to partition graph G into k clusters
def spectral_clustering(G, k):
    
    nodes = list(G.nodes())
    n = len(nodes)

    A = nx.adjacency_matrix(G, nodelist=nodes) 

    degrees = np.array(A.sum(axis=1)).flatten()
    deg_inv = np.zeros_like(degrees, dtype=float)
    nonzero_mask = degrees > 0
    deg_inv[nonzero_mask] = 1.0 / degrees[nonzero_mask]
    
    D_inv = diags(deg_inv)
    
    I = eye(n, format="csr")
    L_rw = I - D_inv @ A
    
    eigvals, eigvecs = eigs(L_rw, k=k, which="SR")
    U = eigvecs.real  # shape: (n, k)
    
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=0)
    labels = kmeans.fit_predict(U)
    
    clustering = {node: int(labels[i]) for i, node in enumerate(nodes)}
    
    return clustering

from collections import Counter
def describe_clusters(clustering):
    counts = Counter(clustering.values())
    total_nodes = len(clustering)
    print("Cluster summary :")
    for cid in sorted(counts.keys()):
        size = counts[cid]
        frac = size / total_nodes
        print(f"Cluster {cid}:   {size} nodes "
              f"({frac:.4f} of nodes, {frac*100:.2f}%)")


#edge_list_path = "/Users/selimlali/Documents/cours 3A M2 Data Science/Advanced AI methods for text and graph/Amphi 4/Lab4/datasets/CA-HepTh.txt"
edge_list_path = "../datasets/CA-HepTh.txt"

G = nx.read_edgelist(edge_list_path, comments="#", delimiter="\t", create_using=nx.Graph(), nodetype=int)
components = list(nx.connected_components(G))
largest_cc_nodes = max(components, key=len)
G_lcc = G.subgraph(largest_cc_nodes).copy()

k_G = 5
k_G_lcc = 5
clustering_G_lcc = spectral_clustering(G_lcc, k_G_lcc)
clustering_G = spectral_clustering(G, k_G)

print("Results of Task 3  \n")

print("Graph G :")  
print("first 10 nodes : ",list(clustering_G.items())[:10])
describe_clusters(clustering_G)

print("\n")

print("Subgraph G_lcc :")  
print("first 10 nodes : ",list(clustering_G_lcc.items())[:10])
describe_clusters(clustering_G_lcc)

print("\n")





############## Task 4 

##################
# your code here #
# Apply Spectral Clustering to the giant connected component (G_lcc) with k = 50
k = 50
clustering_50 = spectral_clustering(G_lcc, k)

print("Task 4 : Spectral Clustering on CA-HepTh (G_lcc)\n")
print(f"Number of nodes in G_lcc: {G_lcc.number_of_nodes()}  ;  " f"Number of clusters for K-Means: {k}")
describe_clusters(clustering_50)

##################




############## Task 5
# Compute modularity value from graph G based on clustering
from collections import defaultdict

def modularity(G, clustering):
    m = G.number_of_edges()
    if m == 0:
        return 0.0

    clusters = defaultdict(list)
    for node, cid in clustering.items():
        clusters[cid].append(node)

    degrees = dict(G.degree())

    d_c = {}
    for cid, nodes in clusters.items():
        d_c[cid] = sum(degrees[v] for v in nodes)

    l_c = {cid: 0 for cid in clusters}
    for u, v in G.edges():
        cu = clustering.get(u, None)
        cv = clustering.get(v, None)
        if cu is not None and cu == cv:
            l_c[cu] += 1

    modularity = 0.0
    two_m = 2.0 * m
    for cid in clusters:
        lc = l_c[cid]
        dc = d_c[cid]
        modularity += (lc / m) - (dc / two_m) ** 2

    return modularity

print("\n")
Q_50 = modularity(G_lcc, clustering_50)
print("Modularity for k=50 clustering on G_lcc:", Q_50)


############## Task 6
#Compute modularity for (i) spectral clustering with k = 50 and (ii) random partition into 50 clusters
##################
# your code here #
print("\n")
k = 50
clustering_spectral = spectral_clustering(G_lcc, k)
Q_spectral = modularity(G_lcc, clustering_spectral)
print(f"Modularity of spectral clustering (k={k}): {Q_spectral:.4f}")

clustering_rand = {node: randint(0, k - 1) for node in G_lcc.nodes()}
Q_rand = modularity(G_lcc, clustering_rand)
print(f"Modularity of random clustering (k={k}):   {Q_rand:.4f}")

##################





