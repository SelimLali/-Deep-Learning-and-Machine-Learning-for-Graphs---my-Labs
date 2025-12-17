"""
Graph Mining - ALTEGRAD - Nov 2025
Selim-Antoine Lali
"""

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np


############## Task 1

#edge_list_path = "/Users/selimlali/Documents/cours 3A M2 Data Science/Advanced AI methods for text and graph/Amphi 4/Lab4/datasets/CA-HepTh.txt"
edge_list_path = "../datasets/CA-HepTh.txt"

G = nx.read_edgelist(edge_list_path, comments="#", delimiter="\t", create_using=nx.Graph(), nodetype=int)

print("Statistics on G:")
print(f"Number of nodes: {G.number_of_nodes()}")
print(f"Number of edges: {G.number_of_edges()}")

degrees = dict(G.degree())
degree_values = np.array(list(degrees.values()))

print(f"Average degree: {degree_values.mean()}")
print(f"Min degree: {degree_values.min()}")
print(f"Max degree: {degree_values.max()}")
print(f"Median degree: {np.median(degree_values)}")
print(f"Standard deviation degree: {np.std(degree_values)}")


num_cc = nx.number_connected_components(G)
largest_cc = max(nx.connected_components(G), key=len)
print("\n")
print(f"Number of connected components: {num_cc}")
print(f"Size of largest connected component: {len(largest_cc)}")
print(f"Graph density: {nx.density(G):.6f}")

example_node = next(iter(G.nodes))
print("\n")
print(f"Example node: {example_node}")
print(f"Degree of node {example_node}: {G.degree(example_node)}")
print(f"Neighbors of {example_node}: {list(G.neighbors(example_node))}")

############## Task 2

components = list(nx.connected_components(G))
num_components = len(components)
print(f"Number of connected components in G: {num_components}")

largest_cc_nodes = max(components, key=len)
G_lcc = G.subgraph(largest_cc_nodes).copy()

num_nodes_lcc = G_lcc.number_of_nodes()
num_edges_lcc = G_lcc.number_of_edges()

print("\n Largest connected component :")
print(f"Nodes in Largest connected component : {num_nodes_lcc}")
print(f"Edges in Largest connected component: {num_edges_lcc}")

total_nodes = G.number_of_nodes() ; total_edges = G.number_of_edges()
frac_nodes = num_nodes_lcc / total_nodes ; frac_edges = num_edges_lcc / total_edges

print("\nFractions of whole graph:")
print(f"Fraction of nodes in Largest connected component: {frac_nodes:.4f} ({frac_nodes*100:.2f}%)")
print(f"Fraction of edges in Largest connected component: {frac_edges:.4f} ({frac_edges*100:.2f}%)")



largest_cc_nodes_ = list(largest_cc)
H = G.subgraph(largest_cc_nodes_)

plt.figure(figsize=(8, 8))
pos = nx.spring_layout(H, seed=0)
nx.draw(H, pos, node_size=7, linewidths=0.2, with_labels=False)
plt.title("Subgraph of CA-HepTh")
plt.show()

#### Question 1

# Build G: two connected components
# Build the complement of G
# Count triangles in complement of G
K20 = nx.complete_graph(20)
K10_10 = nx.complete_bipartite_graph(10, 10)
G = nx.disjoint_union(K20, K10_10)
print(f"Graph G: |V| = {G.number_of_nodes()}, |E| = {G.number_of_edges()}")

G_complement = nx.complement(G)
print(f"Complement of G: |V| = {G_complement.number_of_nodes()}, " f"|E| = {G_complement.number_of_edges()}")

triangles_per_node = nx.triangles(G_complement)
num_triangles = sum(triangles_per_node.values()) // 3
print(f"Number of triangles in complement of G: {num_triangles}")
