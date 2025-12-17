"""
Graph Mining - ALTEGRAD - Nov 2025
Selim-Antoine Lali
"""

import numpy as np
import re
from nltk.stem.porter import PorterStemmer
import warnings
warnings.filterwarnings('ignore')

def load_file(filename):
    labels = []
    docs =[]

    with open(filename, encoding='utf8', errors='ignore') as f:
        for line in f:
            content = line.split(':')
            labels.append(content[0])
            docs.append(content[1][:-1])
    
    return docs,labels  


def clean_str(string):
    string = re.sub(r"[^A-Za-z0-9(),!?\'\`]", " ", string)     
    string = re.sub(r"\'s", " \'s", string) 
    string = re.sub(r"\'ve", " \'ve", string) 
    string = re.sub(r"n\'t", " n\'t", string) 
    string = re.sub(r"\'re", " \'re", string) 
    string = re.sub(r"\'d", " \'d", string) 
    string = re.sub(r"\'ll", " \'ll", string) 
    string = re.sub(r",", " , ", string) 
    string = re.sub(r"!", " ! ", string) 
    string = re.sub(r"\(", " \( ", string) 
    string = re.sub(r"\)", " \) ", string) 
    string = re.sub(r"\?", " \? ", string) 
    string = re.sub(r"\s{2,}", " ", string)
    return string.strip().lower().split()


def preprocessing(docs): 
    preprocessed_docs = []
    n_sentences = 0
    stemmer = PorterStemmer()

    for doc in docs:
        clean_doc = clean_str(doc)
        preprocessed_docs.append([stemmer.stem(w) for w in clean_doc])
    
    return preprocessed_docs
    
    
def get_vocab(train_docs, test_docs):
    vocab = dict()
    
    for doc in train_docs:
        for word in doc:
            if word not in vocab:
                vocab[word] = len(vocab)

    for doc in test_docs:
        for word in doc:
            if word not in vocab:
                vocab[word] = len(vocab)
        
    return vocab


path_to_train_set = '../datasets/train_5500_coarse.label'
path_to_test_set = '../datasets/TREC_10_coarse.label'

# Read and pre-process train data
train_data, y_train = load_file(path_to_train_set)
train_data = preprocessing(train_data)

# Read and pre-process test data
test_data, y_test = load_file(path_to_test_set)
test_data = preprocessing(test_data)

# Extract vocabulary
vocab = get_vocab(train_data, test_data)
print("Vocabulary size: ", len(vocab))


import networkx as nx
import matplotlib.pyplot as plt

# Task 11

def create_graphs_of_words(docs, vocab, window_size):
    graphs = list()
    for idx, doc in enumerate(docs):
        G = nx.Graph()

        for w in set(doc):
            if w in vocab:
                node_id = vocab[w]
                G.add_node(node_id, label=node_id)

        n = len(doc)
        for i in range(n):
            w_i = doc[i]
            if w_i not in vocab:
                continue
            u = vocab[w_i]

            for j in range(i + 1, min(i + 1 + window_size, n)):
                w_j = doc[j]
                if w_j not in vocab:
                    continue
                v = vocab[w_j]

                if u != v:
                    G.add_edge(u, v)

        graphs.append(G)

    return graphs




window_size = 3
# Create graph-of-words representations
G_train_nx = create_graphs_of_words(train_data, vocab, 3) 
G_test_nx = create_graphs_of_words(test_data, vocab, 3)

print("Example of graph-of-words representation of document")
nx.draw_networkx(G_train_nx[20], with_labels=True)
plt.show()


from grakel.utils import graph_from_networkx
from grakel.kernels import WeisfeilerLehman, VertexHistogram
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score



# Task 12


# Construct kernel matrices
#K_train = your code here
#K_test =  your code here



# Transform networkx graphs to grakel representations
G_train = list(graph_from_networkx(G_train_nx, node_labels_tag='label'))
G_test  = list(graph_from_networkx(G_test_nx,  node_labels_tag='label'))

# Initialize a Weisfeiler-Lehman subtree kernel
gk = WeisfeilerLehman(n_iter=1, normalize=False, base_graph_kernel=VertexHistogram)

K_train = gk.fit_transform(G_train)
K_test  = gk.transform(G_test)

print("K_train shape:", K_train.shape)
print("K_test shape:",  K_test.shape)




#Task 13
# Train an SVM classifier and make predictions
clf = SVC(kernel='precomputed')
clf.fit(K_train, y_train)
y_pred = clf.predict(K_test)
# Evaluate the predictions
accuracy = accuracy_score(y_test, y_pred)
print(f"Test accuracy with WL subtree kernel: {accuracy:.6f}")


#Task 14


##################
# your code here #
from grakel.kernels import ShortestPath, RandomWalk, GraphletSampling
# Task 14

kernels = {
    "WL_1": WeisfeilerLehman(n_iter=1, normalize=False, base_graph_kernel=VertexHistogram),

    "WL_2": WeisfeilerLehman(n_iter=2, normalize=False, base_graph_kernel=VertexHistogram),
    
    "ShortestPath": ShortestPath(normalize=True),
}

for name, kernel in kernels.items():
    print(f"\n Kernel: {name} ")
    K_train = kernel.fit_transform(G_train)
    K_test = kernel.transform(G_test)
    
    clf = SVC(kernel='precomputed')
    clf.fit(K_train, y_train)
    y_pred = clf.predict(K_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.8f}")

##################


print("\n")


n_sub_train = 2000
n_sub_test = 500
idx_train = np.random.choice(len(G_train), size=n_sub_train, replace=False)
idx_test = np.random.choice(len(G_test), size=n_sub_test, replace=False)
G_train_sub = [G_train[i] for i in idx_train]
G_test_sub = [G_test[i] for i in idx_test]
y_train_sub = [y_train[i] for i in idx_train]
y_test_sub  = [y_test[i]  for i in idx_test]



gk_rw = RandomWalk(normalize=False,lamda=0.1,method_type="fast",kernel_type="geometric",p=3)
K_train_rw = gk_rw.fit_transform(G_train_sub) ; K_test_rw  = gk_rw.transform(G_test_sub)

print("NaN in K_train_rw?", np.isnan(K_train_rw).any())
print("\n")

clf_rw = SVC(kernel='precomputed')
clf_rw.fit(K_train_rw, y_train_sub)
y_pred_rw = clf_rw.predict(K_test_rw)
acc_rw = accuracy_score(y_test_sub, y_pred_rw)
print("Kernel: RandomWalk")
print(f"Test accuracy RandomWalk (subset): {acc_rw:.8f}")


print("\n")

gk_graphlet = GraphletSampling(normalize=True, sampling={'n_samples': 400})
K_train_graphlet = gk_graphlet.fit_transform(G_train_sub) ; K_test_graphlet  = gk_graphlet.transform(G_test_sub)
clf_graphlet = SVC(kernel='precomputed')
clf_graphlet.fit(K_train_graphlet, y_train_sub)
y_pred_graphlet = clf_graphlet.predict(K_test_graphlet)
acc_graphlet = accuracy_score(y_test_sub, y_pred_graphlet)
print("Kernel: Graphlet")
print(f"Test accuracy Graphlet (subset): {acc_graphlet:.8f}")
