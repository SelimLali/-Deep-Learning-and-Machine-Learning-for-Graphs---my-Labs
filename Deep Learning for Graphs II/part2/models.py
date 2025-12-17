"""
Deep Learning on Graphs - ALTEGRAD - Nov 2025
Selim-Antoine Lali
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class GNN(nn.Module):
    """Simple GNN model"""
    def __init__(self, n_feat, n_hidden_1, n_hidden_2, n_class, dropout):
        super(GNN, self).__init__()

        self.fc1 = nn.Linear(n_feat, n_hidden_1)
        self.fc2 = nn.Linear(n_hidden_1, n_hidden_2)
        self.fc3 = nn.Linear(n_hidden_2, n_class)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x_in, adj):
       # Message passing layer 1: Z0 = ReLU(Â X W0)
       x = self.fc1(x_in)
       x = torch.sparse.mm(adj, x)
       x = self.relu(x)

       # Dropout
       x = self.dropout(x)

       # Message passing layer 2: Z1 = ReLU(Â Z0 W1)
       x = self.fc2(x)
       x = torch.sparse.mm(adj, x)
       x = self.relu(x)

       embeddings = x  # output of the 2nd message passing layer Z1

       # Fully-connected + log-softmax
       x = self.fc3(x)
       out = F.log_softmax(x, dim=1)
       
       return out, embeddings

    








