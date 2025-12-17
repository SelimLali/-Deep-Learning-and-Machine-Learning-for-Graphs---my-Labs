"""
Deep Learning on Graphs - ALTEGRAD - Nov 2025
Selim-Antoine Lali
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class GATLayer(nn.Module):
    """GAT layer"""
    def __init__(self, n_feat, n_hidden, alpha=0.05):
        super(GATLayer, self).__init__()
        self.fc = nn.Linear(n_feat, n_hidden, bias=False)
        self.a = nn.Linear(2*n_hidden, 1)
        self.leakyrelu = nn.LeakyReLU(alpha)
    

    def forward(self, x, adj):
        ############## Task 1
        ##################
        # your code here #
        ##################
        
        z = self.fc(x)  # W z (n, n_hidden) 
        
        adj = adj.coalesce() #Edge list (i,j) 
        indices = adj.indices()  # shape (2, m)
        
        # e_ij = LeakyReLU( a^T [z_i || z_j] )
        z_i = z[indices[0, :]]  # (m, n_hidden)
        z_j = z[indices[1, :]]  # (m, n_hidden)
        h = self.leakyrelu(self.a(torch.cat([z_i, z_j], dim=1)))  # (m, 1)
        
        # --- normalisation softmax par voisinage
        h = torch.exp(h.squeeze())  # (m,)
        unique = torch.unique(indices[0, :])
        t = torch.zeros(unique.size(0), device=x.device)
        h_sum = t.scatter_add(0, indices[0, :], h)
        h_norm = torch.gather(h_sum, 0, indices[0, :])
        alpha = torch.div(h, h_norm)  # (m,)
        
        # Build sparse attention adjacency (A * T)
        adj_att = torch.sparse_coo_tensor(indices, alpha, (x.size(0), x.size(0)), device=x.device)
        #adj_att = torch.sparse.FloatTensor(indices, alpha, torch.Size([x.size(0), x.size(0)])).to(x.device)
        
        ##################
        # your code here #
        ##################
        # Message passing Z^{t+1} = (A ⊙ T) * (W Z^t)
        out = torch.sparse.mm(adj_att, z)

        return out, alpha



class GNN(nn.Module):
    """GNN model"""
    def __init__(self, nfeat, nhid, nclass, dropout):
        super(GNN, self).__init__()
        self.mp1 = GATLayer(nfeat, nhid)
        self.mp2 = GATLayer(nhid, nhid)
        self.fc = nn.Linear(nhid, nclass)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x, adj):
        
        ############## Tasks 2 and 4
        # Message passing layer 1: Z(1) = ReLU( (A ⊙ T(1)) X W(1) )
        x, alpha1 = self.mp1(x, adj)
        x = self.relu(x)
        x = self.dropout(x) # Dropout
        
        # Message passing layer 2: Z(2) = ReLU( (A ⊙ T(2)) Z(1) W(2) )
        x, alpha2 = self.mp2(x, adj)
        x = self.relu(x)
        
        x = self.fc(x) # Fully-connected classifier: Yhat = softmax( Z(2) W(3) )
        
        return F.log_softmax(x, dim=1), alpha1, alpha2 # classification with NLLLoss
        