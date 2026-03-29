import numpy as np
import torch
import torch.nn as nn

from torch_geometric.utils.num_nodes import maybe_num_nodes
from torch_scatter import scatter, scatter_max, scatter_add


def pyg_softmax(src, index, num_nodes=None):
    r"""Computes a sparsely evaluated softmax.
    Given a value tensor :attr:`src`, this function first groups the values
    along the first dimension based on the indices specified in :attr:`index`,
    and then proceeds to compute the softmax individually for each group.

    Args:
        src (Tensor): The source tensor.
        index (LongTensor): The indices of elements for applying the softmax.
        num_nodes (int, optional): The number of nodes, *i.e.*
            :obj:`max_val + 1` of :attr:`index`. (default: :obj:`None`)

    :rtype: :class:`Tensor`
    """

    num_nodes = maybe_num_nodes(index, num_nodes)

    out = src - scatter_max(src, index, dim=0, dim_size=num_nodes)[0][index]
    out = out.exp()
    out = out / (
            scatter_add(out, index, dim=0, dim_size=num_nodes)[index] + 1e-16)

    return out


class Message(nn.Module):
    def __init__(self, in_dim,
                 clamp=5., dropout=0.,
                 ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.clamp = np.abs(clamp)
        self.Aw = nn.Parameter(torch.zeros(in_dim, 1), requires_grad=True)
        nn.init.xavier_normal_(self.Aw)
        self.act = nn.ReLU()
        self.ew = nn.Parameter(torch.zeros(in_dim, 1), requires_grad=True)
        nn.init.xavier_normal_(self.ew)

    def forward(self, x, edge_attr, edge_index):
        score = self.Aw.T * edge_attr

        score = torch.clamp(score, min=-self.clamp, max=self.clamp)

        score = pyg_softmax(score, edge_index[1])

        score = self.dropout(score)

        # Aggregate
        src = edge_index[0]
        dest = edge_index[1]
        msg_v = x[src] * score
        msg_xj = torch.zeros_like(x)
        scatter(msg_v, dest, dim=0, out=msg_xj, reduce='add')
        msg_K = edge_attr * score
        msg_e = torch.zeros_like(x)
        scatter(msg_K, dest, dim=0, out=msg_e, reduce="add")
        msg_e = self.ew.T * msg_e

        h_out = msg_xj + msg_e

        return h_out


class PotNodeUpdate(nn.Module):

    def __init__(self, in_dim, out_dim,
                 weight_dropout=0.0):
        super().__init__()

        self.message = Message(
            in_dim=in_dim,
            dropout=weight_dropout,
            clamp=5.
        )

        self.h = nn.Linear(out_dim, out_dim)

        self.batch_norm1_h = nn.BatchNorm1d(out_dim)
        self.batch_norm2_h = nn.BatchNorm1d(out_dim)

        self.linear_layer = nn.Sequential(
            nn.Linear(out_dim, out_dim * 2),
            nn.ReLU(),
            nn.Linear(out_dim * 2, out_dim),
        )

    def forward(self, h, e_index, e_attr):
        h_in1 = h  # for first residual connection
        h = self.message(h, e_attr, e_index)
        h = self.h(h)
        h = h_in1 + h  # residual connection
        h = self.batch_norm1_h(h)
        h_in2 = h  # for second residual connection
        h = self.linear_layer(h)
        h = h_in2 + h  # residual connection
        h = self.batch_norm2_h(h)

        return h
