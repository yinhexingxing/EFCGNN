import torch
import torch.nn as nn
import torch.nn.functional as F

from pydantic.typing import Literal
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.nn.models.schnet import ShiftedSoftplus

from models.base import BaseSettings
from models.utils import RBFExpansion
from models.pot_nu import PotNodeUpdate, pyg_softmax

import math


class SoftPlus2(nn.Module):
    """SoftPlus2 activation function:
    out = log(exp(x)+1) - log(2)
    softplus function that is 0 at x=0, the implementation aims at avoiding overflow.
    """

    def __init__(self):
        """Initializes the SoftPlus2 class."""
        super().__init__()
        self.ssp = nn.Softplus()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate activation function given the input tensor x.

        Args:
            x (torch.tensor): Input tensor

        Returns:
            out (torch.tensor): Output tensor
        """
        return self.ssp(x) - math.log(2.0)


class EdgeUpdate_MEGNET(nn.Module):

    def __init__(
            self, in_dim, out_dim):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.act = SoftPlus2()

        self.MLP_node_i = nn.Linear(in_dim, in_dim // 2)
        self.MLP_node_j = nn.Linear(in_dim, in_dim // 2)
        self.MLP_e = nn.Linear(in_dim, in_dim // 2)
        self.MLP = nn.Linear(in_dim // 2 * 3, out_dim)

    def forward(self, x, edge_attr, edge_index):
        e_in = edge_attr
        src_node = self.act(self.MLP_node_i(x))
        dst_node = self.act(self.MLP_node_j(x))
        e = self.act(self.MLP_e(edge_attr))
        src = src_node[edge_index[0]]
        dst = dst_node[edge_index[1]]
        pair = torch.cat((src, dst, e), dim=1)
        e = self.MLP(pair)
        e = self.act(e)
        e = e + e_in
        return e


class EdgeUpdate_ALIGNN(nn.Module):

    def __init__(
            self, in_dim, out_dim):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.src_gate = nn.Linear(in_dim, out_dim)
        self.dst_gate = nn.Linear(in_dim, out_dim)
        self.edge_gate = nn.Linear(in_dim, out_dim)
        self.bn_edges = nn.BatchNorm1d(out_dim)
        self.act = nn.SiLU()

    def forward(self, x, edge_attr, edge_index):
        e_in = edge_attr
        n_src = self.src_gate(x)
        n_dst = self.dst_gate(x)
        src = n_src[edge_index[0]]
        dst = n_dst[edge_index[1]]
        h_pair = src + dst
        e = self.edge_gate(edge_attr)
        m = h_pair + e

        e_out = self.act(self.bn_edges(m)) + e_in
        return e_out


class EdgeUpdate(nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.Nws = nn.Parameter(torch.zeros(in_dim, 1), requires_grad=True)
        self.Nwd = nn.Parameter(torch.zeros(in_dim, 1), requires_grad=True)
        self.Ew = nn.Parameter(torch.zeros(in_dim, 1), requires_grad=True)
        self.Ewb = nn.Parameter(torch.zeros(in_dim, 1), requires_grad=True)
        nn.init.xavier_normal_(self.Nws)
        nn.init.xavier_normal_(self.Nwd)
        nn.init.xavier_normal_(self.Ew)
        nn.init.xavier_normal_(self.Ewb)
        self.act = nn.ReLU()
        self.bn_update_edge = nn.BatchNorm1d(out_dim)
        self.e = nn.Linear(out_dim, out_dim)
        self.batch_norm1_e = nn.BatchNorm1d(out_dim)

    def forward(self, x, edge_attr, edge_index):
        """
         x: Node features (N_node, in_dim),in_dim=256
         edge_attr: Edge features (N_edge, in_dim)
         edge_index: Edge_Index(2,N_edge)
         Returns:
        e_out: Updated edge features (N_edge, out_dim),out_dim=256
         """
        e_in = edge_attr
        node_s = self.Nws.T * x
        node_d = self.Nwd.T * x
        src = edge_index[0]
        dest = edge_index[1]
        node = node_s[src] + node_d[dest]

        egde_w = self.Ew.T * edge_attr
        egde_b = self.Ewb.T * edge_attr
        score = node * egde_w
        score = torch.sqrt(torch.relu(score)) - torch.sqrt(torch.relu(-score))
        score = score + egde_b
        e = self.act(score)

        e = self.e(e)
        e = e + e_in
        e_out = self.batch_norm1_e(e)

        return e_out

class EFCGNNConfig(BaseSettings):
    name: Literal["efcgnn"]
    conv_layers: int = 3
    atom_input_features: int = 92
    inf_edge_features: int = 64
    fc_features: int = 256
    output_dim: int = 256
    output_features: int = 1
    rbf_min = -4.0
    rbf_max = 4.0
    geometric = True
    potential = True
    update_edge = True
    rbf = False
    e_update_function: Literal["grit", "megnet", "alignn"] = "grit"

    class Config:
        """Configure model settings behavior."""
        env_prefix = "jv_model"


class PotNetConv(MessagePassing):

    def __init__(self, fc_features):
        super(PotNetConv, self).__init__(node_dim=0)
        self.bn = nn.BatchNorm1d(fc_features)
        self.bn_interaction = nn.BatchNorm1d(fc_features)
        self.nonlinear_full = nn.Sequential(
            nn.Linear(3 * fc_features, fc_features),
            nn.SiLU(),
            nn.Linear(fc_features, fc_features)
        )
        self.nonlinear = nn.Sequential(
            nn.Linear(3 * fc_features, fc_features),
            nn.SiLU(),
            nn.Linear(fc_features, fc_features),
        )

    def forward(self, x, edge_index, edge_attr):
        out = self.propagate(
            edge_index, x=x, edge_attr=edge_attr, size=(x.size(0), x.size(0))
        )
        return F.relu(x + self.bn(out))

    def message(self, x_i, x_j, edge_attr, index):
        score = torch.sigmoid(self.bn_interaction(self.nonlinear_full(torch.cat((x_i, x_j, edge_attr), dim=1))))
        return score * self.nonlinear(torch.cat((x_i, x_j, edge_attr), dim=1))


class EFCGNN(nn.Module):

    def __init__(self, config: EFCGNNConfig = EFCGNNConfig(name="efcgnn")):
        super().__init__()
        self.config = config

        self.atom_embedding = nn.Sequential(
            nn.Linear(config.atom_input_features, config.fc_features),
            nn.SiLU(),
        )

        if config.geometric:
            if not config.rbf:
                self.edge_embedding = nn.Sequential(
                    nn.Linear(1, config.fc_features),
                    nn.SiLU(),
                    nn.Linear(config.fc_features, config.fc_features),
                    nn.BatchNorm1d(config.fc_features),
                    nn.SiLU(),
                    nn.Linear(config.fc_features, config.fc_features),
                    nn.BatchNorm1d(config.fc_features),
                )
            else:
                self.edge_embedding = nn.Sequential(
                    RBFExpansion(
                        vmin=config.rbf_min,
                        vmax=config.rbf_max,
                        bins=config.fc_features,
                    ),
                    nn.Linear(config.fc_features, config.fc_features),
                    nn.SiLU(),
                )

            self.geo_modules = nn.ModuleList(
                [
                    PotNetConv(config.fc_features)
                    for _ in range(config.conv_layers)
                ]
            )
            if config.update_edge:
                if config.e_update_function == "grit":
                    self.edge_updates = nn.ModuleList(
                        [
                            EdgeUpdate(
                                in_dim=config.fc_features,
                                out_dim=config.fc_features,
                            )
                            for _ in range(config.conv_layers)
                        ]
                    )
                elif config.e_update_function == "megnet":
                    self.edge_updates = nn.ModuleList(
                        [
                            EdgeUpdate_MEGNET(
                                in_dim=config.fc_features,
                                out_dim=config.fc_features,
                            )
                            for _ in range(config.conv_layers)
                        ]
                    )
                elif config.e_update_function == "alignn":
                    self.edge_updates = nn.ModuleList(
                        [
                            EdgeUpdate_ALIGNN(
                                in_dim=config.fc_features,
                                out_dim=config.fc_features,
                            )
                            for _ in range(config.conv_layers)
                        ]
                    )

        if config.potential:
            if not config.rbf:
                self.inf_edge_embedding = nn.Sequential(
                    nn.Linear(1, config.fc_features),
                    nn.SiLU(),
                    nn.Linear(config.fc_features, config.fc_features),
                    nn.SiLU(),
                    nn.Linear(config.fc_features, config.fc_features),
                    nn.SiLU(),
                )
            else:
                self.inf_edge_embedding = nn.Sequential(
                    RBFExpansion(
                        vmin=config.rbf_min,
                        vmax=config.rbf_max,
                        bins=config.inf_edge_features,
                        type='multiquadric'
                    ),
                    nn.Linear(config.inf_edge_features, config.fc_features),
                    nn.Softplus(),
                    nn.BatchNorm1d(config.fc_features),
                )

            self.pot_modules = nn.ModuleList(
                [
                    PotNodeUpdate(
                        in_dim=config.fc_features,
                        out_dim=config.fc_features,
                        weight_dropout=0.1,
                    )
                    for _ in range(config.conv_layers)
                ]
            )
            if config.update_edge:
                if config.e_update_function == "grit":
                    self.edge_updates_p = nn.ModuleList(
                        [
                            EdgeUpdate(
                                in_dim=config.fc_features,
                                out_dim=config.fc_features,
                            )
                            for _ in range(config.conv_layers)
                        ]
                    )
                elif config.e_update_function == "megnet":
                    self.edge_updates_p = nn.ModuleList(
                        [
                            EdgeUpdate_MEGNET(
                                in_dim=config.fc_features,
                                out_dim=config.fc_features,
                            )
                            for _ in range(config.conv_layers)
                        ]
                    )
                elif config.e_update_function == "alignn":
                    self.edge_updates_p = nn.ModuleList(
                        [
                            EdgeUpdate_ALIGNN(
                                in_dim=config.fc_features,
                                out_dim=config.fc_features,
                            )
                            for _ in range(config.conv_layers)
                        ]
                    )

        self.fc = nn.Sequential(
            nn.Linear(config.fc_features, config.fc_features), ShiftedSoftplus()
        )

        self.fc_out = nn.Linear(config.output_dim, config.output_features)

    def forward(self, data):

        edge_features, inf_edge_features = None, None
        edge_index, inf_edge_index = None, None

        node_features = self.atom_embedding(data.x)

        if self.config.geometric:
            edge_index = data.edge_index
            if not self.config.rbf:
                edge_features = self.edge_embedding(data.edge_attr.unsqueeze(-1))
            else:
                edge_features = self.edge_embedding(data.edge_attr)

        if self.config.potential:
            inf_edge_index = data.inf_edge_index
            if not self.config.rbf:
                inf_edge_features = self.inf_edge_embedding(data.inf_edge_attr.unsqueeze(-1))
            else:
                inf_edge_features = self.inf_edge_embedding(data.inf_edge_attr)

        for i in range(self.config.conv_layers):
            if self.config.geometric and self.config.potential:
                if self.config.update_edge:
                    edge_features = self.edge_updates[i](node_features, edge_features, edge_index)
                    inf_edge_features = self.edge_updates_p[i](node_features, inf_edge_features, inf_edge_index)

                geo_node_features = self.geo_modules[i](node_features, edge_index, edge_features)
                pot_node_features = self.pot_modules[i](node_features, inf_edge_index,
                                                        inf_edge_features)
                node_features = geo_node_features + pot_node_features

            elif self.config.geometric:
                if self.config.update_edge:
                    edge_features = self.edge_updates[i](node_features, edge_features, edge_index)
                node_features = self.geo_modules[i](node_features, edge_index, edge_features)

            elif self.config.potential:
                if self.config.update_edge:
                    inf_edge_features = self.edge_updates_p[i](node_features, inf_edge_features, inf_edge_index)

                node_features = self.pot_modules[i](node_features, inf_edge_index,
                                                    inf_edge_features)

        features = global_mean_pool(node_features, data.batch)
        features = self.fc(features)
        return torch.squeeze(self.fc_out(features))
