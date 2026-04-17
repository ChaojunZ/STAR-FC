from __future__ import annotations

from typing import Dict, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from rel_transformer import GraphTransformer


_YEO7_COMMUNITIES_116 = [
    1, 1, 6, 6, 4, 4, 5, 5, 5, 5, 3, 5, 5, 5, 6, 6,
    1, 1, 3, 1, 4, 4, 6, 6, 6, 6, 4, 4, 3, 3, 6, 6,
    3, 3, 6, 6, 4, 0, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 2, 5, 5, 3, 3,
    6, 6, 6, 6, 1, 1, 4, 4, 3, 0, 0, 0, 0, 0, 1, 1,
    1, 1, 4, 4, 6, 6, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0,
]


class NodeViewMoE(nn.Module):
    """Node-wise view assignment + node weight experts.

    Returns soft gate probabilities pi (for regularization) and a node_weight scalar.
    """

    def __init__(
        self,
        num_views: int,
        n_nodes: int = 116,
        hidden_dim: int = 64,
        use_expert_mlp: bool = True,
        community_assignments=_YEO7_COMMUNITIES_116,
        community_embed_dim: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_views = num_views
        self.n_nodes = n_nodes

        comm = torch.tensor(community_assignments, dtype=torch.long)
        self.register_buffer('community_ids', comm)
        self.num_communities = int(comm.max().item() + 1)
        self.community_embedding = nn.Embedding(self.num_communities, community_embed_dim)

        gate_in = n_nodes * num_views + community_embed_dim
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_views),
        )

        self.use_expert_mlp = use_expert_mlp
        if use_expert_mlp:
            self.experts = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(n_nodes, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                ) for _ in range(num_views)
            ])
        else:
            self.experts = None

    def forward(self, conn_sym: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """conn_sym: (B,N,N,M). Returns gate_logits, gate_probs, node_weight(B,N,1)."""
        B, N, N2, M = conn_sym.shape
        assert N == self.n_nodes and N2 == self.n_nodes and M == self.num_views

        # flatten per-node multi-view connectivity: [B,N,N,M] -> [B,N,N*M]
        node_feat = conn_sym.permute(0, 2, 1, 3).contiguous().view(B, N, -1)

        comm_emb = self.community_embedding(self.community_ids)  # (N, C)
        comm_emb = comm_emb.unsqueeze(0).expand(B, -1, -1)

        gate_in = torch.cat([node_feat, comm_emb], dim=-1)
        gate_logits = self.gate_net(gate_in)  # (B,N,M)
        gate_probs = F.softmax(gate_logits, dim=-1)

        # expert outputs -> node weight
        if self.use_expert_mlp:
            outs = []
            for k in range(M):
                mat_k = conn_sym[..., k]  # (B,N,N)
                out_k = self.experts[k](mat_k.view(B * N, N)).view(B, N)  # scalar per node
                outs.append(out_k)
            expert_outs = torch.stack(outs, dim=-1)  # (B,N,M)
        else:
            expert_outs = conn_sym.mean(dim=2)  # (B,N,M)

        node_w = torch.sum(gate_probs * expert_outs, dim=-1, keepdim=True)  # (B,N,1)
        return gate_logits, gate_probs, node_w


def sample_view_assign(
    gate_logits: torch.Tensor,
    gate_probs: torch.Tensor,
    temperature: float,
    use_gumbel: bool,
    hard: bool,
) -> torch.Tensor:
    """Return view assignment tensor (B,N,M).

    - warmup: use_gumbel=False -> returns gate_probs (soft assignment)
    - anneal: use_gumbel=True -> returns gumbel_softmax(logits)

    If hard=True, uses straight-through one-hot.
    """
    if not use_gumbel:
        if hard:
            idx = gate_probs.argmax(dim=-1)
            return F.one_hot(idx, num_classes=gate_probs.size(-1)).to(gate_probs.dtype)
        return gate_probs
    return F.gumbel_softmax(gate_logits, tau=temperature, hard=hard, dim=-1)


def fuse_fc(conn_sym: torch.Tensor, view_assign: torch.Tensor) -> torch.Tensor:
    """Fuse multi-view adjacency with node-wise assignment.

    conn_sym   : (B,N,N,M)
    view_assign: (B,N,M)

    Returns fused adjacency W: (B,N,N)
    W_ij = 0.5 * sum_k (a_i,k + a_j,k) * A^k_ij
    """
    B, N, _, M = conn_sym.shape

    # row-weighted: sum_k a_i,k * A^k_{i,j}
    row = (conn_sym * view_assign.unsqueeze(2)).sum(dim=-1)  # (B,N,N)

    # col-weighted: sum_k a_j,k * A^k_{i,j}
    col = (conn_sym * view_assign.unsqueeze(1)).sum(dim=-1)  # (B,N,N)

    W = 0.5 * (row + col)
    # enforce symmetry (numerical)
    W = 0.5 * (W + W.transpose(-1, -2))
    return W


def fuse_ne(ne_multi: torch.Tensor, view_assign: torch.Tensor) -> torch.Tensor:
    """Fuse per-view NE with the same assignment.

    ne_multi   : (B,N,M)
    view_assign: (B,N,M)

    Returns NE_fused: (B,N)
    """
    return (ne_multi * view_assign).sum(dim=-1)


def normalize_adj_bias(W: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize |W| into [0,1] per graph for edge bias term."""
    B, N, _ = W.shape
    adj = W.abs()
    # zero diagonal
    idx = torch.arange(N, device=W.device)
    adj[:, idx, idx] = 0.0
    m = adj.view(B, -1).max(dim=-1).values.view(B, 1, 1)
    return adj / (m + eps)


class HardSelectionNet(nn.Module):
    def __init__(
        self,
        n_nodes: int = 116,
        num_views: int = 3,
        num_class: int = 2,
        hidden_gate: int = 64,
        d_model: int = 128,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        rel_dim: int = 16,
        use_expert_mlp: bool = True,
        use_comm_bias: bool = True,
        use_rel_bias: bool = True,
        use_edge_bias: bool = False,
    ) -> None:
        super().__init__()
        self.n_nodes = n_nodes
        self.num_views = num_views

        # Node-wise assignment + node weights
        self.assigner = NodeViewMoE(
            num_views=num_views,
            n_nodes=n_nodes,
            hidden_dim=hidden_gate,
            use_expert_mlp=use_expert_mlp,
            dropout=dropout,
        )

        # Node feature: fused adjacency row (N) + NE (1) => N+1
        in_size = n_nodes + 1
        self.backbone = GraphTransformer(
            in_size=in_size,
            num_class=num_class,
            d_model=d_model,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout,
            num_views=num_views,
            rel_dim=rel_dim,
            use_comm_bias=use_comm_bias,
            use_rel_bias=use_rel_bias,
            use_edge_bias=use_edge_bias,
            n_nodes=n_nodes,
        )

    def forward(
        self,
        conn_sym: torch.Tensor,
        ne_multi: torch.Tensor,
        temperature: float = 1.0,
        use_gumbel: bool = False,
        hard: bool = False,
        return_extras: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:

        gate_logits, gate_probs, node_w = self.assigner(conn_sym)
        view_assign = sample_view_assign(
            gate_logits=gate_logits,
            gate_probs=gate_probs,
            temperature=temperature,
            use_gumbel=use_gumbel,
            hard=hard,
        )

        W = fuse_fc(conn_sym, view_assign)  # (B,N,N)
        ne_fused = fuse_ne(ne_multi, view_assign)  # (B,N)

        x = torch.cat([W, ne_fused.unsqueeze(-1)], dim=-1)  # (B,N,N+1)
        adj_bias = normalize_adj_bias(W)

        logits = self.backbone(
            x=x,
            node_w=node_w,
            view_ass=view_assign,
            adj_bias=adj_bias,
        )

        extras = {}
        if return_extras:
            extras = {
                'gate_logits': gate_logits,
                'gate_probs': gate_probs,
                'view_assign': view_assign,
                'node_w': node_w,
                'fused_fc': W,
                'ne_fused': ne_fused,
            }
        return logits, extras
