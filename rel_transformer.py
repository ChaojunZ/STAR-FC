from __future__ import annotations

from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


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


class RelationalSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_views: int,
        rel_dim: int,
        dropout: float,
        n_nodes: int = 116,
        use_comm_bias: bool = True,
        use_rel_bias: bool = True,
        use_edge_bias: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, 
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5
        self.n_nodes = n_nodes

        self.use_comm_bias = use_comm_bias
        self.use_rel_bias = use_rel_bias
        self.use_edge_bias = use_edge_bias

        # Q/K depend on (h, node_weight). V depends on h.
        self.q_proj = nn.Linear(d_model + 1, d_model)
        self.k_proj = nn.Linear(d_model + 1, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)

        # === Relation bias (low-rank) ===
        self.rel_out = nn.Parameter(torch.randn(num_views, rel_dim) * 0.02)
        self.rel_in = nn.Parameter(torch.randn(num_views, rel_dim) * 0.02)
        self.rel_proj = nn.Linear(rel_dim, num_heads, bias=False)

        
        self.edge_gamma = nn.Parameter(torch.zeros(num_heads))

        # === Community bias (Yeo7) ===
        if use_comm_bias:
            if n_nodes != 116:
                raise ValueError("Community bias mask is defined for N=116 only.")
            yeo = torch.tensor(_YEO7_COMMUNITIES_116, dtype=torch.long)
            num_communities = int(yeo.max().item()) + 1
            self.register_buffer('comm_ids', yeo)

            comm_mask = torch.zeros(num_communities, n_nodes, n_nodes, dtype=torch.bool)
            for c in range(num_communities):
                idx = (yeo == c)
                comm_mask[c] = idx.unsqueeze(0) & idx.unsqueeze(1)
            self.register_buffer('comm_mask', comm_mask)

            # learnable per-head per-community epsilon
            self.epsilon = nn.Parameter(torch.ones(num_heads, num_communities))
        else:
            self.register_buffer('comm_ids', torch.zeros(n_nodes, dtype=torch.long))
            self.register_buffer('comm_mask', torch.zeros(1, n_nodes, n_nodes, dtype=torch.bool))
            self.epsilon = nn.Parameter(torch.zeros(num_heads, 1), requires_grad=False)

    def _community_bias(self) -> torch.Tensor:
        """Return (H, N, N) community bias."""
        # epsilon: (H, C), comm_mask: (C, N, N)
        eps = self.epsilon.unsqueeze(-1).unsqueeze(-1)        # (H, C, 1, 1)
        mask = self.comm_mask.unsqueeze(0).float()            # (1, C, N, N)
        comm = (eps * mask).sum(dim=1)                        # (H, N, N)

        # zero diag
        diag = torch.eye(self.n_nodes, device=comm.device).bool()
        comm.masked_fill_(diag, 0.0)
        return comm

    def _relation_bias(self, view_ass: torch.Tensor) -> torch.Tensor:
        """Return (B, H, N, N) relation bias from view assignment.

        view_ass: (B, N, M) soft/hard.
        """
        B, N, M = view_ass.shape
        assert N == self.n_nodes

        out_emb = torch.matmul(view_ass, self.rel_out)   
        in_emb = torch.matmul(view_ass, self.rel_in)    

        out_score = self.rel_proj(out_emb) 
        in_score = self.rel_proj(in_emb)    

        # (B, H, N, N) via broadcast sum
        out_s = out_score.permute(0, 2, 1).unsqueeze(-1)  
        in_s = in_score.permute(0, 2, 1).unsqueeze(-2)    
        return out_s + in_s

    def forward(
        self,
        h: torch.Tensor,
        node_w: torch.Tensor,
        view_ass: Optional[torch.Tensor] = None,
        adj_bias: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ):
        """Dense multi-head attention.

        h       : (B, N, d_model)
        node_w  : (B, N, 1)
        view_ass: (B, N, M) (optional)
        adj_bias: (B, N, N) (optional, nonnegative, typically normalized)
        """
        B, N, D = h.shape
        assert N == self.n_nodes

        q_in = torch.cat([h, node_w], dim=-1)  # (B, N, D+1)
        k_in = torch.cat([h, node_w], dim=-1)

        Q = self.q_proj(q_in)
        K = self.k_proj(k_in)
        V = self.v_proj(h)

        # reshape to (B, H, N, d)
        Q = Q.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N, self.num_heads, self.head_dim).transpose(1, 2)

        dots = torch.matmul(Q, K.transpose(-1, -2)) * self.scale  # (B,H,N,N)

        if self.use_comm_bias:
            comm = self._community_bias().unsqueeze(0)  # (1,H,N,N)
            dots = dots + comm

        if self.use_rel_bias and view_ass is not None:
            dots = dots + self._relation_bias(view_ass)

        if self.use_edge_bias and adj_bias is not None:
            # adj_bias expected (B,N,N)
            gamma = self.edge_gamma.view(1, self.num_heads, 1, 1)
            dots = dots + gamma * adj_bias.unsqueeze(1)

        attn = F.softmax(dots, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, V)  # (B,H,N,d)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(out)

        return out, (attn if return_attn else None)


class TransformerEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        num_views: int,
        rel_dim: int,
        dropout: float,
        dim_ff: Optional[int] = None,
        n_nodes: int = 116,
        use_comm_bias: bool = True,
        use_rel_bias: bool = True,
        use_edge_bias: bool = True,
        pre_norm: bool = False,
    ) -> None:
        super().__init__()

        self.self_attn = RelationalSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            num_views=num_views,
            rel_dim=rel_dim,
            dropout=dropout,
            n_nodes=n_nodes,
            use_comm_bias=use_comm_bias,
            use_rel_bias=use_rel_bias,
            use_edge_bias=use_edge_bias,
        )

        if dim_ff is None:
            dim_ff = 2 * d_model

        self.linear1 = nn.Linear(d_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, d_model)
        self.dropout = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.pre_norm = pre_norm

    def forward(self, h, node_w, view_ass=None, adj_bias=None, return_attn=False):
        if self.pre_norm:
            h2 = self.norm1(h)
            attn_out, attn = self.self_attn(h2, node_w, view_ass=view_ass, adj_bias=adj_bias, return_attn=return_attn)
            h = h + self.dropout1(attn_out)

            h2 = self.norm2(h)
            ff = self.linear2(self.dropout(F.gelu(self.linear1(h2))))
            h = h + self.dropout2(ff)
            return h, attn

        # post-norm
        attn_out, attn = self.self_attn(h, node_w, view_ass=view_ass, adj_bias=adj_bias, return_attn=return_attn)
        h = h + self.dropout1(attn_out)
        h = self.norm1(h)

        ff = self.linear2(self.dropout(F.gelu(self.linear1(h))))
        h = h + self.dropout2(ff)
        h = self.norm2(h)
        return h, attn


class GraphTransformer(nn.Module):
    """Graph-level classifier with relation-aware dense transformer."""

    def __init__(
        self,
        in_size: int,
        num_class: int = 2,
        d_model: int = 128,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.1,
        dim_ff: Optional[int] = None,
        num_views: int = 3,
        rel_dim: int = 16,
        n_nodes: int = 116,
        use_comm_bias: bool = True,
        use_rel_bias: bool = True,
        use_edge_bias: bool = True,
        pre_norm: bool = False,
    ) -> None:
        super().__init__()

        self.n_nodes = n_nodes
        self.embedding = nn.Linear(in_size, d_model)

        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=d_model,
                num_heads=num_heads,
                num_views=num_views,
                rel_dim=rel_dim,
                dropout=dropout,
                dim_ff=dim_ff,
                n_nodes=n_nodes,
                use_comm_bias=use_comm_bias,
                use_rel_bias=use_rel_bias,
                use_edge_bias=use_edge_bias,
                pre_norm=pre_norm,
            )
            for _ in range(num_layers)
        ])

        self.fc = nn.Sequential(
            nn.Linear(d_model * n_nodes, 256),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 32),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, num_class),
        )

    def forward(self, x, node_w, view_ass=None, adj_bias=None, return_attn: bool = False):
        """Forward.

        x       : (B, N, F)
        node_w  : (B, N, 1)
        view_ass: (B, N, M)
        adj_bias: (B, N, N)
        """
        B, N, Fdim = x.shape
        assert N == self.n_nodes

        h = self.embedding(x)  # (B,N,d)

        attn_last = None
        for layer in self.layers:
            h, attn_last = layer(h, node_w=node_w, view_ass=view_ass, adj_bias=adj_bias, return_attn=return_attn)

        h_flat = h.reshape(B, -1)
        logits = self.fc(h_flat)
        if return_attn:
            return logits, attn_last
        return logits
