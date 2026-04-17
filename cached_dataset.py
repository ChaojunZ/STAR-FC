from __future__ import annotations

import os
from typing import Dict, Any

import torch
from torch.utils.data import Dataset


class CachedDataset(Dataset):
    def __init__(self, cache_dir: str) -> None:
        super().__init__()
        self.cache_dir = cache_dir
        self.conn_sym = torch.load(os.path.join(cache_dir, 'conn_sym.pt'), map_location='cpu')
        self.ne_multi = torch.load(os.path.join(cache_dir, 'ne_multi.pt'), map_location='cpu')
        self.labels = torch.load(os.path.join(cache_dir, 'labels.pt'), map_location='cpu').long()
        self.ids = torch.load(os.path.join(cache_dir, 'ids.pt'), map_location='cpu')

        assert self.conn_sym.dim() == 4, f"conn_sym must be (B,N,N,M), got {self.conn_sym.shape}"
        assert self.ne_multi.dim() == 3, f"ne_multi must be (B,N,M), got {self.ne_multi.shape}"
        assert self.labels.dim() == 1, f"labels must be (B,), got {self.labels.shape}"

        # Convenience metadata used by training / model constructors.
        # conn_sym: (B, N, N, M)
        b, n, n2, m = self.conn_sym.shape
        assert n == n2, f"conn_sym must be square in the node dims, got {self.conn_sym.shape}"
        assert self.ne_multi.shape[0] == b and self.ne_multi.shape[1] == n and self.ne_multi.shape[2] == m, (
            f"ne_multi must match conn_sym in (B,N,M). conn_sym={self.conn_sym.shape}, ne_multi={self.ne_multi.shape}"
        )
        self.n_subjects = int(b)
        self.n_nodes = int(n)
        self.num_views = int(m)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            'id': int(self.ids[idx]) if torch.is_tensor(self.ids[idx]) else self.ids[idx],
            'conn_sym': self.conn_sym[idx],
            'ne_multi': self.ne_multi[idx],
            'label': self.labels[idx],
        }
