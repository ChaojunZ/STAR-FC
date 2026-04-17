from __future__ import annotations

import argparse
import os
from typing import List, Optional

import torch
from tqdm import tqdm

from dataset import Dataset
from fc_utils import compute_multi_fc, compute_ne_multi, save_cache, cache_exists


def main(cache_dir: str, force: bool = False, verbose: bool = False) -> None:
    if cache_exists(cache_dir) and not force:
        print(f"Cache already exists at {cache_dir}. Use --force to recompute.")
        return

    ds = Dataset(k_fold=None)

    conn_list: List[torch.Tensor] = []
    ne_list: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    ids: List[int] = []

    print(f"Precomputing conn_sym and ne_multi for {len(ds)} subjects...")
    for i in tqdm(range(len(ds)), desc="Subjects"):
        item = ds[i]
        sid = int(item['id'])
        y = item['label'].long().view(1)
        ts = item['timeseries']  # (T, N) torch
        ts_np = ts.detach().cpu().numpy()

        conn = compute_multi_fc(ts_np)  # (N, N, M) np
        ne = compute_ne_multi(conn, verbose=verbose)  # (N, M) np

        conn_list.append(torch.tensor(conn, dtype=torch.float32))
        ne_list.append(torch.tensor(ne, dtype=torch.float32))
        labels.append(y)
        ids.append(sid)

    conn_sym = torch.stack(conn_list, dim=0)
    ne_multi = torch.stack(ne_list, dim=0)
    labels_t = torch.cat(labels, dim=0)
    ids_t = torch.tensor(ids, dtype=torch.long)

    save_cache(cache_dir, conn_sym, ne_multi, labels_t, ids_t)
    print(f"Saved cache to: {os.path.abspath(cache_dir)}")
    print(f"conn_sym: {tuple(conn_sym.shape)}  ne_multi: {tuple(ne_multi.shape)}")


def cli(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache_dir', type=str, default='cache')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--verbose', action='store_true')
    args = ap.parse_args(argv)
    main(cache_dir=args.cache_dir, force=args.force, verbose=args.verbose)


if __name__ == '__main__':
    cli()
