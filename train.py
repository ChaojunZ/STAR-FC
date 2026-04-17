from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, precision_score, recall_score

from cached_dataset import CachedDataset
from model import HardSelectionNet


###python train.py --cache_dir cache###

@dataclass
class TrainConfig:
    seed: int = 42
    k_folds: int = 10  
    epochs: int = 100
    warmup_epochs: int = 10
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-5
    tau_start: float = 1.0
    tau_min: float = 0.2
    tau_decay: float = 0.95
    lambda_bal: float = 0.1  
    lambda_sharp: float = 0.1
    d_model: int = 128
    num_heads: int = 8
    num_layers: int = 4
    dropout: float = 0.1


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_losses(logits: torch.Tensor, y: torch.Tensor, gate_probs: torch.Tensor, cfg: TrainConfig) -> Tuple[torch.Tensor, Dict[str, float]]:
    ce = F.cross_entropy(logits, y)

    B, N, M = gate_probs.shape
    p_bar = gate_probs.mean(dim=(0, 1))  
    bal = ((p_bar - 1.0 / M) ** 2).sum()

    sharp = (gate_probs * (1.0 - gate_probs)).sum(dim=-1).mean()

    loss = ce + cfg.lambda_bal * bal + cfg.lambda_sharp * sharp
    parts = {
        'loss': float(loss.detach().cpu()),
        'ce': float(ce.detach().cpu()),
        'bal': float(bal.detach().cpu()),
        'sharp': float(sharp.detach().cpu()),
    }
    return loss, parts


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, epoch_cfg: Dict) -> Dict[str, float]:
    model.eval()
    y_true = []
    y_prob = []
    y_pred = []

    for batch in loader:
        conn = batch['conn_sym'].to(device)
        ne = batch['ne_multi'].to(device)
        y = batch['label'].to(device)

        logits, _extra = model(conn, ne, **epoch_cfg)
        prob = torch.softmax(logits, dim=-1)[:, 1]
        pred = torch.argmax(logits, dim=-1)

        y_true.append(y.detach().cpu().numpy())
        y_prob.append(prob.detach().cpu().numpy())
        y_pred.append(pred.detach().cpu().numpy())

    y_true = np.concatenate(y_true)
    y_prob = np.concatenate(y_prob)
    y_pred = np.concatenate(y_pred)

    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float('nan')
    f1 = f1_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)

    return {'acc': acc, 'auc': auc, 'f1': f1, 'precision': prec, 'recall': rec}


def train_one_fold(
    fold: int,
    dataset: CachedDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,  
    cfg: TrainConfig,
    device: torch.device,
) -> Dict[str, float]:
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=cfg.batch_size, shuffle=False)
    test_loader = DataLoader(Subset(dataset, test_idx), batch_size=cfg.batch_size, shuffle=False)
    model = HardSelectionNet(
        n_nodes=dataset.n_nodes,
        num_views=dataset.num_views,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=5, min_lr=1e-6)

    best = {'acc': -1.0}
    best_state = None

    tau = cfg.tau_start

    for epoch in range(cfg.epochs):
        model.train()

        if epoch < cfg.warmup_epochs:
            epoch_cfg = {'use_gumbel': False, 'hard': False, 'temperature': 1.0}
        else:
            tau = max(cfg.tau_min, tau * cfg.tau_decay)
            epoch_cfg = {'use_gumbel': True, 'hard': True, 'temperature': tau}

        running = {'loss': 0.0, 'ce': 0.0, 'bal': 0.0, 'sharp': 0.0}
        steps = 0

        for batch in train_loader:
            conn = batch['conn_sym'].to(device)
            ne = batch['ne_multi'].to(device)
            y = batch['label'].to(device)

            opt.zero_grad(set_to_none=True)
            logits, extra = model(conn, ne, **epoch_cfg)

            loss, parts = compute_losses(logits, y, extra['gate_probs'], cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            for k in running:
                running[k] += parts[k]
            steps += 1

        for k in running:
            running[k] /= max(1, steps)

        val_metrics = evaluate(model, val_loader, device, epoch_cfg={'use_gumbel': False, 'hard': True, 'temperature': 0.1})
        sched.step(val_metrics['acc'])

        if val_metrics['acc'] > best['acc']:
            best = val_metrics
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

        print(
            f"[Fold {fold}] Epoch {epoch:03d} | "
            f"loss {running['loss']:.4f} (ce {running['ce']:.4f}, bal {running['bal']:.4f}, sharp {running['sharp']:.4f}) | "
            f"val acc {val_metrics['acc']:.4f} auc {val_metrics['auc']:.4f} f1 {val_metrics['f1']:.4f} | tau {epoch_cfg['temperature']:.3f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    final_metrics = evaluate(model, test_loader, device, epoch_cfg={'use_gumbel': False, 'hard': True, 'temperature': 0.1})
    return final_metrics


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache_dir', type=str, default='cache')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args(argv)

    cfg = TrainConfig()
    set_seed(cfg.seed)

    dataset = CachedDataset(args.cache_dir)
    y = dataset.labels.numpy()

    skf = StratifiedKFold(n_splits=cfg.k_folds, shuffle=True, random_state=cfg.seed)

    device = torch.device(args.device)

    fold_results = []
    for fold, (train_val_idx, test_idx) in enumerate(skf.split(np.zeros_like(y), y), start=1):
        train_idx, val_idx = train_test_split(train_val_idx, test_size=2/9, stratify=y[train_val_idx], random_state=cfg.seed)

        res = train_one_fold(fold, dataset, train_idx, val_idx, test_idx, cfg, device)
        fold_results.append(res)
        print(f"[Fold {fold}] best/val metrics: {res}")

    keys = fold_results[0].keys()
    mean = {k: float(np.nanmean([r[k] for r in fold_results])) for k in keys}
    std = {k: float(np.nanstd([r[k] for r in fold_results])) for k in keys}

    print("\n==== K-fold summary ====")
    for k in keys:
        print(f"{k:>10s}: {mean[k]:.4f} ± {std[k]:.4f}")


if __name__ == '__main__':
    main()
