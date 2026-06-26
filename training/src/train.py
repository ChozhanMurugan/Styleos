"""
training/src/train.py
──────────────────────
Training loop for the two-tower model.

Run from the repo root:
    python -m src.train --data_dir data/ --epochs 5 --batch_size 2048

Or import and call train() from a Kaggle/Colab notebook.
"""

import argparse
import math
import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm, trange

from .data    import HMDataset, TemporalSplit, collate_fn
from .towers  import TwoTowerModel, ItemTower, UserTower, MatrixFactorisation
from .losses  import InfoNCELoss, AlignmentUniformityLoss, mutual_info_lower_bound, compute_log_q
from .evaluate import Evaluator


def build_model(split: TemporalSplit, d_out: int = 128, dropout: float = 0.1) -> TwoTowerModel:
    arts = split.articles

    def n_uniq(col): return int(arts[col].nunique()) if col in arts.columns else 1

    item_tower = ItemTower(
        n_articles       = len(split.article_encoder),
        n_product_types  = n_uniq('product_type_no'),
        n_colours        = n_uniq('colour_group_code'),
        n_departments    = n_uniq('department_no'),
        n_index_codes    = n_uniq('index_code'),
        n_sections       = n_uniq('section_no'),
        n_garment_groups = n_uniq('garment_group_no'),
        d_out            = d_out,
        dropout          = dropout,
        use_id_embed     = True,
        use_text         = False,   # enable after encoding descriptions
        use_image        = False,   # enable after encoding images
    )
    user_tower = UserTower(
        item_tower  = item_tower,
        d_out       = d_out,
        dropout     = dropout,
    )
    return TwoTowerModel(user_tower, item_tower)


def precompute_item_embed_table(model, split: TemporalSplit, device: str) -> torch.Tensor:
    """Build a [N+1, d] lookup table of all item embeddings (used by user tower's history lookup)."""
    # Unwrap DataParallel if present
    m = model.module if isinstance(model, nn.DataParallel) else model
    N = len(split.article_encoder)
    d = m.item_tower.net[-1].out_features  # last linear layer out_features

    table = torch.zeros(N + 1, d, device=device)

    m.eval()
    arts = split.articles.copy()
    arts['article_idx'] = split.article_encoder.transform(arts['article_id'].values)

    BS = 512
    for start in range(0, len(arts), BS):
        chunk = arts.iloc[start:start+BS]
        idxs  = torch.tensor(chunk['article_idx'].values, dtype=torch.long, device=device)

        def t(col, default=0):
            vals = chunk[col].fillna(default).astype(int).values if col in chunk.columns else [default]*len(chunk)
            return torch.tensor(vals, dtype=torch.long, device=device)

        def f(col, default=0.0):
            vals = chunk[col].fillna(default).astype(float).values if col in chunk.columns else [default]*len(chunk)
            return torch.tensor(vals, dtype=torch.float32, device=device)

        with torch.no_grad():
            v = m.item_tower(
                article_idx   = idxs,
                product_type  = t('product_type_no'),
                colour_group  = t('colour_group_code'),
                department    = t('department_no'),
                index_code    = t('index_code'),
                section_no    = t('section_no'),
                garment_group = t('garment_group_no'),
                price_log     = f('price_log'),
            )
        table[idxs] = v.detach()

    m.train()
    return table


def compute_popularity(split: TemporalSplit) -> np.ndarray:
    """
    Per-article sampling probability for logQ debiasing.
    P(k) ∝ count(k)^0.75  (following word2vec smoothed frequency).
    """
    N = len(split.article_encoder)
    counts = np.ones(N + 1, dtype=np.float32)
    vc = split.tx_train['article_idx'].value_counts()
    for idx, cnt in vc.items():
        if idx <= N:
            counts[idx] = cnt

    counts = counts ** 0.75
    counts /= counts.sum()
    return counts


def train(
    data_dir:   str,
    out_dir:    str  = 'checkpoints/',
    epochs:     int  = 5,
    batch_size: int  = 2048,
    d_out:      int  = 128,
    lr:         float = 3e-4,
    weight_decay:float = 1e-5,
    tau_learnable:bool = True,
    hard_neg_start_epoch: int = 2,
    device:     Optional[str] = None,
    log_every:  int  = 50,
):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ──────────────────────────────────────────────────────────
    split = TemporalSplit(data_dir)
    train_pairs, val_pairs, test_pairs = split.get_pairs()

    train_ds = HMDataset(train_pairs, split)
    n_workers = min(8, torch.multiprocessing.cpu_count())
    train_dl = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=n_workers, pin_memory=True,
        persistent_workers=True, prefetch_factor=4,
        drop_last=True,
    )

    # ── Model & optimiser ──────────────────────────────────────────────
    model = build_model(split, d_out=d_out).to(device)
    loss_fn = InfoNCELoss(tau_learnable=tau_learnable).to(device)
    au_fn   = AlignmentUniformityLoss()

    params = list(model.parameters()) + list(loss_fn.parameters())
    optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

    popularity = torch.tensor(compute_popularity(split), device=device)

    # ── Training loop ──────────────────────────────────────────────────
    history = []

    for epoch in trange(1, epochs + 1, desc='Epochs'):
        model.train()

        # Rebuild item embed table each epoch (embeddings change)
        item_table = precompute_item_embed_table(model, split, device)

        epoch_loss = epoch_align = epoch_unif = epoch_mi = 0.0
        n_steps = 0

        for step, batch in enumerate(tqdm(train_dl, desc=f'Epoch {epoch}', leave=False)):
            batch = {k: v.to(device) for k, v in batch.items()}

            u, v = model(batch, item_table)

            log_q = compute_log_q(batch['article_idx'], popularity)
            loss  = loss_fn(u, v, log_q)

            au = au_fn(u, v)
            mi = mutual_info_lower_bound(loss.detach(), batch_size)

            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            optimiser.step()

            epoch_loss  += loss.item()
            epoch_align += au['alignment'].item()
            epoch_unif  += au['uniformity'].item()
            epoch_mi    += mi.item() if torch.is_tensor(mi) else mi
            n_steps     += 1

            if (step + 1) % log_every == 0:
                print(
                    f"  step {step+1} | loss={epoch_loss/n_steps:.4f}"
                    f" | align={epoch_align/n_steps:.4f}"
                    f" | unif={epoch_unif/n_steps:.4f}"
                    f" | I≥{epoch_mi/n_steps:.2f}"
                    f" | τ={loss_fn.tau.item():.4f}"
                )

        scheduler.step()

        # ── Save checkpoint (unwrap DataParallel so state_dict is portable) ─
        _m = model.module if isinstance(model, nn.DataParallel) else model
        torch.save({
            'epoch':       epoch,
            'model':       _m.state_dict(),
            'loss_fn':     loss_fn.state_dict(),
            'optimiser':   optimiser.state_dict(),
        }, out_dir / f'checkpoint_epoch{epoch}.pt')

        epoch_metrics = {
            'epoch':      epoch,
            'loss':       epoch_loss   / n_steps,
            'alignment':  epoch_align  / n_steps,
            'uniformity': epoch_unif   / n_steps,
            'mutual_info_lb': epoch_mi / n_steps,
            'tau':        loss_fn.tau.item(),
        }
        history.append(epoch_metrics)
        print(f"Epoch {epoch} summary:", epoch_metrics)

    # ── Save full history ──────────────────────────────────────────────
    with open(out_dir / 'train_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\nDone. Checkpoints in {out_dir}/")
    # Return unwrapped model so callers don't need to handle DataParallel
    return (model.module if isinstance(model, nn.DataParallel) else model), split


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_dir',   default='data/')
    ap.add_argument('--out_dir',    default='checkpoints/')
    ap.add_argument('--epochs',     type=int,   default=5)
    ap.add_argument('--batch_size', type=int,   default=2048)
    ap.add_argument('--d_out',      type=int,   default=128)
    ap.add_argument('--lr',         type=float, default=3e-4)
    args = ap.parse_args()
    train(**vars(args))
