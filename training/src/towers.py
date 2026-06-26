"""
training/src/towers.py
───────────────────────
User tower and item tower architectures.

Design principles (from the build guide):
  - Both towers output L2-normalised d-dim vectors on the unit hypersphere Sᵈ⁻¹.
  - User tower: history-pooled item embeddings (primary) + maskable demographics.
  - Item tower: category features + price + text projection + image projection.
  - Temperature τ is in the loss, not here (so ONNX export is τ-free).
  - The user-tower forward() signature matches the ONNX export spec:
      input  user_history : float32[1, d]   (pre-pooled item embeddings)
      output user_embedding : float32[1, d]

References
----------
  Covington et al. (2016) — Deep Neural Networks for YouTube Recommendations
  Yi et al. (2019)        — Sampling-Bias-Corrected Two-Tower
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Shared building blocks ────────────────────────────────────────────────────

def mlp(in_dim: int, hidden_dims: list[int], out_dim: int, dropout: float = 0.1) -> nn.Sequential:
    layers = []
    dims = [in_dim, *hidden_dims]
    for i in range(len(dims) - 1):
        layers += [nn.Linear(dims[i], dims[i+1]), nn.LayerNorm(dims[i+1]), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


class L2Normalize(nn.Module):
    def forward(self, x):
        return F.normalize(x, p=2, dim=-1)


# ── Item Tower ────────────────────────────────────────────────────────────────

class ItemTower(nn.Module):
    """
    Multimodal item tower.

    Features
    --------
    article_id      : learned ID embedding (optional — zero out for cold-start)
    product_type    : category embedding
    colour_group    : colour embedding
    department      : department embedding
    index_code      : garment group embedding
    section_no      : section embedding
    garment_group   : garment group
    price_log       : scalar, normalised
    text_vec        : d_text-dim pre-encoded text (from sentence-transformers)
    image_vec       : d_img-dim pre-encoded image (from CLIP/ResNet)
    """

    def __init__(
        self,
        n_articles:   int,
        n_product_types: int,
        n_colours:    int,
        n_departments:int,
        n_index_codes:int,
        n_sections:   int,
        n_garment_groups: int,
        d_embed:      int = 32,       # categorical embedding dim
        d_text:       int = 384,      # sentence-transformer output dim
        d_image:      int = 512,      # image encoder output dim
        d_out:        int = 128,      # shared output dim
        hidden_dims:  list = None,
        use_id_embed: bool = True,
        use_text:     bool = True,
        use_image:    bool = False,
        dropout:      float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]

        self.use_id_embed = use_id_embed
        self.use_text     = use_text
        self.use_image    = use_image

        # Categorical embeddings
        self.id_embed  = nn.Embedding(n_articles + 1, d_embed, padding_idx=0) if use_id_embed else None
        self.pt_embed  = nn.Embedding(n_product_types + 1, d_embed, padding_idx=0)
        self.col_embed = nn.Embedding(n_colours + 1, d_embed, padding_idx=0)
        self.dep_embed = nn.Embedding(n_departments + 1, d_embed, padding_idx=0)
        self.idx_embed = nn.Embedding(n_index_codes + 1, d_embed, padding_idx=0)
        self.sec_embed = nn.Embedding(n_sections + 1, d_embed, padding_idx=0)
        self.gg_embed  = nn.Embedding(n_garment_groups + 1, d_embed, padding_idx=0)

        # Modality projections
        if use_text:
            self.text_proj = nn.Sequential(
                nn.Linear(d_text, d_embed * 2),
                nn.GELU(),
                nn.Linear(d_embed * 2, d_embed),
            )
        if use_image:
            self.image_proj = nn.Sequential(
                nn.Linear(d_image, d_embed * 2),
                nn.GELU(),
                nn.Linear(d_embed * 2, d_embed),
            )

        # Compute input dim
        n_cat = 6 + (1 if use_id_embed else 0)  # categorical slots
        n_mod = (1 if use_text else 0) + (1 if use_image else 0)
        in_dim = n_cat * d_embed + n_mod * d_embed + 1  # +1 for price_log

        self.net  = mlp(in_dim, hidden_dims, d_out, dropout)
        self.norm = L2Normalize()

    def forward(
        self,
        article_idx,
        product_type,
        colour_group,
        department,
        index_code,
        section_no,
        garment_group,
        price_log,
        text_vec=None,
        image_vec=None,
    ):
        parts = [
            self.pt_embed(product_type),
            self.col_embed(colour_group),
            self.dep_embed(department),
            self.idx_embed(index_code),
            self.sec_embed(section_no),
            self.gg_embed(garment_group),
        ]
        if self.use_id_embed and article_idx is not None:
            parts.insert(0, self.id_embed(article_idx))
        if self.use_text and text_vec is not None:
            parts.append(self.text_proj(text_vec))
        if self.use_image and image_vec is not None:
            parts.append(self.image_proj(image_vec))

        parts.append(price_log.unsqueeze(-1))  # scalar → [B, 1]

        x = torch.cat(parts, dim=-1)
        return self.norm(self.net(x))


# ── User Tower ────────────────────────────────────────────────────────────────

class HistoryPool(nn.Module):
    """
    Pool a variable-length sequence of item embeddings into one vector.

    mode='mean'      : mean of non-padding positions
    mode='attention' : learned attention weights (simple dot-product attention)
    """

    def __init__(self, d: int, mode: str = 'attention'):
        super().__init__()
        self.mode = mode
        if mode == 'attention':
            self.attn = nn.Linear(d, 1, bias=False)

    def forward(self, item_embeds: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        item_embeds : [B, T, d]   padded item embedding sequences
        lengths     : [B]         actual sequence lengths (0 → return zero vector)
        """
        B, T, d = item_embeds.shape
        # Mask: True at valid positions
        mask = torch.arange(T, device=lengths.device).unsqueeze(0) < lengths.unsqueeze(1)  # [B, T]
        mask_f = mask.float().unsqueeze(-1)  # [B, T, 1]

        if self.mode == 'mean':
            out = (item_embeds * mask_f).sum(1) / (lengths.float().unsqueeze(1).clamp(min=1))
        else:  # attention
            scores = self.attn(item_embeds).squeeze(-1)  # [B, T]
            scores = scores.masked_fill(~mask, float('-inf'))
            weights = torch.softmax(scores, dim=1).unsqueeze(-1)  # [B, T, 1]
            out = (item_embeds * weights).sum(1)

        # Zero out users with empty history
        empty = (lengths == 0).float().unsqueeze(1)
        return out * (1 - empty)


class UserTower(nn.Module):
    """
    User tower: history (primary) + maskable demographics.

    The ONNX export exposes a simplified interface:
        input : user_history  float32[1, d_out]  (pre-pooled item embeddings)
        output: user_embedding float32[1, d_out]

    During training the full forward() is used (history IDs + demographics).
    """

    def __init__(
        self,
        item_tower: ItemTower,     # shared item embedding table
        n_age_bands:   int = 11,   # 0=unknown + bands 1-10
        n_news_freqs:  int = 4,    # 0=unknown + 3 freqs
        n_active:      int = 3,    # 0=unknown + 0/1
        n_club:        int = 4,    # 0=unknown + ACTIVE/PRE-CREATE/LEFT CLUB
        d_demo:        int = 16,
        d_out:         int = 128,
        hidden_dims:   list = None,
        pool_mode:     str = 'attention',
        dropout:       float = 0.1,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 128]

        self.item_tower = item_tower
        d_item = d_out  # item tower output dim

        self.pool = HistoryPool(d_item, mode=pool_mode)

        # Demographic embeddings (all include an "unknown" slot at index 0)
        self.age_embed  = nn.Embedding(n_age_bands, d_demo)
        self.news_embed = nn.Embedding(n_news_freqs, d_demo)
        self.act_embed  = nn.Embedding(n_active, d_demo)
        self.club_embed = nn.Embedding(n_club, d_demo)

        in_dim = d_item + 4 * d_demo
        self.net  = mlp(in_dim, hidden_dims, d_out, dropout)
        self.norm = L2Normalize()

    def forward(
        self,
        history_item_embeds: torch.Tensor,  # [B, T, d_item]
        history_len: torch.Tensor,           # [B]
        age_band: torch.Tensor,              # [B]
        news_freq: torch.Tensor,             # [B]
        active_flag: torch.Tensor,           # [B]
        club_member: torch.Tensor,           # [B]
    ) -> torch.Tensor:
        pooled = self.pool(history_item_embeds, history_len)  # [B, d_item]

        demo = torch.cat([
            self.age_embed(age_band),
            self.news_embed(news_freq),
            self.act_embed(active_flag),
            self.club_embed(club_member),
        ], dim=-1)

        x = torch.cat([pooled, demo], dim=-1)
        return self.norm(self.net(x))

    def forward_from_pooled(self, pooled: torch.Tensor) -> torch.Tensor:
        """
        Simplified forward used for ONNX export / browser inference.
        Receives pre-pooled item embeddings; demographics are masked (all-unknown).

        Input  : [B, d_item]
        Output : [B, d_out]
        """
        B = pooled.size(0)
        device = pooled.device
        unk = torch.zeros(B, dtype=torch.long, device=device)

        demo = torch.cat([
            self.age_embed(unk),
            self.news_embed(unk),
            self.act_embed(unk),
            self.club_embed(unk),
        ], dim=-1)

        x = torch.cat([pooled, demo], dim=-1)
        return self.norm(self.net(x))


# ── Full two-tower model ──────────────────────────────────────────────────────

class TwoTowerModel(nn.Module):
    """
    Convenience wrapper that runs both towers and returns (u, v).
    """

    def __init__(self, user_tower: UserTower, item_tower: ItemTower):
        super().__init__()
        self.user_tower = user_tower
        self.item_tower = item_tower

    def embed_items(self, batch: dict) -> torch.Tensor:
        return self.item_tower(
            article_idx  = batch.get('article_idx'),
            product_type = batch['product_type'],
            colour_group = batch['colour_group'],
            department   = batch['department'],
            index_code   = batch['index_code'],
            section_no   = batch['section_no'],
            garment_group= batch['garment_group'],
            price_log    = batch['price_log'],
            text_vec     = batch.get('text_vec'),
            image_vec    = batch.get('image_vec'),
        )

    def embed_users(self, batch: dict, item_embed_table: torch.Tensor) -> torch.Tensor:
        hist   = batch['history']             # [B, T]   article indices
        h_len  = batch['history_len']         # [B]
        B, T   = hist.shape
        # Look up item embeddings for each history slot
        flat   = hist.view(-1)               # [B*T]
        embeds = item_embed_table[flat]       # [B*T, d]
        embeds = embeds.view(B, T, -1)        # [B, T, d]

        return self.user_tower(
            history_item_embeds = embeds,
            history_len         = h_len,
            age_band            = batch['age_band'],
            news_freq           = batch['news_freq'],
            active_flag         = batch['active_flag'],
            club_member         = batch['club_member'],
        )

    def forward(self, batch: dict, item_embed_table: torch.Tensor):
        v = self.embed_items(batch)
        u = self.embed_users(batch, item_embed_table)
        return u, v


# ── Matrix factorisation baseline ────────────────────────────────────────────

class MatrixFactorisation(nn.Module):
    """
    Linear ID-only two-tower = matrix factorisation.

    By Eckart–Young–Mirsky, the optimal rank-d factorisation is truncated SVD.
    Train this with InfoNCELoss to establish the MF baseline before showing
    the neural towers beat it.
    """

    def __init__(self, n_users: int, n_items: int, d: int = 128):
        super().__init__()
        self.user_embed = nn.Embedding(n_users + 1, d, padding_idx=0)
        self.item_embed = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.norm = L2Normalize()

        # Initialise with small variance (important for contrastive training)
        nn.init.normal_(self.user_embed.weight, std=1/math.sqrt(d))
        nn.init.normal_(self.item_embed.weight, std=1/math.sqrt(d))

    def forward(self, customer_idx: torch.Tensor, article_idx: torch.Tensor):
        u = self.norm(self.user_embed(customer_idx))
        v = self.norm(self.item_embed(article_idx))
        return u, v
