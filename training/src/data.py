"""
training/src/data.py
────────────────────
H&M dataset loader with temporal train/val/test split.

The key constraint: NEVER use random splits — they leak future purchase
signals into the training set and silently inflate every metric.

Usage
-----
from src.data import HMDataset, TemporalSplit

split = TemporalSplit('data/')
train_pairs, val_pairs, test_pairs = split.get_pairs()
dataset = HMDataset(train_pairs, split.articles, split.customers, split.item_encoder)
"""

import os
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from torch.utils.data import Dataset
import torch


# ── Schema ────────────────────────────────────────────────────────────────────

@dataclass
class ArticleFeatures:
    """One-hot / embedding-ready article features."""
    article_id: int
    product_type_no: int
    colour_group_code: int
    department_no: int
    index_code: int    # A/B/C garment group
    section_no: int
    garment_group_no: int
    price_log: float
    description_tokens: Optional[List[int]] = field(default_factory=list)
    image_path: Optional[str] = None


@dataclass
class CustomerFeatures:
    """Maskable customer demographics + interaction history."""
    customer_idx: int
    age_band: int          # 0–9 buckets; -1 = unknown (masked)
    fashion_news_freq: int # 0=none, 1=reg, 2=monthly; -1=unknown
    active_flag: int       # 0/1/-1
    club_member: int       # 0/1/-1
    # History: list of article_idx for mean-pooling
    history_indices: List[int] = field(default_factory=list)


# ── Encoders ──────────────────────────────────────────────────────────────────

class LabelEncoder:
    """Fit-once integer encoder; reserves 0 for OOV/padding."""
    def __init__(self):
        self._map: Dict = {}
        self._next = 1

    def fit(self, values):
        for v in pd.unique(values):
            if v not in self._map:
                self._map[v] = self._next
                self._next += 1
        return self

    def transform(self, values):
        return np.array([self._map.get(v, 0) for v in values], dtype=np.int64)

    def __len__(self):
        return self._next  # vocab size including OOV slot

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump(self._map, f)

    @classmethod
    def load(cls, path: str) -> 'LabelEncoder':
        enc = cls()
        with open(path) as f:
            enc._map = json.load(f)
        enc._next = max(enc._map.values()) + 1 if enc._map else 1
        return enc


# ── Temporal split ────────────────────────────────────────────────────────────

class TemporalSplit:
    """
    Splits transactions_train.csv by purchase date.

    Strategy (recommended):
      - Test  : last 7 days of the dataset
      - Val   : 7 days before test
      - Train : everything earlier

    This mirrors the competition evaluation period.
    """

    def __init__(
        self,
        data_dir: str,
        test_days: int = 7,
        val_days: int = 7,
        history_window_days: int = 90,
        min_interactions: int = 5,
    ):
        self.data_dir = Path(data_dir)
        self.test_days = test_days
        self.val_days = val_days
        self.history_window_days = history_window_days
        self.min_interactions = min_interactions

        self._load()

    def _load(self):
        print("Loading transactions…")
        tx = pd.read_csv(self.data_dir / 'transactions_train.csv',
                         parse_dates=['t_dat'],
                         dtype={'customer_id': 'str', 'article_id': 'str'})
        tx = tx.sort_values('t_dat')

        # Encode customers and articles to integer indices
        self.customer_encoder = LabelEncoder().fit(tx['customer_id'].values)
        self.article_encoder  = LabelEncoder().fit(tx['article_id'].values)

        tx['customer_idx'] = self.customer_encoder.transform(tx['customer_id'].values)
        tx['article_idx']  = self.article_encoder.transform(tx['article_id'].values)

        # ── Temporal boundaries ───────────────────────────────────────────
        t_max  = tx['t_dat'].max()
        t_test = t_max - pd.Timedelta(days=self.test_days)
        t_val  = t_test - pd.Timedelta(days=self.val_days)

        self.tx_train = tx[tx['t_dat'] < t_val].copy()
        self.tx_val   = tx[(tx['t_dat'] >= t_val) & (tx['t_dat'] < t_test)].copy()
        self.tx_test  = tx[tx['t_dat'] >= t_test].copy()

        print(f"  Train: {len(self.tx_train):,} · Val: {len(self.tx_val):,} · Test: {len(self.tx_test):,}")
        print(f"  Cutoffs — val: {t_val.date()}  test: {t_test.date()}")

        # ── History: per-customer interaction list (training window only) ─
        hist_start = t_val - pd.Timedelta(days=self.history_window_days)
        hist_tx = tx[(tx['t_dat'] >= hist_start) & (tx['t_dat'] < t_val)]
        self._history = (
            hist_tx.groupby('customer_idx')['article_idx']
            .apply(list)
            .to_dict()
        )

        # ── Load metadata ─────────────────────────────────────────────────
        print("Loading articles & customers…")
        self.articles   = pd.read_csv(self.data_dir / 'articles.csv',
                                       dtype={'article_id': 'str'})
        self.customers  = pd.read_csv(self.data_dir / 'customers.csv',
                                       dtype={'customer_id': 'str'})

        # Factorise categorical article features to contiguous integer codes.
        # Some columns (e.g. index_code) are alphabetic ('A','B',...) and others
        # are sparse numeric codes; both must map to 0..K-1 so embedding tables
        # sized by cardinality are indexed safely. 0 is reserved for unknown/NaN.
        self._cat_maps = {}
        for col in ['product_type_no', 'colour_group_code', 'department_no',
                    'index_code', 'section_no', 'garment_group_no']:
            if col in self.articles.columns:
                codes, uniques = pd.factorize(self.articles[col], use_na_sentinel=True)
                # factorize gives -1 for NaN; shift so 0=unknown, 1..K=known
                self.articles[col] = codes + 1
                self._cat_maps[col] = {v: i + 1 for i, v in enumerate(uniques)}

    def get_pairs(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Return (train_pairs, val_pairs, test_pairs) DataFrames with
        columns [customer_idx, article_idx]."""

        def _filter(tx):
            # Keep only customers with >= min_interactions in training history
            active = set(
                k for k, v in self._history.items()
                if len(v) >= self.min_interactions
            )
            return tx[tx['customer_idx'].isin(active)][
                ['customer_idx', 'article_idx']
            ].drop_duplicates()

        return (
            _filter(self.tx_train),
            _filter(self.tx_val),
            _filter(self.tx_test),
        )

    def get_history(self, customer_idx: int, max_len: int = 50) -> List[int]:
        hist = self._history.get(customer_idx, [])
        return hist[-max_len:]   # most recent


# ── PyTorch Dataset ───────────────────────────────────────────────────────────

class HMDataset(Dataset):
    """
    Returns dicts suitable for the two-tower collate_fn.

    Each sample: positive (customer_idx, article_idx) pair.
    In-batch negatives are formed by the DataLoader collate / loss fn.
    """

    def __init__(
        self,
        pairs: pd.DataFrame,
        split: TemporalSplit,
        max_history: int = 50,
        mask_demo_prob: float = 0.2,  # randomly mask demographics for robustness
    ):
        self.pairs = pairs.values  # numpy for fast indexing
        self.split = split
        self.max_history = max_history
        self.mask_demo_prob = mask_demo_prob

        self._build_item_features()
        self._build_customer_features()

    def _build_item_features(self):
        """Pre-encode article features into fast numpy arrays indexed by article_idx."""
        arts = self.split.articles.copy()
        arts['article_idx'] = self.split.article_encoder.transform(
            arts['article_id'].values
        )

        for col in ['product_type_no', 'colour_group_code',
                    'department_no', 'index_code', 'section_no', 'garment_group_no']:
            if col not in arts.columns:
                arts[col] = 0
        if 'price' in arts.columns:
            arts['price_log'] = np.log1p(arts['price'].fillna(0))
        else:
            arts['price_log'] = 0.0

        N = len(self.split.article_encoder)
        # Pre-allocate arrays of size N+1 (index 0 = unknown/padding)
        self._item_pt    = np.zeros(N + 1, dtype=np.int32)
        self._item_col   = np.zeros(N + 1, dtype=np.int32)
        self._item_dep   = np.zeros(N + 1, dtype=np.int32)
        self._item_idx_c = np.zeros(N + 1, dtype=np.int32)
        self._item_sec   = np.zeros(N + 1, dtype=np.int32)
        self._item_gg    = np.zeros(N + 1, dtype=np.int32)
        self._item_price = np.zeros(N + 1, dtype=np.float32)

        idxs = arts['article_idx'].values.astype(int)
        self._item_pt[idxs]    = arts['product_type_no'].fillna(0).astype(int).values
        self._item_col[idxs]   = arts['colour_group_code'].fillna(0).astype(int).values
        self._item_dep[idxs]   = arts['department_no'].fillna(0).astype(int).values
        self._item_idx_c[idxs] = arts['index_code'].fillna(0).astype(int).values
        self._item_sec[idxs]   = arts['section_no'].fillna(0).astype(int).values
        self._item_gg[idxs]    = arts['garment_group_no'].fillna(0).astype(int).values
        self._item_price[idxs] = arts['price_log'].fillna(0).astype(float).values

    def _build_customer_features(self):
        """Pre-encode customer features into fast numpy arrays indexed by customer_idx."""
        custs = self.split.customers.copy()
        custs['customer_idx'] = self.split.customer_encoder.transform(
            custs['customer_id'].values
        )

        def _age_band(age):
            if pd.isna(age): return -1
            return min(int(age) // 10, 9)

        def _freq(f):
            if pd.isna(f): return -1
            return {'NONE': 0, 'Regularly': 1, 'Monthly': 2}.get(str(f), -1)

        def _club(c):
            if pd.isna(c): return -1
            return {'ACTIVE': 0, 'PRE-CREATE': 1, 'LEFT CLUB': 2}.get(str(c), -1)

        custs['age_band'] = custs.get('age', pd.Series(dtype=float)).apply(_age_band)

        if 'fashion_news_frequency' in custs.columns:
            custs['news_freq'] = custs['fashion_news_frequency'].apply(_freq)
        else:
            custs['news_freq'] = -1

        if 'Active' in custs.columns:
            custs['active_flag'] = custs['Active'].apply(
                lambda a: 1 if (not pd.isna(a) and int(a) == 1) else -1)
        else:
            custs['active_flag'] = -1

        if 'club_member_status' in custs.columns:
            custs['club_member_status'] = custs['club_member_status'].apply(_club)
        else:
            custs['club_member_status'] = -1

        M = len(self.split.customer_encoder)
        self._cust_age   = np.full(M + 1, -1, dtype=np.int8)
        self._cust_freq  = np.full(M + 1, -1, dtype=np.int8)
        self._cust_act   = np.full(M + 1, -1, dtype=np.int8)
        self._cust_club  = np.full(M + 1, -1, dtype=np.int8)

        cidxs = custs['customer_idx'].values.astype(int)
        self._cust_age[cidxs]  = custs['age_band'].values.astype(np.int8)
        self._cust_freq[cidxs] = custs['news_freq'].values.astype(np.int8)
        self._cust_act[cidxs]  = custs['active_flag'].values.astype(np.int8)
        self._cust_club[cidxs] = custs['club_member_status'].values.astype(np.int8)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        customer_idx, article_idx = int(self.pairs[idx, 0]), int(self.pairs[idx, 1])

        # ── User features (O(1) numpy array lookup) ────────────────────
        # Return plain Python scalars / numpy history here; all tensor
        # construction is done vectorized in collate_fn (≈14 allocs per
        # batch instead of ~20 per sample).
        history = self.split.get_history(customer_idx, self.max_history)

        mask_demo = np.random.random() < self.mask_demo_prob
        if mask_demo:
            age_band = news_freq = active = club = -1
        else:
            age_band = int(self._cust_age[customer_idx])
            news_freq = int(self._cust_freq[customer_idx])
            active    = int(self._cust_act[customer_idx])
            club      = int(self._cust_club[customer_idx])

        # ── Item features (O(1) numpy array lookup) ────────────────────
        return {
            # User side
            'customer_idx':  customer_idx,
            'history':       history,                  # python list of ints
            'age_band':      age_band + 1,             # +1 → 0=unknown
            'news_freq':     news_freq + 1,
            'active_flag':   active + 1,
            'club_member':   club + 1,
            # Item side
            'article_idx':   article_idx,
            'product_type':  int(self._item_pt[article_idx]),
            'colour_group':  int(self._item_col[article_idx]),
            'department':    int(self._item_dep[article_idx]),
            'index_code':    int(self._item_idx_c[article_idx]),
            'section_no':    int(self._item_sec[article_idx]),
            'garment_group': int(self._item_gg[article_idx]),
            'price_log':     float(self._item_price[article_idx]),
        }


_LONG_KEYS = (
    'customer_idx', 'age_band', 'news_freq', 'active_flag', 'club_member',
    'article_idx', 'product_type', 'colour_group', 'department',
    'index_code', 'section_no', 'garment_group',
)


def collate_fn(batch):
    """
    Build batched tensors in one shot from plain-scalar samples.
    History sequences are padded to the same length within each batch.
    """
    from torch.nn.utils.rnn import pad_sequence

    histories = [torch.as_tensor(b['history'], dtype=torch.long) for b in batch]
    hist_lens = torch.tensor([len(b['history']) for b in batch], dtype=torch.long)
    padded    = pad_sequence(histories, batch_first=True, padding_value=0)

    out = {
        k: torch.tensor([b[k] for b in batch], dtype=torch.long)
        for k in _LONG_KEYS
    }
    out['price_log']   = torch.tensor([b['price_log'] for b in batch],
                                      dtype=torch.float32)
    out['history']     = padded
    out['history_len'] = hist_lens
    return out
