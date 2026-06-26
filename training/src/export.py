"""
training/src/export.py
───────────────────────
Export trained artifacts for in-browser serving.

Outputs (all go to out_dir/, which maps to app/public/ after copy):
  item_vectors.bin   — Int8 quantised item embeddings [N, d]
  catalog.json       — item metadata for the frontend
  umap_coords.json   — 2-D UMAP coordinates per item id
  user_tower.onnx    — user-tower MLP (simplified, pooled-history input)

Usage
─────
from src.export import export_all

export_all(
    model,
    split,
    out_dir='../app/public/',
    n_items=2000,       # curate top-n most-purchased items
    onnx_opset=17,
)
"""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def _quantize_to_int8(vecs: np.ndarray) -> np.ndarray:
    """Scale L2-normalised float32 vectors to int8 (max abs ≤ 1 → scale=127)."""
    scaled = np.clip(vecs * 127, -127, 127).astype(np.int8)
    return scaled


def export_item_vectors(
    model,
    split,
    device: str,
    out_dir: Path,
    n_items: int = 2000,
) -> tuple[np.ndarray, list]:
    """
    Compute item embeddings, curate top-n by purchase frequency,
    write item_vectors.bin (int8) and catalog.json.

    Returns (float32_vectors[N,d], catalog_list).
    """
    from .train import precompute_item_embed_table

    print(f"Computing item embeddings for {n_items} items…")
    item_table = precompute_item_embed_table(model, split, device)  # [N+1, d]

    # Rank by purchase frequency in training data
    counts = split.tx_train['article_idx'].value_counts()
    top_indices = [int(i) for i in counts.index[:n_items] if i <= len(split.article_encoder)]

    # Reverse-map: article_idx → original article_id
    inv_map = {v: k for k, v in split.article_encoder._map.items()}

    vecs = item_table[top_indices].cpu().numpy()  # [n_items, d]

    # Build catalog JSON
    arts = split.articles.copy()
    arts['article_idx'] = split.article_encoder.transform(arts['article_id'].values)
    arts = arts.set_index('article_idx')

    catalog = []
    for orig_idx, idx in enumerate(top_indices):
        art_id = inv_map.get(idx)
        row = arts.loc[idx] if idx in arts.index else None
        catalog.append({
            'id':       art_id or str(idx),
            'name':     str(row['prod_name']) if row is not None and 'prod_name' in row.index else f'Article {art_id}',
            'category': str(row['index_name']) if row is not None and 'index_name' in row.index else 'Unknown',
            'sub':      str(row['product_type_name']) if row is not None and 'product_type_name' in row.index else '',
            'color':    str(row['colour_group_name']) if row is not None and 'colour_group_name' in row.index else '',
            'price':    float(row['price']) * 100 if row is not None and 'price' in row.index else 0,
            'img':      f'thumbs/{art_id}.jpg',
        })

    # Write int8 binary
    int8_vecs = _quantize_to_int8(vecs)
    with open(out_dir / 'item_vectors.bin', 'wb') as f:
        f.write(int8_vecs.tobytes())
    print(f"  item_vectors.bin: {int8_vecs.nbytes / 1024:.1f} KB  shape={int8_vecs.shape}")

    with open(out_dir / 'catalog.json', 'w') as f:
        json.dump(catalog, f)
    print(f"  catalog.json: {len(catalog)} items")

    return vecs, catalog


def export_umap(vecs: np.ndarray, catalog: list, out_dir: Path):
    """Compute 2-D UMAP of item vectors and write umap_coords.json."""
    try:
        import umap
    except ImportError:
        print("  umap-learn not installed — skipping umap_coords.json")
        return

    print("Computing UMAP (this takes a few minutes)…")
    reducer = umap.UMAP(n_components=2, metric='cosine', n_neighbors=15, min_dist=0.1, random_state=42)
    coords_2d = reducer.fit_transform(vecs)

    # Normalise to [-0.6, 0.6]  (matches worldToCanvas in TasteMap.jsx)
    for dim_i in range(2):
        lo, hi = coords_2d[:, dim_i].min(), coords_2d[:, dim_i].max()
        coords_2d[:, dim_i] = (coords_2d[:, dim_i] - lo) / (hi - lo + 1e-9) * 1.2 - 0.6

    coords_dict = {item['id']: coords_2d[i].tolist() for i, item in enumerate(catalog)}
    with open(out_dir / 'umap_coords.json', 'w') as f:
        json.dump(coords_dict, f)
    print(f"  umap_coords.json: {len(coords_dict)} positions")


def export_onnx(model, d: int, out_dir: Path, opset: int = 17):
    """
    Export the user-tower MLP to ONNX.

    The exported graph accepts pre-pooled item embeddings [1, d] and
    outputs the user embedding [1, d].  This is the interface used by
    pooling.js in the browser.
    """
    import torch.onnx

    print("Exporting user_tower.onnx…")

    class UserTowerONNX(nn.Module):
        """Thin wrapper exposing only the simplified forward path."""
        def __init__(self, user_tower):
            super().__init__()
            self.user_tower = user_tower

        def forward(self, user_history: torch.Tensor) -> torch.Tensor:
            # user_history: [1, d]
            return self.user_tower.forward_from_pooled(user_history)

    wrapper = UserTowerONNX(model.user_tower).cpu().eval()
    dummy = torch.zeros(1, d, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy,),
        str(out_dir / 'user_tower.onnx'),
        input_names  = ['user_history'],
        output_names = ['user_embedding'],
        dynamic_axes = {'user_history': {0: 'batch'}, 'user_embedding': {0: 'batch'}},
        opset_version = opset,
    )
    size_kb = (out_dir / 'user_tower.onnx').stat().st_size / 1024
    print(f"  user_tower.onnx: {size_kb:.1f} KB")


def export_all(
    model,
    split,
    out_dir: str = '../app/public/',
    n_items: int = 2000,
    onnx_opset: int = 17,
    device: str = 'cpu',
):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model.eval()
    vecs, catalog = export_item_vectors(model, split, device, out, n_items)

    d = vecs.shape[1]
    export_umap(vecs, catalog, out)
    export_onnx(model, d, out, onnx_opset)

    print(f"\nAll artifacts written to {out}/")
    print("Next: copy product thumbnails to app/public/thumbs/<article_id>.jpg")
