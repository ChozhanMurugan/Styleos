"""
training/src/evaluate.py
─────────────────────────
Full-catalog evaluation: Recall@K, NDCG@K, MAP@K.

Key design choices
──────────────────
1. Full-catalog metrics (NOT sampled).
   Krichene & Rendle (2020) show sampled metrics systematically disagree
   with full-catalog metrics, especially at lower ranks.  Always report
   full-catalog numbers.

2. Temporal test set only.
   The test split contains user-item pairs from the final 7 days.
   Users seen in test but not in train are cold-start users; they are
   evaluated using session-style pooling (same code path as the browser).

3. Also reports: coverage, novelty, diversity — a recommender that only
   returns blockbusters has failed even if Recall@K looks fine.

Usage
─────
from src.evaluate import Evaluator

evaluator = Evaluator(item_vectors, catalog_df, article_encoder)
metrics = evaluator.run(model, test_pairs, k_values=[10, 20, 50])
"""

import math
from collections import defaultdict

import numpy as np
import torch
import pandas as pd
from tqdm.auto import tqdm


class Evaluator:
    def __init__(
        self,
        item_vectors: np.ndarray,   # [N, d]  L2-normalised float32
        article_encoder,            # LabelEncoder (article_id → idx)
        popularity: np.ndarray,     # [N]  purchase counts for novelty
    ):
        self.item_vectors    = item_vectors
        self.article_encoder = article_encoder
        self.popularity      = popularity
        self.N               = len(item_vectors)

    @torch.no_grad()
    def run(
        self,
        get_user_vector_fn,            # callable(customer_idx) → np.ndarray [d]
        test_pairs: pd.DataFrame,      # columns [customer_idx, article_idx]
        k_values: list = None,
    ) -> dict:
        if k_values is None:
            k_values = [10, 20, 50]

        results = defaultdict(list)
        retrieved_sets = []  # for coverage

        user_groups = test_pairs.groupby('customer_idx')['article_idx'].apply(list)

        for customer_idx, true_items in tqdm(user_groups.items(), desc='Evaluating'):
            u = get_user_vector_fn(customer_idx)  # [d]
            if u is None:
                continue

            # Brute-force cosine: scores [N]
            scores = self.item_vectors @ u         # [N]
            ranked = np.argsort(-scores)           # highest first

            for k in k_values:
                top_k = set(ranked[:k].tolist())
                hits  = len(set(true_items) & top_k)

                # Recall@K
                recall = hits / max(len(true_items), 1)
                results[f'Recall@{k}'].append(recall)

                # NDCG@K — DCG = Σ (2^rel - 1) / log2(i+2)
                dcg = 0.0
                for rank_pos, idx in enumerate(ranked[:k]):
                    if idx in set(true_items):
                        dcg += 1.0 / math.log2(rank_pos + 2)
                ideal_dcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(true_items), k)))
                ndcg = dcg / ideal_dcg if ideal_dcg > 0 else 0.0
                results[f'NDCG@{k}'].append(ndcg)

                # MAP@K — AP = Σ precision@i * rel_i / |relevant|
                ap = 0.0
                n_hit = 0
                for rank_pos, idx in enumerate(ranked[:k]):
                    if idx in set(true_items):
                        n_hit += 1
                        ap += n_hit / (rank_pos + 1)
                results[f'MAP@{k}'].append(ap / max(len(true_items), 1))

            retrieved_sets.append(set(ranked[:max(k_values)].tolist()))

        metrics = {k: float(np.mean(v)) for k, v in results.items()}

        # ── Catalogue-level metrics ───────────────────────────────────────
        max_k = max(k_values)
        metrics['coverage'] = len(set().union(*retrieved_sets)) / self.N

        # Novelty: mean log2(popularity) in top-K recommendations
        # Lower is more novel (less popular items surface)
        novelty_scores = []
        for s in retrieved_sets:
            for idx in s:
                pop = max(self.popularity[idx], 1)
                novelty_scores.append(-math.log2(pop))
        metrics['novelty'] = float(np.mean(novelty_scores)) if novelty_scores else 0.0

        # Intra-list diversity: mean pairwise l2 distance in top-K
        # Subsample for speed
        sample = retrieved_sets[:min(200, len(retrieved_sets))]
        div_scores = []
        for s in sample:
            idxs = list(s)[:10]
            if len(idxs) < 2: continue
            vecs = self.item_vectors[idxs]  # [≤10, d]
            dists = []
            for i in range(len(vecs)):
                for j in range(i+1, len(vecs)):
                    dists.append(float(np.linalg.norm(vecs[i] - vecs[j])))
            div_scores.append(np.mean(dists))
        metrics['diversity'] = float(np.mean(div_scores)) if div_scores else 0.0

        return metrics
