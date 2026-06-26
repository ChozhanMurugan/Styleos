"""
training/src/losses.py
───────────────────────
InfoNCE / sampled-softmax loss with logQ debiasing.

Reference:
  Yi et al. (2019) — Sampling-Bias-Corrected Neural Modeling for
                     Large Corpus Item Recommendations (logQ correction)
  Oord et al. (2018) — Contrastive Predictive Coding (InfoNCE)
  Wang & Isola (2020) — Alignment and Uniformity on the Hypersphere

Mathematical guarantee
──────────────────────
With N positive pairs in a batch, the InfoNCE bound gives:

    I(user; item) ≥ log N − L_NCE

Training maximises a lower bound on mutual information between the
user embedding u and the item embedding v.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """
    Symmetric in-batch InfoNCE loss.

    Both user→item and item→user directions are summed and averaged,
    which stabilises training (Yi et al. §3).

    Args:
        tau:         temperature (learned if tau_learnable=True)
        tau_learnable: if True, τ is a nn.Parameter optimised by SGD
        reduction:   'mean' (default) or 'sum'
    """

    def __init__(self, tau: float = 0.07, tau_learnable: bool = False, reduction: str = 'mean'):
        super().__init__()
        self.reduction = reduction
        if tau_learnable:
            # Parameterise log τ for unconstrained optimisation; clamp to [0.005, 0.5]
            self.log_tau = nn.Parameter(torch.tensor(math.log(tau)))
        else:
            self.register_buffer('log_tau', torch.tensor(math.log(tau)))

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(0.005, 0.5)

    def forward(
        self,
        u: torch.Tensor,    # [B, d]  user embeddings  (L2-normalised)
        v: torch.Tensor,    # [B, d]  item embeddings  (L2-normalised)
        log_q: torch.Tensor | None = None,  # [B]  log Q(v_j) for logQ correction
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        u:     [B, d]  user embeddings
        v:     [B, d]  item embeddings
        log_q: [B]     optional log-sampling-probabilities for debiasing

        Returns
        -------
        Scalar loss.
        """
        B = u.size(0)
        tau = self.tau

        # S[i,j] = u_i · v_j / τ
        logits = (u @ v.T) / tau         # [B, B]

        # logQ correction: subtract log Q(v_j) from each logit column
        # This debiases in-batch negatives which oversample popular items
        if log_q is not None:
            logits = logits - log_q.unsqueeze(0)  # broadcast over users

        labels = torch.arange(B, device=u.device)

        loss_u = F.cross_entropy(logits,   labels, reduction=self.reduction)  # user→item
        loss_v = F.cross_entropy(logits.T, labels, reduction=self.reduction)  # item→user

        return (loss_u + loss_v) / 2


class AlignmentUniformityLoss(nn.Module):
    """
    Alignment + uniformity decomposition (Wang & Isola, 2020).

    Useful as diagnostic metrics; can also be added to the training objective
    to explicitly enforce geometry.

    alignment(u, v) = E[-2 * u · v]           (closer is better: more negative)
    uniformity(z)   = log E[exp(-2 ||z_i - z_j||²)]   (more negative = more spread)
    """

    @staticmethod
    def alignment(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Mean −2 · dot(u_i, v_i) over positive pairs."""
        return -2 * (u * v).sum(dim=1).mean()

    @staticmethod
    def uniformity(z: torch.Tensor) -> torch.Tensor:
        """Log Gaussian potential on the sphere."""
        sq_dists = torch.pdist(z, p=2).pow(2)
        return sq_dists.mul(-2).exp().mean().log()

    def forward(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
    ) -> dict:
        align = self.alignment(u, v)
        unif_u = self.uniformity(u)
        unif_v = self.uniformity(v)
        return {
            'alignment':  align,
            'uniformity': (unif_u + unif_v) / 2,
        }


def mutual_info_lower_bound(loss: torch.Tensor, batch_size: int) -> torch.Tensor:
    """
    Empirical lower bound on I(user; item):
        I ≥ log N − L_NCE
    where N = batch_size (the number of negatives sampled per positive).
    """
    return math.log(batch_size) - loss


def compute_log_q(article_indices: torch.Tensor, popularity: torch.Tensor) -> torch.Tensor:
    """
    Compute log Q(v_j) for the logQ correction.

    popularity[k] = P(article k is drawn as a negative sample)
    Typically proportional to purchase frequency, smoothed by some power α:
        P(k) ∝ count(k)^α   with α=0.75 (following word2vec convention)

    Parameters
    ----------
    article_indices : [B]  article indices in the batch
    popularity      : [N_articles]  per-article sampling probability (sums to ~1)

    Returns
    -------
    [B] log-probabilities
    """
    probs = popularity[article_indices].clamp(min=1e-9)
    return probs.log()
