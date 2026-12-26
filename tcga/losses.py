"""Discrete-time survival binning and negative log-likelihood loss."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn


def fit_time_bins(
    times: np.ndarray,
    events: np.ndarray,
    n_bins: int = 4,
) -> np.ndarray:
    """Compute discrete survival interval cut-points strictly on uncensored training times.

    Returns an array of shape ``(n_bins + 1,)`` with ``-inf`` and ``+inf`` outer edges.
    """
    uncensored_times = np.asarray(times, dtype=np.float64)[np.asarray(events) == 1]
    if uncensored_times.size < n_bins:
        raise ValueError(
            f"Need at least {n_bins} uncensored training events to build {n_bins} bins, "
            f"got {uncensored_times.size}."
        )

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    inner_edges = np.quantile(uncensored_times, quantiles)

    # Guard against tied quantile edges on very small smoke-test subsets.
    if np.unique(inner_edges).size < inner_edges.size:
        lo, hi = float(np.min(uncensored_times)), float(np.max(uncensored_times))
        inner_edges = np.linspace(lo, hi, n_bins + 1)[1:-1]

    return np.concatenate(([-np.inf], inner_edges, [np.inf]))


def assign_time_bins(times: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """Map continuous survival times to discrete interval indices in ``[0, n_bins - 1]``."""
    inner_edges = bin_edges[1:-1]
    return np.digitize(np.asarray(times, dtype=np.float64), inner_edges, right=True).astype(
        np.int64
    )


def hazards_to_risk(logits: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert per-bin hazard logits ``(B, K)`` to scalar risk scores ``(B,)`` and survival curves."""
    hazards = torch.sigmoid(logits)
    survival = torch.cumprod(1.0 - hazards, dim=-1)
    # Higher risk score = lower cumulative survival probability = worse prognosis.
    risk = -torch.sum(survival, dim=-1)
    return risk, survival


class NLLSurvLoss(nn.Module):
    """Discrete-time Negative Log-Likelihood loss for right-censored survival data.

    Unbiased discrete-time likelihood (``alpha=0.0``) with optional upweighting of
    uncensored events (``alpha > 0``) to stabilize training under high censoring rates.

    Citations:
        - Gorgi Zadeh, S., & Schmid, M. (2021). Bias in cross-entropy-based training of
          deep survival networks. IEEE Transactions on Pattern Analysis and Machine
          Intelligence (TPAMI), 43(9), 3126-3137. DOI: 10.1109/TPAMI.2020.2979450
        - Chen, R. J., et al. (2021/2022). Multimodal Co-Attention Transformer /
          Pan-Cancer Integrative Histology-Genomic Analysis (PORPOISE). Cancer Cell,
          40(8), 865-878. DOI: 10.1016/j.ccell.2022.07.004
    """

    def __init__(self, alpha: float = 0.15, eps: float = 1e-7) -> None:
        super().__init__()
        if not 0.0 <= alpha < 1.0:
            raise ValueError(f"alpha must be in [0, 1), got {alpha}")
        self.alpha = alpha
        self.eps = eps

    def forward(
        self,
        logits: torch.Tensor,
        bin_labels: torch.Tensor,
        events: torch.Tensor,
    ) -> torch.Tensor:
        """Compute mean discrete-time survival NLL.

        Args:
            logits: Raw hazard logits of shape ``(B, n_bins)``.
            bin_labels: Integer time-interval indices in ``[0, n_bins - 1]`` of shape ``(B,)``.
            events: Binary event indicators (1 = event observed, 0 = right-censored) of shape ``(B,)``.
        """
        hazards = torch.sigmoid(logits)
        survival = torch.cumprod(1.0 - hazards, dim=1)
        ones = torch.ones((logits.size(0), 1), device=logits.device, dtype=logits.dtype)
        s_padded = torch.cat([ones, survival], dim=1)  # S_{-1} = 1, S_k = s_padded[:, k+1]

        idx = bin_labels.long().unsqueeze(1)
        s_prev = torch.gather(s_padded, dim=1, index=idx).squeeze(1)
        s_curr = torch.gather(s_padded, dim=1, index=idx + 1).squeeze(1)
        h_curr = torch.gather(hazards, dim=1, index=idx).squeeze(1)

        event_mask = events.to(dtype=logits.dtype)
        cens_mask = 1.0 - event_mask

        uncensored_loss = -event_mask * (
            torch.log(s_prev.clamp_min(self.eps)) + torch.log(h_curr.clamp_min(self.eps))
        )
        censored_loss = -cens_mask * torch.log(s_curr.clamp_min(self.eps))

        loss = (1.0 - self.alpha) * (uncensored_loss + censored_loss) + self.alpha * uncensored_loss
        return loss.mean()
