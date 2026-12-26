"""Survival models: Model 0 (Mean-Cox), 1 (ABMIL), 2B (TransMIL), 3A (SRAL), 3B (PointMLP-2D), 3C (LitePT-2D)."""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.spatial import cKDTree


# ---------------------------------------------------------------------------
# Shared Reusable Building Blocks & OS-Invariant 2D Spatial Utilities
# ---------------------------------------------------------------------------
class GatedAttentionPool(nn.Module):
    """Permutation-invariant gated attention pooling layer shared across MIL models.

    Citation:
        Ilse, M., Tomczak, J. M., & Welling, M. (2018). Attention-based Deep Multiple
        Instance Learning. ICML 2018 (PMLR 80, 2127-2136).
        DOI: 10.48550/arXiv.1802.04712
    """

    def __init__(self, hidden_dim: int, attn_dim: int = 128) -> None:
        super().__init__()
        self.attn_v = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Tanh())
        self.attn_u = nn.Sequential(nn.Linear(hidden_dim, attn_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(attn_dim, 1)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool patch representations ``(N, D)`` into ``(1, D)`` and weights ``(N,)``."""
        scores = self.attn_w(self.attn_v(h) * self.attn_u(h))  # (N, 1)
        weights = torch.softmax(scores, dim=0)
        bag_repr = torch.sum(weights * h, dim=0, keepdim=True)  # (1, D)
        return bag_repr, weights.squeeze(1)


def spatial_knn_indices(
    coords: Optional[torch.Tensor],
    n_nodes: int,
    k: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Compute exact 2D spatial k-NN indices and distances using SciPy cKDTree.

    OS-invariant (pure C/SciPy on CPU, returned on ``device``). Gracefully handles
    tiny slides (``n_nodes < k``) and missing/degenerate coordinates.

    Returns:
        knn_idx: LongTensor of shape ``(n_nodes, k)``.
        knn_dist: FloatTensor of shape ``(n_nodes, k)``.
        median_step: Estimated adjacent-patch physical spacing in coordinate units.
    """
    if coords is None or coords.numel() == 0 or n_nodes <= 1:
        idx = torch.zeros((n_nodes, k), device=device, dtype=torch.long)
        dist = torch.zeros((n_nodes, k), device=device, dtype=torch.float32)
        return idx, dist, 1.0

    pts = coords.detach().cpu().numpy().astype(np.float64)
    k_eff = min(k, n_nodes)
    tree = cKDTree(pts)
    dists, indices = tree.query(pts, k=k_eff)

    if k_eff == 1:
        dists = dists[:, None]
        indices = indices[:, None]

    if k_eff < k:
        pad = k - k_eff
        indices = np.concatenate([indices, np.repeat(indices[:, -1:], pad, axis=1)], axis=1)
        dists = np.concatenate([dists, np.repeat(dists[:, -1:], pad, axis=1)], axis=1)

    # Estimate tile grid pitch from the nearest non-self neighbor distance.
    nn1 = dists[:, 1] if k > 1 else dists[:, 0]
    pos_nn1 = nn1[nn1 > 0.0]
    median_step = float(np.median(pos_nn1)) if pos_nn1.size > 0 else 1.0

    return (
        torch.from_numpy(indices.astype(np.int64)).to(device),
        torch.from_numpy(dists.astype(np.float32)).to(device),
        median_step,
    )


def morton_order_2d(coords: torch.Tensor, transpose: bool = False) -> torch.Tensor:
    """Serialize 2D patch coordinates along a Z-order (Morton) space-filling curve.

    Citation:
        Wu, X., Jiang, L., Wang, P.-S., et al. (2024). Point Transformer V3: Simpler,
        Faster, Stronger. CVPR 2024, 4840-4851. DOI: 10.1109/CVPR52733.2024.00463
    """
    pts = coords.detach().cpu().numpy().astype(np.float64)
    n = pts.shape[0]
    if n <= 1:
        return torch.arange(n, device=coords.device, dtype=torch.long)

    mins = pts.min(axis=0)
    spans = np.maximum(pts.max(axis=0) - mins, 1e-6)
    q = np.clip(np.round(((pts - mins) / spans) * 65535.0), 0, 65535).astype(np.uint32)
    x, y = (q[:, 1], q[:, 0]) if transpose else (q[:, 0], q[:, 1])

    def _spread_bits_16(v: np.ndarray) -> np.ndarray:
        v = (v | (v << np.uint32(8))) & np.uint32(0x00FF00FF)
        v = (v | (v << np.uint32(4))) & np.uint32(0x0F0F0F0F)
        v = (v | (v << np.uint32(2))) & np.uint32(0x33333333)
        v = (v | (v << np.uint32(1))) & np.uint32(0x55555555)
        return v

    codes = _spread_bits_16(x) | (_spread_bits_16(y) << np.uint32(1))
    order = np.argsort(codes, kind="mergesort")
    return torch.from_numpy(order.astype(np.int64)).to(coords.device)


def count_parameters(model: nn.Module) -> int:
    """Count trainable scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Model 0: Mean-Pooled Embeddings + L2-Penalized Cox Proportional Hazards
# ---------------------------------------------------------------------------
class MeanPoolRidgeCox:
    """L2-regularized Cox Proportional Hazards model on mean-pooled slide embeddings.

    Citation:
        Cox, D. R. (1972). Regression Models and Life-Tables. Journal of the Royal
        Statistical Society: Series B (Methodological), 34(2), 187-202.
        DOI: 10.1111/j.2517-6161.1972.tb00899.x
    """

    def __init__(self, l2_penalty: float = 1.0, max_iter: int = 500) -> None:
        self.l2_penalty = float(l2_penalty)
        self.max_iter = int(max_iter)
        self.coef_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "MeanPoolRidgeCox":
        X = np.asarray(X, dtype=np.float64)
        times = np.asarray(times, dtype=np.float64)
        events = np.asarray(events, dtype=np.float64)

        n_events = float(np.sum(events))
        if n_events <= 0.0:
            raise ValueError("Cannot fit Cox model with zero observed events.")

        order = np.argsort(-times, kind="mergesort")
        X_s, t_s, e_s = X[order], times[order], events[order]
        n = t_s.shape[0]

        change = np.empty(n, dtype=bool)
        change[0] = True
        change[1:] = t_s[1:] != t_s[:-1]
        group_starts = np.flatnonzero(change)
        group_ends = np.append(group_starts[1:] - 1, n - 1)
        group_ids = np.cumsum(change) - 1
        left_start = group_starts[group_ids]
        right_end = group_ends[group_ids]

        def loss_and_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
            eta = X_s @ beta
            eta_shift = eta - np.max(eta)
            exp_eta = np.exp(eta_shift)
            risk_set_sum = np.cumsum(exp_eta)[right_end]

            nll = -np.sum(e_s * (eta_shift - np.log(risk_set_sum))) / n_events
            loss = float(nll + 0.5 * self.l2_penalty * np.dot(beta, beta))

            w = e_s / risk_set_sum
            rev_cum_w = np.cumsum(w[::-1])[::-1]
            d_eta = (-e_s + exp_eta * rev_cum_w[left_start]) / n_events
            grad = X_s.T @ d_eta + self.l2_penalty * beta
            return loss, grad

        res = minimize(
            loss_and_grad,
            np.zeros(X.shape[1], dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": self.max_iter},
        )
        self.coef_ = res.x
        return self

    def predict_risk(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model must be fitted before calling predict_risk.")
        return np.asarray(X, dtype=np.float64) @ self.coef_


# ---------------------------------------------------------------------------
# Model 1: Gated Attention-Based Deep Multiple Instance Learning (ABMIL)
# ---------------------------------------------------------------------------
class GatedABMIL(nn.Module):
    """Gated Attention-based Deep Multiple Instance Learning for survival prediction.

    Citation:
        Ilse, M., Tomczak, J. M., & Welling, M. (2018). Attention-based Deep Multiple
        Instance Learning. ICML 2018 (PMLR 80, 2127-2136).
        DOI: 10.48550/arXiv.1802.04712
    """

    def __init__(
        self,
        in_dim: int,
        n_bins: int = 4,
        hidden_dim: int = 256,
        attn_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.pool = GatedAttentionPool(hidden_dim=hidden_dim, attn_dim=attn_dim)
        self.classifier = nn.Linear(hidden_dim, n_bins)

    def forward(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        del coords  # Unordered bag model
        if features.ndim == 3:
            features = features.squeeze(0)
        h = self.encoder(features)
        bag_repr, weights = self.pool(h)
        return self.classifier(bag_repr), weights


# ---------------------------------------------------------------------------
# Model 2B: TransMIL (Nyström Self-Attention + PPEG)
# ---------------------------------------------------------------------------
def _iterative_moore_penrose_pinv(mat: torch.Tensor, n_iter: int = 6) -> torch.Tensor:
    """Iterative Moore-Penrose pseudoinverse via 4th-order Newton-Schulz iteration.

    Citation:
        Xiong, Y., et al. (2021). Nyströmformer: A Nyström-Based Algorithm for
        Approximating Self-Attention. AAAI 2021. DOI: 10.48550/arXiv.2102.03902
    """
    m = mat.size(-1)
    eye = torch.eye(m, device=mat.device, dtype=mat.dtype)
    norm_1 = mat.abs().sum(dim=-2).amax(dim=-1, keepdim=True).unsqueeze(-1)
    norm_inf = mat.abs().sum(dim=-1).amax(dim=-1, keepdim=True).unsqueeze(-1)
    z = mat.transpose(-1, -2) / (norm_1 * norm_inf).clamp_min(1e-6)

    for _ in range(n_iter):
        kz = torch.matmul(mat, z)
        z = 0.25 * torch.matmul(
            z,
            13.0 * eye - torch.matmul(kz, 15.0 * eye - torch.matmul(kz, 7.0 * eye - kz)),
        )
    return z


class NystromAttention(nn.Module):
    """Linear-time Nyström-approximated multi-head self-attention in pure PyTorch.

    Citation:
        Xiong, Y., et al. (2021). Nyströmformer. AAAI 2021.
        DOI: 10.48550/arXiv.2102.03902
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        num_landmarks: int = 64,
        pinv_iterations: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.num_landmarks = num_landmarks
        self.pinv_iterations = pinv_iterations

        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.res_conv = nn.Conv2d(
            num_heads, num_heads, kernel_size=(3, 1), padding=(1, 0), groups=num_heads, bias=False
        )
        self.to_out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.to_qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)

        if seq_len <= self.num_landmarks:
            out = F.scaled_dot_product_attention(q, k, v)
        else:
            m = self.num_landmarks
            pad = (m - (seq_len % m)) % m
            q_p = F.pad(q, (0, 0, 0, pad)) if pad > 0 else q
            k_p = F.pad(k, (0, 0, 0, pad)) if pad > 0 else k
            v_p = F.pad(v, (0, 0, 0, pad)) if pad > 0 else v

            seg_len = q_p.size(2) // m
            q_land = q_p.reshape(bsz, self.num_heads, m, seg_len, self.head_dim).mean(dim=3)
            k_land = k_p.reshape(bsz, self.num_heads, m, seg_len, self.head_dim).mean(dim=3)

            k1 = torch.softmax(torch.matmul(q_p, k_land.transpose(-1, -2)) * self.scale, dim=-1)
            k2 = torch.softmax(torch.matmul(q_land, k_land.transpose(-1, -2)) * self.scale, dim=-1)
            k3 = torch.softmax(torch.matmul(q_land, k_p.transpose(-1, -2)) * self.scale, dim=-1)

            k2_pinv = _iterative_moore_penrose_pinv(k2, n_iter=self.pinv_iterations)
            out = torch.matmul(torch.matmul(k1, k2_pinv), torch.matmul(k3, v_p))[:, :, :seq_len, :]

        out = out + self.res_conv(v)
        return self.to_out(out.transpose(1, 2).reshape(bsz, seq_len, dim))


class PPEG(nn.Module):
    """Pyramid Position Encoding Generator (multi-scale depthwise 2D convolutions).

    Citation:
        Shao, Z., et al. (2021). TransMIL. NeurIPS 2021. DOI: 10.48550/arXiv.2106.00908
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj7 = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.proj5 = nn.Conv2d(dim, dim, kernel_size=5, padding=2, groups=dim)
        self.proj3 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)

    def forward(self, x: torch.Tensor, h_grid: int, w_grid: int) -> torch.Tensor:
        bsz, _, dim = x.shape
        cls_token, feat_tokens = x[:, :1, :], x[:, 1:, :]
        grid = feat_tokens.transpose(1, 2).reshape(bsz, dim, h_grid, w_grid)
        grid = grid + self.proj7(grid) + self.proj5(grid) + self.proj3(grid)
        return torch.cat([cls_token, grid.flatten(2).transpose(1, 2)], dim=1)


class TransLayer(nn.Module):
    """Pre-norm Nyström Transformer layer used inside TransMIL."""

    def __init__(self, dim: int, num_heads: int = 8, num_landmarks: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(dim=dim, num_heads=num_heads, num_landmarks=num_landmarks, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.attn(self.norm(x))


class TransMIL(nn.Module):
    """Transformer-based Correlated Multiple Instance Learning (TransMIL) for survival.

    Citations:
        - Shao, Z., Bian, H., Chen, Y., Wang, Y., Zhang, J., Ji, X., & Zhang, Y. (2021).
          TransMIL: Transformer based Correlated Multiple Instance Learning for Whole
          Slide Image Classification. NeurIPS 2021. DOI: 10.48550/arXiv.2106.00908
        - Xiong, Y., et al. (2021). Nyströmformer. AAAI 2021.
          DOI: 10.48550/arXiv.2102.03902
    """

    def __init__(
        self,
        in_dim: int,
        n_bins: int = 4,
        hidden_dim: int = 256,
        num_heads: int = 8,
        num_landmarks: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.fc_in = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.02)
        self.layer1 = TransLayer(hidden_dim, num_heads=num_heads, num_landmarks=num_landmarks, dropout=dropout)
        self.ppeg = PPEG(hidden_dim)
        self.layer2 = TransLayer(hidden_dim, num_heads=num_heads, num_landmarks=num_landmarks, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_bins)

    def forward(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        del coords  # TransMIL approximates layout via square-grid PPEG
        if features.ndim == 2:
            features = features.unsqueeze(0)
        h = self.fc_in(features)

        n_tokens = h.size(1)
        side = math.ceil(math.sqrt(n_tokens))
        pad_len = side * side - n_tokens
        if pad_len > 0:
            h = torch.cat([h, h[:, :pad_len, :]], dim=1)

        cls = self.cls_token.expand(h.size(0), -1, -1)
        h = torch.cat([cls, h], dim=1)
        h = self.layer1(h)
        h = self.ppeg(h, side, side)
        h = self.layer2(h)
        return self.classifier(self.norm(h)[:, 0]), None


# ---------------------------------------------------------------------------
# Model 3A: SRAL (2-Sliced-Wasserstein Set Feature Encoder + Adversarial Perturbation)
# ---------------------------------------------------------------------------
class SlicedWassersteinSFE(nn.Module):
    """2-Sliced-Wasserstein Set Feature Encoder (SFE) via 1D quantile-matched Monge maps.

    Treats a slide bag as an empirical distribution, projects both the bag and a
    learnable reference distribution onto R unit-norm slices on S^{d-1}, and encodes
    the signed 1D optimal-transport quantile displacements in O(R * N log N).

    Citations:
        - Chen, Y., Zhang, X., Zou, H. P., He, B., Li, Y., Yu, P. S., King, I., & Liu, X.
          (2026). Adversarial Encoding Perturbation and Synthesis for Set Representation
          Auxiliary Learning (SRAL). ICLR 2026.
          URL: https://proceedings.iclr.cc/paper_files/paper/2026/file/1f75afddff190aab5d3633d0c78db98c-Paper-Conference.pdf
        - Kolouri, S., Naderializadeh, N., Rohde, G. K., & Hoffmann, H. (2021).
          Wasserstein Embedding for Graph Learning. ICLR 2021.
          DOI: 10.48550/arXiv.2006.09430
    """

    def __init__(self, embed_dim: int, num_slices: int = 32, num_ref_points: int = 32) -> None:
        super().__init__()
        self.num_slices = num_slices
        self.num_ref_points = num_ref_points
        self.out_dim = num_slices * num_ref_points

        # Learnable reference distribution V_O and slice directions Theta.
        self.ref_points = nn.Parameter(torch.randn(num_ref_points, embed_dim) * 0.1)
        init_slices = F.normalize(torch.randn(num_slices, embed_dim), dim=-1)
        self.slice_dirs = nn.Parameter(init_slices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode variable-size set ``(N, embed_dim)`` into fixed vector ``(1, R * H_ref)``."""
        n_pts = x.size(0)
        w = F.normalize(self.slice_dirs, dim=-1)  # (R, D)

        # 1D push-forward projections onto R slices.
        x_proj = torch.matmul(x, w.transpose(0, 1))              # (N, R)
        ref_proj = torch.matmul(self.ref_points, w.transpose(0, 1))  # (H_ref, R)

        x_sorted, _ = torch.sort(x_proj, dim=0)
        ref_sorted, _ = torch.sort(ref_proj, dim=0)

        # Exact linear interpolation of the empirical quantile function at H_ref ranks.
        if n_pts == 1:
            x_quantiles = x_sorted.expand(self.num_ref_points, -1)
        else:
            pos = torch.linspace(0.0, float(n_pts - 1), self.num_ref_points, device=x.device, dtype=x.dtype)
            lo = torch.floor(pos).long()
            hi = torch.ceil(pos).long()
            frac = (pos - lo.to(x.dtype)).unsqueeze(1)  # (H_ref, 1)
            x_quantiles = (1.0 - frac) * x_sorted[lo] + frac * x_sorted[hi]

        # Signed 2-Sliced-Wasserstein Monge displacement normalized by sqrt(R * H_ref).
        displacement = (x_quantiles - ref_sorted) / math.sqrt(float(self.out_dim))
        return displacement.reshape(1, self.out_dim)


class SRALSurvival(nn.Module):
    """SRAL: 2-Sliced-Wasserstein Set Encoder with Adversarial Encoding Perturbation.

    Exposes ``compute_aux_loss(features)`` implementing the 1-step gradient-ascent
    min-max adversarial perturbation consistency objective backed by a FIFO negative
    embedding queue (enabling exact SRAL auxiliary training at ``batch_size=1``).

    Citation:
        Chen, Y., Zhang, X., Zou, H. P., He, B., Li, Y., Yu, P. S., King, I., & Liu, X.
        (2026). Adversarial Encoding Perturbation and Synthesis for Set Representation
        Auxiliary Learning (SRAL). ICLR 2026.
        URL: https://proceedings.iclr.cc/paper_files/paper/2026/file/1f75afddff190aab5d3633d0c78db98c-Paper-Conference.pdf
    """

    def __init__(
        self,
        in_dim: int,
        n_bins: int = 4,
        hidden_dim: int = 256,
        num_slices: int = 32,
        num_ref_points: int = 32,
        dropout: float = 0.25,
        perturb_radius: float = 0.1,
        adv_step_size: float = 0.5,
        temperature: float = 0.2,
        queue_size: int = 32,
    ) -> None:
        super().__init__()
        self.perturb_radius = perturb_radius
        self.adv_step_size = adv_step_size
        self.temperature = temperature
        self._neg_queue: Deque[torch.Tensor] = deque(maxlen=queue_size)

        self.patch_encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.sfe = SlicedWassersteinSFE(
            embed_dim=hidden_dim, num_slices=num_slices, num_ref_points=num_ref_points
        )
        self.head = nn.Sequential(
            nn.LayerNorm(self.sfe.out_dim),
            nn.Linear(self.sfe.out_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_bins),
        )

    @staticmethod
    def _project_l2(tensor: torch.Tensor, radius: float) -> torch.Tensor:
        """Project each row vector onto the L2 ball of radius ``radius``."""
        norms = tensor.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-8)
        scale = torch.clamp(radius / norms, max=1.0)
        return tensor * scale

    def _sample_l2_noise(self, ref: torch.Tensor) -> torch.Tensor:
        raw = torch.randn_like(ref)
        unit = F.normalize(raw, dim=-1)
        mag = torch.rand((ref.size(0), 1), device=ref.device, dtype=ref.dtype) * self.perturb_radius
        return unit * mag

    def _contrastive_loss(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Euclidean-distance InfoNCE over two perturbed views plus FIFO negatives."""
        pos_dist_sq = torch.sum((z1 - z2) ** 2, dim=-1)  # (1,)
        if len(self._neg_queue) == 0:
            return pos_dist_sq.mean()

        negatives = torch.cat(list(self._neg_queue), dim=0).to(z1.device, dtype=z1.dtype)  # (Q, D)
        neg_dist_sq = torch.sum((z1 - negatives) ** 2, dim=-1)  # (Q,)
        logits = torch.cat([-pos_dist_sq, -neg_dist_sq], dim=0) / self.temperature
        target = torch.zeros(1, device=z1.device, dtype=torch.long)
        return F.cross_entropy(logits.unsqueeze(0), target)

    def compute_aux_loss(self, features: torch.Tensor) -> torch.Tensor:
        """Compute SRAL's 1-step adversarial encoding perturbation auxiliary loss."""
        if features.ndim == 3:
            features = features.squeeze(0)

        h = self.patch_encoder(features)
        h_det = h.detach()
        noise1 = self._sample_l2_noise(h_det)
        noise2 = self._sample_l2_noise(h_det)

        # Inner step: 1-step gradient ascent to find worst-case shared perturbation sigma.
        eps = torch.zeros_like(h_det, requires_grad=True)
        z1_in = F.normalize(self.sfe(h_det + noise1 + eps), dim=-1)
        z2_in = F.normalize(self.sfe(h_det + noise2 + eps), dim=-1)
        inner_loss = self._contrastive_loss(z1_in, z2_in)
        grad_eps = torch.autograd.grad(inner_loss, eps, only_inputs=True)[0]
        sigma = self._project_l2(self.adv_step_size * grad_eps, self.perturb_radius).detach()

        # Outer step: train patch_encoder + SFE to stay consistent under worst-case sigma.
        z1_adv = F.normalize(self.sfe(h + noise1 + sigma), dim=-1)
        z2_adv = F.normalize(self.sfe(h + noise2 + sigma), dim=-1)
        aux_loss = self._contrastive_loss(z1_adv, z2_adv)

        # Update detached FIFO queue after computing loss (safe against in-place autograd).
        with torch.no_grad():
            self._neg_queue.append(F.normalize(self.sfe(h_det), dim=-1).detach().cpu())

        return aux_loss

    def forward(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        del coords
        if features.ndim == 3:
            features = features.squeeze(0)
        h = self.patch_encoder(features)
        set_emb = self.sfe(h)
        return self.head(set_emb), None


# ---------------------------------------------------------------------------
# Model 3B: PointMLP-2D (Geometric Affine Module + Residual MLPs over 2D k-NN)
# ---------------------------------------------------------------------------
class PointMLPBlock2D(nn.Module):
    """Single PointMLP stage adapted to 2D whole-slide patch coordinates.

    Applies the Geometric Affine Module to normalize neighbor-center differences
    (stripping global slide/stain offsets in favor of local morphological contrast),
    followed by pre-aggregation and post-aggregation residual MLPs. Uses LayerNorm
    instead of BatchNorm for batch_size=1 variable-length WSI bags.

    Citation:
        Ma, X., Qin, C., You, H., Ran, H., & Fu, Y. (2022). Rethinking Network Design
        and Local Geometry in Point Cloud: A Simple Residual MLP Framework (PointMLP).
        ICLR 2022. DOI: 10.48550/arXiv.2202.07123
    """

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        # Learnable per-channel geometric affine parameters (Eq. 3, Ma et al., 2022).
        self.alpha = nn.Parameter(torch.ones(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

        self.pre_proj = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        self.pre_res = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.pos_res = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, h: torch.Tensor, knn_idx: torch.Tensor) -> torch.Tensor:
        """Update patch embeddings ``(N, D)`` using precomputed 2D ``knn_idx`` ``(N, k)``."""
        f_nbr = h[knn_idx]                 # (N, k, D)
        f_ctr = h.unsqueeze(1)             # (N, 1, D)
        diff = f_nbr - f_ctr
        sigma = torch.sqrt(torch.mean(diff * diff) + 1e-5)
        f_affine = self.alpha * (diff / sigma) + self.beta

        grouped = torch.cat([f_ctr.expand_as(f_affine), f_affine], dim=-1)  # (N, k, 2D)
        g = self.pre_proj(grouped)
        g = F.gelu(g + self.pre_res(g))
        agg = torch.max(g, dim=1).values   # (N, D)
        out = F.gelu(agg + self.pos_res(agg))
        return h + out


class PointMLP2D(nn.Module):
    """2D PointMLP survival aggregator over WSI patch embeddings and level-0 coordinates.

    Citation:
        Ma, X., Qin, C., You, H., Ran, H., & Fu, Y. (2022). Rethinking Network Design
        and Local Geometry in Point Cloud: A Simple Residual MLP Framework (PointMLP).
        ICLR 2022. DOI: 10.48550/arXiv.2202.07123
    """

    def __init__(
        self,
        in_dim: int,
        n_bins: int = 4,
        hidden_dim: int = 256,
        k_neighbors: int = 8,
        num_stages: int = 2,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.k_neighbors = k_neighbors
        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.stages = nn.ModuleList([PointMLPBlock2D(hidden_dim, dropout=dropout) for _ in range(num_stages)])
        self.pool = GatedAttentionPool(hidden_dim=hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_bins)

    def forward(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if features.ndim == 3:
            features = features.squeeze(0)
        h = self.stem(features)
        knn_idx, _, _ = spatial_knn_indices(coords, h.size(0), self.k_neighbors, h.device)
        for stage in self.stages:
            h = stage(h, knn_idx)
        bag_repr, weights = self.pool(h)
        return self.classifier(bag_repr), weights


# ---------------------------------------------------------------------------
# Model 3C: LitePT-2D (Early Local Spatial Conv + Adaptive Grid Pool + Deep PointROPE Attn)
# ---------------------------------------------------------------------------
class PointROPE2D(nn.Module):
    """Parameter-free 2D Point Rotary Positional Embedding (PointROPE).

    Splits each attention head into two equal subspaces corresponding to the x and y
    spatial axes and rotates query/key pairs using normalized 2D coordinates.

    Citations:
        - Yue, Y., Robert, D., Wang, J., Hong, S., Wegner, J. D., Rupprecht, C., &
          Schindler, K. (2026). LitePT: Lighter Yet Stronger Point Transformer.
          CVPR 2026. DOI: 10.48550/arXiv.2512.13689
        - Su, J., et al. (2024). RoFormer: Enhanced Transformer with Rotary Position
          Embedding. Neurocomputing, 568, 127063. DOI: 10.1016/j.neucom.2023.127063
    """

    def __init__(self, head_dim: int, base: float = 100.0) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError(f"PointROPE2D requires head_dim divisible by 4, got {head_dim}.")
        axis_dim = head_dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, axis_dim, 2, dtype=torch.float32) / axis_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rotate_axis(self, t: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        angles = pos.unsqueeze(-1) * self.inv_freq  # (..., axis_dim // 2)
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        t_even = t[..., 0::2]
        t_odd = t[..., 1::2]
        out_even = t_even * cos - t_odd * sin
        out_odd = t_even * sin + t_odd * cos
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        coords_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply 2D PointROPE to ``q, k`` of shape ``(B, H, L, D_h)`` using ``coords_norm (B, L, 2)``."""
        pos_x = coords_norm[..., 0].unsqueeze(1)  # (B, 1, L)
        pos_y = coords_norm[..., 1].unsqueeze(1)
        qx, qy = q.chunk(2, dim=-1)
        kx, ky = k.chunk(2, dim=-1)
        q_rot = torch.cat([self._rotate_axis(qx, pos_x), self._rotate_axis(qy, pos_y)], dim=-1)
        k_rot = torch.cat([self._rotate_axis(kx, pos_x), self._rotate_axis(ky, pos_y)], dim=-1)
        return q_rot, k_rot


class LocalSpatialConv2D(nn.Module):
    """Lightweight early-stage continuous 2D spatial convolution over k-NN patches.

    Pure-PyTorch 2D counterpart to LitePT's early-stage sparse convolution blocks,
    capturing high-resolution local geometry with minimal parameter overhead.
    """

    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.rel_pos_weight = nn.Sequential(
            nn.Linear(2, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.proj = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        coords: torch.Tensor,
        knn_idx: torch.Tensor,
        step: float,
    ) -> torch.Tensor:
        h_norm = self.norm(h)
        rel_xy = (coords[knn_idx] - coords.unsqueeze(1)) / max(step, 1e-6)  # (N, k, 2)
        kernel_w = self.rel_pos_weight(rel_xy)                              # (N, k, D)
        local_agg = torch.mean(h_norm[knn_idx] * kernel_w, dim=1)           # (N, D)
        return h + self.proj(local_agg)


class LitePTAttentionBlock2D(nn.Module):
    """Deep-stage serialized window self-attention augmented with parameter-free 2D PointROPE."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        window_size: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.rope = PointROPE2D(self.head_dim)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,
        coords_norm: torch.Tensor,
        transpose_order: bool = False,
    ) -> torch.Tensor:
        """Apply serialized 2D PointROPE attention on compressed tokens ``(M, D)``."""
        m_tokens, dim = h.shape
        order = morton_order_2d(coords_norm, transpose=transpose_order)
        inv_order = torch.argsort(order)

        x = self.norm1(h[order])
        c = coords_norm[order]

        win = min(self.window_size, m_tokens)
        pad = (win - (m_tokens % win)) % win
        if pad > 0:
            x = torch.cat([x, x[:pad]], dim=0)
            c = torch.cat([c, c[:pad]], dim=0)

        n_win = x.size(0) // win
        x_w = x.reshape(n_win, win, dim)
        c_w = c.reshape(n_win, win, 2)

        qkv = self.qkv(x_w).reshape(n_win, win, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)  # (n_win, H, win, D_h)
        q, k = self.rope(q, k, c_w)

        attn_out = F.scaled_dot_product_attention(q, k, v)
        attn_out = attn_out.transpose(1, 2).reshape(n_win * win, dim)[:m_tokens]
        attn_out = self.proj(attn_out)[inv_order]

        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        return h


class LitePT2D(nn.Module):
    """LitePT-2D: Lightweight Coordinate-Aware Point Transformer for WSI Survival.

    Decouples early high-resolution local geometric convolutions from deeper
    compressed-stage self-attention equipped with parameter-free 2D PointROPE and
    alternating Z-order / transposed Z-order serialization.

    Citation:
        Yue, Y., Robert, D., Wang, J., Hong, S., Wegner, J. D., Rupprecht, C., &
        Schindler, K. (2026). LitePT: Lighter Yet Stronger Point Transformer.
        CVPR 2026. DOI: 10.48550/arXiv.2512.13689
    """

    def __init__(
        self,
        in_dim: int,
        n_bins: int = 4,
        hidden_dim: int = 256,
        k_neighbors: int = 8,
        num_heads: int = 8,
        window_size: int = 128,
        pool_stride: float = 2.0,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.k_neighbors = k_neighbors
        self.pool_stride = pool_stride

        self.stem = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Early stage: lightweight local convolutions at full patch resolution.
        self.conv1 = LocalSpatialConv2D(hidden_dim, dropout=dropout)
        self.conv2 = LocalSpatialConv2D(hidden_dim, dropout=dropout)

        # Deep stage: PointROPE attention on 2D grid-pooled spatial super-tokens.
        self.attn1 = LitePTAttentionBlock2D(hidden_dim, num_heads=num_heads, window_size=window_size, dropout=dropout)
        self.attn2 = LitePTAttentionBlock2D(hidden_dim, num_heads=num_heads, window_size=window_size, dropout=dropout)

        self.pool = GatedAttentionPool(hidden_dim=hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_bins)

    @staticmethod
    def _grid_pool_2d(
        h: torch.Tensor,
        coords: torch.Tensor,
        cell_size: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Adaptive 2D grid pooling (pure NumPy grouping + MPS/CUDA-safe index_add_)."""
        n = h.size(0)
        if n <= 64 or cell_size <= 0.0:
            return h, coords

        pts = coords.detach().cpu().numpy().astype(np.float64)
        spans = pts.max(axis=0) - pts.min(axis=0)
        if float(np.max(spans)) <= 0.0:
            return h, coords

        grid_xy = np.floor((pts - pts.min(axis=0)) / cell_size).astype(np.int64)
        max_y = int(grid_xy[:, 1].max()) + 1
        keys = grid_xy[:, 0] * max_y + grid_xy[:, 1]
        _, inv_np, counts_np = np.unique(keys, return_inverse=True, return_counts=True)
        n_cells = counts_np.shape[0]
        if n_cells >= n:
            return h, coords

        inv_idx = torch.from_numpy(inv_np.astype(np.int64)).to(h.device)
        counts = torch.from_numpy(counts_np.astype(np.float32)).to(h.device).unsqueeze(1)

        pooled_h = torch.zeros((n_cells, h.size(1)), device=h.device, dtype=h.dtype)
        pooled_h.index_add_(0, inv_idx, h)
        pooled_h = pooled_h / counts

        pooled_c = torch.zeros((n_cells, 2), device=coords.device, dtype=coords.dtype)
        pooled_c.index_add_(0, inv_idx, coords)
        pooled_c = pooled_c / counts
        return pooled_h, pooled_c

    def forward(
        self,
        features: torch.Tensor,
        coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if features.ndim == 3:
            features = features.squeeze(0)
        h = self.stem(features)

        if coords is None or coords.numel() == 0:
            c = torch.zeros((h.size(0), 2), device=h.device, dtype=h.dtype)
        else:
            c = coords.to(device=h.device, dtype=h.dtype)

        # Stage 1: Early-stage local convolutions at native patch resolution.
        knn_idx, _, step = spatial_knn_indices(c, h.size(0), self.k_neighbors, h.device)
        h = self.conv1(h, c, knn_idx, step)
        h = self.conv2(h, c, knn_idx, step)

        # Adaptive 2x2 spatial grid downsampling before deep attention.
        cell_size = self.pool_stride * max(step, 1e-6)
        h_coarse, c_coarse = self._grid_pool_2d(h, c, cell_size=cell_size)

        # Normalize coordinates to grid-cell units for scale-invariant 2D PointROPE.
        c_norm = (c_coarse - c_coarse.mean(dim=0, keepdim=True)) / max(cell_size, 1e-6)

        # Stage 2: Deep PointROPE attention alternating Z-order and transposed Z-order.
        h_coarse = self.attn1(h_coarse, c_norm, transpose_order=False)
        h_coarse = self.attn2(h_coarse, c_norm, transpose_order=True)

        bag_repr, weights = self.pool(h_coarse)
        return self.classifier(bag_repr), weights


# ---------------------------------------------------------------------------
# Model Registry
# ---------------------------------------------------------------------------
DEEP_MODEL_NAMES = ("abmil", "transmil", "sral", "pointmlp", "litept")


def build_deep_model(
    model_name: str,
    in_dim: int,
    n_bins: int,
    hidden_dim: int = 256,
    dropout: float = 0.25,
) -> nn.Module:
    """Factory registry for deep MIL survival models (1, 2B, 3A, 3B, 3C)."""
    key = model_name.strip().lower()
    if key == "abmil":
        return GatedABMIL(in_dim=in_dim, n_bins=n_bins, hidden_dim=hidden_dim, dropout=dropout)
    if key == "transmil":
        return TransMIL(in_dim=in_dim, n_bins=n_bins, hidden_dim=hidden_dim, dropout=dropout)
    if key == "sral":
        return SRALSurvival(in_dim=in_dim, n_bins=n_bins, hidden_dim=hidden_dim, dropout=dropout)
    if key == "pointmlp":
        return PointMLP2D(in_dim=in_dim, n_bins=n_bins, hidden_dim=hidden_dim, dropout=dropout)
    if key == "litept":
        return LitePT2D(in_dim=in_dim, n_bins=n_bins, hidden_dim=hidden_dim, dropout=dropout)
    raise ValueError(f"Unknown deep model: {model_name!r}. Expected one of {DEEP_MODEL_NAMES}.")
