"""EWMA-anchored one-step ensemble generator trained with proper scores (FinFlow v2).

Why (outputs/synthetic_scaling, outputs/research): the MSE-trained CFM ODE is under-dispersed
(spread-skill ~0.75) even with 100x more independent data, while a past-only multivariate
EWMA + Ledoit-Wolf Gaussian is within 0.003 ES of the exact oracle. So:

  * the analytic EWMA/LW law is the *scaffold*: base = std_ewma * (C_LW z), z ~ N(0, I);
  * the DiT learns a per-sample, context- and member-dependent correction
        x = base * exp(g) + d,      (g, d) = DiT([base, xi, log std_ewma], ctx)
    with an extra noise channel xi so it can add mass the Gaussian scaffold lacks (jumps,
    fat tails, vol-of-vol). The output head is zero-initialised, so at step 0 the model IS
    the EWMA baseline and training can only move it where a proper score says to;
  * training minimises fair energy score + fair CRPS (+ CRPS of cumulative paths), which is
    minimised in expectation only by the true conditional law, so spread is part of the loss.

anchor=False gives the same generator from plain N(0, I) noise (ablation of the scaffold).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from finflow_dit.models.market_encoder import MarketContext
from finflow_dit.models.patched_dit import PatchedFlowDiT


def patchify_ens(x: torch.Tensor, p: int) -> torch.Tensor:
    """(..., H, N) -> (..., H_p, N, p), same layout as data.dataset.patchify."""
    H, N = x.shape[-2:]
    return x.reshape(*x.shape[:-2], H // p, p, N).transpose(-2, -1).contiguous()


def unpatchify_ens(x: torch.Tensor) -> torch.Tensor:
    """(..., H_p, N, p) -> (..., H, N)."""
    Hp, N, p = x.shape[-3:]
    return x.transpose(-2, -1).contiguous().reshape(*x.shape[:-3], Hp * p, N)


def center_ensemble(x: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Mean-neutral ensemble: remove the across-member mean per (window, day, asset) and rescale by
    sqrt(M/(M-1)) so the member variance stays unbiased. Encodes the efficient-market prior that
    the conditional drift is unpredictable at this horizon: on unseen markets a learned drift was
    the generator's largest loss (outputs/cross_market/drift_test.json). Masked zeros stay zero."""
    M = x.shape[dim]
    if M < 2:
        return x
    return (x - x.mean(dim=dim, keepdim=True)) * (M / (M - 1)) ** 0.5


def ewma_base(z: torch.Tensor, std_norm: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
    """z (B, M, H, N) iid N(0,1); std_norm (B, N); chol (B, N, N) -> correlated (B, M, H, N).
    Identical construction to MultivariateEWMABaseline (corr_z = z @ chol^T, times std)."""
    return torch.einsum("bmhi,bji->bmhj", z, chol) * std_norm[:, None, None, :]


class AnchoredScoreGenerator(nn.Module):
    def __init__(self, horizon: int, patch_size: int, num_assets: int, num_sectors: int,
                 d_h: int = 128, d_model: int = 128, num_layers: int = 6, num_heads: int = 8,
                 dropout: float = 0.1, anchor: bool = True, gain_clip: float = 1.5,
                 use_stock_emb: bool = True, symmetric: bool = False) -> None:
        """symmetric=True: odd-symmetric (antithetic) generator x(eps) = (f(eps) - f(-eps)) / 2, so every
        conditional law is exactly symmetric about 0 (mean-neutral by construction, any M, members
        stay iid so fair scores stay unbiased). Removes the learned-drift channel that hurt
        out-of-market forecasts and let the generator memorise training futures."""
        super().__init__()
        self.anchor = bool(anchor)
        self.symmetric = bool(symmetric)
        self.patch_size = patch_size
        self.gain_clip = float(gain_clip)
        self.net = PatchedFlowDiT(horizon=horizon, patch_size=patch_size, num_assets=num_assets,
                                  num_sectors=num_sectors, d_h=d_h, d_model=d_model, num_layers=num_layers,
                                  num_heads=num_heads, dropout=dropout, in_mult=3, out_mult=2,
                                  use_stock_emb=use_stock_emb)

    def base(self, z: torch.Tensor, std_norm: Optional[torch.Tensor], chol: Optional[torch.Tensor]) -> torch.Tensor:
        if not self.anchor:
            return z
        return ewma_base(z, std_norm, chol)

    def forward(self, z: torch.Tensor, xi: torch.Tensor, ctx: MarketContext, sector_ids: torch.Tensor,
                std_norm: Optional[torch.Tensor] = None, chol: Optional[torch.Tensor] = None,
                base: Optional[torch.Tensor] = None) -> torch.Tensor:
        """z, xi (B, M, H, N) iid N(0,1) -> ensemble (B, M, H, N) in s_{i,t}-normalised units.
        base (optional, (B, M, H, N)): externally sampled anchor draws (e.g. historical bootstrap
        blocks) used instead of the EWMA Gaussian scaffold; the head is still zero-initialised,
        so at step 0 the generator reproduces that anchor exactly."""
        if not self.symmetric:
            return self._f(z, xi, ctx, sector_ids, std_norm, chol, base)
        M = z.shape[1]
        nb = None if base is None else torch.cat([base, -base], 1)
        both = self._f(torch.cat([z, -z], 1), torch.cat([xi, -xi], 1), ctx, sector_ids, std_norm, chol, nb)
        return 0.5 * (both[:, :M] - both[:, M:])

    def _f(self, z, xi, ctx, sector_ids, std_norm, chol, base=None) -> torch.Tensor:
        B, M, H, N = z.shape
        p = self.patch_size
        base = self.base(z, std_norm, chol) if base is None else base
        if self.anchor:
            ls = torch.log(std_norm.clamp_min(1e-3))[:, None, None, :].expand(B, M, H, N)
        else:
            ls = torch.zeros_like(base)
        inp = torch.cat([patchify_ens(base, p), patchify_ens(xi, p), patchify_ens(ls, p)], dim=-1)
        Hp = H // p
        fctx = ctx.repeat_interleave(M, dim=0)
        sec = sector_ids if sector_ids.ndim == 2 else sector_ids.unsqueeze(0).expand(B, N)
        out = self.net(inp.reshape(B * M, Hp, N, 3 * p), torch.zeros(B * M, device=z.device), fctx,
                       sec.repeat_interleave(M, dim=0))
        g, d = out.float().view(B, M, Hp, N, 2 * p).chunk(2, dim=-1)
        g = self.gain_clip * torch.tanh(g / self.gain_clip)
        x = patchify_ens(base, p) * torch.exp(g) + d
        x = unpatchify_ens(x)
        if ctx.asset_mask is not None:
            x = x * ctx.asset_mask[:, None, None, :].to(x.dtype)
        return x
