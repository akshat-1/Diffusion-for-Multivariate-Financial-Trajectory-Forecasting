"""Conditionally factorized diagonal Gaussian source prior P_psi(xi_0 | h_t)
with separate zero-initialized mean and sigmoid-bounded scale heads,
consistent asset-mask application on all source samples, target-mask-aware
log-likelihoods, Common-Random-Number sampling helper, and FrozenPriorMixture.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from finflow_dit.models.market_encoder import MarketContext


def apply_asset_mask(x: torch.Tensor, asset_mask: Optional[torch.Tensor]) -> torch.Tensor:
    """Zero out inactive asset coordinates in source/trajectory tensors.

    Supports:
      - 4D patched state:    (B, H_p, N, p)
      - 5D patched ensemble: (B, M, H_p, N, p)
    """
    if asset_mask is None:
        return x
    m = asset_mask.to(x.dtype)
    if x.ndim == 4:
        return x * m[:, None, :, None]
    if x.ndim == 5:
        return x * m[:, None, None, :, None]
    raise ValueError(f"Unsupported tensor rank for apply_asset_mask: {x.shape}")


class ConditionalSourcePrior(nn.Module):
    """P_psi(xi_0 | h_t) = N(mu_psi(h_t), diag(sigma_psi^2(h_t))) in R^{H_p x N x p}.

    Guaranteed initialization:
      mu_psi(h_t) == 0 and sigma_psi(h_t) == 1 identically at step 0,
      with sigma_psi strictly bounded in [sigma_min, sigma_max] by construction.
    """

    def __init__(
        self,
        horizon: int = 20,
        patch_size: int = 4,
        d_h: int = 128,
        hidden_dim: int = 128,
        sigma_min: float = 0.20,
        sigma_max: float = 4.00,
    ) -> None:
        super().__init__()
        if not (0.0 < sigma_min < 1.0 < sigma_max):
            raise ValueError(f"Expected 0 < sigma_min < 1 < sigma_max, got ({sigma_min}, {sigma_max}).")
        if horizon % patch_size != 0:
            raise ValueError(f"horizon ({horizon}) must be divisible by patch_size ({patch_size}).")

        self.horizon = horizon
        self.patch_size = patch_size
        self.num_patches = horizon // patch_size
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

        self.global_film = nn.Linear(d_h, 2 * d_h)
        self.stock_norm = nn.LayerNorm(d_h)
        self.mlp = nn.Sequential(
            nn.Linear(d_h, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )

        out_per_stock = self.num_patches * self.patch_size
        self.mu_head = nn.Linear(hidden_dim, out_per_stock)
        self.scale_head = nn.Linear(hidden_dim, out_per_stock)

        nn.init.zeros_(self.mu_head.weight)
        nn.init.zeros_(self.mu_head.bias)

        b0 = math.log((1.0 - self.sigma_min) / (self.sigma_max - 1.0))
        nn.init.zeros_(self.scale_head.weight)
        nn.init.constant_(self.scale_head.bias, b0)

    def dist_params(self, ctx: MarketContext) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (mu, sigma) each of shape (B, H_p, N, p)."""
        B, N, _ = ctx.stocks.shape
        gamma, beta = self.global_film(ctx.global_emb).chunk(2, dim=-1)
        h = self.stock_norm(ctx.stocks) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        feat = self.mlp(h)

        mu_raw = self.mu_head(feat)
        scale_raw = self.scale_head(feat)

        mu = mu_raw.view(B, N, self.num_patches, self.patch_size).permute(0, 2, 1, 3).contiguous()
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(
            scale_raw.view(B, N, self.num_patches, self.patch_size).permute(0, 2, 1, 3).contiguous()
        )
        return mu, sigma

    def sample_with_eps(self, ctx: MarketContext, eps: torch.Tensor) -> torch.Tensor:
        """Transform provided base noise eps ((B,H_p,N,p) or (B,M,H_p,N,p)) via
        reparameterization and mask inactive assets identically to 0.0.
        """
        mu, sigma = self.dist_params(ctx)
        if eps.ndim == 4:
            x = mu + sigma * eps
        elif eps.ndim == 5:
            x = mu.unsqueeze(1) + sigma.unsqueeze(1) * eps
        else:
            raise ValueError(f"Expected 4D or 5D eps, got {eps.shape}")
        return apply_asset_mask(x, ctx.asset_mask)

    def rsample(self, ctx: MarketContext, num_samples: Optional[int] = None) -> torch.Tensor:
        """Attached reparameterized sample (for pathwise SW2 / Sinkhorn gradients),
        strictly masked to 0.0 on inactive assets.
        """
        mu, sigma = self.dist_params(ctx)
        if num_samples is None:
            eps = torch.randn_like(mu)
            x = mu + sigma * eps
        else:
            eps = torch.randn((mu.shape[0], num_samples, *mu.shape[1:]), device=mu.device, dtype=mu.dtype)
            x = mu.unsqueeze(1) + sigma.unsqueeze(1) * eps
        return apply_asset_mask(x, ctx.asset_mask)

    @torch.no_grad()
    def sample_detached(self, ctx: MarketContext, num_samples: Optional[int] = None) -> torch.Tensor:
        """Detached sample (for RLOO, Block B rollouts, and inference), masked on inactive assets."""
        return self.rsample(ctx, num_samples=num_samples).detach()

    def _log_prob_elementwise(self, x: torch.Tensor, ctx: MarketContext) -> torch.Tensor:
        mu, sigma = self.dist_params(ctx)
        var = sigma.pow(2)
        return -0.5 * (math.log(2.0 * math.pi) + 2.0 * torch.log(sigma) + (x - mu).pow(2) / var)

    def _resolve_coord_mask(
        self,
        ctx: MarketContext,
        target_mask_patch: Optional[torch.Tensor],
        ref_tensor: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if target_mask_patch is not None:
            m = target_mask_patch.bool()
            if ctx.asset_mask is not None:
                m = m & ctx.asset_mask[:, None, :, None].bool()
            return m.to(ref_tensor.dtype)
        if ctx.asset_mask is not None:
            return ctx.asset_mask[:, None, :, None].expand_as(ref_tensor).to(ref_tensor.dtype)
        return None

    def log_prob_sum(
        self,
        x: torch.Tensor,
        ctx: MarketContext,
        target_mask_patch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Full joint log-probability summed over all active coordinates."""
        lp = self._log_prob_elementwise(x, ctx)
        m = self._resolve_coord_mask(ctx, target_mask_patch, lp)
        if m is not None:
            lp = lp * m
        return lp.sum(dim=(1, 2, 3))

    def log_prob_per_dim(
        self,
        x: torch.Tensor,
        ctx: MarketContext,
        target_mask_patch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Mean log-probability per active scalar coordinate (nats/coord)."""
        lp = self._log_prob_elementwise(x, ctx)
        m = self._resolve_coord_mask(ctx, target_mask_patch, lp)
        if m is not None:
            denom = m.sum(dim=(1, 2, 3)).clamp_min(1.0)
            return (lp * m).sum(dim=(1, 2, 3)) / denom
        return lp.mean(dim=(1, 2, 3))

    def kl_per_dim(self, ref_prior: "ConditionalSourcePrior", ctx: MarketContext) -> torch.Tensor:
        """Analytical per-coordinate D_KL(P_psi || P_ref) / D_active for each context."""
        mu_p, sig_p = self.dist_params(ctx)
        with torch.no_grad():
            mu_r, sig_r = ref_prior.dist_params(ctx)
        var_p = sig_p.pow(2)
        var_r = sig_r.pow(2)
        kl_elem = 0.5 * (torch.log(var_r / var_p) + (var_p + (mu_p - mu_r).pow(2)) / var_r - 1.0)
        if ctx.asset_mask is not None:
            m = ctx.asset_mask[:, None, :, None].expand_as(kl_elem).to(kl_elem.dtype)
            denom = m.sum(dim=(1, 2, 3)).clamp_min(1.0)
            return (kl_elem * m).sum(dim=(1, 2, 3)) / denom
        return kl_elem.mean(dim=(1, 2, 3))

    @torch.no_grad()
    def boundary_saturation_stats(self, ctx: MarketContext, tol: float = 0.02) -> Dict[str, float]:
        """Fraction of active predicted scales within `tol` of sigma_min or sigma_max."""
        _, sigma = self.dist_params(ctx)
        if ctx.asset_mask is not None:
            m = ctx.asset_mask[:, None, :, None].expand_as(sigma).bool()
            active_sig = sigma[m]
            if active_sig.numel() == 0:
                active_sig = sigma.reshape(-1)
        else:
            active_sig = sigma.reshape(-1)
        near_min = (active_sig <= self.sigma_min + tol).float().mean().item()
        near_max = (active_sig >= self.sigma_max - tol).float().mean().item()
        return {
            "sigma_mean": float(active_sig.mean().item()),
            "sigma_std": float(active_sig.std().item()) if active_sig.numel() > 1 else 0.0,
            "frac_near_min": float(near_min),
            "frac_near_max": float(near_max),
        }

    @torch.no_grad()
    def horizon_aggregated_scale(self, ctx: MarketContext) -> torch.Tensor:
        """Horizon-aggregated RMS prior scale per asset: sqrt((1/H) sum_h sigma_{i,t,h}^2) -> (B, N)."""
        _, sigma = self.dist_params(ctx)
        rms = torch.sqrt(sigma.pow(2).mean(dim=(1, 3)))
        if ctx.asset_mask is not None:
            rms = rms * ctx.asset_mask.to(rms.dtype)
        return rms


class FrozenPriorMixture:
    """Fixed Block B source mixture q_b = rho * P_new + (1 - rho) * P_old."""

    def __init__(
        self,
        prior_new: ConditionalSourcePrior,
        prior_old: ConditionalSourcePrior,
        rho: float = 0.7,
    ) -> None:
        self.prior_new = prior_new
        self.prior_old = prior_old
        self.rho = float(rho)
        for mod in (self.prior_new, self.prior_old):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def sample_detached(self, ctx: MarketContext, num_samples: Optional[int] = None) -> torch.Tensor:
        xi_new = self.prior_new.sample_detached(ctx, num_samples=num_samples)
        xi_old = self.prior_old.sample_detached(ctx, num_samples=num_samples)
        if num_samples is None:
            choose_new = torch.rand((xi_new.shape[0], 1, 1, 1), device=xi_new.device) < self.rho
        else:
            choose_new = torch.rand((xi_new.shape[0], num_samples, 1, 1, 1), device=xi_new.device) < self.rho
        out = torch.where(choose_new, xi_new, xi_old)
        return apply_asset_mask(out, ctx.asset_mask)

    @torch.no_grad()
    def log_prob_sum(self, x: torch.Tensor, ctx: MarketContext) -> torch.Tensor:
        lp_new = self.prior_new.log_prob_sum(x, ctx) + math.log(max(self.rho, 1e-12))
        lp_old = self.prior_old.log_prob_sum(x, ctx) + math.log(max(1.0 - self.rho, 1e-12))
        return torch.logsumexp(torch.stack([lp_new, lp_old], dim=0), dim=0)

    @staticmethod
    def _pairwise_gaussian_kl_per_dim(mu: torch.Tensor, sig: torch.Tensor) -> torch.Tensor:
        B = mu.shape[0]
        m = mu.reshape(B, -1).float()
        v = sig.reshape(B, -1).float().pow(2)
        log_v = torch.log(v)
        diff_sq = (m[:, None, :] - m[None, :, :]).pow(2)
        kl = 0.5 * (log_v[None, :, :] - log_v[:, None, :] + (v[:, None, :] + diff_sq) / v[None, :, :] - 1.0)
        return kl.mean(dim=-1).clamp_min(0.0)

    @torch.no_grad()
    def symmetric_kl_upper_bound(self, ctx: MarketContext) -> torch.Tensor:
        mu_n, sig_n = self.prior_new.dist_params(ctx)
        mu_o, sig_o = self.prior_old.dist_params(ctx)
        kl_n = self._pairwise_gaussian_kl_per_dim(mu_n, sig_n)
        kl_o = self._pairwise_gaussian_kl_per_dim(mu_o, sig_o)
        u_dir = self.rho * kl_n + (1.0 - self.rho) * kl_o
        return 0.5 * (u_dir + u_dir.T)

    @torch.no_grad()
    def mc_symmetric_mixture_kl(
        self,
        ctx_i: MarketContext,
        ctx_j: MarketContext,
        num_samples: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xi_i = self.sample_detached(ctx_i, num_samples=num_samples)
        xi_j = self.sample_detached(ctx_j, num_samples=num_samples)
        B, S, H_p, N, p = xi_i.shape
        D = float(H_p * N * p)

        ctx_i_rep = ctx_i.repeat_interleave(S, dim=0)
        ctx_j_rep = ctx_j.repeat_interleave(S, dim=0)
        flat_i = xi_i.flatten(0, 1)
        flat_j = xi_j.flatten(0, 1)

        fwd = (self.log_prob_sum(flat_i, ctx_i_rep) - self.log_prob_sum(flat_i, ctx_j_rep)).view(B, S) / D
        rev = (self.log_prob_sum(flat_j, ctx_j_rep) - self.log_prob_sum(flat_j, ctx_i_rep)).view(B, S) / D

        sym_samples = 0.5 * (fwd + rev)
        mean_est = sym_samples.mean(dim=1)
        std_err = sym_samples.std(dim=1, unbiased=True) / math.sqrt(S)
        return mean_est, std_err
