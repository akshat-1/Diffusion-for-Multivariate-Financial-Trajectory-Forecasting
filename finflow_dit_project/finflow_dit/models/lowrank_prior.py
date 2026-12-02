"""Low-rank-plus-diagonal conditional source prior.

For every lead day d (patch h, offset j) the cross-asset covariance is

    Sigma_d = diag(sigma_d^2) + L_d L_d^T,      L_d in R^{N x r}

with loadings L_{d,i,:} = W_L * feat_i (the same per-stock features that produce mu and
sigma), and lead days independent (as in the diagonal prior). Sampling:

    x = mu + sigma * eps + L z,      eps ~ N(0, I_{H_p N p}),  z ~ N(0, I_{H_p p r})

The loading head is zero-initialised, so a model warm-started from a ConditionalSourcePrior
state dict reproduces it exactly. NOTE: L = 0 is a saddle point of the NLL (it depends on L
only through L L^T), so training must first re-initialise factor_head.weight with small noise. log_prob uses Woodbury / the matrix determinant
lemma with inactive coordinates removed exactly (zeroed loadings + excluded diagonal terms),
which is the true Gaussian marginal over the active subset.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from finflow_dit.models.market_encoder import MarketContext
from finflow_dit.models.source_prior import ConditionalSourcePrior, apply_asset_mask


class LowRankSourcePrior(ConditionalSourcePrior):
    def __init__(self, *args, rank: int = 4, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.rank = int(rank)
        hidden = self.mu_head.in_features
        self.factor_head = nn.Linear(hidden, self.num_patches * self.patch_size * self.rank)
        nn.init.zeros_(self.factor_head.weight)
        nn.init.zeros_(self.factor_head.bias)

    # ------------------------------------------------------------------ parameters
    def _features(self, ctx: MarketContext) -> torch.Tensor:
        gamma, beta = self.global_film(ctx.global_emb).chunk(2, dim=-1)
        h = self.stock_norm(ctx.stocks) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return self.mlp(h)

    def full_params(self, ctx: MarketContext) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """mu, sigma: (B, H_p, N, p); loadings: (B, H_p, N, p, r), zero on inactive assets."""
        B, N, _ = ctx.stocks.shape
        feat = self._features(ctx)
        Hp, p, r = self.num_patches, self.patch_size, self.rank
        mu = self.mu_head(feat).view(B, N, Hp, p).permute(0, 2, 1, 3).contiguous()
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(
            self.scale_head(feat).view(B, N, Hp, p).permute(0, 2, 1, 3).contiguous())
        L = self.factor_head(feat).view(B, N, Hp, p, r).permute(0, 2, 1, 3, 4).contiguous()
        if ctx.asset_mask is not None:
            L = L * ctx.asset_mask[:, None, :, None, None].to(L.dtype)
        return mu, sigma, L

    # ------------------------------------------------------------------ sampling
    def factor_noise_shape(self, eps: torch.Tensor) -> Tuple[int, ...]:
        return (*eps.shape[:-2], eps.shape[-1], self.rank)       # (..., H_p, p, r)

    def sample_with_eps(self, ctx: MarketContext, eps: torch.Tensor, z: Optional[torch.Tensor] = None,
                        generator: Optional[torch.Generator] = None) -> torch.Tensor:
        """eps (B[,M],H_p,N,p); z (B[,M],H_p,p,r) factor noise (drawn if None)."""
        mu, sigma, L = self.full_params(ctx)
        if z is None:
            z = torch.randn(self.factor_noise_shape(eps), generator=generator,
                            device="cpu" if generator is not None else eps.device).to(eps.device, eps.dtype)
        if eps.ndim == 5:
            mu, sigma, L = mu.unsqueeze(1), sigma.unsqueeze(1), L.unsqueeze(1)
        elif eps.ndim != 4:
            raise ValueError(f"Expected 4D or 5D eps, got {eps.shape}")
        common = torch.einsum("...hnpr,...hpr->...hnp", L, z)
        return apply_asset_mask(mu + sigma * eps + common, ctx.asset_mask)

    def rsample(self, ctx: MarketContext, num_samples: Optional[int] = None) -> torch.Tensor:
        mu, _, _ = self.full_params(ctx)
        shape = mu.shape if num_samples is None else (mu.shape[0], num_samples, *mu.shape[1:])
        return self.sample_with_eps(ctx, torch.randn(shape, device=mu.device, dtype=mu.dtype))

    # ------------------------------------------------------------------ likelihood
    def log_prob_sum(self, x: torch.Tensor, ctx: MarketContext,
                     target_mask_patch: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Exact joint log-density over active coordinates, (B,)."""
        mu, sigma, L = self.full_params(ctx)
        m = self._resolve_coord_mask(ctx, target_mask_patch, mu)
        if m is None:
            m = torch.ones_like(mu)
        # -> per lead day: (B, H_p, p, N) and loadings (B, H_p, p, N, r)
        r_ = ((x - mu) * m).permute(0, 1, 3, 2)
        d = sigma.pow(2).permute(0, 1, 3, 2)
        mm = m.permute(0, 1, 3, 2)
        Ld = L.permute(0, 1, 3, 2, 4) * mm.unsqueeze(-1)
        dinv = mm / d
        # Woodbury: A = I + L^T D^-1 L,  quad = r^T D^-1 r - b^T A^-1 b,  b = L^T D^-1 r
        A = torch.eye(self.rank, device=x.device, dtype=x.dtype) + torch.einsum("...nr,...n,...ns->...rs", Ld, dinv, Ld)
        b = torch.einsum("...nr,...n->...r", Ld, dinv * r_)
        chol = torch.linalg.cholesky(A)
        sol = torch.cholesky_solve(b.unsqueeze(-1), chol).squeeze(-1)
        quad = (r_.pow(2) * dinv).sum(-1) - (b * sol).sum(-1)
        logdet = (torch.log(d) * mm).sum(-1) + 2.0 * torch.log(torch.diagonal(chol, dim1=-2, dim2=-1)).sum(-1)
        n_act = mm.sum(-1)
        lp = -0.5 * (n_act * math.log(2.0 * math.pi) + logdet + quad)   # (B, H_p, p)
        return lp.sum(dim=(1, 2))

    def log_prob_per_dim(self, x: torch.Tensor, ctx: MarketContext,
                         target_mask_patch: Optional[torch.Tensor] = None) -> torch.Tensor:
        m = self._resolve_coord_mask(ctx, target_mask_patch, x)
        denom = (m.sum(dim=(1, 2, 3)) if m is not None else torch.full((x.shape[0],), x[0].numel(),
                                                                         device=x.device)).clamp_min(1.0)
        return self.log_prob_sum(x, ctx, target_mask_patch) / denom

    def dist_params(self, ctx: MarketContext) -> Tuple[torch.Tensor, torch.Tensor]:
        """Marginal (mu, std) per coordinate: std = sqrt(sigma^2 + ||L_row||^2)."""
        mu, sigma, L = self.full_params(ctx)
        return mu, torch.sqrt(sigma.pow(2) + L.pow(2).sum(-1))
