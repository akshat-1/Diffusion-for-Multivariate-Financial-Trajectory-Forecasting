"""Ensemble calibration: ensemble-size-independent diagnostics, a score-corrected stochastic
sampler, and a post-hoc per-horizon spread calibrator for deployment.

Why rank-based diagnostics: an empirical [q_0.05, q_0.95] interval from M samples covers
less than 90% even for a perfectly calibrated ensemble (about 85% at M=32 with linear
interpolation), so quantile coverage at small M confounds model miscalibration with
finite-ensemble bias. The randomized rank PIT is exactly uniform for a calibrated
(exchangeable) ensemble at any M, so its coverage of [a, 1-a] measures the model alone.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from finflow_dit.models.market_encoder import MarketContext
from finflow_dit.models.source_prior import ConditionalSourcePrior, apply_asset_mask


# =============================================================================
# Rank / PIT diagnostics
# =============================================================================


def rank_pit(ens: torch.Tensor, y: torch.Tensor, gen: Optional[torch.Generator] = None) -> torch.Tensor:
    """Randomized rank PIT in (0, 1). ens (B, M, ...), y (B, ...) -> (B, ...).
    u = (#{e < y} + V * (#{e == y} + 1)) / (M + 1), V ~ U(0,1): exactly uniform for an
    exchangeable (calibrated) ensemble at any M."""
    M = ens.shape[1]
    below = (ens < y.unsqueeze(1)).sum(dim=1).float()
    ties = (ens == y.unsqueeze(1)).sum(dim=1).float()
    v = torch.rand(below.shape, generator=gen, device="cpu").to(below.device)
    return (below + v * (ties + 1.0)) / (M + 1.0)


@dataclass
class CalibAccumulator:
    """Streams windows in chunks; holds only per-element PITs and moment sums."""

    horizon: int
    bins: int = 10
    pit: List[torch.Tensor] = field(default_factory=list)          # flattened masked PITs
    pit_h: List[torch.Tensor] = field(default_factory=list)        # matching horizon index
    pit_cum1: List[torch.Tensor] = field(default_factory=list)
    pit_cum5: List[torch.Tensor] = field(default_factory=list)
    pit_cumH: List[torch.Tensor] = field(default_factory=list)
    var_sum: Optional[torch.Tensor] = None    # (H,)
    se_sum: Optional[torch.Tensor] = None     # (H,)
    cnt: Optional[torch.Tensor] = None        # (H,)
    q_cov32: List[float] = field(default_factory=list)
    q_cov_full: List[float] = field(default_factory=list)
    q_w: List[float] = field(default_factory=list)
    M: int = 0

    def update(self, ens: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, scale: torch.Tensor,
               gen: torch.Generator) -> None:
        """ens (B, M, H, N) normalized; y (B, H, N); mask (B, H, N) bool; scale (B, N)."""
        ens, y, mask, scale = ens.float(), y.float(), mask.bool(), scale.float()
        B, M, H, N = ens.shape
        self.M = M
        u = rank_pit(ens, y, gen)                                       # (B, H, N)
        hidx = torch.arange(H).view(1, H, 1).expand(B, H, N)
        self.pit.append(u[mask].cpu())
        self.pit_h.append(hidx.to(mask.device)[mask].cpu())

        # Physical cumulative-return PITs (VaR calibration) for assets realized over the span
        for span, store in ((1, self.pit_cum1), (5, self.pit_cum5), (H, self.pit_cumH)):
            act = mask[:, :span, :].all(dim=1)                          # (B, N)
            ce = (ens[:, :, :span, :] * scale[:, None, None, :]).sum(dim=2)   # (B, M, N)
            cy = (y[:, :span, :] * scale[:, None, :]).sum(dim=1)              # (B, N)
            store.append(rank_pit(ce, cy, gen)[act].cpu())

        # Spread-skill moments per horizon (unbiased ensemble variance, mean-forecast SE)
        mean = ens.mean(dim=1)
        var = ens.var(dim=1, unbiased=True)
        se = (mean - y) ** 2
        mf = mask.float()
        vs, ss, cn = (var * mf).sum(dim=(0, 2)), (se * mf).sum(dim=(0, 2)), mf.sum(dim=(0, 2))
        self.var_sum = vs.cpu() if self.var_sum is None else self.var_sum + vs.cpu()
        self.se_sum = ss.cpu() if self.se_sum is None else self.se_sum + ss.cpu()
        self.cnt = cn.cpu() if self.cnt is None else self.cnt + cn.cpu()

        # Quantile-interval coverage: full M vs the first 32 members (shows finite-M bias)
        for sub, store in ((M, self.q_cov_full), (min(32, M), self.q_cov32)):
            e = ens[:, :sub]
            lo, hi = torch.quantile(e, 0.05, dim=1), torch.quantile(e, 0.95, dim=1)
            c = ((y >= lo) & (y <= hi)).float()
            store.append(float((c * mf).sum() / mf.sum().clamp_min(1)))
        self.q_w.append(float(mf.sum()))

    def report(self) -> Dict[str, Any]:
        u = torch.cat(self.pit)
        hidx = torch.cat(self.pit_h)
        w = np.asarray(self.q_w)
        hist = torch.histc(u, bins=self.bins, min=0.0, max=1.0)
        hist = (hist / hist.sum() * self.bins).tolist()                 # 1.0 = uniform

        def _cov(x: torch.Tensor, a: float) -> float:
            return float(((x > a) & (x < 1 - a)).float().mean())

        m_corr = self.M / (self.M + 1.0)
        ssr_h = torch.sqrt(self.var_sum * (self.M + 1.0) / self.M / self.se_sum).tolist()
        out = {
            "M": self.M,
            "pit_cov90": _cov(u, 0.05),
            "pit_cov50": _cov(u, 0.25),
            "pit_hist10": [round(x, 3) for x in hist],
            "pit_tail_lo05": float((u < 0.05).float().mean()),
            "pit_tail_hi95": float((u > 0.95).float().mean()),
            "spread_skill_ratio": float(torch.sqrt(self.var_sum.sum() / m_corr / self.se_sum.sum())),
            "spread_skill_by_h": [round(x, 3) for x in ssr_h],
            "pit_cov90_by_h": [round(_cov(u[hidx == h], 0.05), 3) for h in range(self.horizon)],
            "q_cov90_fullM": float(np.average(self.q_cov_full, weights=w)),
            "q_cov90_M32": float(np.average(self.q_cov32, weights=w)),
        }
        for name, store in (("1d", self.pit_cum1), ("5d", self.pit_cum5), (f"{self.horizon}d", self.pit_cumH)):
            x = torch.cat(store)
            out[f"cum{name}_var05_breach"] = float((x < 0.05).float().mean())
            out[f"cum{name}_var01_breach"] = float((x < 0.01).float().mean())
            out[f"cum{name}_pit_cov90"] = _cov(x, 0.05)
        return out


# =============================================================================
# Score-corrected stochastic sampler (same marginals as the probability-flow ODE)
# =============================================================================


@torch.no_grad()
def sde_rollout(
    vel_net: nn.Module,
    xi_0: torch.Tensor,                 # (B, H_p, N, p) source sample
    ctx: MarketContext,
    sector_ids: torch.Tensor,
    mu: torch.Tensor,                   # (B, H_p, N, p) source mean
    sigma: torch.Tensor,                # (B, H_p, N, p) source std
    num_steps: int = 32,
    churn: float = 1.0,
    gen: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Euler-Maruyama for dx = [v + g^2/2 * score] dt + g dW on the linear path
    x_t = (1 - t) x_0 + t x_1 with x_0 ~ N(mu, sigma^2) independent of x_1 given context.

    Score from the velocity: x0_hat = x - t v,  score = -(x0_hat - mu) / ((1 - t) sigma^2).
    With g^2(t) = churn * (1 - t) * sigma^2 the drift correction is -churn/2 * (x0_hat - mu),
    bounded at t -> 1, and the diffusion vanishes at t = 1. churn = 0 recovers Euler ODE.
    Exact only for the independent coupling the DiT was trained with (Stage 1/2)."""
    B = xi_0.shape[0]
    x = apply_asset_mask(xi_0.float(), ctx.asset_mask)
    dt = 1.0 / num_steps
    for k in range(num_steps):
        t = k * dt
        tau = torch.full((B,), t, device=x.device, dtype=torch.float32)
        v = apply_asset_mask(vel_net(x, tau, ctx, sector_ids).float(), ctx.asset_mask)
        x0_hat = x - t * v
        drift = v - 0.5 * churn * (x0_hat - mu)
        g = torch.sqrt(torch.as_tensor(churn * (1.0 - t))) * sigma
        z = torch.randn(x.shape, generator=gen, device="cpu").to(x.device)
        x = x + drift * dt + g * z * (dt ** 0.5)
        x = apply_asset_mask(x, ctx.asset_mask)
    return x


def source_moments(prior: Optional[ConditionalSourcePrior], ctx: MarketContext, patch_shape) -> tuple:
    if prior is None:
        B = ctx.stocks.shape[0]
        z = torch.zeros((B, *patch_shape), device=ctx.stocks.device)
        return z, torch.ones_like(z)
    return prior.dist_params(ctx)


# =============================================================================
# Post-hoc spread calibration (deployment)
# =============================================================================


@dataclass
class SpreadCalibrator:
    """e' = mean + k_h * (e - mean) per lead day h: rescales dispersion, keeps the ensemble
    mean and every cross-asset / cross-day correlation of the deviations unchanged.

    Fitted per lead day by spread-skill matching on a calibration slice that must be
    disjoint from (and precede) every slice it is evaluated on."""

    k: List[float]
    fitted_on: Dict[str, Any] = field(default_factory=dict)

    def apply(self, ens: np.ndarray | torch.Tensor):
        """ens (..., M, H, N): M is the ensemble axis at -3."""
        is_t = isinstance(ens, torch.Tensor)
        e = ens if is_t else torch.from_numpy(np.asarray(ens))
        k = torch.tensor(self.k, dtype=e.dtype, device=e.device).view(-1, 1)   # (H, 1)
        mean = e.mean(dim=-3, keepdim=True)
        out = mean + k * (e - mean)
        return out if is_t else out.numpy()

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "per_horizon_spread", "k": [float(x) for x in self.k], "fitted_on": self.fitted_on}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SpreadCalibrator":
        if d.get("type") != "per_horizon_spread":
            raise ValueError(f"Unknown calibrator type: {d.get('type')}")
        return cls(k=list(d["k"]), fitted_on=dict(d.get("fitted_on", {})))

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "SpreadCalibrator":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def fit(cls, ens: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, k_min: float = 0.8,
            k_max: float = 1.6, meta: Optional[Dict[str, Any]] = None) -> "SpreadCalibrator":
        """ens (B, M, H, N), y (B, H, N), mask (B, H, N). Per-horizon k_h = spread-skill
        correction sqrt(MSE_mean * M/(M+1) / Var_ens), which makes E[(y - mean)^2] match the
        predictive variance of an M-member ensemble; clipped to [k_min, k_max]."""
        ens, y, mf = ens.float(), y.float(), mask.float()
        M = ens.shape[1]
        mean = ens.mean(dim=1)
        var = ens.var(dim=1, unbiased=True)
        se = (mean - y) ** 2
        var_h = (var * mf).sum(dim=(0, 2))
        se_h = (se * mf).sum(dim=(0, 2))
        # E[se] = sigma^2 (1 + 1/M) for a calibrated ensemble -> target var = se * M / (M + 1)
        k = torch.sqrt(se_h * M / (M + 1.0) / var_h.clamp_min(1e-12)).clamp(k_min, k_max)
        return cls(k=k.tolist(), fitted_on=dict(meta or {}, M=M, n_windows=int(ens.shape[0])))
