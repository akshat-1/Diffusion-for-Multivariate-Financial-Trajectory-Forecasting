"""Classical strictly past-only multivariate financial forecasting baselines:
  1. Historical Block Bootstrap (strictly past blocks of length H)
  2. Multivariate EWMA Volatility + Ledoit-Wolf Correlation Gaussian simulator
"""

from __future__ import annotations

import numpy as np
import torch

from finflow_dit.data.preprocessing import MarketPanel, compute_shrinkage_corr_matrix


class HistoricalBlockBootstrap:
    """Draws M historical blocks of length H strictly ending at or before origin t,
    normalized by the current rolling scale s_{i,t}.
    """

    def __init__(self, panel: MarketPanel, horizon: int = 20, seed: int = 42) -> None:
        self.panel = panel
        self.horizon = horizon
        self.rng = np.random.default_rng(seed)

    def sample_ensemble(self, origin_indices: np.ndarray, num_samples: int = 32) -> torch.Tensor:
        B = len(origin_indices)
        N = self.panel.log_returns.shape[1]
        H = self.horizon
        out = np.zeros((B, num_samples, H, N), dtype=np.float32)

        for bi, t in enumerate(origin_indices):
            t = int(t)
            # Valid past block start s satisfies s + H - 1 <= t => s <= t - H + 1
            max_start = t - H + 1
            starts = self.rng.integers(1, max(2, max_start + 1), size=num_samples)
            scale_t = self.panel.rolling_scale[t]  # (N,)
            mask_t = self.panel.asset_mask[t]
            for m, s in enumerate(starts):
                blk = self.panel.log_returns[s : s + H]  # (H, N)
                out[bi, m] = (blk / scale_t[None, :]) * mask_t[None, :]

        return torch.from_numpy(out)


def ewma_lw_factors(panel: MarketPanel, t: int, lookback: int = 60, ewma_lambda: float = 0.94):
    """Strictly past-only (returns <= t) EWMA vol normalised by s_{i,t} and the Cholesky factor of
    the Ledoit-Wolf shrinkage correlation: returns (std_norm (N,), chol (N, N)), float64."""
    win = panel.log_returns[t - lookback + 1 : t + 1]  # (L, N)
    var_ewma = np.var(win[: min(10, len(win))], axis=0) + 1e-8
    for row in win:
        var_ewma = ewma_lambda * var_ewma + (1.0 - ewma_lambda) * (row ** 2)
    std_norm = np.sqrt(var_ewma) / panel.rolling_scale[t]
    corr = compute_shrinkage_corr_matrix(win, asset_mask=panel.asset_mask[t]).astype(np.float64)
    chol = np.linalg.cholesky(corr + 1e-5 * np.eye(corr.shape[0]))
    return std_norm, chol


class MultivariateEWMABaseline:
    """Strictly past-only EWMA diagonal volatility + Ledoit-Wolf shrinkage correlation
    multivariate Gaussian simulation over horizon H.
    """

    def __init__(
        self,
        panel: MarketPanel,
        lookback: int = 60,
        horizon: int = 20,
        ewma_lambda: float = 0.94,
        seed: int = 42,
    ) -> None:
        self.panel = panel
        self.lookback = lookback
        self.horizon = horizon
        self.ewma_lambda = float(ewma_lambda)
        self.rng = np.random.default_rng(seed)

    def sample_ensemble(self, origin_indices: np.ndarray, num_samples: int = 32) -> torch.Tensor:
        B = len(origin_indices)
        N = self.panel.log_returns.shape[1]
        H = self.horizon
        out = np.zeros((B, num_samples, H, N), dtype=np.float32)

        for bi, t in enumerate(origin_indices):
            t = int(t)
            std_norm, chol = ewma_lw_factors(self.panel, t, self.lookback, self.ewma_lambda)
            mask_t = self.panel.asset_mask[t]
            z = self.rng.standard_normal(size=(num_samples, H, N))
            corr_z = np.einsum("mhi,ji->mhj", z, chol)
            out[bi] = (corr_z * std_norm[None, None, :] * mask_t[None, None, :]).astype(np.float32)

        return torch.from_numpy(out)


def ewma_variance_path(log_returns: np.ndarray, return_valid: np.ndarray, lam: float = 0.94,
                       init_days: int = 20) -> np.ndarray:
    """(T, N) one-step-ahead EWMA variance: row u uses returns <= u-1 only (past-only filter)."""
    T, N = log_returns.shape
    r = np.where(return_valid, log_returns, 0.0)
    out = np.zeros((T, N))
    v = np.var(r[1:init_days + 1], axis=0) + 1e-8
    for u in range(T):
        out[u] = v
        if u >= 1:
            v = np.where(return_valid[u], lam * v + (1.0 - lam) * r[u] ** 2, v)
    return out


class FilteredHistoricalSimulation:
    """Filtered historical simulation (Barone-Adesi et al. 1999), mean-neutral.

    Past H-day blocks are de-volatilised by the EWMA vol in force when they happened, then
    re-volatilised by today's EWMA vol (ewma_lw_factors, the same as the EWMA baseline), so the
    ensemble keeps the empirical tails / cross-sectional co-movement of real paths but the vol
    level of the current regime. Each member gets a random sign: the law is symmetric (zero mean),
    matching the odd-symmetric generator. Strictly past-only (blocks end at or before t)."""

    def __init__(self, panel: MarketPanel, lookback: int = 60, horizon: int = 20, ewma_lambda: float = 0.94,
                 seed: int = 42, min_history: int = 252) -> None:
        self.panel, self.lookback, self.horizon = panel, lookback, horizon
        self.lam, self.min_history = float(ewma_lambda), int(min_history)
        self.rng = np.random.default_rng(seed)
        var = ewma_variance_path(panel.log_returns, panel.return_valid, lam=self.lam)
        self.z = np.where(panel.return_valid, panel.log_returns / np.sqrt(var), 0.0)   # standardised residuals

    def sample_ensemble(self, origin_indices: np.ndarray, num_samples: int = 32) -> torch.Tensor:
        H, N = self.horizon, self.panel.log_returns.shape[1]
        out = np.zeros((len(origin_indices), num_samples, H, N), dtype=np.float32)
        for bi, t in enumerate(origin_indices):
            t = int(t)
            std_norm, _ = ewma_lw_factors(self.panel, t, self.lookback, self.lam)    # today's vol / s_t
            lo = max(1, t - H + 1 - 5 * 252)            # last ~5 years of blocks
            starts = self.rng.integers(lo, max(lo + 1, t - H + 2), size=num_samples)
            signs = self.rng.choice([-1.0, 1.0], size=num_samples)
            mask_t = self.panel.asset_mask[t]
            for m, s in enumerate(starts):
                blk = self.z[s:s + H]
                ok = self.panel.return_valid[s:s + H]
                out[bi, m] = signs[m] * np.where(ok, blk, 0.0) * std_norm[None, :] * mask_t[None, :]
        return torch.from_numpy(out)


def ewma_term_structure_std(panel: MarketPanel, t: int, horizon: int, lookback: int = 60, ewma_lambda: float = 0.94,
                            phi: float = 0.97, lr_window: int = 504) -> np.ndarray:
    """(H, N) per-lead-day std (normalised by s_t) with GARCH-style mean reversion of variance:
    sigma^2_h = sigma^2_LR + phi^(h-1) (sigma^2_EWMA - sigma^2_LR). sigma^2_LR = variance of the last
    `lr_window` valid returns (<= t). phi=1 recovers the flat EWMA baseline. Past-only."""
    std_now, _ = ewma_lw_factors(panel, t, lookback, ewma_lambda)
    v_now = (std_now * panel.rolling_scale[t]) ** 2
    lo = max(1, t - lr_window + 1)
    r, ok = panel.log_returns[lo:t + 1], panel.return_valid[lo:t + 1]
    n = np.maximum(ok.sum(0), 1)
    v_lr = np.where(ok.sum(0) > 40, (np.where(ok, r, 0.0) ** 2).sum(0) / n, v_now)
    decay = phi ** np.arange(horizon)[:, None]
    return np.sqrt(v_lr[None] + decay * (v_now - v_lr)[None]) / panel.rolling_scale[t][None]


class MeanRevertingEWMABaseline(MultivariateEWMABaseline):
    """EWMA + Ledoit-Wolf Gaussian with a mean-reverting (GARCH-like) volatility term structure."""

    def __init__(self, panel: MarketPanel, lookback: int = 60, horizon: int = 20, ewma_lambda: float = 0.94,
                 seed: int = 42, phi: float = 0.97, lr_window: int = 504) -> None:
        super().__init__(panel, lookback=lookback, horizon=horizon, ewma_lambda=ewma_lambda, seed=seed)
        self.phi, self.lr_window = float(phi), int(lr_window)

    def sample_ensemble(self, origin_indices: np.ndarray, num_samples: int = 32) -> torch.Tensor:
        B, N, H = len(origin_indices), self.panel.log_returns.shape[1], self.horizon
        out = np.zeros((B, num_samples, H, N), dtype=np.float32)
        for bi, t in enumerate(origin_indices):
            t = int(t)
            _, chol = ewma_lw_factors(self.panel, t, self.lookback, self.ewma_lambda)
            std_h = ewma_term_structure_std(self.panel, t, H, self.lookback, self.ewma_lambda, self.phi, self.lr_window)
            z = self.rng.standard_normal(size=(num_samples, H, N))
            out[bi] = (np.einsum("mhi,ji->mhj", z, chol) * std_h[None] * self.panel.asset_mask[t][None, None]).astype(np.float32)
        return torch.from_numpy(out)
