"""Synthetic factor-GARCH market with an exact conditional oracle.

Same dynamics as `generate_synthetic_market_data` (GARCH(1,1) market factor with t(6) shocks
and rare variance jumps, t(7) sector factors, t(6) idiosyncratic shocks scaled by market vol),
but split into fixed *market parameters* (param_seed) and *shock paths* (path_seed), with the
filter state (mkt_var, mkt_ret) recorded. Given the state at origin t, `oracle_futures`
simulates the true conditional distribution of the next H log returns, so any forecaster can
be compared to the Bayes-optimal ensemble (spread-skill = 1, minimal expected ES).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd


@dataclass
class FactorGarchMarket:
    num_assets: int = 50
    num_sectors: int = 8
    param_seed: int = 0
    omega: float = 1e-6
    alpha: float = 0.08
    beta: float = 0.89
    jump_prob: float = 0.008
    jump_mult: float = 3.5
    drift: float = 0.0002
    sec_scale: float = 0.006

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.param_seed)
        self.sector_ids = np.arange(self.num_assets, dtype=np.int64) % self.num_sectors
        self.beta_mkt = rng.uniform(0.5, 1.3, size=self.num_assets)
        self.beta_sec = rng.uniform(0.3, 0.8, size=self.num_assets)
        self.idio_scale = rng.uniform(0.006, 0.014, size=self.num_assets)
        self.init_prices = rng.uniform(100.0, 2000.0, size=self.num_assets)
        self.base_vol = rng.uniform(5e5, 5e6, size=self.num_assets)

    # ------------------------------------------------------------------ shocks
    @staticmethod
    def _t(rng, df, size):
        return rng.standard_t(df=df, size=size) / np.sqrt(df / (df - 2.0))

    def _step(self, rng, var_prev, ret_prev, n):
        """One day for n parallel paths. Returns (var, mkt_ret, asset_returns (n, N))."""
        var = self.omega + self.alpha * ret_prev ** 2 + self.beta * var_prev
        var = np.where(rng.random(n) < self.jump_prob, var * self.jump_mult, var)
        mret = self.drift + np.sqrt(var) * self._t(rng, 6, n)
        sec = self.sec_scale * self._t(rng, 7, (n, self.num_sectors))
        idio = self._t(rng, 6, (n, self.num_assets))
        r = (self.beta_mkt[None] * mret[:, None] + self.beta_sec[None] * sec[:, self.sector_ids]
             + self.idio_scale[None] * np.sqrt(var / 0.01 ** 2)[:, None] * idio)
        return var, mret, r

    # ------------------------------------------------------------------ simulation
    def simulate(self, num_days: int, path_seed: int) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(10_000 + path_seed)
        N = self.num_assets
        mkt_var = np.zeros(num_days)
        mkt_ret = np.zeros(num_days)
        returns = np.zeros((num_days, N))
        mkt_var[0] = 0.01 ** 2
        # vectorise over days is impossible (recursion); per-day loop over scalar state
        for t in range(1, num_days):
            v, m, r = self._step(rng, mkt_var[t - 1:t], mkt_ret[t - 1:t], 1)
            mkt_var[t], mkt_ret[t], returns[t] = v[0], m[0], r[0]

        close = self.init_prices * np.exp(np.cumsum(returns, axis=0))
        open_gap = rng.normal(0.0, 0.003, size=(num_days, N))
        open_p = np.vstack([self.init_prices[None, :], close[:-1] * np.exp(open_gap[1:])])
        spread = np.abs(rng.normal(0.006, 0.004, size=(num_days, N))) + np.abs(returns) * 0.4
        high = np.maximum(open_p, close) * np.exp(spread)
        low = np.minimum(open_p, close) * np.exp(-spread)
        volumes = self.base_vol[None, :] * np.exp(rng.normal(0.0, 0.35, size=(num_days, N)) + 8.0 * np.abs(returns))
        return_valid = np.zeros((num_days, N), dtype=bool)
        return_valid[1:] = True
        return {
            # numpy business days (no pandas ns-timestamp limit: 200k days runs past year 2262)
            "dates": np.busday_offset("1990-01-01", np.arange(num_days), roll="forward").astype(str),
            "open": open_p, "high": high, "low": low, "close": close, "volume": volumes,
            "sector_ids": self.sector_ids.copy(),
            "asset_mask": np.ones((num_days, N), dtype=bool), "return_valid": return_valid,
            # oracle state (not seen by any model)
            "mkt_var": mkt_var, "mkt_ret": mkt_ret, "true_returns": returns,
        }

    def oracle_futures(self, mkt_var_t: float, mkt_ret_t: float, horizon: int, num_samples: int,
                       seed: int) -> np.ndarray:
        """(M, H, N) draws of log returns for days t+1..t+H from the TRUE conditional law."""
        rng = np.random.default_rng(seed)
        v = np.full(num_samples, mkt_var_t)
        m = np.full(num_samples, mkt_ret_t)
        out = np.zeros((num_samples, horizon, self.num_assets))
        for h in range(horizon):
            v, m, out[:, h] = self._step(rng, v, m, num_samples)
        return out
