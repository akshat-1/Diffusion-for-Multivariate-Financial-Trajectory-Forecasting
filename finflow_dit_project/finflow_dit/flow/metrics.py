"""Target-mask-aware probabilistic forecasting metrics, explicit 3-subset Factored
Variogram Score, per-horizon Ledoit-Wolf correlation error, maximum drawdown,
and stylized financial diagnostics.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.stats import kurtosis, skew
from sklearn.covariance import LedoitWolf


def _squeeze_last(t: torch.Tensor, expected_ndim: int) -> torch.Tensor:
    if t.ndim == expected_ndim + 1 and t.shape[-1] == 1:
        return t.squeeze(-1)
    return t


def unbiased_energy_score(
    ens_y: torch.Tensor,                       # (B, M, H, N) or (B, M, H, N, 1)
    true_y: torch.Tensor,                      # (B, H, N) or (B, H, N, 1)
    target_mask: Optional[torch.Tensor] = None,# (B, H, N) bool
) -> torch.Tensor:
    """Strictly proper unbiased Energy Score (denominator M*(M-1)), normalized per window
    by sqrt(D_active) where D_active is the number of valid coordinates in `target_mask`.
    """
    ens_y = _squeeze_last(ens_y, 4)
    true_y = _squeeze_last(true_y, 3)

    B, M, H, N = ens_y.shape
    if M < 2:
        raise ValueError("Unbiased Energy Score requires ensemble size M >= 2.")

    e_flat = ens_y.reshape(B, M, -1).float()
    y_flat = true_y.reshape(B, 1, -1).float()

    if target_mask is not None:
        m_flat = target_mask.reshape(B, 1, -1).to(e_flat.dtype)
        e_flat = e_flat * m_flat
        y_flat = y_flat * m_flat
        active_d = m_flat.sum(dim=-1).squeeze(-1).clamp_min(1.0)  # (B,)
        scale = active_d.sqrt()                                   # (B,)
    else:
        scale = torch.full((B,), float(H * N) ** 0.5, device=ens_y.device, dtype=torch.float32)

    term1 = torch.linalg.vector_norm(e_flat - y_flat, dim=-1).mean(dim=1) / scale
    pair_dist = torch.cdist(e_flat, e_flat, p=2) / scale[:, None, None]
    term2 = pair_dist.sum(dim=(1, 2)) / (2.0 * float(M * (M - 1)))
    return (term1 - term2).mean()


class FactoredVariogramScore:
    """Target-mask-aware explicit 3-subset Factored Variogram Score (p = 0.5):
      L_VS = sum_{s in {temp, asset, cross}} w_s * (sum_{(a,b) in S_s} m_a m_b d_p(a,b)) / sum m_a m_b
    """

    def __init__(
        self,
        horizon: int,
        num_assets: int,
        p_order: float = 0.5,
        num_cross_pairs: int = 2000,
        weights: Tuple[float, float, float] = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
        seed: int = 12345,
    ) -> None:
        self.H = horizon
        self.N = num_assets
        self.p_order = float(p_order)
        self.w_t, self.w_a, self.w_x = weights

        t1, t2 = torch.triu_indices(horizon, horizon, offset=1)
        self.t1, self.t2 = t1, t2

        a1, a2 = torch.triu_indices(num_assets, num_assets, offset=1)
        self.a1, self.a2 = a1, a2

        rng = np.random.default_rng(seed)
        max_possible = (horizon * (horizon - 1) * num_assets * (num_assets - 1)) // 2
        k_cross = min(num_cross_pairs, max(1, max_possible))
        pairs = set()
        h1_list, n1_list, h2_list, n2_list = [], [], [], []
        while len(h1_list) < k_cross:
            ch1 = int(rng.integers(0, horizon))
            ch2 = int(rng.integers(0, horizon))
            cn1 = int(rng.integers(0, num_assets))
            cn2 = int(rng.integers(0, num_assets))
            if ch1 == ch2 or cn1 == cn2:
                continue
            key = tuple(sorted(((ch1, cn1), (ch2, cn2))))
            if key not in pairs:
                pairs.add(key)
                h1_list.append(key[0][0])
                n1_list.append(key[0][1])
                h2_list.append(key[1][0])
                n2_list.append(key[1][1])

        self.ch1 = torch.tensor(h1_list, dtype=torch.long)
        self.cn1 = torch.tensor(n1_list, dtype=torch.long)
        self.ch2 = torch.tensor(h2_list, dtype=torch.long)
        self.cn2 = torch.tensor(n2_list, dtype=torch.long)

    @staticmethod
    def _masked_mean(vals: torch.Tensor, pair_mask: Optional[torch.Tensor]) -> torch.Tensor:
        if pair_mask is None:
            return vals.mean()
        pm = pair_mask.to(vals.dtype)
        return (vals * pm).sum() / pm.sum().clamp_min(1.0)

    def __call__(
        self,
        ens_y: torch.Tensor,
        true_y: torch.Tensor,
        target_mask: Optional[torch.Tensor] = None,  # (B, H, N) bool
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ens_y = _squeeze_last(ens_y, 4)
        true_y = _squeeze_last(true_y, 3)

        device = ens_y.device
        p = self.p_order
        e = ens_y.float()
        y = true_y.float()
        m = None if target_mask is None else target_mask.to(device).bool()

        # 1. Temporal subset S_temp
        t1, t2 = self.t1.to(device), self.t2.to(device)
        y_dt = (y[:, t1, :] - y[:, t2, :]).abs().pow(p)
        e_dt = (e[:, :, t1, :] - e[:, :, t2, :]).abs().pow(p).mean(dim=1)
        m_dt = None if m is None else (m[:, t1, :] & m[:, t2, :])
        vs_temp = self._masked_mean((y_dt - e_dt).pow(2), m_dt)

        # 2. Cross-asset subset S_asset
        a1, a2 = self.a1.to(device), self.a2.to(device)
        y_da = (y[:, :, a1] - y[:, :, a2]).abs().pow(p)
        e_da = (e[:, :, :, a1] - e[:, :, :, a2]).abs().pow(p).mean(dim=1)
        m_da = None if m is None else (m[:, :, a1] & m[:, :, a2])
        vs_asset = self._masked_mean((y_da - e_da).pow(2), m_da)

        # 3. Cross-time / cross-asset subset S_cross
        ch1, cn1 = self.ch1.to(device), self.cn1.to(device)
        ch2, cn2 = self.ch2.to(device), self.cn2.to(device)
        y_dx = (y[:, ch1, cn1] - y[:, ch2, cn2]).abs().pow(p)
        e_dx = (e[:, :, ch1, cn1] - e[:, :, ch2, cn2]).abs().pow(p).mean(dim=1)
        m_dx = None if m is None else (m[:, ch1, cn1] & m[:, ch2, cn2])
        vs_cross = self._masked_mean((y_dx - e_dx).pow(2), m_dx)

        total = self.w_t * vs_temp + self.w_a * vs_asset + self.w_x * vs_cross
        return total, {
            "vs_total": float(total.detach().item()),
            "vs_temp": float(vs_temp.detach().item()),
            "vs_asset": float(vs_asset.detach().item()),
            "vs_cross": float(vs_cross.detach().item()),
        }


def marginal_crps(
    ens_y: torch.Tensor,
    true_y: torch.Tensor,
    target_mask: Optional[torch.Tensor] = None,
) -> float:
    """Target-mask-aware empirical unbiased marginal CRPS."""
    ens_y = _squeeze_last(ens_y, 4)
    true_y = _squeeze_last(true_y, 3)

    e = ens_y.float()
    y = true_y.float().unsqueeze(1)
    M = e.shape[1]
    term1 = (e - y).abs().mean(dim=1)

    e_sorted, _ = torch.sort(e, dim=1)
    idx = torch.arange(M, device=e.device, dtype=torch.float32)
    weights = (2.0 * idx - float(M - 1)).view(1, M, 1, 1)
    half_pair_sum = (weights * e_sorted).sum(dim=1)
    term2 = half_pair_sum / float(M * (M - 1))
    crps_elem = term1 - term2

    if target_mask is not None:
        m = target_mask.to(e.device).float()
        return float(((crps_elem * m).sum() / m.sum().clamp_min(1.0)).item())
    return float(crps_elem.mean().item())


def interval_coverage_and_width(
    ens_y: torch.Tensor,
    true_y: torch.Tensor,
    alpha: float = 0.10,
    target_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Target-mask-aware empirical coverage and width of (1 - alpha) intervals."""
    ens_y = _squeeze_last(ens_y, 4)
    true_y = _squeeze_last(true_y, 3)

    q_lo = torch.quantile(ens_y.float(), alpha / 2.0, dim=1)
    q_hi = torch.quantile(ens_y.float(), 1.0 - alpha / 2.0, dim=1)
    y = true_y.float()
    cov_elem = ((y >= q_lo) & (y <= q_hi)).float()
    width_elem = q_hi - q_lo

    if target_mask is not None:
        m = target_mask.to(y.device).float()
        denom = m.sum().clamp_min(1.0)
        covered = float(((cov_elem * m).sum() / denom).item())
        width = float(((width_elem * m).sum() / denom).item())
    else:
        covered = float(cov_elem.mean().item())
        width = float(width_elem.mean().item())

    pct = int(round((1.0 - alpha) * 100))
    return {f"cov_{pct}": covered, f"width_{pct}": width}


def point_forecast_metrics(
    ens_y: torch.Tensor,
    true_y: torch.Tensor,
    target_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Target-mask-aware point metrics on ensemble mean and median (never best-of-M)."""
    ens_y = _squeeze_last(ens_y, 4)
    true_y = _squeeze_last(true_y, 3)

    y = true_y.float()
    mean_pred = ens_y.float().mean(dim=1)
    med_pred = ens_y.float().median(dim=1).values

    sq_err = (mean_pred - y).pow(2)
    abs_err = (mean_pred - y).abs()
    med_sq_err = (med_pred - y).pow(2)
    dir_ok = ((mean_pred > 0) == (y > 0)).float()

    if target_mask is not None:
        m = target_mask.to(y.device).float()
        denom = m.sum().clamp_min(1.0)
        mean_rmse = float(torch.sqrt((sq_err * m).sum() / denom).item())
        mean_mae = float(((abs_err * m).sum() / denom).item())
        med_rmse = float(torch.sqrt((med_sq_err * m).sum() / denom).item())
        dir_acc = float(((dir_ok * m).sum() / denom).item())
    else:
        mean_rmse = float(torch.sqrt(sq_err.mean()).item())
        mean_mae = float(abs_err.mean().item())
        med_rmse = float(torch.sqrt(med_sq_err.mean()).item())
        dir_acc = float(dir_ok.mean().item())

    return {
        "mean_rmse": mean_rmse,
        "mean_mae": mean_mae,
        "median_rmse": med_rmse,
        "dir_acc": dir_acc,
    }


def _lw_corr(mat: np.ndarray) -> np.ndarray:
    N = mat.shape[1]
    if mat.shape[0] < 3 or N < 2:
        return np.eye(N, dtype=np.float64)
    try:
        cov = LedoitWolf(assume_centered=False).fit(mat).covariance_
    except Exception:
        cov = np.cov(mat, rowvar=False) + 1e-6 * np.eye(N)
    d = np.sqrt(np.maximum(np.diag(cov), 1e-8))
    c = cov / np.outer(d, d)
    c = np.clip(c, -1.0, 1.0)
    np.fill_diagonal(c, 1.0)
    return c


def per_horizon_lw_corr_error(
    ens_y: torch.Tensor,
    true_y: torch.Tensor,
    target_mask: Optional[torch.Tensor] = None,
) -> float:
    """Target-mask-aware mean per-horizon N_active x N_active Ledoit-Wolf correlation
    Frobenius error across evaluation dates.
    """
    ens_y = _squeeze_last(ens_y, 4)
    true_y = _squeeze_last(true_y, 3)

    e_np = ens_y.detach().cpu().numpy()
    y_np = true_y.detach().cpu().numpy()
    m_np = None if target_mask is None else target_mask.detach().cpu().numpy().astype(bool)
    B_eval, M, H, N = e_np.shape

    errs = []
    for h in range(H):
        if m_np is not None:
            mh = m_np[:, h, :]  # (B_eval, N)
            # Keep assets valid across at least 50% of evaluation dates (and >= 3 dates)
            valid_assets = np.where(mh.sum(axis=0) >= max(3, int(0.5 * B_eval)))[0]
            if len(valid_assets) < 2:
                continue
            valid_dates = mh[:, valid_assets].all(axis=1)
            if valid_dates.sum() < 3:
                continue
            y_sub = y_np[np.ix_(valid_dates, [h], valid_assets)].squeeze(1)
            e_sub = e_np[valid_dates, :, h, :][:, :, valid_assets].reshape(-1, len(valid_assets))
            n_act = len(valid_assets)
        else:
            y_sub = y_np[:, h, :]
            e_sub = e_np[:, :, h, :].reshape(B_eval * M, N)
            n_act = N

        real_c = _lw_corr(y_sub)
        gen_c = _lw_corr(e_sub)
        errs.append(float(np.linalg.norm(gen_c - real_c, ord="fro") / n_act))

    return float(np.mean(errs)) if errs else 0.0


def _mean_max_drawdown(log_ret_paths: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """Mean maximum drawdown computed from cumulative log-return paths along axis -2."""
    # log_ret_paths: (..., H, N)
    cum = np.cumsum(log_ret_paths, axis=-2)
    running_max = np.maximum.accumulate(np.maximum(cum, 0.0), axis=-2)
    dd = 1.0 - np.exp(cum - running_max)  # positive drawdown fraction in [0, 1)
    max_dd = dd.max(axis=-2)              # (..., N)
    if mask is not None:
        # mask: (B, H, N) -> valid path iff all H days active (or at least 1 active day)
        path_valid = mask.any(axis=-2)    # (B, N)
        while path_valid.ndim < max_dd.ndim:
            path_valid = np.expand_dims(path_valid, axis=1)
        path_valid = np.broadcast_to(path_valid, max_dd.shape)
        vals = max_dd[path_valid]
        return float(vals.mean()) if vals.size > 0 else 0.0
    return float(max_dd.mean())


def physical_risk_metrics(
    e_np: np.ndarray,                  # (B, M, H, N) normalized ensemble returns
    y_np: np.ndarray,                  # (B, H, N) normalized realized returns
    scale_t: torch.Tensor,             # (B, N) past-only rolling scale s_{i,t}
    m_np: Optional[np.ndarray] = None, # (B, H, N) bool target mask
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Drawdown and horizon tail risk on PHYSICAL log returns r = y_norm * s_{i,t}.

    Since targets are normalized as y = r / s_{i,t} with no clipping, multiplying by
    the same past-only scale recovers the exact raw log returns.

    Returns:
      gen/real_max_drawdown_mean: mean per-path max drawdown fraction
      gen/real_var_{alpha}:       mean over (date, asset) of the alpha-quantile of the
                                  H-day cumulative log return (realized: pooled quantile)
      cum_ret_var_coverage:       fraction of realized cumulative returns below the
                                  model's per-(date, asset) VaR (target: alpha)
      gen_es_{alpha}:             mean model expected shortfall of cumulative return
    """
    s = scale_t.detach().cpu().numpy().astype(np.float64)       # (B, N)
    e_phys = e_np * s[:, None, None, :]
    y_phys = y_np * s[:, None, :]
    if m_np is not None:
        e_phys = np.where(m_np[:, None, :, :], e_phys, 0.0)
        y_phys = np.where(m_np, y_phys, 0.0)

    gen_mdd = _mean_max_drawdown(e_phys, mask=m_np)
    real_mdd = _mean_max_drawdown(y_phys, mask=m_np)

    e_cum = e_phys.sum(axis=2)                                   # (B, M, N)
    y_cum = y_phys.sum(axis=1)                                   # (B, N)
    valid = np.ones_like(y_cum, dtype=bool) if m_np is None else m_np.any(axis=1)

    var_gen = np.quantile(e_cum, alpha, axis=1)                  # (B, N)
    tail = e_cum <= var_gen[:, None, :]
    es_gen = (e_cum * tail).sum(axis=1) / np.maximum(tail.sum(axis=1), 1)

    tag = f"{int(round(alpha * 100)):02d}"
    if not valid.any():
        return {}
    return {
        "gen_max_drawdown_mean": gen_mdd,
        "real_max_drawdown_mean": real_mdd,
        f"gen_cum_var{tag}": float(var_gen[valid].mean()),
        f"real_cum_var{tag}": float(np.quantile(y_cum[valid], alpha)),
        f"gen_cum_es{tag}": float(es_gen[valid].mean()),
        f"cum_ret_var{tag}_hit_rate": float((y_cum[valid] < var_gen[valid]).mean()),
    }


def stylized_facts_and_vol_diagnostics(
    ens_y: torch.Tensor,
    true_y: torch.Tensor,
    prior_horizon_scale: Optional[torch.Tensor] = None,
    target_mask: Optional[torch.Tensor] = None,
    scale_t: Optional[torch.Tensor] = None,   # (B, N) past-only scale -> physical risk metrics
    tail_alpha: float = 0.05,
) -> Dict[str, float]:
    """Target-mask-aware financial realism diagnostics: excess kurtosis, skewness,
    squared-return ACF(1), generated-vs-realized max drawdown, volatility calibration,
    and exploratory horizon-aggregated prior-scale correlation.

    Pass `scale_t` to additionally get physical-return drawdown and H-day VaR/ES.
    """
    ens_y = _squeeze_last(ens_y, 4)
    true_y = _squeeze_last(true_y, 3)

    e_np = ens_y.detach().cpu().numpy().astype(np.float64)
    y_np = true_y.detach().cpu().numpy().astype(np.float64)
    m_np = None if target_mask is None else target_mask.detach().cpu().numpy().astype(bool)

    if m_np is not None:
        m_ens = np.broadcast_to(m_np[:, None, :, :], e_np.shape)
        y_vals = y_np[m_np]
        e_vals = e_np[m_ens]
    else:
        y_vals = y_np.ravel()
        e_vals = e_np.ravel()

    gen_kurt = float(kurtosis(e_vals, fisher=True)) if e_vals.size > 4 else 0.0
    real_kurt = float(kurtosis(y_vals, fisher=True)) if y_vals.size > 4 else 0.0
    gen_skew = float(skew(e_vals)) if e_vals.size > 4 else 0.0
    real_skew = float(skew(y_vals)) if y_vals.size > 4 else 0.0

    def _sq_acf_lag1(arr: np.ndarray, valid: Optional[np.ndarray]) -> float:
        sq = arr ** 2
        x0 = sq[..., :-1, :]
        x1 = sq[..., 1:, :]
        if valid is not None:
            pair_ok = valid[..., :-1, :] & valid[..., 1:, :]
            x0, x1 = x0[pair_ok], x1[pair_ok]
        else:
            x0, x1 = x0.ravel(), x1.ravel()
        if x0.size < 3 or x0.std() < 1e-12 or x1.std() < 1e-12:
            return 0.0
        return float(np.corrcoef(x0, x1)[0, 1])

    gen_sq_acf1 = _sq_acf_lag1(e_np, None if m_np is None else np.broadcast_to(m_np[:, None, :, :], e_np.shape))
    real_sq_acf1 = _sq_acf_lag1(y_np, m_np)

    # Volatility calibration over paths with fully valid horizons
    if m_np is not None:
        full_valid = m_np.all(axis=1)  # (B_eval, N)
        real_vol = y_np.std(axis=1)
        gen_vol = e_np.std(axis=2).mean(axis=1)
        vol_cal_mae = float(np.abs(gen_vol[full_valid] - real_vol[full_valid]).mean()) if full_valid.any() else 0.0
    else:
        full_valid = np.ones((y_np.shape[0], y_np.shape[2]), dtype=bool)
        real_vol = y_np.std(axis=1)
        gen_vol = e_np.std(axis=2).mean(axis=1)
        vol_cal_mae = float(np.abs(gen_vol - real_vol).mean())

    # Legacy normalized-unit drawdown proxy (kept only for comparability with v4.3.1
    # benchmark JSONs; NOT a physical quantity). Physical metrics are below.
    gen_mdd = _mean_max_drawdown(e_np * 0.01, mask=m_np)
    real_mdd = _mean_max_drawdown(y_np * 0.01, mask=m_np)

    out = {
        "gen_excess_kurtosis": gen_kurt,
        "real_excess_kurtosis": real_kurt,
        "gen_skew": gen_skew,
        "real_skew": real_skew,
        "gen_sq_acf1": gen_sq_acf1,
        "real_sq_acf1": real_sq_acf1,
        "gen_vol_cal_mae": vol_cal_mae,
        "gen_norm_max_drawdown_mean": gen_mdd,
        "real_norm_max_drawdown_mean": real_mdd,
    }

    if scale_t is not None:
        out.update(physical_risk_metrics(e_np, y_np, scale_t, m_np, alpha=tail_alpha))

    if prior_horizon_scale is not None:
        p_np = prior_horizon_scale.detach().cpu().numpy().astype(np.float64)
        p_v = p_np[full_valid]
        r_v = real_vol[full_valid]
        if p_v.size > 2 and p_v.std() > 1e-12 and r_v.std() > 1e-12:
            out["exploratory_prior_vol_corr"] = float(np.corrcoef(p_v, r_v)[0, 1])
        else:
            out["exploratory_prior_vol_corr"] = 0.0

    return out


def ensemble_forecast_metrics(
    ens_y: torch.Tensor,                         # (B, M, H, N[, 1]) normalized ensemble
    true_y: torch.Tensor,                        # (B, H, N[, 1]) normalized realized
    variogram_fn: "FactoredVariogramScore",
    target_mask: Optional[torch.Tensor] = None,  # (B, H, N) bool
    scale_t: Optional[torch.Tensor] = None,      # (B, N) -> physical drawdown / VaR
) -> Dict[str, float]:
    """Full proper-score + calibration + realism bundle used by every stage."""
    es = float(unbiased_energy_score(ens_y, true_y, target_mask=target_mask).item())
    _, vs_dict = variogram_fn(ens_y, true_y, target_mask=target_mask)
    out = {
        "energy_score": es,
        "crps": marginal_crps(ens_y, true_y, target_mask=target_mask),
        "lw_corr_fro_err": per_horizon_lw_corr_error(ens_y, true_y, target_mask=target_mask),
    }
    out.update(vs_dict)
    out.update(interval_coverage_and_width(ens_y, true_y, alpha=0.10, target_mask=target_mask))
    out.update(interval_coverage_and_width(ens_y, true_y, alpha=0.50, target_mask=target_mask))
    out.update(point_forecast_metrics(ens_y, true_y, target_mask=target_mask))
    out.update(stylized_facts_and_vol_diagnostics(ens_y, true_y, target_mask=target_mask, scale_t=scale_t))
    return out
