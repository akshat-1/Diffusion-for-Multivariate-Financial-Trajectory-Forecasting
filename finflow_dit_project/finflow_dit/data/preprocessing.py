"""Leakage-safe financial preprocessing, calibration-prefix volatility floors,
12 compact past-only features, strict causal missing-data handling (no bfill),
explicit return_valid masks, and shrinkage correlation graph construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


@dataclass
class MarketPanel:
    """Container for raw OHLCV data, strictly past-only engineered features,
    price availability mask (`asset_mask`), and return validity mask (`return_valid`).
    """

    dates: np.ndarray              # (T,) string or datetime64
    open_prices: np.ndarray        # (T, N)
    high_prices: np.ndarray        # (T, N)
    low_prices: np.ndarray         # (T, N)
    close_prices: np.ndarray       # (T, N) adjusted close
    volumes: np.ndarray            # (T, N)
    sector_ids: np.ndarray         # (N,) int64
    asset_mask: np.ndarray         # (T, N) bool, True iff valid positive close observed on date t
    return_valid: np.ndarray       # (T, N) bool, True iff both close[t] and close[t-1] genuinely observed
    log_returns: np.ndarray        # (T, N) float32 (0.0 where return_valid is False)
    rolling_scale: np.ndarray      # (T, N) float32, strictly past-only s_{i,t}
    vol_floor: np.ndarray          # (N,) float32, fitted strictly on calibration prefix
    features: np.ndarray           # (T, N, 12) float32
    tickers: Optional[np.ndarray] = None  # (N,) asset-axis labels when loaded from CSV


def generate_synthetic_market_data(
    num_days: int = 1200,
    num_assets: int = 15,
    num_sectors: int = 4,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Generate realistic multivariate OHLCV data with factor correlation,
    GARCH-like volatility clustering, and heavy-tailed shocks for testing.
    """
    rng = np.random.default_rng(seed)
    sector_ids = np.arange(num_assets, dtype=np.int64) % num_sectors

    beta_mkt = rng.uniform(0.5, 1.3, size=num_assets)
    beta_sec = rng.uniform(0.3, 0.8, size=num_assets)
    idio_scale = rng.uniform(0.006, 0.014, size=num_assets)

    mkt_var = np.zeros(num_days, dtype=np.float64)
    mkt_var[0] = 0.01**2
    mkt_ret = np.zeros(num_days, dtype=np.float64)
    sec_ret = np.zeros((num_days, num_sectors), dtype=np.float64)
    returns = np.zeros((num_days, num_assets), dtype=np.float64)

    for t in range(1, num_days):
        z_mkt = rng.standard_t(df=6) / np.sqrt(6.0 / 4.0)
        mkt_var[t] = 1e-6 + 0.08 * (mkt_ret[t - 1] ** 2) + 0.89 * mkt_var[t - 1]
        if rng.random() < 0.008:
            mkt_var[t] *= 3.5
        mkt_ret[t] = 0.0002 + np.sqrt(mkt_var[t]) * z_mkt

        z_sec = rng.standard_t(df=7, size=num_sectors) / np.sqrt(7.0 / 5.0)
        sec_ret[t] = 0.006 * z_sec

        z_idio = rng.standard_t(df=6, size=num_assets) / np.sqrt(6.0 / 4.0)
        returns[t] = (
            beta_mkt * mkt_ret[t]
            + beta_sec * sec_ret[t, sector_ids]
            + idio_scale * np.sqrt(mkt_var[t] / (0.01**2)) * z_idio
        )

    init_prices = rng.uniform(100.0, 2000.0, size=num_assets)
    close = init_prices * np.exp(np.cumsum(returns, axis=0))
    open_gap = rng.normal(0.0, 0.003, size=(num_days, num_assets))
    open_p = np.vstack([init_prices[None, :], close[:-1] * np.exp(open_gap[1:])])
    intraday_spread = np.abs(rng.normal(0.006, 0.004, size=(num_days, num_assets))) + np.abs(returns) * 0.4
    high = np.maximum(open_p, close) * np.exp(intraday_spread)
    low = np.minimum(open_p, close) * np.exp(-intraday_spread)

    base_vol = rng.uniform(5e5, 5e6, size=num_assets)
    vol_noise = np.exp(rng.normal(0.0, 0.35, size=(num_days, num_assets)) + 8.0 * np.abs(returns))
    volumes = base_vol[None, :] * vol_noise

    dates = pd.bdate_range("2015-01-01", periods=num_days).strftime("%Y-%m-%d").to_numpy()
    asset_mask = np.ones((num_days, num_assets), dtype=bool)
    return_valid = np.zeros((num_days, num_assets), dtype=bool)
    return_valid[1:] = True

    return {
        "dates": dates,
        "open": open_p.astype(np.float64),
        "high": high.astype(np.float64),
        "low": low.astype(np.float64),
        "close": close.astype(np.float64),
        "volume": volumes.astype(np.float64),
        "sector_ids": sector_ids,
        "asset_mask": asset_mask,
        "return_valid": return_valid,
    }


def load_market_panel_from_csv(
    csv_path: str,
    tickers: Optional[Sequence[str]] = None,
    sector_map: Optional[Dict[str, int]] = None,
) -> Dict[str, np.ndarray]:
    """Load multi-asset daily split/dividend-adjusted OHLCV from a long-format CSV
    with STRICT causal missing-data handling (zero backward-filling).

    Expected columns: date, ticker, sector_id, open, high, low, close, volume
    Note: All OHLC columns must be consistently adjusted for splits and corporate actions.
    Missing observations are preserved as NaN and tracked explicitly via `asset_mask`
    and `return_valid` so suspended or delisted days never become fabricated zero returns.
    """
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "ticker"])

    # `tickers` pins the asset axis to a trained model's universe/order (live inference):
    # tickers absent from the CSV become all-NaN columns -> inactive via asset_mask.
    tickers = sorted(df["ticker"].unique()) if tickers is None else list(tickers)
    dates = np.sort(df["date"].unique())

    def _pivot(col: str) -> np.ndarray:
        piv = df.pivot(index="date", columns="ticker", values=col).reindex(index=dates, columns=tickers)
        return piv.to_numpy(dtype=np.float64)

    close_raw = _pivot("close")
    open_raw = _pivot("open")
    high_raw = _pivot("high")
    low_raw = _pivot("low")
    volume_raw = _pivot("volume")

    # Strict observation availability: NO bfill() anywhere
    price_valid = np.isfinite(close_raw) & (close_raw > 0.0)
    return_valid = np.zeros_like(price_valid, dtype=bool)
    return_valid[1:] = price_valid[1:] & price_valid[:-1]

    # Fixed-sector approximation documented explicitly; uses first observed non-null sector per ticker
    csv_sectors = df.dropna(subset=["sector_id"]).groupby("ticker")["sector_id"].first().to_dict()
    merged = dict(csv_sectors)
    if sector_map:
        merged.update(sector_map)
    missing = [tk for tk in tickers if tk not in merged]
    if missing:
        raise ValueError(f"No sector_id for tickers {missing}; pass sector_map.")
    sector_ids = np.array([int(merged[tk]) for tk in tickers], dtype=np.int64)

    return {
        "dates": pd.to_datetime(dates).strftime("%Y-%m-%d").to_numpy(),
        "open": open_raw,
        "high": high_raw,
        "low": low_raw,
        "close": close_raw,
        "volume": volume_raw,
        "sector_ids": sector_ids,
        "tickers": np.array(tickers),
        "asset_mask": price_valid,
        "return_valid": return_valid,
    }


FEATURE_NAMES = (
    "log_ret",
    "norm_ret",
    "hl_range",
    "oc_ret",
    "vol_chg",
    "rolling_scale",
    "down_vol",
    "mom_5",
    "mom_20",
    "mom_60",
    "universe_mean_ret",
    "sector_mean_ret",
)


def compute_past_only_features(
    raw_data: Dict[str, np.ndarray],
    cal_prefix_days: int = 252,
    vol_window: int = 20,
    vol_floor_percentile: float = 5.0,
    eps: float = 1e-6,
) -> MarketPanel:
    """Compute strictly past-only returns, calibration-prefix volatility floor s_min,
    rolling scale s_{i,t}, and 12 compact causal financial features per asset.

    Guaranteed causal invariant:
      Perturbing raw_data strictly after date t leaves vol_floor, features[:t+1],
      log_returns[:t+1], return_valid[:t+1], and rolling_scale[:t+1] unchanged
      by identically 0.0 for all t >= cal_prefix_days.
    """
    open_raw = np.asarray(raw_data["open"], dtype=np.float64)
    high_raw = np.asarray(raw_data["high"], dtype=np.float64)
    low_raw = np.asarray(raw_data["low"], dtype=np.float64)
    close_raw = np.asarray(raw_data["close"], dtype=np.float64)
    vol_raw = np.asarray(raw_data["volume"], dtype=np.float64)
    sector_ids = np.asarray(raw_data["sector_ids"], dtype=np.int64)
    dates = np.asarray(raw_data["dates"])

    T, N = close_raw.shape
    if cal_prefix_days <= vol_window:
        raise ValueError(f"cal_prefix_days ({cal_prefix_days}) must exceed vol_window ({vol_window}).")
    if cal_prefix_days >= T:
        raise ValueError(f"cal_prefix_days ({cal_prefix_days}) must be less than total days ({T}).")

    # Derive strict observation validity masks (honoring explicit masks if passed)
    price_valid = np.isfinite(close_raw) & (close_raw > 0.0)
    if "asset_mask" in raw_data and raw_data["asset_mask"] is not None:
        price_valid = price_valid & np.asarray(raw_data["asset_mask"], dtype=bool)

    return_valid = np.zeros((T, N), dtype=bool)
    return_valid[1:] = price_valid[1:] & price_valid[:-1]
    if "return_valid" in raw_data and raw_data["return_valid"] is not None:
        return_valid = return_valid & np.asarray(raw_data["return_valid"], dtype=bool)

    # 1. Adjusted daily log returns: computed ONLY where both consecutive closes are genuinely valid
    log_ret = np.zeros((T, N), dtype=np.float64)
    safe_c_curr = np.where(return_valid[1:], close_raw[1:], 1.0)
    safe_c_prev = np.where(return_valid[1:], close_raw[:-1], 1.0)
    log_ret[1:] = np.where(return_valid[1:], np.log(safe_c_curr / safe_c_prev), 0.0)

    # 2. Past-only rolling volatility s_{i,t} computed strictly over VALID returns in [t-W+1, ..., t]
    raw_vol = np.full((T, N), np.nan, dtype=np.float64)
    down_vol = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        start = max(0, t - vol_window + 1)
        win_r = log_ret[start : t + 1]       # (w_len, N)
        win_m = return_valid[start : t + 1]  # (w_len, N) bool
        cnt = win_m.sum(axis=0)              # (N,)

        has_two = cnt >= 2
        if np.any(has_two):
            m_f = win_m[:, has_two].astype(np.float64)
            r_v = win_r[:, has_two] * m_f
            c_v = cnt[has_two].astype(np.float64)
            mean_w = r_v.sum(axis=0, keepdims=True) / c_v[None, :]
            sq_diff = ((win_r[:, has_two] - mean_w) ** 2) * m_f
            var_w = sq_diff.sum(axis=0) / np.maximum(c_v - 1.0, 1.0)
            raw_vol[t, has_two] = np.sqrt(var_w + eps)

            neg_sq = (np.minimum(win_r[:, has_two], 0.0) ** 2) * m_f
            down_vol[t, has_two] = np.sqrt(neg_sq.sum(axis=0) / c_v + eps)

        # Fallback for assets with < 2 valid returns in window: carry forward strictly past raw_vol
        need_fb = ~has_two
        if t > 0 and np.any(need_fb):
            raw_vol[t, need_fb] = raw_vol[t - 1, need_fb]
            down_vol[t, need_fb] = down_vol[t - 1, need_fb]

    # 3. Frozen per-asset volatility floor fitted STRICTLY on read-only calibration prefix
    cal_slice = raw_vol[vol_window:cal_prefix_days]  # strictly indices < cal_prefix_days
    vol_floor = np.full(N, np.sqrt(eps), dtype=np.float64)
    for i in range(N):
        valid_cal = cal_slice[:, i]
        valid_cal = valid_cal[np.isfinite(valid_cal)]
        if len(valid_cal) > 0:
            vol_floor[i] = max(float(np.percentile(valid_cal, vol_floor_percentile)), np.sqrt(eps))
        else:
            # Cross-sectional calibration-prefix fallback (still strictly < cal_prefix_days)
            all_cal = cal_slice[np.isfinite(cal_slice)]
            vol_floor[i] = max(
                float(np.percentile(all_cal, vol_floor_percentile)) if len(all_cal) > 0 else np.sqrt(eps),
                np.sqrt(eps),
            )

    rolling_scale = np.where(
        np.isfinite(raw_vol), np.maximum(vol_floor[None, :], raw_vol), vol_floor[None, :]
    )

    # 4. Normalized historical returns (0.0 where return_valid is False)
    norm_ret = np.where(return_valid, log_ret / rolling_scale, 0.0)

    # 5. Price range, open-close, volume change (strictly gated by valid individual OHLCV fields, NO bfill)
    hl_valid = price_valid & np.isfinite(high_raw) & np.isfinite(low_raw) & (high_raw > 0.0) & (low_raw > 0.0)
    hl_range = np.where(
        hl_valid,
        np.log(np.where(hl_valid, high_raw, 1.0) / np.where(hl_valid, low_raw, 1.0)),
        0.0,
    )

    oc_valid = price_valid & np.isfinite(open_raw) & (open_raw > 0.0)
    oc_ret = np.where(
        oc_valid,
        np.log(np.where(oc_valid, close_raw, 1.0) / np.where(oc_valid, open_raw, 1.0)),
        0.0,
    )

    vol_ok = price_valid & np.isfinite(vol_raw) & (vol_raw >= 0.0)
    vol_chg = np.zeros((T, N), dtype=np.float64)
    vol_pair_ok = vol_ok[1:] & vol_ok[:-1]
    v_curr = np.where(vol_pair_ok, vol_raw[1:], 0.0)
    v_prev = np.where(vol_pair_ok, vol_raw[:-1], 0.0)
    vol_chg[1:] = np.where(vol_pair_ok, np.log((v_curr + 1.0) / (v_prev + 1.0)), 0.0)

    # 6. Past-only multi-horizon cumulative log returns over valid returns (5d, 20d, 60d)
    def _cum_mom(window: int) -> np.ndarray:
        out = np.zeros((T, N), dtype=np.float64)
        cs = np.cumsum(log_ret, axis=0)
        out[:window] = cs[:window]
        out[window:] = cs[window:] - cs[:-window]
        return out

    mom_5 = _cum_mom(5)
    mom_20 = _cum_mom(20)
    mom_60 = _cum_mom(60)

    # 7. Equal-weighted UNIVERSE-mean return over return_valid assets (feature #11).
    #    NOTE: this is NOT the cap-weighted broad index (e.g. ^NSEI); it is the
    #    equal-weighted mean of the modeled universe. Ingest the real index as a
    #    separate macro feature if needed.
    rm_f = return_valid.astype(np.float64)
    univ_denom = np.maximum(rm_f.sum(axis=1, keepdims=True), 1.0)
    universe_mean_ret_1d = (log_ret * rm_f).sum(axis=1, keepdims=True) / univ_denom
    universe_mean_ret = np.broadcast_to(universe_mean_ret_1d, (T, N)).copy()

    sec_ret = np.zeros((T, N), dtype=np.float64)
    for sec in np.unique(sector_ids):
        idx = np.where(sector_ids == sec)[0]
        sec_m = rm_f[:, idx]
        denom = np.maximum(sec_m.sum(axis=1, keepdims=True), 1.0)
        s_avg = (log_ret[:, idx] * sec_m).sum(axis=1, keepdims=True) / denom
        sec_ret[:, idx] = s_avg

    features = np.stack(
        [
            log_ret,
            norm_ret,
            hl_range,
            oc_ret,
            vol_chg,
            rolling_scale,
            down_vol,
            mom_5,
            mom_20,
            mom_60,
            universe_mean_ret,
            sec_ret,
        ],
        axis=-1,
    )
    # Zero out features for inactive assets at date t
    features = features * price_valid[:, :, None]

    # Store clean past-only forward-filled OHLCV copies solely for non-NaN numeric storage
    # (all active/valid semantics are governed strictly by price_valid & return_valid; NO bfill)
    def _causal_store(arr: np.ndarray) -> np.ndarray:
        return pd.DataFrame(arr).ffill().fillna(0.0).to_numpy(dtype=np.float32)

    return MarketPanel(
        dates=dates,
        open_prices=_causal_store(open_raw),
        high_prices=_causal_store(high_raw),
        low_prices=_causal_store(low_raw),
        close_prices=_causal_store(close_raw),
        volumes=_causal_store(np.where(np.isfinite(vol_raw), np.maximum(vol_raw, 0.0), np.nan)),
        sector_ids=sector_ids,
        asset_mask=price_valid,
        return_valid=return_valid,
        log_returns=log_ret.astype(np.float32),
        rolling_scale=rolling_scale.astype(np.float32),
        vol_floor=vol_floor.astype(np.float32),
        features=features.astype(np.float32),
        tickers=None if raw_data.get("tickers") is None else np.asarray(raw_data["tickers"]),
    )


def compute_shrinkage_corr_matrix(
    returns_window: np.ndarray,
    asset_mask: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    min_valid_obs: int = 10,
    eps: float = 1e-8,
) -> np.ndarray:
    """Compute a well-conditioned N x N Ledoit-Wolf shrinkage correlation matrix
    strictly from a historical (L, N) returns window, honoring asset_mask (N,)
    and optional per-day return validity mask `valid_mask` (L, N).
    """
    L, N = returns_window.shape
    active = np.ones(N, dtype=bool) if asset_mask is None else np.asarray(asset_mask, dtype=bool).copy()

    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        active = active & (vm.sum(axis=0) >= min(min_valid_obs, L))

    corr = np.eye(N, dtype=np.float32)
    act_idx = np.where(active)[0]
    if len(act_idx) < 2 or L < 3:
        return corr

    sub = np.asarray(returns_window[:, act_idx], dtype=np.float64)
    if valid_mask is not None:
        sub_vm = np.asarray(valid_mask[:, act_idx], dtype=bool)
        # Keep rows where all active assets have valid returns if sufficient, else mean-impute missing entries
        complete_rows = sub_vm.all(axis=1)
        if complete_rows.sum() >= min(min_valid_obs, L):
            sub = sub[complete_rows]
        else:
            col_means = np.sum(sub * sub_vm, axis=0) / np.maximum(sub_vm.sum(axis=0), 1)
            sub = np.where(sub_vm, sub, col_means[None, :])

    stds = sub.std(axis=0)
    valid_local = stds > eps
    if valid_local.sum() < 2:
        return corr

    sub_valid = sub[:, valid_local]
    try:
        lw = LedoitWolf(assume_centered=False).fit(sub_valid)
        cov = lw.covariance_
    except Exception:
        cov = np.cov(sub_valid, rowvar=False) + eps * np.eye(sub_valid.shape[1])

    diag = np.sqrt(np.maximum(np.diag(cov), eps))
    sub_corr = cov / np.outer(diag, diag)
    sub_corr = np.clip(sub_corr, -1.0, 1.0)
    np.fill_diagonal(sub_corr, 1.0)

    final_idx = act_idx[valid_local]
    corr[np.ix_(final_idx, final_idx)] = sub_corr.astype(np.float32)
    return corr
