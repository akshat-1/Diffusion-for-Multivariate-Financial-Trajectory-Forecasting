"""Prospective (live) forecast verification: an append-only forecast ledger, scoring of matured
or partially matured forecasts against realized returns, and Diebold-Mariano comparison.

Design rules (no trading, verification only):
  * A forecast is written ONCE per (model_id, origin_date) and never overwritten, with the
    checkpoint SHA-256 and a SHA-256 of the exact input window -> pre-registered predictions.
  * Every forecast stores the classical baselines (Historical Block Bootstrap, Multivariate
    EWMA) drawn from the same origin, so "does the model beat naive?" is answered per date.
  * Scores are DERIVED data: recomputed from the ledger + latest prices on every run.
  * Partially realized horizons are scored with the same target-mask-aware metrics
    (realized days only); a forecast is "final" once all H days are realized.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from scipy.stats import norm

from finflow_dit.calibration import rank_pit
from finflow_dit.data.preprocessing import MarketPanel
from finflow_dit.flow.metrics import (
    FactoredVariogramScore,
    interval_coverage_and_width,
    marginal_crps,
    unbiased_energy_score,
)

ENSEMBLE_KEYS = ("model", "model_raw", "bootstrap", "ewma")   # model_raw: pre-calibration, if stored


def window_sha256(panel: MarketPanel, t: int, lookback: int) -> str:
    """Fingerprint of every input the model sees for origin t (features, returns, masks, prices)."""
    h = hashlib.sha256()
    sl = slice(t - lookback + 1, t + 1)
    for arr in (panel.features[sl], panel.log_returns[sl], panel.asset_mask[sl], panel.return_valid[sl],
                panel.rolling_scale[t], panel.close_prices[t], panel.sector_ids):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def origin_seed(origin_date: str, salt: int = 0) -> int:
    return int(hashlib.sha256(f"{origin_date}|{salt}".encode()).hexdigest()[:8], 16)


# =============================================================================
# Ledger
# =============================================================================


@dataclass
class Ledger:
    root: str

    def forecast_path(self, model_id: str, origin_date: str) -> str:
        return os.path.join(self.root, "forecasts", model_id, f"{origin_date}.npz")

    def exists(self, model_id: str, origin_date: str) -> bool:
        return os.path.isfile(self.forecast_path(model_id, origin_date))

    def write(
        self,
        model_id: str,
        origin_date: str,
        ensembles: Dict[str, np.ndarray],     # key -> (M, H, N) normalized
        scale_t: np.ndarray,
        last_price: np.ndarray,
        asset_mask: np.ndarray,
        tickers: Sequence[str],
        meta: Dict[str, Any],
        summary: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Write-once. Raises FileExistsError rather than overwrite a registered forecast."""
        path = self.forecast_path(model_id, origin_date)
        if os.path.exists(path):
            raise FileExistsError(f"Forecast already registered: {path}")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        meta = dict(meta, model_id=model_id, origin_date=origin_date,
                    created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        tmp = path + ".tmp.npz"
        np.savez_compressed(
            tmp,
            **{f"ens_{k}": v.astype(np.float32) for k, v in ensembles.items()},
            scale_t=scale_t.astype(np.float32), last_price=last_price.astype(np.float64),
            asset_mask=asset_mask.astype(bool), tickers=np.asarray(tickers),
            meta=np.asarray(json.dumps(meta)),
        )
        os.replace(tmp, path)
        if summary is not None:
            with open(path[:-4] + ".summary.json", "w") as f:
                json.dump({"meta": meta, "assets": summary}, f, indent=2)
        with open(os.path.join(self.root, "index.jsonl"), "a") as f:
            f.write(json.dumps({"model_id": model_id, "origin_date": origin_date, "path": path,
                                "created_utc": meta["created_utc"]}) + "\n")
        return path

    def records(self) -> List[Dict[str, Any]]:
        out = []
        base = os.path.join(self.root, "forecasts")
        if not os.path.isdir(base):
            return out
        for model_id in sorted(os.listdir(base)):
            for fn in sorted(os.listdir(os.path.join(base, model_id))):
                if fn.endswith(".npz") and not fn.endswith(".tmp.npz"):
                    out.append({"model_id": model_id, "origin_date": fn[:-4],
                                "path": os.path.join(base, model_id, fn)})
        return out

    @staticmethod
    def load(path: str) -> Dict[str, Any]:
        z = np.load(path, allow_pickle=False)
        rec = {k: z[k] for k in z.files}
        rec["meta"] = json.loads(str(rec["meta"]))
        return rec


# =============================================================================
# Scoring
# =============================================================================


def realized_targets(panel: MarketPanel, origin_date: str, horizon: int, scale_t: np.ndarray,
                     asset_mask: np.ndarray, cols: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """Realized normalized returns for days t+1..t+H that exist in `panel` (rest masked).
    cols (N_ledger,): panel column for each ledger asset, -1 = absent from the latest panel (masked)."""
    dates = [str(d)[:10] for d in panel.dates]
    if origin_date not in dates:
        raise KeyError(f"Origin {origin_date} not found in the latest panel.")
    t = dates.index(origin_date)
    h_avail = int(max(0, min(horizon, len(dates) - 1 - t)))
    N = panel.log_returns.shape[1] if cols is None else len(cols)      # ledger asset axis
    y = np.zeros((horizon, N), dtype=np.float64)
    m = np.zeros((horizon, N), dtype=bool)
    if h_avail > 0:
        raw = panel.log_returns[t + 1: t + 1 + h_avail].astype(np.float64)
        rv = panel.return_valid[t + 1: t + 1 + h_avail]
        if cols is not None:
            present = cols >= 0
            raw = np.where(present[None], raw[:, np.maximum(cols, 0)], 0.0)
            rv = np.where(present[None], rv[:, np.maximum(cols, 0)], False)
        valid = rv & asset_mask[None, :].astype(bool)
        y[:h_avail] = np.where(valid, raw / scale_t[None, :], 0.0)
        m[:h_avail] = valid
    return {"y_norm": y, "mask": m, "h_realized": h_avail,
            "realized_dates": dates[t + 1: t + 1 + h_avail]}


def score_ensemble(ens: np.ndarray, y: np.ndarray, mask: np.ndarray, scale_t: np.ndarray,
                   variogram_fn: Optional[FactoredVariogramScore], h_realized: int) -> Dict[str, float]:
    """Mask-aware proper scores for one origin + physical cumulative-return tail checks."""
    if h_realized == 0 or not mask.any():
        return {}
    E = torch.from_numpy(ens[None].astype(np.float32))
    Y = torch.from_numpy(y[None].astype(np.float32))
    M = torch.from_numpy(mask[None])
    out = {
        "energy_score": float(unbiased_energy_score(E, Y, target_mask=M).item()),
        "crps": float(marginal_crps(E, Y, target_mask=M)),
    }
    out.update(interval_coverage_and_width(E, Y, alpha=0.10, target_mask=M))
    out.update(interval_coverage_and_width(E, Y, alpha=0.50, target_mask=M))
    # Ensemble-size-independent calibration: randomized rank PIT over realized coordinates
    pit = rank_pit(E, Y, torch.Generator().manual_seed(0))[M]
    out["pit_cov90"] = float(((pit > 0.05) & (pit < 0.95)).float().mean())
    out["pit_mean"] = float(pit.mean())
    if variogram_fn is not None and h_realized >= 2:
        _, vs = variogram_fn(E, Y, target_mask=M)
        out["vs_total"] = float(vs["vs_total"])

    # Cumulative physical return over the realized days, per active asset
    h = h_realized
    act = mask[:h].all(axis=0)
    if act.any():
        cum_ens = (ens[:, :h, :] * scale_t[None, None, :]).sum(axis=1)[:, act]     # (M, n_act)
        cum_real = (y[:h, :] * scale_t[None, :]).sum(axis=0)[act]                  # (n_act,)
        var05 = np.quantile(cum_ens, 0.05, axis=0)
        pit = (cum_ens <= cum_real[None, :]).mean(axis=0)
        out.update({
            "cum_var05_hit_rate": float((cum_real < var05).mean()),
            "cum_pit_mean": float(pit.mean()),
            "cum_direction_acc": float((np.sign(np.median(cum_ens, axis=0)) == np.sign(cum_real)).mean()),
            "n_assets_scored": int(act.sum()),
        })
    return out


def score_ledger(ledger: Ledger, panel: MarketPanel, horizon: int,
                 align_by_ticker: bool = False) -> List[Dict[str, Any]]:
    """align_by_ticker=False (NIFTY: fixed trained universe) fails loudly on any ticker-order change;
    True (cross-market universes, whose membership can drift between downloads) maps by name."""
    rows = []
    vs_cache: Dict[int, FactoredVariogramScore] = {}
    for r in ledger.records():
        rec = Ledger.load(r["path"])
        tick = [str(x) for x in rec["tickers"]]
        cols = None
        if panel.tickers is not None and [str(x) for x in panel.tickers] != tick:
            if not align_by_ticker:
                raise ValueError(f"Ticker order mismatch between ledger ({r['path']}) and latest panel.")
            pos = {str(x): i for i, x in enumerate(panel.tickers)}
            cols = np.array([pos.get(tk, -1) for tk in tick])     # universe drift: align by name
        tgt = realized_targets(panel, r["origin_date"], horizon, rec["scale_t"].astype(np.float64), rec["asset_mask"],
                               cols=cols)
        N = len(tick)
        if N not in vs_cache:
            vs_cache[N] = FactoredVariogramScore(horizon=horizon, num_assets=N, seed=0)
        row = {"model_id": r["model_id"], "origin_date": r["origin_date"], "h_realized": tgt["h_realized"],
               "final": tgt["h_realized"] == horizon, "scores": {}}
        for key in ENSEMBLE_KEYS:
            k = f"ens_{key}"
            if k in rec:
                row["scores"][key] = score_ensemble(rec[k].astype(np.float64), tgt["y_norm"], tgt["mask"],
                                                    rec["scale_t"].astype(np.float64), vs_cache[N], tgt["h_realized"])
        rows.append(row)
    return rows


def diebold_mariano(loss_a: Sequence[float], loss_b: Sequence[float], horizon: int) -> Dict[str, float]:
    """DM test of equal expected loss with Newey-West HAC variance (lag = horizon - 1), the
    right correction for overlapping H-day forecasts from consecutive daily origins.
    Negative statistic => model A has lower loss."""
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    n = len(d)
    if n < 3:
        return {"n": n, "mean_diff": float(d.mean()) if n else float("nan"), "dm_stat": float("nan"),
                "p_value": float("nan"), "reliable": False}
    dbar = d.mean()
    dc = d - dbar
    L = min(max(horizon - 1, 0), n - 1)
    var = float(dc @ dc) / n
    for k in range(1, L + 1):
        var += 2.0 * (1.0 - k / (L + 1.0)) * float(dc[k:] @ dc[:-k]) / n
    var = max(var, 1e-18)
    stat = dbar / math.sqrt(var / n)
    return {"n": n, "mean_diff": float(dbar), "dm_stat": float(stat),
            "p_value": float(2.0 * (1.0 - norm.cdf(abs(stat)))),
            "reliable": bool(n >= 3 * horizon)}


def aggregate_report(rows: List[Dict[str, Any]], horizon: int) -> Dict[str, Any]:
    """Per model_id: mean scores of model vs baselines over FINAL forecasts (+ interim count),
    and DM tests (model vs each baseline) on Energy Score and CRPS."""
    report: Dict[str, Any] = {}
    for model_id in sorted({r["model_id"] for r in rows}):
        mine = [r for r in rows if r["model_id"] == model_id]
        final = sorted([r for r in mine if r["final"]], key=lambda r: r["origin_date"])
        rep: Dict[str, Any] = {"n_forecasts": len(mine), "n_final": len(final),
                               "n_pending": len(mine) - len(final),
                               "first_origin": min((r["origin_date"] for r in mine), default=None),
                               "last_origin": max((r["origin_date"] for r in mine), default=None)}
        means: Dict[str, Dict[str, float]] = {}
        for key in ENSEMBLE_KEYS:
            vals = [r["scores"].get(key, {}) for r in final]
            vals = [v for v in vals if v]
            if not vals:
                continue
            metrics = sorted({m for v in vals for m in v})
            means[key] = {m: float(np.mean([v[m] for v in vals if m in v])) for m in metrics}
        rep["mean_scores_final"] = means
        tests: Dict[str, Any] = {}
        for base in ("bootstrap", "ewma", "model_raw"):
            for metric in ("energy_score", "crps"):
                pairs = [(r["scores"]["model"][metric], r["scores"][base][metric]) for r in final
                         if metric in r["scores"].get("model", {}) and metric in r["scores"].get(base, {})]
                if pairs:
                    a, b = zip(*pairs)
                    tests[f"model_vs_{base}_{metric}"] = diebold_mariano(a, b, horizon)
        rep["diebold_mariano"] = tests
        report[model_id] = rep
    return report
