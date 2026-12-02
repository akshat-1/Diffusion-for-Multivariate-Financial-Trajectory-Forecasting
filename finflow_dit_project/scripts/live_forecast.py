"""Live forward verification on real market data (forecasting only, NO trading).

Workflow (run once per trading day, after the NSE close):
  python scripts/live_forecast.py daily --ckpt outputs/stage2_centered/stage2_matched_checkpoint.pt

Individual steps:
  fetch     download fresh adjusted daily OHLCV for the trained universe (incomplete sessions dropped)
  forecast  integrity-check the data, then register a write-once forecast for the latest session
            (model ensemble + Historical Bootstrap + EWMA baselines) in the ledger
  score     score every registered forecast against realized returns (partial horizons included)
  report    aggregate final scores, model vs. baselines, Diebold-Mariano (HAC) tests
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from finflow_dit.baselines.classical import HistoricalBlockBootstrap, MultivariateEWMABaseline  # noqa: E402
from finflow_dit.data.preprocessing import MarketPanel, compute_past_only_features, load_market_panel_from_csv  # noqa: E402
from finflow_dit.calibration import SpreadCalibrator  # noqa: E402
from finflow_dit.inference import (  # noqa: E402
    build_origin_inputs, file_sha256, load_deploy_bundle, sample_forecast, summarize_forecast,
)
from finflow_dit.live import Ledger, aggregate_report, origin_seed, score_ledger, window_sha256  # noqa: E402
from scripts.train_stage1 import resolve_device  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
SESSION_FINAL_IST = (16, 0)  # NSE closes 15:30 IST; treat a day's bar as final after 16:00


def training_universe(train_csv: str) -> Dict[str, int]:
    """Ticker -> sector_id of the TRAINING CSV, in the panel's (sorted) asset order."""
    df = pd.read_csv(train_csv, usecols=["ticker", "sector_id"]).drop_duplicates("ticker")
    return {str(t): int(s) for t, s in sorted(zip(df["ticker"], df["sector_id"]))}


def build_panel(csv_path: str, universe: Dict[str, int], dcfg: Dict[str, Any]) -> MarketPanel:
    raw = load_market_panel_from_csv(csv_path, tickers=list(universe), sector_map=universe)
    return compute_past_only_features(raw, cal_prefix_days=dcfg["cal_prefix_days"], vol_window=dcfg["vol_window"],
                                      vol_floor_percentile=dcfg["vol_floor_percentile"])


def drop_incomplete_session(df: pd.DataFrame, now_ist: Optional[datetime] = None) -> pd.DataFrame:
    now_ist = now_ist or datetime.now(IST)
    today = now_ist.strftime("%Y-%m-%d")
    if (now_ist.hour, now_ist.minute) < SESSION_FINAL_IST:
        return df[df["date"] < today]
    return df


def integrity_checks(live: MarketPanel, train: MarketPanel, t: int, tol: float = 1e-3) -> Dict[str, Any]:
    """The live panel must reproduce the training history: same calibration-prefix vol floor
    and (up to vendor revisions) the same returns on overlapping dates."""
    vf_rel = float(np.max(np.abs(live.vol_floor - train.vol_floor) / np.maximum(np.abs(train.vol_floor), 1e-12)))
    n = min(len(train.dates), len(live.dates))
    same_dates = bool(np.array_equal(np.asarray(live.dates[:n]).astype(str), np.asarray(train.dates[:n]).astype(str)))
    ret_diff = float(np.max(np.abs(live.log_returns[:n] - train.log_returns[:n]))) if same_dates else float("inf")
    return {
        "vol_floor_max_rel_diff": vf_rel,
        "history_dates_identical": same_dates,
        "overlap_max_abs_logret_diff": ret_diff,
        "vol_floor_ok": vf_rel <= tol,
        "history_ok": same_dates and ret_diff <= 5e-3,
        "n_active_assets_at_origin": int(live.asset_mask[t].sum()),
        "train_last_date": str(train.dates[-1])[:10],
    }


# ----------------------------------------------------------------------------- commands


def cmd_fetch(args: argparse.Namespace, cfg: Dict[str, Any]) -> str:
    from scripts.download_nifty50 import download_universe

    universe = training_universe(cfg["data"]["csv_path"])
    start = str(pd.read_csv(cfg["data"]["csv_path"], usecols=["date"])["date"].min())
    end = (datetime.now(IST) + timedelta(days=1)).strftime("%Y-%m-%d")  # yfinance end is exclusive
    tmp = args.live_csv + ".download.csv"
    download_universe(universe, start=start, end=end, out=tmp, min_days=0)
    df = drop_incomplete_session(pd.read_csv(tmp))
    df.to_csv(args.live_csv, index=False)
    os.remove(tmp)
    print(f"[fetch] {args.live_csv}: {df['ticker'].nunique()} tickers, last complete session {df['date'].max()}")
    return args.live_csv


def cmd_forecast(args: argparse.Namespace, cfg: Dict[str, Any], ckpt: str,
                 calibrator_path: Optional[str] = None) -> Optional[str]:
    device = resolve_device(args.device)
    bundle = load_deploy_bundle(ckpt, device)
    calib = None
    model_id = bundle.model_id
    if calibrator_path:
        # The calibrator is part of the registered forecaster: a new calibrator is a new model_id.
        calib = SpreadCalibrator.load(calibrator_path)
        model_id = f"{bundle.model_id}-cal{file_sha256(calibrator_path)[:8]}"
    dcfg = bundle.cfg["data"]
    universe = training_universe(cfg["data"]["csv_path"])
    if len(universe) != bundle.num_assets:
        raise ValueError(f"Universe has {len(universe)} tickers but model expects {bundle.num_assets}.")

    live = build_panel(args.live_csv, universe, dcfg)
    train = build_panel(cfg["data"]["csv_path"], universe, dcfg)
    dates = [str(d)[:10] for d in live.dates]
    as_of = args.as_of or dates[-1]
    t = max(i for i, d in enumerate(dates) if d <= as_of)
    origin = dates[t]
    if t < dcfg["cal_prefix_days"] + dcfg["lookback"]:
        raise ValueError("Origin too early: lookback would overlap the calibration prefix.")

    checks = integrity_checks(live, train, t)
    if not (checks["vol_floor_ok"] and checks["history_ok"]) and not args.allow_history_revision:
        raise RuntimeError(
            "Live data does not reproduce the training history (vendor revision / different start date): "
            f"{checks}. Re-check the data or pass --allow-history-revision to record it anyway.")

    ledger = Ledger(args.ledger)
    if ledger.exists(model_id, origin):
        print(f"[forecast] already registered: {model_id} @ {origin} (write-once, skipping)")
        return None

    inputs = build_origin_inputs(live, t, dcfg["lookback"])
    seed = origin_seed(origin)
    ens_model = sample_forecast(bundle, inputs, num_samples=args.num_samples, solver=args.solver, nfe=args.nfe,
                                seed=seed).numpy()
    ensembles = {"model": ens_model}
    if calib is not None:
        ensembles = {"model": calib.apply(ens_model.astype(np.float64)).astype(np.float32), "model_raw": ens_model}
        ens_model = ensembles["model"]
    H = dcfg["horizon"]
    ens_boot = HistoricalBlockBootstrap(live, horizon=H, seed=seed).sample_ensemble(
        np.array([t]), num_samples=args.num_samples)[0].numpy()
    ens_ewma = MultivariateEWMABaseline(live, lookback=dcfg["lookback"], horizon=H, seed=seed).sample_ensemble(
        np.array([t]), num_samples=args.num_samples)[0].numpy()

    scale = inputs["scale_t"][0].numpy().astype(np.float64)
    price = inputs["last_price_t"][0].numpy().astype(np.float64)
    amask = inputs["asset_mask"][0].numpy()
    tickers = list(universe)
    meta = {
        "checkpoint": os.path.abspath(ckpt), "checkpoint_sha256": bundle.checkpoint_sha256,
        "checkpoint_tag": bundle.checkpoint_tag, "solver": args.solver, "nfe": args.nfe,
        "num_samples": args.num_samples, "seed": seed, "horizon": H, "input_window_sha256":
        window_sha256(live, t, dcfg["lookback"]), "out_of_sample": origin > checks["train_last_date"],
        "integrity": checks, "live_csv": os.path.abspath(args.live_csv),
        "calibrator": None if calib is None else {"path": os.path.abspath(calibrator_path),
                                                  "sha256": file_sha256(calibrator_path), **calib.to_dict()},
    }
    summary = summarize_forecast(ens_model, scale, price, amask, tickers)
    ensembles.update(bootstrap=ens_boot, ewma=ens_ewma)
    path = ledger.write(model_id, origin, ensembles,
                        scale, price, amask, tickers, meta, summary)
    print(f"[forecast] registered {model_id} @ {origin} -> {path}")
    _print_summary(summary, origin)
    return path


def _print_summary(summary: Dict[str, Any], origin: str, top: int = 10) -> None:
    rows = []
    for tk, rec in summary.items():
        if not rec.get("active"):
            continue
        h = rec["horizons"]["20"]
        rows.append((tk, h["prob_up"], h["cum_logret_quantiles"]["q50"], h["cum_logret_quantiles"]["q05"],
                     h["cum_logret_quantiles"]["q95"]))
    rows.sort(key=lambda r: r[1], reverse=True)
    print(f"\n20-day forecast from {origin} (cumulative log return; top/bottom {top} by P(up))")
    print(f"{'ticker':<15s} {'P(up)':>6s} {'median':>8s} {'q05':>8s} {'q95':>8s}")
    for r in rows[:top] + [("...", float("nan"), float("nan"), float("nan"), float("nan"))] + rows[-top:]:
        print(f"{r[0]:<15s} {r[1]:6.2f} {r[2]:8.4f} {r[3]:8.4f} {r[4]:8.4f}")


def cmd_score(args: argparse.Namespace, cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    universe = training_universe(cfg["data"]["csv_path"])
    live = build_panel(args.live_csv, universe, cfg["data"])
    rows = score_ledger(Ledger(args.ledger), live, horizon=cfg["data"]["horizon"])
    os.makedirs(args.ledger, exist_ok=True)
    with open(os.path.join(args.ledger, "scores_latest.json"), "w") as f:
        json.dump(rows, f, indent=2)
    n_final = sum(r["final"] for r in rows)
    print(f"[score] {len(rows)} forecasts scored ({n_final} final, {len(rows) - n_final} partially realized)")
    return rows


def cmd_report(args: argparse.Namespace, cfg: Dict[str, Any], rows: Optional[List[Dict[str, Any]]] = None) -> Dict:
    if rows is None:
        with open(os.path.join(args.ledger, "scores_latest.json")) as f:
            rows = json.load(f)
    rep = aggregate_report(rows, horizon=cfg["data"]["horizon"])
    with open(os.path.join(args.ledger, "report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    for model_id, r in rep.items():
        print(f"\n[report] {model_id}: {r['n_forecasts']} forecasts ({r['n_final']} final, {r['n_pending']} pending) "
              f"| {r['first_origin']} -> {r['last_origin']}")
        for key, m in r["mean_scores_final"].items():
            print(f"  {key:<10s} ES {m.get('energy_score', float('nan')):.4f} | CRPS {m.get('crps', float('nan')):.4f}"
                  f" | Cov90 {m.get('cov_90', float('nan')):.3f} | VaR05 hit {m.get('cum_var05_hit_rate', float('nan')):.3f}")
        for name, t in r["diebold_mariano"].items():
            flag = "" if t["reliable"] else "  (too few final forecasts to trust)"
            print(f"  DM {name}: diff {t['mean_diff']:+.4f} stat {t['dm_stat']:+.2f} p {t['p_value']:.3f} n={t['n']}{flag}")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Live forward verification (no trading).")
    ap.add_argument("command", choices=["fetch", "forecast", "score", "report", "daily"])
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--ckpt", action="append", default=[], help="model checkpoint(s); repeatable")
    ap.add_argument("--live-csv", default="data/live/nifty50_live.csv")
    ap.add_argument("--ledger", default="ledger")
    ap.add_argument("--as-of", default=None, help="origin date YYYY-MM-DD (default: last complete session)")
    ap.add_argument("--num-samples", type=int, default=256)
    ap.add_argument("--solver", default="heun", choices=["euler", "heun", "rk4", "prior_only"])
    ap.add_argument("--nfe", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--allow-history-revision", action="store_true")
    ap.add_argument("--calibrator", action="append", default=[],
                    help="SpreadCalibrator JSON per --ckpt (same order; 'none' to skip)")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)

    if args.command in ("fetch", "daily"):
        os.makedirs(os.path.dirname(args.live_csv) or ".", exist_ok=True)
        cmd_fetch(args, cfg)
    if args.command in ("forecast", "daily"):
        if not args.ckpt:
            raise SystemExit("--ckpt is required for forecast/daily")
        cals = args.calibrator or [None] * len(args.ckpt)
        if len(cals) != len(args.ckpt):
            raise SystemExit("--calibrator must be given once per --ckpt (use 'none' to skip one)")
        for ck, cal in zip(args.ckpt, cals):
            cmd_forecast(args, cfg, ck, None if cal in (None, "none") else cal)
    rows = None
    if args.command in ("score", "daily"):
        rows = cmd_score(args, cfg)
    if args.command in ("report", "daily"):
        cmd_report(args, cfg, rows)


if __name__ == "__main__":
    main()
