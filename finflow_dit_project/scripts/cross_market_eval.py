"""Cross-market verification on fresh live data (forecasting only, NO trading).

Models trained on NIFTY 50 (train <= 2022-11, val selection <= 2024-09-11) are applied ZERO-SHOT
to four other 50-stock universes downloaded today (US, Europe, Japan, India Next 50 -- no ticker
overlaps the training universe). Every origin from --eval-start (after all data the models or
their checkpoint selection ever saw) whose 20-day future is fully realized is scored; forecasts
from today's latest complete session are registered write-once in a ledger for later scoring.

Scores per universe: unbiased ES, CRPS, rank-PIT 90% coverage, spread-skill, VaR breaches; DM
(Newey-West, lag H-1) model vs EWMA / bootstrap per universe and pooled across universes.

  python scripts/cross_market_eval.py                 # download + evaluate all universes
  python scripts/cross_market_eval.py --no-download   # reuse data/cross_market/*.csv
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import norm  # noqa: E402

from finflow_dit.baselines.classical import HistoricalBlockBootstrap, MultivariateEWMABaseline  # noqa: E402
from finflow_dit.data.preprocessing import compute_past_only_features, load_market_panel_from_csv  # noqa: E402
from finflow_dit.data.universes import LIVE_UNIVERSES, SESSION_FINAL_LOCAL, UNIVERSES  # noqa: E402
from finflow_dit.inference import build_origin_inputs, load_deploy_bundle, sample_forecast, summarize_forecast  # noqa: E402
from finflow_dit.live import Ledger, diebold_mariano, origin_seed, window_sha256  # noqa: E402
from finflow_dit.training.alternating import build_context_cache  # noqa: E402
from scripts.diagnose_calibration import generate as cfm_generate, score  # noqa: E402
from scripts.eval_score_generator import per_window  # noqa: E402
from scripts.synthetic_scaling import dataset, summary  # noqa: E402
from scripts.train_score_generator import Factors, generate as gen_generate  # noqa: E402
from scripts.train_stage1 import resolve_device  # noqa: E402

DEFAULT_CKPTS = ["outputs/score_generator_real/es_anchor.pt", "outputs/score_generator_real/es_noanchor.pt",
                 "outputs/stage2_centered/stage2_matched_checkpoint.pt"]


def download(name: str, start: str, out: str, n_assets: int) -> list:
    from scripts.download_nifty50 import download_universe

    sectors, tz = UNIVERSES[name]
    now = datetime.now(ZoneInfo(tz))
    end = (now + timedelta(days=1)).strftime("%Y-%m-%d")
    tmp = out + ".download.csv"
    df = download_universe(sectors, start=start, end=end, out=tmp, min_days=0)
    today = now.strftime("%Y-%m-%d")
    if (now.hour, now.minute) < SESSION_FINAL_LOCAL[tz]:
        df = df[df["date"] < today]                       # today's bar not final yet
    df.to_csv(out, index=False)
    os.remove(tmp)
    return sorted(df["ticker"].unique())


def build_universe_panel(name: str, csv: str, dcfg, n_assets: int):
    sectors, _ = UNIVERSES[name]
    have = set(pd.read_csv(csv, usecols=["ticker"])["ticker"].unique())
    tickers = [t for t in sectors if t in have][:n_assets]
    pads = [f"__PAD{i}" for i in range(n_assets - len(tickers))]   # absent -> asset_mask False
    smap = {**{t: sectors[t] for t in tickers}, **{p: 0 for p in pads}}
    raw = load_market_panel_from_csv(csv, tickers=tickers + pads, sector_map=smap)
    panel = compute_past_only_features(raw, cal_prefix_days=dcfg["cal_prefix_days"], vol_window=dcfg["vol_window"],
                                       vol_floor_percentile=dcfg["vol_floor_percentile"])
    return panel, tickers + pads


def pooled_dm(series: list, horizon: int) -> dict:
    """Combine independent per-universe HAC means: sum(dbar_i) / sqrt(sum var(dbar_i))."""
    num, var = 0.0, 0.0
    for d in series:
        d = np.asarray(d, dtype=np.float64)
        n = len(d)
        dc = d - d.mean()
        L = min(horizon - 1, n - 1)
        v = float(dc @ dc) / n
        for k in range(1, L + 1):
            v += 2.0 * (1.0 - k / (L + 1.0)) * float(dc[k:] @ dc[:-k]) / n
        num += d.mean()
        var += max(v, 1e-18) / n
    stat = num / math.sqrt(var)
    return {"mean_diff_avg": num / len(series), "dm_stat": stat, "p_value": float(2 * (1 - norm.cdf(abs(stat))))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--universes", default=",".join(LIVE_UNIVERSES))
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--start", default="2022-09-01", help="download start (needs cal prefix + lookback before eval)")
    ap.add_argument("--eval-start", default="2024-09-19", help="first origin (after all training/val targets)")
    ap.add_argument("--data-dir", default="data/cross_market")
    ap.add_argument("--out", default="outputs/cross_market")
    ap.add_argument("--ledger", default="ledger_cross_market")
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--latest-only", action="store_true",
                    help="only register today's write-once forecasts (no historical scoring)")
    args = ap.parse_args()
    ckpts = args.ckpt or DEFAULT_CKPTS
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.out, exist_ok=True)
    device = resolve_device("auto")
    bundles = [load_deploy_bundle(c, device) for c in ckpts]
    dcfg = bundles[0].cfg["data"]
    H, N = dcfg["horizon"], bundles[0].num_assets
    res_path = os.path.join(args.out, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    per_univ_losses = {}

    for name in args.universes.split(","):
        csv = os.path.join(args.data_dir, f"{name}.csv")
        if not args.no_download or not os.path.exists(csv):
            print(f"[{name}] downloading ...", flush=True)
            download(name, args.start, csv, N)
        panel, tickers = build_universe_panel(name, csv, dcfg, N)
        dates = [str(d)[:10] for d in panel.dates]
        T = len(dates)
        lo = max(dcfg["cal_prefix_days"] + dcfg["lookback"], next(i for i, d in enumerate(dates) if d >= args.eval_start))
        origins = np.arange(lo, T - H)                   # fully realized 20-day futures
        n_real = sum(not t.startswith("__PAD") for t in tickers)
        print(f"[{name}] {n_real} stocks, {T} days, scored origins {dates[origins[0]]} -> {dates[origins[-1]]} "
              f"({len(origins)}), latest session {dates[-1]}", flush=True)
        rec = {"n_stocks": n_real, "latest_session": dates[-1], "models": {}}
        if not args.latest_only:   # score every fully realized origin (skipped for daily registration)
            ds = dataset(panel, origins, dcfg)
            fac = Factors(panel, origins, dcfg["lookback"])
            rec = {"n_stocks": n_real, "first_origin": dates[origins[0]], "last_scored_origin": dates[origins[-1]],
                   "latest_session": dates[-1], "n_windows": int(len(origins)), "models": {}}
            losses = {}
            ref_cache = None
            for b in bundles:
                cache = build_context_cache(b.encoder, ds, device)
                ref_cache = cache
                if b.generator is not None:
                    ens = gen_generate(b.generator, cache, fac, args.M, device)
                else:
                    ens = cfm_generate(cache, b.prior, b.dit, "ode", args.M, device, seed=1, nfe=8)
                rec["models"][b.model_id] = summary(score(ens, cache, device))
                losses[b.model_id] = per_window(ens, cache, device)
                print(f"[{name}] {b.model_id}: {rec['models'][b.model_id]}", flush=True)
                del ens
            for bname, sampler in (("ewma", MultivariateEWMABaseline(panel, lookback=dcfg["lookback"], horizon=H, seed=42)),
                                   ("bootstrap", HistoricalBlockBootstrap(panel, horizon=H, seed=42))):
                ens = sampler.sample_ensemble(origins, num_samples=args.M).to(torch.float16)
                rec["models"][bname] = summary(score(ens, ref_cache, device))
                losses[bname] = per_window(ens, ref_cache, device)
                print(f"[{name}] {bname}: {rec['models'][bname]}", flush=True)
            rec["dm"] = {f"{m}_vs_{bl}": {"es": diebold_mariano(losses[m][0], losses[bl][0], H),
                                          "crps": diebold_mariano(losses[m][1], losses[bl][1], H)}
                         for m in [b.model_id for b in bundles] for bl in ("ewma", "bootstrap")}
            per_univ_losses[name] = losses

        # today's forecast (latest complete session), write-once
        t = T - 1
        inputs = build_origin_inputs(panel, t, dcfg["lookback"])
        seed = origin_seed(f"{name}|{dates[t]}")
        ledger = Ledger(os.path.join(args.ledger, name))
        latest = {}
        n_written = n_skipped = 0
        for b in bundles:
            ens = sample_forecast(b, inputs, num_samples=256, seed=seed).numpy()
            boot = HistoricalBlockBootstrap(panel, horizon=H, seed=seed).sample_ensemble(np.array([t]), 256)[0].numpy()
            ew = MultivariateEWMABaseline(panel, lookback=dcfg["lookback"], horizon=H, seed=seed).sample_ensemble(
                np.array([t]), 256)[0].numpy()
            scale = inputs["scale_t"][0].numpy().astype(np.float64)
            price = inputs["last_price_t"][0].numpy().astype(np.float64)
            amask = inputs["asset_mask"][0].numpy()
            summ = summarize_forecast(ens, scale, price, amask, tickers)
            if ledger.exists(b.model_id, dates[t]):
                n_skipped += 1
            else:
                n_written += 1
                ledger.write(b.model_id, dates[t], {"model": ens, "bootstrap": boot, "ewma": ew}, scale, price, amask,
                             tickers, {"universe": name, "checkpoint_sha256": b.checkpoint_sha256, "seed": seed,
                                       "horizon": H, "input_window_sha256": window_sha256(panel, t, dcfg["lookback"]),
                                       "zero_shot_cross_market": True}, summ)
            q = [summ[tk]["horizons"]["20"]["cum_logret_quantiles"] for tk in tickers if summ[tk].get("active")]
            latest[b.model_id] = {"median_q05_q95_width_avg": float(np.mean([x["q95"] - x["q05"] for x in q]))}
        q_ew = np.quantile(np.cumsum(ew * scale[None, None], 1)[:, -1], [0.05, 0.95], axis=0)
        latest["ewma"] = {"median_q05_q95_width_avg": float(np.mean((q_ew[1] - q_ew[0])[amask]))}
        rec["latest_forecast"] = {"origin": dates[t], **latest}
        if not args.latest_only:
            results[name] = rec
        else:
            print(f"[{name}] latest origin {dates[-1]}: {n_written} new forecasts written, {n_skipped} already "
                  f"registered (write-once)", flush=True)
        json.dump(results, open(res_path, "w"), indent=2)

    if len(per_univ_losses) > 1:
        ids = [b.model_id for b in bundles]
        results["pooled_dm"] = {
            f"{m}_vs_{bl}": {k: pooled_dm([per_univ_losses[u][m][j] - per_univ_losses[u][bl][j] for u in per_univ_losses], H)
                             for j, k in ((0, "es"), (1, "crps"))}
            for m in ids for bl in ("ewma", "bootstrap")}
        results["pooled_dm_note"] = ("universes treated as independent; cross-market correlation makes this "
                                     "somewhat anti-conservative")
        json.dump(results, open(res_path, "w"), indent=2)
        print(json.dumps(results["pooled_dm"], indent=1))


if __name__ == "__main__":
    main()
