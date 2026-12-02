"""Where does the score generator lose on unseen markets? (reuses data/cross_market/*.csv)

Per market and model: spread-skill by lead day, 20-day cumulative-return calibration (lower /
upper 5% breaches, cumulative spread-skill), ensemble-mean drift bias, and per-window ES
difference vs EWMA split by volatility regime (tercile of EWMA vol at the origin).

  python scripts/analyse_cross_market.py --ckpt outputs/score_generator_real/es_anchor.pt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from finflow_dit.baselines.classical import HistoricalBlockBootstrap, MultivariateEWMABaseline  # noqa: E402
from finflow_dit.data.universes import LIVE_UNIVERSES  # noqa: E402
from finflow_dit.inference import load_deploy_bundle  # noqa: E402
from finflow_dit.training.alternating import build_context_cache  # noqa: E402
from scripts.cross_market_eval import build_universe_panel  # noqa: E402
from scripts.diagnose_calibration import score  # noqa: E402
from scripts.eval_score_generator import per_window  # noqa: E402
from scripts.synthetic_scaling import dataset  # noqa: E402
from scripts.train_score_generator import Factors, generate  # noqa: E402
from scripts.train_stage1 import resolve_device  # noqa: E402


def cum_diagnostics(ens: torch.Tensor, cache) -> dict:
    """20-day cumulative (normalised) return calibration over active assets."""
    e = ens.float()
    y = cache.y_norm.squeeze(-1).float()
    m = cache.tmask.float()
    full = m.all(dim=1)                                         # (n, N) assets with full 20d future
    ce, cy = (e * m[:, None]).sum(2), (y * m).sum(1)            # (n, M, N), (n, N)
    q05, q95 = torch.quantile(ce, 0.05, dim=1), torch.quantile(ce, 0.95, dim=1)
    mu, sd = ce.mean(1), ce.std(1)
    f = full
    M = e.shape[1]
    return {
        "cum20_lo_breach": float((cy < q05)[f].float().mean()),
        "cum20_hi_breach": float((cy > q95)[f].float().mean()),
        "cum20_spread_skill": float(sd[f].pow(2).mean().sqrt() / ((cy - mu)[f].pow(2).mean() * M / (M + 1)).sqrt()),
        "cum20_mean_bias": float((mu - cy)[f].mean()),
        "daily_spread_ratio_vs_realized_rms": float(e.std(1).mean() / (y.pow(2) * m).sum().div(m.sum()).sqrt()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="outputs/score_generator_real/es_anchor.pt")
    ap.add_argument("--data-dir", default="data/cross_market")
    ap.add_argument("--eval-start", default="2024-09-19")
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--out", default="outputs/cross_market/analysis.json")
    args = ap.parse_args()
    device = resolve_device("auto")
    b = load_deploy_bundle(args.ckpt, device)
    dcfg, H = b.cfg["data"], b.cfg["data"]["horizon"]
    out = {}
    for name in LIVE_UNIVERSES:
        panel, _ = build_universe_panel(name, os.path.join(args.data_dir, f"{name}.csv"), dcfg, b.num_assets)
        dates = [str(d)[:10] for d in panel.dates]
        lo = next(i for i, d in enumerate(dates) if d >= args.eval_start)
        origins = np.arange(lo, len(dates) - H)
        ds = dataset(panel, origins, dcfg)
        fac = Factors(panel, origins, dcfg["lookback"])
        cache = build_context_cache(b.encoder, ds, device)
        ens = {"model": generate(b.generator, cache, fac, args.M, device),
               "ewma": MultivariateEWMABaseline(panel, lookback=dcfg["lookback"], horizon=H, seed=42)
               .sample_ensemble(origins, args.M).to(torch.float16),
               "bootstrap": HistoricalBlockBootstrap(panel, horizon=H, seed=42).sample_ensemble(origins, args.M)
               .to(torch.float16)}
        rec, es = {}, {}
        for k, e in ens.items():
            r = score(e, cache, device)
            rec[k] = {"spread_skill_by_h": [round(v, 3) for v in r["spread_skill_by_h"]],
                      "pit_cov90": round(r["pit_cov90"], 4), **{kk: round(v, 4) for kk, v in cum_diagnostics(e, cache).items()}}
            es[k] = per_window(e, cache, device)[0]
        # volatility regime: mean EWMA std (relative to the 20d rolling scale) x scale level
        vol = (fac.std * cache.scale_t).mean(1).numpy()
        terc = np.quantile(vol, [1 / 3, 2 / 3])
        reg = np.digitize(vol, terc)
        rec["es_diff_model_minus_ewma_by_vol_tercile"] = [round(float((es["model"] - es["ewma"])[reg == i].mean()), 5)
                                                          for i in range(3)]
        rec["es_diff_bootstrap_minus_ewma_by_vol_tercile"] = [round(float((es["bootstrap"] - es["ewma"])[reg == i].mean()), 5)
                                                              for i in range(3)]
        out[name] = rec
        print(name, json.dumps(rec), flush=True)
    json.dump(out, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
