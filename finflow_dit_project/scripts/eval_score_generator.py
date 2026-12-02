"""Paired significance of score-generator arms vs EWMA / bootstrap on the real validation split.

Per-window unbiased ES and CRPS on the purged report half (val[half + H:], never used for
checkpoint selection), Diebold-Mariano with Newey-West HAC (lag H-1, overlapping windows).
Test split untouched.

  python scripts/eval_score_generator.py --arms es_anchor,es_noanchor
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
from finflow_dit.flow.metrics import marginal_crps, unbiased_energy_score  # noqa: E402
from finflow_dit.live import diebold_mariano  # noqa: E402
from finflow_dit.models.market_encoder import freeze_encoder  # noqa: E402
from finflow_dit.training.alternating import build_context_cache  # noqa: E402
from scripts.diagnose_calibration import subset_cache  # noqa: E402
from scripts.synthetic_scaling import dataset  # noqa: E402
from scripts.train_score_generator import Factors, build_models, generate  # noqa: E402
from scripts.train_stage1 import build_panel_and_splits, resolve_device  # noqa: E402


def per_window(ens, cache, device):
    es, cr = [], []
    for i in range(ens.shape[0]):
        e = ens[i:i + 1].float().to(device)
        y = cache.y_norm[i:i + 1].squeeze(-1).float().to(device)
        m = cache.tmask[i:i + 1].bool().to(device)
        es.append(float(unbiased_energy_score(e, y, target_mask=m)))
        cr.append(marginal_crps(e, y, target_mask=m))
    return np.array(es), np.array(cr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--dir", default="outputs/score_generator_real")
    ap.add_argument("--arms", default="es_anchor,es_noanchor")
    ap.add_argument("--M", type=int, default=64)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    dcfg, H = cfg["data"], cfg["data"]["horizon"]
    device = resolve_device(cfg["device"])
    panel, splits = build_panel_and_splits(cfg)
    val = np.asarray(splits["val"])
    half = len(val) // 2
    rep = torch.arange(half + H, len(val))
    ds = dataset(panel, val, dcfg)
    fac = Factors(panel, val, dcfg["lookback"])
    N, S = panel.log_returns.shape[1], int(panel.sector_ids.max()) + 1

    losses, ref_cache = {}, None
    for arm in args.arms.split(","):
        ck = torch.load(os.path.join(args.dir, f"{arm}.pt"), map_location="cpu")
        enc, gen = build_models(cfg, N, S, ck["anchor"], device)
        enc.load_state_dict(ck["encoder"]); gen.load_state_dict(ck["generator"])
        freeze_encoder(enc); gen.eval()
        cache = subset_cache(build_context_cache(enc, ds, device), rep)
        ref_cache = cache
        losses[arm] = per_window(generate(gen, cache, fac, args.M, device), cache, device)
    rep_orig = val[rep.numpy()]
    losses["ewma"] = per_window(MultivariateEWMABaseline(panel, lookback=dcfg["lookback"], horizon=H, seed=cfg["seed"])
                                .sample_ensemble(rep_orig, args.M), ref_cache, device)
    losses["bootstrap"] = per_window(HistoricalBlockBootstrap(panel, horizon=H, seed=cfg["seed"])
                                     .sample_ensemble(rep_orig, args.M), ref_cache, device)
    out = {"n_windows": len(rep), "mean": {k: {"es": float(v[0].mean()), "crps": float(v[1].mean())}
                                            for k, v in losses.items()}, "dm": {}}
    for arm in args.arms.split(","):
        for b in ("ewma", "bootstrap"):
            out["dm"][f"{arm}_vs_{b}"] = {"es": diebold_mariano(losses[arm][0], losses[b][0], H),
                                          "crps": diebold_mariano(losses[arm][1], losses[b][1], H)}
    print(json.dumps(out, indent=2))
    json.dump(out, open(os.path.join(args.dir, "dm_report_half.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
