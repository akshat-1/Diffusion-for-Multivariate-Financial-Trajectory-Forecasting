"""Calibration diagnostic + post-hoc spread calibration (validation split only; test untouched).

Step 1: where does ensemble under-dispersion come from?
  * finite-ensemble metric bias   (quantile coverage at M=32 vs rank-PIT coverage at M=256)
  * EMA vs raw weights            (Stage 2 'dit'/'prior' vs 'ema_dit'/'ema_prior')
  * generalization                (same model on a train-split subset)
  * source                        (prior-only, Exp A N(0,I), Stage 2 static prior, Exp G)
  * sampler                       (probability-flow ODE vs score-corrected SDE at several churns)
Step 2: per-horizon SpreadCalibrator fitted on the first half of validation and evaluated on
  the chronologically later half (with an H-window gap so no target day is shared).

  python scripts/diagnose_calibration.py --out outputs/calibration [--M 64 --nfe 8]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from finflow_dit.baselines.classical import HistoricalBlockBootstrap, MultivariateEWMABaseline  # noqa: E402
from finflow_dit.calibration import CalibAccumulator, SpreadCalibrator, sde_rollout, source_moments  # noqa: E402
from finflow_dit.data.dataset import unpatchify  # noqa: E402
from finflow_dit.flow.metrics import marginal_crps, unbiased_energy_score  # noqa: E402
from finflow_dit.flow.ode_solvers import chunked_ode_rollout, nfe_to_steps  # noqa: E402
from finflow_dit.training.alternating import (  # noqa: E402
    ContextCache, _build_dit, _build_prior, load_stage2_bundle,
)
from scripts.train_stage1 import build_panel_and_splits, resolve_device, set_seed  # noqa: E402


def _state(entry: Any) -> Dict[str, torch.Tensor]:
    return entry["model"] if isinstance(entry, dict) and "model" in entry else entry


def subset_cache(c: ContextCache, idx: torch.Tensor) -> ContextCache:
    return ContextCache(**{f: getattr(c, f)[idx] for f in c.__dataclass_fields__})


@torch.no_grad()
def generate(cache: ContextCache, prior, dit, mode: str, M: int, device, seed: int, nfe: int = 16,
             churn: float = 0.0, sde_steps: int = 32, chunk_windows: int = 4) -> torch.Tensor:
    """(n, M, H, N) float16 ensemble on CPU, CRN across configs (same eps for the same window)."""
    n = len(cache)
    shape = cache.patch_shape
    outs = []
    for s in range(0, n, chunk_windows):
        idx = torch.arange(s, min(s + chunk_windows, n))
        ctx = cache.ctx(idx, device)
        sec = cache.sector_ids[idx].to(device)
        g = torch.Generator().manual_seed(seed * 100003 + s)
        eps = torch.randn((len(idx), M, *shape), generator=g).to(device)
        mu, sigma = source_moments(prior, ctx, shape)
        xi = mu.unsqueeze(1) + sigma.unsqueeze(1) * eps
        xi = xi * ctx.asset_mask.float()[:, None, None, :, None]
        if mode == "prior_only":
            z = xi
        elif mode == "ode":
            z, _, _ = chunked_ode_rollout(vel_net=dit, xi_0_ens=xi, ctx=ctx, sector_ids=sec, solver="heun",
                                          num_steps=nfe_to_steps("heun", nfe), chunk_size=256)
        elif mode == "sde":
            B = len(idx)
            fctx = ctx.repeat_interleave(M, dim=0)
            fsec = sec.repeat_interleave(M, dim=0)
            fmu = mu.repeat_interleave(M, dim=0)
            fsig = sigma.repeat_interleave(M, dim=0)
            fx = xi.reshape(B * M, *shape)
            parts = []
            for c0 in range(0, B * M, 256):
                sl = slice(c0, c0 + 256)
                parts.append(sde_rollout(dit, fx[sl], fctx.index_select(torch.arange(c0, min(c0 + 256, B * M), device=device)),
                                         fsec[sl], fmu[sl], fsig[sl], num_steps=sde_steps, churn=churn, gen=g))
            z = torch.cat(parts).view(B, M, *shape)
        else:
            raise ValueError(mode)
        outs.append(unpatchify(z, patch_size=shape[-1]).squeeze(-1).to(torch.float16).cpu())
    return torch.cat(outs)


def score(ens: torch.Tensor, cache: ContextCache, device, seed: int = 0) -> Dict[str, Any]:
    """Rank-PIT calibration + chunked unbiased ES and CRPS for an (n, M, H, N) ensemble."""
    acc = CalibAccumulator(horizon=ens.shape[2])
    gen = torch.Generator().manual_seed(seed)
    es_sum = crps_sum = 0.0
    n = ens.shape[0]
    for s in range(0, n, 8):
        sl = slice(s, s + 8)
        e = ens[sl].float()
        y = cache.y_norm[sl].squeeze(-1).float()
        m = cache.tmask[sl].bool()
        acc.update(e, y, m, cache.scale_t[sl].float(), gen)
        ed, yd, md = e.to(device), y.to(device), m.to(device)
        es_sum += float(unbiased_energy_score(ed, yd, target_mask=md).item()) * e.shape[0]
        crps_sum += float(marginal_crps(ed, yd, target_mask=md)) * e.shape[0]
    out = acc.report()
    out["energy_score"] = es_sum / n
    out["crps"] = crps_sum / n
    return out


def baseline_ens(sampler, cache: ContextCache, M: int) -> torch.Tensor:
    out = []
    origins = cache.date_idx.numpy()
    for s in range(0, len(origins), 16):
        out.append(sampler.sample_ensemble(origins[s:s + 16], num_samples=M).to(torch.float16))
    return torch.cat(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--stage2-ckpt", default="outputs/stage2_centered/stage2_matched_checkpoint.pt")
    ap.add_argument("--stage1-ckpt", default="outputs/stage1_full/stage1_checkpoint.pt")
    ap.add_argument("--expg-ckpt", default="outputs/alt_full/exp_g/deploy_checkpoint.pt")
    ap.add_argument("--out", default="outputs/calibration")
    ap.add_argument("--M", type=int, default=64, help="rank-PIT metrics are unbiased at any M")
    ap.add_argument("--nfe", type=int, default=8)
    ap.add_argument("--only", default=None, help="comma list of config names to run")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = json.load(open(args.config))
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])
    panel, splits = build_panel_and_splits(cfg)
    bx = load_stage2_bundle(cfg, panel, splits, args.stage2_ckpt, device)
    val = bx.val_cache
    H = cfg["data"]["horizon"]
    tr_idx = torch.linspace(0, len(bx.train_cache) - 1, len(val)).round().long()
    train_sub = subset_cache(bx.train_cache, tr_idx)
    bx.train_cache = None  # free

    ck2 = torch.load(args.stage2_ckpt, map_location="cpu")
    def mk(prior_sd, dit_sd):
        p = None
        if prior_sd is not None:
            p = _build_prior(cfg).to(device).eval()
            p.load_state_dict(_state(prior_sd))
        d = _build_dit(cfg, bx.num_assets, bx.num_sectors).to(device).eval()
        d.load_state_dict(_state(dit_sd))
        return p, d

    s2_ema = mk(ck2["ema_prior"], ck2["ema_dit"])
    s2_raw = mk(ck2["prior"], ck2["dit"])
    ck1 = torch.load(args.stage1_ckpt, map_location="cpu")
    enc1 = _state(ck1["ema_encoder"])
    same_enc = all(torch.equal(enc1[k].cpu(), ck2["encoder"][k].cpu()) for k in enc1)
    exp_a = mk(None, ck1["ema_dit"])
    ckg = torch.load(args.expg_ckpt, map_location="cpu")
    exp_g = mk(ckg["ema_prior"], ckg["ema_dit"])
    del ck1, ck2, ckg
    print(f"[setup] val={len(val)} train_sub={len(train_sub)} M={args.M} | stage1 encoder == stage2 encoder: {same_enc}")

    M, nfe = args.M, args.nfe
    boot = HistoricalBlockBootstrap(panel, horizon=H, seed=cfg["seed"])
    ewma = MultivariateEWMABaseline(panel, lookback=cfg["data"]["lookback"], horizon=H, seed=cfg["seed"])
    runs: Dict[str, Callable[[], torch.Tensor]] = {
        "s2_ema_ode": lambda: generate(val, *s2_ema, "ode", M, device, 1, nfe),
        "s2_raw_ode": lambda: generate(val, *s2_raw, "ode", M, device, 1, nfe),
        "s2_ema_ode_TRAIN": lambda: generate(train_sub, *s2_ema, "ode", M, device, 1, nfe),
        "s2_prior_only": lambda: generate(val, *s2_ema, "prior_only", M, device, 1),
        "exp_a_ode": lambda: generate(val, *exp_a, "ode", M, device, 1, nfe),
        "exp_g_ode": lambda: generate(val, *exp_g, "ode", M, device, 1, nfe),
        "s2_ema_sde_c1": lambda: generate(val, *s2_ema, "sde", M, device, 1, churn=1.0),
        "baseline_ewma": lambda: baseline_ens(ewma, val, M),
        "baseline_bootstrap": lambda: baseline_ens(boot, val, M),
    }
    keep_for_step2 = {"s2_ema_ode", "exp_a_ode", "exp_g_ode", "s2_ema_sde_c1", "baseline_ewma"}
    only = set(args.only.split(",")) if args.only else None

    res_path = os.path.join(args.out, "diagnostic.json")
    results: Dict[str, Any] = json.load(open(res_path)) if os.path.exists(res_path) else {}
    kept: Dict[str, torch.Tensor] = {}
    for name, fn in runs.items():
        if only and name not in only:
            continue
        t0 = time.perf_counter()
        ens = fn()
        cache = train_sub if name.endswith("_TRAIN") else val
        r = score(ens, cache, device)
        r["gen_sec"] = time.perf_counter() - t0
        results[name] = r
        print(f"[{name:20s}] ES {r['energy_score']:.4f} CRPS {r['crps']:.4f} | PITcov90 {r['pit_cov90']:.3f} "
              f"qcov90@M {r['q_cov90_fullM']:.3f} @32 {r['q_cov90_M32']:.3f} | SSR {r['spread_skill_ratio']:.3f} | "
              f"VaR05 1d {r['cum1d_var05_breach']:.3f} {H}d {r[f'cum{H}d_var05_breach']:.3f} | "
              f"tails {r['pit_tail_lo05']:.3f}/{r['pit_tail_hi95']:.3f} | {r['gen_sec']:.0f}s", flush=True)
        json.dump(results, open(res_path, "w"), indent=2)
        if name in keep_for_step2:
            kept[name] = ens
        else:
            del ens

    # ---------------- Step 2: post-hoc spread calibration (val first half -> later half)
    n = len(val)
    half = n // 2
    cal_idx = torch.arange(0, half)
    hold_idx = torch.arange(half + H, n)
    cal_c, hold_c = subset_cache(val, cal_idx), subset_cache(val, hold_idx)
    step2: Dict[str, Any] = {"calib_windows": len(cal_idx), "holdout_windows": len(hold_idx), "gap": H}
    for name, ens in kept.items():
        calib = SpreadCalibrator.fit(ens[cal_idx].float(), cal_c.y_norm.squeeze(-1), cal_c.tmask,
                                     meta={"source": name, "split": "val[0:%d]" % half})
        raw = score(ens[hold_idx], hold_c, device)
        adj = score(calib.apply(ens[hold_idx].float()).to(torch.float16), hold_c, device)
        step2[name] = {"k": [round(x, 3) for x in calib.k], "holdout_raw": raw, "holdout_calibrated": adj}
        calib.save(os.path.join(args.out, f"spread_calibrator_{name}.json"))
        print(f"[step2 {name:16s}] k {np.round(calib.k[0], 3)}..{np.round(calib.k[-1], 3)} | "
              f"ES {raw['energy_score']:.4f}->{adj['energy_score']:.4f} | CRPS {raw['crps']:.4f}->{adj['crps']:.4f} | "
              f"PITcov90 {raw['pit_cov90']:.3f}->{adj['pit_cov90']:.3f} | "
              f"VaR05 {H}d {raw[f'cum{H}d_var05_breach']:.3f}->{adj[f'cum{H}d_var05_breach']:.3f}", flush=True)
    json.dump(step2, open(os.path.join(args.out, "step2_spread_calibration.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
