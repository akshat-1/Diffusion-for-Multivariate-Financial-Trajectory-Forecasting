"""Synthetic data-scaling test for ODE under-dispersion (Exp A pipeline: end-to-end encoder +
DiT, N(0, I) source, MSE CFM), against an exact oracle.

Same market (fixed parameters) at every size; only the length of the training history
changes. Every run gets the SAME optimizer-step budget, so differences isolate the amount of
independent data (~train_days / H independent futures). Evaluation on a separate held-out
path of the same market, 400 origins strided by 5 days, M members, rank-PIT diagnostics:

  * spread-skill -> 1 and PIT cov90 -> 0.90 with more data  => cause = data regime (scales away)
  * stays ~0.85 at 100x data                                 => cause = objective/architecture

  python scripts/synthetic_scaling.py --train-days 2000,20000,200000 --steps 6000
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, RandomSampler  # noqa: E402

from finflow_dit.baselines.classical import MultivariateEWMABaseline  # noqa: E402
from finflow_dit.data.dataset import FinancialTrajectoryDataset  # noqa: E402
from finflow_dit.data.preprocessing import compute_past_only_features  # noqa: E402
from finflow_dit.data.synthetic_oracle import FactorGarchMarket  # noqa: E402
from finflow_dit.flow.losses import cfm_loss, sample_flow_time  # noqa: E402
from finflow_dit.models.market_encoder import MarketEncoder, freeze_encoder  # noqa: E402
from finflow_dit.models.patched_dit import EMAWrapper, PatchedFlowDiT  # noqa: E402
from finflow_dit.models.source_prior import apply_asset_mask  # noqa: E402
from finflow_dit.training.alternating import build_context_cache  # noqa: E402
from scripts.diagnose_calibration import generate, score  # noqa: E402
from scripts.train_stage1 import resolve_device, set_seed  # noqa: E402


class _NoCache(dict):
    """Disables the dataset's per-origin adjacency cache (unbounded at 200k windows)."""

    def __setitem__(self, key, value) -> None:  # noqa: D401
        return None


def make_panel(market: FactorGarchMarket, days: int, seed: int, dcfg):
    raw = market.simulate(days, path_seed=seed)
    state = {"mkt_var": raw.pop("mkt_var"), "mkt_ret": raw.pop("mkt_ret")}
    true_r = raw.pop("true_returns")
    panel = compute_past_only_features(raw, cal_prefix_days=dcfg["cal_prefix_days"],
                                       vol_window=dcfg["vol_window"], vol_floor_percentile=dcfg["vol_floor_percentile"])
    assert np.allclose(panel.log_returns[1:200], true_r[1:200], atol=1e-6), "log-return alignment"
    del raw, true_r
    gc.collect()
    return panel, state


def valid_origins(panel, dcfg) -> np.ndarray:
    lo = dcfg["cal_prefix_days"] + dcfg["lookback"] - 1
    hi = len(panel.dates) - dcfg["horizon"] - 1
    return np.arange(lo, hi + 1)


def dataset(panel, origins, dcfg) -> FinancialTrajectoryDataset:
    ds = FinancialTrajectoryDataset(panel, origins, lookback=dcfg["lookback"], horizon=dcfg["horizon"],
                                    patch_size=dcfg["patch_size"])
    ds._adj_cache = _NoCache()
    return ds


def train_exp_a(cfg, panel, origins, steps, device, seed):
    dcfg, m, s1 = cfg["data"], cfg["model"], cfg["stage1"]
    N = panel.log_returns.shape[1]
    S = int(panel.sector_ids.max()) + 1
    enc = MarketEncoder(num_assets=N, num_sectors=S, lookback=dcfg["lookback"], in_features=m["in_features"],
                        d_h=m["d_h"], temp_layers=m["temp_layers"], temp_heads=m["temp_heads"],
                        gnn_layers=m["gnn_layers"], gnn_heads=m["gnn_heads"], dropout=m["dropout"]).to(device)
    dit = PatchedFlowDiT(horizon=dcfg["horizon"], patch_size=dcfg["patch_size"], num_assets=N, num_sectors=S,
                         d_h=m["d_h"], d_model=m["d_model"], num_layers=m["dit_layers"], num_heads=m["dit_heads"],
                         dropout=m["dropout"]).to(device)
    ema_e, ema_d = EMAWrapper(enc, decay=s1["ema_decay"]), EMAWrapper(dit, decay=s1["ema_decay"])
    params = list(enc.parameters()) + list(dit.parameters())
    opt = torch.optim.AdamW(params, lr=s1["lr"], weight_decay=s1["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    use_bf16 = bool(cfg.get("use_bf16_autocast", False) and device.type == "cuda")
    ac = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    ds = dataset(panel, origins, dcfg)
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(ds, batch_size=s1["batch_size"], drop_last=True,
                        sampler=RandomSampler(ds, replacement=False, generator=g))
    it = iter(loader)
    losses, hist, t0 = [], [], time.perf_counter()
    enc.train(); dit.train()
    for step in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        past_x, adj = batch["past_x"].to(device), batch["adj"].to(device)
        sec, mask = batch["sector_ids"].to(device), batch["asset_mask"].to(device)
        y, tm = batch["future_y_patch"].to(device), batch["target_mask_patch"].to(device)
        B = y.shape[0]
        xi = apply_asset_mask(torch.randn_like(y), mask)
        tau = sample_flow_time(B, device=device, mode=s1["time_sampling"])
        z = (1 - tau.view(B, 1, 1, 1)) * xi + tau.view(B, 1, 1, 1) * y
        with ac:
            ctx = enc(past_x, adj, sec, asset_mask=mask)
            loss = cfm_loss(dit(z, tau, ctx, sec), y - xi, loss_type=s1["cfm_loss_type"], asset_mask=mask,
                            target_mask_patch=tm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, s1["grad_clip"])
        opt.step()
        sched.step()
        ema_e.update(enc)
        ema_d.update(dit)
        losses.append(float(loss.detach()))
        if step % 500 == 0:
            hist.append({"step": step, "cfm_loss": float(np.mean(losses[-500:]))})
            print(f"    step {step}/{steps} loss {hist[-1]['cfm_loss']:.4f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    e, d = ema_e.frozen_snapshot(), ema_d.frozen_snapshot()
    freeze_encoder(e)
    return e, d, hist, time.perf_counter() - t0


def oracle_ensemble(market, panel, state, origins, H, M) -> torch.Tensor:
    out = []
    for t in origins:
        r = market.oracle_futures(state["mkt_var"][t], state["mkt_ret"][t], H, M, seed=int(t))
        out.append(r / panel.rolling_scale[t][None, None, :])
    return torch.from_numpy(np.stack(out)).to(torch.float16)


def summary(r):
    keys = ("energy_score", "crps", "pit_cov90", "spread_skill_ratio", "cum1d_var05_breach", "cum20d_var05_breach",
            "pit_tail_lo05", "pit_tail_hi95")
    return {k: round(float(r[k]), 4) for k in keys if k in r}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--train-days", default="2000,20000,200000")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--test-days", type=int, default=2400)
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--nfe", type=int, default=8)
    ap.add_argument("--out", default="outputs/synthetic_scaling")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = json.load(open(args.config))
    dcfg = cfg["data"]
    H = dcfg["horizon"]
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])
    market = FactorGarchMarket(num_assets=dcfg["num_assets"], num_sectors=dcfg["num_sectors"], param_seed=0)
    res_path = os.path.join(args.out, "scaling_results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}

    # Fixed held-out evaluation path + oracle + EWMA (computed once)
    test_panel, test_state = make_panel(market, args.test_days, seed=999, dcfg=dcfg)
    test_orig = valid_origins(test_panel, dcfg)[::5][: args.n_eval]
    test_ds = dataset(test_panel, test_orig, dcfg)
    if "oracle" not in results:
        # score() only reads targets/masks/scales from the cache; any frozen encoder will do
        enc0 = MarketEncoder(num_assets=dcfg["num_assets"], num_sectors=dcfg["num_sectors"], lookback=dcfg["lookback"],
                             in_features=cfg["model"]["in_features"], d_h=cfg["model"]["d_h"]).to(device)
        freeze_encoder(enc0)
        dummy = build_context_cache(enc0, test_ds, device)
        results["oracle"] = summary(score(oracle_ensemble(market, test_panel, test_state, test_orig, H, args.M), dummy, device))
        ewma = MultivariateEWMABaseline(test_panel, lookback=dcfg["lookback"], horizon=H, seed=cfg["seed"])
        results["ewma"] = summary(score(ewma.sample_ensemble(test_orig, num_samples=args.M).to(torch.float16), dummy, device))
        print(f"[oracle] {results['oracle']}\n[ewma]   {results['ewma']}", flush=True)
        json.dump(results, open(res_path, "w"), indent=2)

    for days in [int(x) for x in args.train_days.split(",")]:
        key = f"days_{days}"
        if key in results:
            print(f"[skip] {key} done")
            continue
        print(f"[{key}] simulating + features ...", flush=True)
        panel, _ = make_panel(market, days, seed=days, dcfg=dcfg)
        orig = valid_origins(panel, dcfg)
        n_windows, eff = len(orig), len(orig) / H
        print(f"[{key}] train windows {n_windows} (~{eff:.0f} independent futures), steps {args.steps} "
              f"(~{args.steps * cfg['stage1']['batch_size'] / n_windows:.1f} epochs)", flush=True)
        enc, dit, hist, wall = train_exp_a(cfg, panel, orig, args.steps, device, seed=cfg["seed"])

        test_cache = build_context_cache(enc, test_ds, device)
        ev = score(generate(test_cache, None, dit, "ode", args.M, device, 1, args.nfe), test_cache, device)
        tr_orig = orig[np.linspace(0, len(orig) - 1, args.n_eval).round().astype(int)]
        tr_cache = build_context_cache(enc, dataset(panel, tr_orig, dcfg), device)
        ev_tr = score(generate(tr_cache, None, dit, "ode", args.M, device, 1, args.nfe), tr_cache, device)
        results[key] = {"train_windows": n_windows, "independent_futures": round(eff, 1), "steps": args.steps,
                        "epochs": round(args.steps * cfg["stage1"]["batch_size"] / n_windows, 2),
                        "train_wall_sec": round(wall, 1), "history": hist,
                        "test": summary(ev), "train_subset": summary(ev_tr),
                        "spread_skill_by_h_test": ev["spread_skill_by_h"]}
        print(f"[{key}] TEST {results[key]['test']}\n[{key}] TRAIN {results[key]['train_subset']}", flush=True)
        json.dump(results, open(res_path, "w"), indent=2)
        del panel, enc, dit, test_cache, tr_cache
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
