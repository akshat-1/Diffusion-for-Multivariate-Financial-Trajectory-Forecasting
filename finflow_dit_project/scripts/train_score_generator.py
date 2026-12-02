"""FinFlow v2: EWMA-anchored DiT ensemble generator trained with fair energy score + CRPS.

Arms (same encoder/DiT sizes as Exp A):
  es_anchor    EWMA/LW scaffold + DiT correction, proper-score loss       (the redesign)
  es_noanchor  same generator from plain N(0, I) noise                    (objective-only ablation)
  anchor_init  the anchored generator at step 0 (== EWMA; sanity check, no training)

  # synthetic factor-GARCH market with exact oracle (compare to outputs/synthetic_scaling)
  python scripts/train_score_generator.py --data synthetic --train-days 20000 --arms anchor_init,es_anchor,es_noanchor
  # real NIFTY 50: select on val[:half], report val[half+gap:] and full val (test split untouched)
  python scripts/train_score_generator.py --data real --arms es_anchor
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

from finflow_dit.baselines.classical import MultivariateEWMABaseline, ewma_lw_factors  # noqa: E402
from finflow_dit.data.synthetic_oracle import FactorGarchMarket  # noqa: E402
from finflow_dit.flow.proper_scores import fair_crps, fair_energy_score  # noqa: E402
from finflow_dit.models.market_encoder import MarketEncoder, freeze_encoder  # noqa: E402
from finflow_dit.models.patched_dit import EMAWrapper  # noqa: E402
from finflow_dit.models.score_generator import AnchoredScoreGenerator, center_ensemble  # noqa: E402
from finflow_dit.training.alternating import build_context_cache  # noqa: E402
from scripts.diagnose_calibration import score, subset_cache  # noqa: E402
from scripts.synthetic_scaling import dataset, make_panel, oracle_ensemble, summary, valid_origins  # noqa: E402
from scripts.train_stage1 import build_panel_and_splits, resolve_device, set_seed  # noqa: E402


class Factors:
    """Past-only EWMA std (normalised) + LW-correlation Cholesky per origin, looked up by day."""

    def __init__(self, panel, origins, lookback: int, lam: float = 0.94) -> None:
        origins = np.asarray(origins, dtype=np.int64)
        N = panel.log_returns.shape[1]
        self.pos = np.full(len(panel.dates), -1, dtype=np.int64)
        self.pos[origins] = np.arange(len(origins))
        self.std = torch.zeros(len(origins), N)
        self.chol = torch.zeros(len(origins), N, N)
        for i, t in enumerate(origins):
            s, c = ewma_lw_factors(panel, int(t), lookback, lam)
            self.std[i] = torch.from_numpy(s.astype(np.float32))
            self.chol[i] = torch.from_numpy(c.astype(np.float32))

    def get(self, date_idx: torch.Tensor, device):
        rows = torch.from_numpy(self.pos[date_idx.cpu().numpy()])
        if bool((rows < 0).any()):
            raise KeyError("origin without precomputed EWMA factors")
        return self.std[rows].to(device), self.chol[rows].to(device)


class WithFactors(torch.utils.data.Dataset):
    """Attaches each window's EWMA/LW factors to the item, so markets can be pooled (ConcatDataset)."""

    def __init__(self, ds, fac: "Factors", panel=None, boot_M: int = 0) -> None:
        """boot_M > 0: also attach boot_M historical H-day blocks (strictly past, normalised by the
        origin's s_t, like HistoricalBlockBootstrap) as item["boot"] for the bootstrap anchor."""
        self.ds, self.fac, self.panel, self.boot_M = ds, fac, panel, int(boot_M)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i):
        item = self.ds[i]
        r = int(self.fac.pos[int(item["date_idx"])])
        item["ewma_std"], item["ewma_chol"] = self.fac.std[r], self.fac.chol[r]
        if self.boot_M > 0:
            t, H = int(item["date_idx"]), item["future_y_norm"].shape[0]
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,))))   # per-worker torch seed
            starts = rng.integers(1, max(2, t - H + 2), size=self.boot_M)
            idx = starts[:, None] + np.arange(H)[None]
            blk = self.panel.log_returns[idx] / self.panel.rolling_scale[t][None, None]
            blk = np.where(self.panel.return_valid[idx], blk, 0.0) * self.panel.asset_mask[t][None, None]
            item["boot"] = torch.from_numpy(blk.astype(np.float32))
        return item


def build_models(cfg, N, S, anchor, device, use_stock_emb: bool = True, symmetric: bool = False):
    dcfg, m = cfg["data"], cfg["model"]
    enc = MarketEncoder(num_assets=N, num_sectors=S, lookback=dcfg["lookback"], in_features=m["in_features"],
                        d_h=m["d_h"], temp_layers=m["temp_layers"], temp_heads=m["temp_heads"],
                        gnn_layers=m["gnn_layers"], gnn_heads=m["gnn_heads"], dropout=m["dropout"],
                        use_stock_emb=use_stock_emb).to(device)
    gen = AnchoredScoreGenerator(horizon=dcfg["horizon"], patch_size=dcfg["patch_size"], num_assets=N, num_sectors=S,
                                 d_h=m["d_h"], d_model=m["d_model"], num_layers=m["dit_layers"],
                                 num_heads=m["dit_heads"], dropout=m["dropout"], anchor=anchor,
                                 use_stock_emb=use_stock_emb, symmetric=symmetric).to(device)
    return enc, gen


def loss_fn(ens, y, tmask, lam_crps, lam_cum, center: bool = False):
    """ens (B,M,H,N), y (B,H,N), tmask (B,H,N) bool.
    center=True: mean-neutral but skew-preserving target law X - E[X|ctx]. The distance-to-outcome
    terms use centred members rescaled by sqrt(M/(M-1)) (unbiased second moment of X - mu); the
    pairwise spread terms use the RAW members, since X_i - X_j is unchanged by centring. (Rescaling
    the pairwise terms too biased the score toward over-dispersion: SSR 1.33 in an earlier run.)"""
    B, M = ens.shape[:2]
    m = tmask.float()
    pair = None
    if center:
        pair = ens
        ens = (ens - ens.mean(1, keepdim=True)) * (M / (M - 1)) ** 0.5
    rp = (lambda t: None if t is None else t.reshape(B, M, -1))
    es = fair_energy_score(ens.reshape(B, M, -1), y.reshape(B, -1), m.reshape(B, -1), ens_pair=rp(pair))
    cr = fair_crps(ens.reshape(B, M, -1), y.reshape(B, -1), m.reshape(B, -1), ens_pair=rp(pair))
    cum_e, cum_y = (ens * m[:, None]).cumsum(2), (y * m).cumsum(1)
    cum_p = None if pair is None else (pair * m[:, None]).cumsum(2)
    cc = fair_crps(cum_e.reshape(B, M, -1), cum_y.reshape(B, -1), m.reshape(B, -1), ens_pair=rp(cum_p))
    return es + lam_crps * cr + lam_cum * cc, {"es": float(es.detach()), "crps": float(cr.detach()), "cum_crps": float(cc.detach())}


@torch.no_grad()
def generate(gen, cache, fac, M, device, seed=1, chunk=4, center=False, base_fn=None):
    """(n, M, H, N) fp16 ensemble with common random numbers per window.
    base_fn(date_idx (k,), M) -> (k, M, H, N) anchor draws (bootstrap anchor); None = EWMA scaffold."""
    H, N = cache.y_norm.shape[1], cache.y_norm.shape[2]
    outs = []
    for s in range(0, len(cache), chunk):
        idx = torch.arange(s, min(s + chunk, len(cache)))
        g = torch.Generator().manual_seed(seed * 100003 + s)
        z = torch.randn((len(idx), M, H, N), generator=g).to(device)
        xi = torch.randn((len(idx), M, H, N), generator=g).to(device)
        std, chol = fac.get(cache.date_idx[idx], device)
        base = None if base_fn is None else base_fn(cache.date_idx[idx], M).to(device)
        x = gen(z, xi, cache.ctx(idx, device), cache.sector_ids[idx].to(device), std, chol, base=base)
        if center:
            x = center_ensemble(x)
        outs.append(x.to(torch.float16).cpu())
    return torch.cat(outs)


def train(cfg, panel, origins, fac, args, anchor, device, select_fn=None, ds=None, num_assets=None,
          num_sectors=None, use_stock_emb: bool = True, symmetric: bool = False):
    """ds (optional): a dataset whose items already carry ewma_std / ewma_chol (pooled markets)."""
    s1 = cfg["stage1"]
    N = num_assets or panel.log_returns.shape[1]
    S = num_sectors or int(panel.sector_ids.max()) + 1
    set_seed(cfg["seed"])
    enc, gen = build_models(cfg, N, S, anchor, device, use_stock_emb=use_stock_emb, symmetric=symmetric)
    ema_e, ema_g = EMAWrapper(enc, decay=args.ema), EMAWrapper(gen, decay=args.ema)
    params = list(enc.parameters()) + list(gen.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=s1["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-5)
    ac = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
          if cfg.get("use_bf16_autocast", False) and device.type == "cuda" else nullcontext())
    ds = ds if ds is not None else dataset(panel, origins, cfg["data"])
    loader = DataLoader(ds, batch_size=args.batch, drop_last=True, num_workers=2, persistent_workers=True,
                        sampler=RandomSampler(ds, replacement=False, generator=torch.Generator().manual_seed(cfg["seed"])))
    it, hist, run, t0 = iter(loader), [], [], time.perf_counter()
    best = (float("inf"), None, 0)
    enc.train(); gen.train()
    for step in range(1, args.steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        past_x, adj = batch["past_x"].to(device), batch["adj"].to(device)
        sec, mask = batch["sector_ids"].to(device), batch["asset_mask"].to(device)
        y, tm = batch["future_y_norm"].squeeze(-1).to(device), batch["target_mask"].to(device)
        if "ewma_std" in batch:
            std, chol = batch["ewma_std"].to(device), batch["ewma_chol"].to(device)
        else:
            std, chol = fac.get(batch["date_idx"], device)
        B, H, Nn = y.shape
        z = torch.randn(B, args.M, H, Nn, device=device)
        xi = torch.randn(B, args.M, H, Nn, device=device)
        with ac:
            ctx = enc(past_x, adj, sec, asset_mask=mask)
            base = batch["boot"].to(device) if "boot" in batch else None
            ens = gen(z, xi, ctx, sec, std, chol, base=base)
        loss, parts = loss_fn(ens.float(), y, tm, args.lam_crps, args.lam_cum, center=getattr(args, "center", False))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, s1["grad_clip"])
        opt.step(); sched.step()
        ema_e.update(enc); ema_g.update(gen)
        run.append(parts)
        if step % args.log_every == 0:
            rec = {"step": step, **{k: float(np.mean([r[k] for r in run])) for k in run[0]}}
            run = []
            if select_fn is not None:
                e, g_ = ema_e.frozen_snapshot(), ema_g.frozen_snapshot()
                freeze_encoder(e); g_.eval()
                rec["select_es"] = select_fn(e, g_)
                if rec["select_es"] < best[0]:
                    best = (rec["select_es"], ({k: v.detach().clone() for k, v in e.state_dict().items()},
                                               {k: v.detach().clone() for k, v in g_.state_dict().items()}), step)
                del e, g_
            hist.append(rec)
            print(f"    step {step}/{args.steps} {json.dumps({k: round(v, 4) for k, v in rec.items() if k != 'step'})} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    e, g_ = ema_e.frozen_snapshot(), ema_g.frozen_snapshot()
    if select_fn is not None and best[1] is not None:
        e.load_state_dict(best[1][0]); g_.load_state_dict(best[1][1])
    freeze_encoder(e); g_.eval()
    return e, g_, hist, time.perf_counter() - t0, best[2]


def ewma_scores(panel, origins, cache, cfg, M, device):
    ewma = MultivariateEWMABaseline(panel, lookback=cfg["data"]["lookback"], horizon=cfg["data"]["horizon"], seed=cfg["seed"])
    return score(ewma.sample_ensemble(origins, num_samples=M).to(torch.float16), cache, device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--data", choices=["synthetic", "real"], default="synthetic")
    ap.add_argument("--arms", default="anchor_init,es_anchor,es_noanchor")
    ap.add_argument("--train-days", type=int, default=20000)
    ap.add_argument("--test-days", type=int, default=2400)
    ap.add_argument("--n-eval", type=int, default=400)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--M", type=int, default=4, help="training members per context")
    ap.add_argument("--M-eval", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--lam-crps", type=float, default=1.0)
    ap.add_argument("--lam-cum", type=float, default=0.5)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--symmetric", action="store_true", help="odd-symmetric (mean-neutral) generator")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_dir = args.out or f"outputs/score_generator_{args.data}"
    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(args.config))
    dcfg = cfg["data"]
    device = resolve_device(cfg["device"])
    res_path = os.path.join(out_dir, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}
    results.setdefault("config", {})[args.arms] = vars(args)

    if args.data == "synthetic":
        market = FactorGarchMarket(num_assets=dcfg["num_assets"], num_sectors=dcfg["num_sectors"], param_seed=0)
        test_panel, test_state = make_panel(market, args.test_days, seed=999, dcfg=dcfg)
        eval_orig = valid_origins(test_panel, dcfg)[::5][: args.n_eval]
        panel, _ = make_panel(market, args.train_days, seed=args.train_days, dcfg=dcfg)
        train_orig = valid_origins(panel, dcfg)
        eval_panel, select_fn = test_panel, None
    else:
        panel, splits = build_panel_and_splits(cfg)
        train_orig, eval_orig = np.asarray(splits["train"]), np.asarray(splits["val"])
        eval_panel = panel
    print(f"[data] {args.data}: train origins {len(train_orig)}, eval origins {len(eval_orig)}", flush=True)
    t0 = time.perf_counter()
    fac_tr = Factors(panel, train_orig, dcfg["lookback"])
    fac_ev = Factors(eval_panel, eval_orig, dcfg["lookback"])
    print(f"[data] EWMA/LW factors in {time.perf_counter() - t0:.0f}s", flush=True)
    eval_ds = dataset(eval_panel, eval_orig, dcfg)

    if args.data == "real":
        half = len(eval_orig) // 2
        sel_idx = torch.arange(0, half)
        rep_idx = torch.arange(half + dcfg["horizon"], len(eval_orig))   # purge overlap with selection half

        def select_fn(e, g_):
            c = subset_cache(build_context_cache(e, eval_ds, device), sel_idx)
            return float(score(generate(g_, c, fac_ev, 16, device, seed=11), c, device)["energy_score"])

    if "ewma" not in results:
        enc0 = MarketEncoder(num_assets=dcfg["num_assets"], num_sectors=dcfg["num_sectors"], lookback=dcfg["lookback"],
                             in_features=cfg["model"]["in_features"], d_h=cfg["model"]["d_h"]).to(device)
        freeze_encoder(enc0)
        dummy = build_context_cache(enc0, eval_ds, device)
        ew = ewma_scores(eval_panel, eval_orig, dummy, cfg, args.M_eval, device)
        results["ewma"] = summary(ew)
        if args.data == "synthetic":
            results["oracle"] = summary(score(oracle_ensemble(market, test_panel, test_state, eval_orig, dcfg["horizon"],
                                                              args.M_eval), dummy, device))
        else:
            ew_ens = MultivariateEWMABaseline(panel, lookback=dcfg["lookback"], horizon=dcfg["horizon"],
                                              seed=cfg["seed"]).sample_ensemble(eval_orig, num_samples=args.M_eval)
            results["ewma_report_half"] = summary(score(ew_ens[rep_idx].to(torch.float16), subset_cache(dummy, rep_idx), device))
        print(f"[baselines] { {k: results[k] for k in results if k != 'config'} }", flush=True)
        json.dump(results, open(res_path, "w"), indent=2)

    for arm in args.arms.split(","):
        if arm in results:
            print(f"[skip] {arm}")
            continue
        anchor = arm in ("es_anchor", "anchor_init")
        print(f"[{arm}] training ({args.steps if arm != 'anchor_init' else 0} steps)", flush=True)
        if arm == "anchor_init":
            N, S = panel.log_returns.shape[1], int(panel.sector_ids.max()) + 1
            set_seed(cfg["seed"])
            enc, gen = build_models(cfg, N, S, True, device)
            freeze_encoder(enc); gen.eval()
            hist, wall, best_step = [], 0.0, 0
        else:
            enc, gen, hist, wall, best_step = train(cfg, panel, train_orig, fac_tr, args, anchor, device,
                                                    select_fn=select_fn, symmetric=args.symmetric)
        cache = build_context_cache(enc, eval_ds, device)
        ens = generate(gen, cache, fac_ev, args.M_eval, device)
        ev = score(ens, cache, device)
        rec = {"steps": args.steps if arm != "anchor_init" else 0, "train_wall_sec": round(wall, 1),
               "best_step": best_step, "history": hist, "eval": summary(ev),
               "spread_skill_by_h": ev["spread_skill_by_h"], "pit_cov90_by_h": ev.get("pit_cov90_by_h")}
        if args.data == "real":
            rec["eval_report_half"] = summary(score(ens[rep_idx], subset_cache(cache, rep_idx), device))
        if arm != "anchor_init":
            torch.save({"encoder": enc.state_dict(), "generator": gen.state_dict(), "anchor": anchor,
                        "args": vars(args), "config": cfg, "symmetric": bool(args.symmetric), "num_assets": int(panel.log_returns.shape[1]),
                        "num_sectors": int(panel.sector_ids.max()) + 1, "best_step": best_step,
                        "tag": f"scoregen_{'anchor' if anchor else 'noanchor'}_{args.data}"},
                       os.path.join(out_dir, f"{arm}.pt"))
        results[arm] = rec
        print(f"[{arm}] EVAL {rec['eval']}" + (f"\n[{arm}] REPORT-HALF {rec['eval_report_half']}" if args.data == "real" else ""),
              flush=True)
        json.dump(results, open(res_path, "w"), indent=2)
        del enc, gen, cache, ens
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
