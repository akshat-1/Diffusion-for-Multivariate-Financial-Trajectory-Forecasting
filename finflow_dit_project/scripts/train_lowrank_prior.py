"""Step 3 experiment: low-rank-plus-diagonal source prior, warm-started from the Stage 2 EMA
prior and trained by exact Gaussian NLL on frozen-encoder contexts (train split), model
selection by validation NLL. Evaluated as a 0-NFE forecaster with the same rank-PIT /
ES / CRPS diagnostics as scripts/diagnose_calibration.py (validation only; test untouched).

  python scripts/train_lowrank_prior.py --ranks 2,4,8 --out outputs/lowrank_prior
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from finflow_dit.data.dataset import unpatchify  # noqa: E402
from finflow_dit.flow.metrics import per_horizon_lw_corr_error  # noqa: E402
from finflow_dit.models.lowrank_prior import LowRankSourcePrior  # noqa: E402
from finflow_dit.models.patched_dit import EMAWrapper  # noqa: E402
from finflow_dit.training.alternating import ContextCache, load_stage2_bundle  # noqa: E402
from scripts.diagnose_calibration import score  # noqa: E402
from scripts.train_stage1 import build_panel_and_splits, resolve_device, set_seed  # noqa: E402


def build(cfg, rank: int) -> LowRankSourcePrior:
    d, m = cfg["data"], cfg["model"]
    return LowRankSourcePrior(horizon=d["horizon"], patch_size=d["patch_size"], d_h=m["d_h"],
                              hidden_dim=m["prior_hidden_dim"], sigma_min=m["prior_sigma_min"],
                              sigma_max=m["prior_sigma_max"], rank=rank)


def mean_nll(prior, cache: ContextCache, device, bs: int = 128) -> float:
    prior.eval()
    tot, cnt = 0.0, 0.0
    with torch.no_grad():
        for s in range(0, len(cache), bs):
            idx = torch.arange(s, min(s + bs, len(cache)))
            ctx = cache.ctx(idx, device)
            y = cache.y_patch[idx].to(device)
            tm = cache.tmask_patch[idx].to(device)
            lp = prior.log_prob_sum(y, ctx, target_mask_patch=tm)
            act = (tm & ctx.asset_mask[:, None, :, None]).float().sum()
            tot += float(-lp.sum())
            cnt += float(act)
    return tot / cnt


@torch.no_grad()
def prior_ensemble(prior, cache: ContextCache, M: int, device, seed: int = 1) -> torch.Tensor:
    prior.eval()
    outs = []
    shape = cache.patch_shape
    for s in range(0, len(cache), 4):
        idx = torch.arange(s, min(s + 4, len(cache)))
        ctx = cache.ctx(idx, device)
        g = torch.Generator().manual_seed(seed * 100003 + s)
        eps = torch.randn((len(idx), M, *shape), generator=g).to(device)       # same eps as diagnostic
        z = torch.randn((len(idx), M, shape[0], shape[2], prior.rank), generator=g).to(device)
        x = prior.sample_with_eps(ctx, eps, z=z)
        outs.append(unpatchify(x, patch_size=shape[-1]).squeeze(-1).to(torch.float16).cpu())
    return torch.cat(outs)


def lw_err(ens: torch.Tensor, cache: ContextCache) -> float:
    """Ledoit-Wolf correlation error on the first 32 members (comparable to Stage 2/5 sweeps)."""
    return float(per_horizon_lw_corr_error(ens[:, :32].float().unsqueeze(-1), cache.y_norm, target_mask=cache.tmask))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--stage2-ckpt", default="outputs/stage2_centered/stage2_matched_checkpoint.pt")
    ap.add_argument("--ranks", default="2,4,8")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--out", default="outputs/lowrank_prior")
    ap.add_argument("--factor-init-std", type=float, default=0.05)
    ap.add_argument("--trainable", default="factor_head",
                    help="comma list of parameter-name prefixes to train (ignored with --train-all)")
    ap.add_argument("--train-all", action="store_true",
                    help="also train the Stage 2 mu/sigma heads (overfits at N=50 daily); default: factor head only")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = json.load(open(args.config))
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])
    panel, splits = build_panel_and_splits(cfg)
    bx = load_stage2_bundle(cfg, panel, splits, args.stage2_ckpt, device)
    tr, va = bx.train_cache, bx.val_cache
    s2_prior_state = torch.load(args.stage2_ckpt, map_location="cpu")["ema_prior"]["model"]
    results = {}

    for rank in [int(r) for r in args.ranks.split(",")]:
        torch.manual_seed(cfg["seed"] + rank)
        prior = build(cfg, rank).to(device)
        missing, unexpected = prior.load_state_dict(s2_prior_state, strict=False)
        assert not unexpected and all(k.startswith("factor_head") for k in missing), (missing, unexpected)
        nll0 = mean_nll(prior, va, device)
        # L = 0 is a saddle of the NLL (it depends on L only via L L^T, so dNLL/dL = 0 there):
        # break symmetry with a small random loading init (diag prior reproduced up to O(std^2)).
        torch.nn.init.normal_(prior.factor_head.weight, std=args.factor_init_std)
        ema = EMAWrapper(prior, decay=0.995)
        if not args.train_all:
            for name, prm in prior.named_parameters():
                prm.requires_grad_(any(name.startswith(x) for x in args.trainable.split(",")))
        params = [p_ for p_ in prior.parameters() if p_.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
        best = (nll0, 0, copy.deepcopy(prior.state_dict()))
        hist = []
        rng = np.random.default_rng(cfg["seed"] + rank)
        t0 = time.perf_counter()
        for ep in range(1, args.epochs + 1):
            prior.train()
            perm = torch.from_numpy(rng.permutation(len(tr)))
            losses = []
            for s in range(0, len(tr), args.batch):
                idx = perm[s:s + args.batch]
                ctx = tr.ctx(idx, device)
                y = tr.y_patch[idx].to(device)
                tm = tr.tmask_patch[idx].to(device)
                loss = -prior.log_prob_per_dim(y, ctx, target_mask_patch=tm).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                ema.update(prior)
                losses.append(float(loss))
            sched.step()
            ema_model = copy.deepcopy(prior)
            ema_model.load_state_dict(ema.state_dict()["model"])
            v = mean_nll(ema_model, va, device)
            hist.append({"epoch": ep, "train_nll": float(np.mean(losses)), "val_nll_ema": v})
            if v < best[0]:
                best = (v, ep, copy.deepcopy(ema_model.state_dict()))
            if ep % 5 == 0 or ep == 1:
                print(f"[rank {rank} | ep {ep:02d}] train NLL {np.mean(losses):.4f} | val NLL (EMA) {v:.4f} "
                      f"| best {best[0]:.4f}@{best[1]}", flush=True)

        prior.load_state_dict(best[2])
        torch.save({"rank": rank, "trainable": "all" if args.train_all else args.trainable, "config": cfg, "lowrank_prior": best[2], "best_epoch": best[1],
                    "stage2_ckpt": args.stage2_ckpt}, os.path.join(args.out, f"lowrank_r{rank}.pt"))
        tr_sub = ContextCache(**{f: getattr(tr, f)[torch.linspace(0, len(tr) - 1, len(va)).round().long()]
                                 for f in tr.__dataclass_fields__})
        ens = prior_ensemble(prior, va, args.M, device)
        r = score(ens, va, device)
        r_tr = score(prior_ensemble(prior, tr_sub, args.M, device), tr_sub, device)
        lw = lw_err(ens, va)
        init = build(cfg, rank).to(device)
        init.load_state_dict(s2_prior_state, strict=False)
        ens0 = prior_ensemble(init, va, args.M, device)
        lw0, r0 = lw_err(ens0, va), score(ens0, va, device)
        results[f"r{rank}"] = {"val_nll_init": nll0, "val_nll_best": best[0], "best_epoch": best[1],
                               "train_sec": time.perf_counter() - t0, "history": hist, "val": r,
                               "train_subset": {k: r_tr[k] for k in ("energy_score", "crps", "pit_cov90")},
                               "lw_corr_fro_err_M32": lw, "stage2_diag_prior": {"val": r0, "lw_corr_fro_err_M32": lw0}}
        print(f"[rank {rank}] val NLL {nll0:.4f} -> {best[0]:.4f} (ep {best[1]}) | ES {r['energy_score']:.4f} "
              f"CRPS {r['crps']:.4f} | PITcov90 {r['pit_cov90']:.3f} SSR {r['spread_skill_ratio']:.3f} | "
              f"VaR05 20d {r['cum20d_var05_breach']:.3f} | LW {lw:.4f} (diag {lw0:.4f}, ES {r0['energy_score']:.4f}) | "
              f"train ES {r_tr['energy_score']:.4f}", flush=True)
        json.dump(results, open(os.path.join(args.out, "lowrank_results.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
