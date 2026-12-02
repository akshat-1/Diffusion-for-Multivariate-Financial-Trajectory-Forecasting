"""Mechanism probes for ODE under-dispersion (validation/train only; test untouched).

P1 effective data: overlap of 20-day targets and temporal adjacency of encoder-context kNN.
P2 memorization (Bertrand et al. 2025: the empirical-optimal velocity reproduces training
   targets): are generated samples closer to training futures than real futures are, and on
   train windows do samples collapse onto that window's own target?
P3 variance trajectory: pooled Var(z_t) along the ODE vs the independent-coupling marginal
   (1-t)^2 E[sigma0^2] + t^2 E[y^2], for Exp A (N(0,I)) and Stage 2 (static prior).

  python scripts/probe_dispersion.py --out outputs/research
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

from finflow_dit.calibration import source_moments  # noqa: E402
from finflow_dit.data.dataset import unpatchify  # noqa: E402
from finflow_dit.flow.losses import context_knn  # noqa: E402
from finflow_dit.models.source_prior import apply_asset_mask  # noqa: E402
from finflow_dit.training.alternating import _build_dit, _build_prior, load_stage2_bundle  # noqa: E402
from scripts.diagnose_calibration import _state, subset_cache  # noqa: E402
from scripts.train_stage1 import build_panel_and_splits, resolve_device, set_seed  # noqa: E402


@torch.no_grad()
def rollout_traj(dit, prior, cache, idx, M, device, steps=16, seed=7):
    """Euler (fine grid) trajectory; returns final samples (n,M,H,N) and pooled variance per t."""
    shape = cache.patch_shape
    var_t = torch.zeros(steps + 1, dtype=torch.float64)
    cnt = 0.0
    finals = []
    for s in range(0, len(idx), 4):
        sub = idx[s:s + 4]
        ctx = cache.ctx(sub, device)
        sec = cache.sector_ids[sub].to(device)
        g = torch.Generator().manual_seed(seed + s)
        eps = torch.randn((len(sub), M, *shape), generator=g).to(device)
        mu, sig = source_moments(prior, ctx, shape)
        x = apply_asset_mask(mu.unsqueeze(1) + sig.unsqueeze(1) * eps, ctx.asset_mask)
        B = len(sub)
        fx = x.reshape(B * M, *shape)
        fctx = ctx.repeat_interleave(M, dim=0)
        fsec = sec.repeat_interleave(M, dim=0)
        m = (cache.tmask_patch[sub].to(device) & ctx.asset_mask[:, None, :, None]).float()  # (B,Hp,N,p)
        def pooled_var(z):
            zz = z.view(B, M, *shape)
            v = zz.var(dim=1, unbiased=True)               # within-context (conditional) variance
            return float((v * m).sum()), float(m.sum())
        dt = 1.0 / steps
        a, c = pooled_var(fx)
        var_t[0] += a
        cnt += c
        for k in range(steps):
            tau = torch.full((B * M,), k * dt, device=device)
            fx = fx + dt * apply_asset_mask(dit(fx, tau, fctx, fsec).float(), fctx.asset_mask)
            var_t[k + 1] += pooled_var(fx)[0]
        finals.append(unpatchify(fx.view(B, M, *shape), patch_size=shape[-1]).squeeze(-1).cpu())
    return torch.cat(finals), (var_t / cnt).tolist()


def flat_future(cache, idx):
    y = cache.y_norm[idx].squeeze(-1)                       # (n,H,N)
    m = cache.tmask[idx].float()
    return (y * m).reshape(len(idx), -1), m.reshape(len(idx), -1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--stage2-ckpt", default="outputs/stage2_centered/stage2_matched_checkpoint.pt")
    ap.add_argument("--stage1-ckpt", default="outputs/stage1_full/stage1_checkpoint.pt")
    ap.add_argument("--out", default="outputs/research")
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--M", type=int, default=32)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = json.load(open(args.config))
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])
    panel, splits = build_panel_and_splits(cfg)
    bx = load_stage2_bundle(cfg, panel, splits, args.stage2_ckpt, device)
    tr, va = bx.train_cache, bx.val_cache
    H = cfg["data"]["horizon"]
    out = {}

    # ---------------- P1: effective data size and kNN temporal adjacency
    n_tr = len(tr)
    dates = tr.date_idx.numpy()
    k = int(cfg["stage2"]["neighborhood_size"])
    _, nn_idx, _ = context_knn(tr.global_emb, k=k, context_mean=bx.context_mean)
    nn = nn_idx[:, 1:].numpy()
    gap = np.abs(dates[nn] - dates[:, None])
    yf, mf = flat_future(tr, torch.arange(n_tr))
    # fraction of target days shared with each neighbor
    share = np.clip(H - gap, 0, H) / H
    out["P1"] = {
        "train_windows": n_tr, "horizon": H,
        "independent_futures_approx": round(n_tr / H, 1),
        "coords_per_future": int(yf.shape[1]),
        "knn_k": k - 1,
        "knn_frac_within_H_days": float((gap < H).mean()),
        "knn_frac_within_5_days": float((gap <= 5).mean()),
        "knn_mean_shared_target_fraction": float(share.mean()),
        "dit_params": int(sum(p.numel() for p in bx.dit.parameters())),
    }
    # local vs global target variance: kNN neighborhoods' futures vs random windows
    loc = []
    for i in range(0, n_tr, 7):
        g = torch.from_numpy(nn_idx[i].numpy())
        loc.append(float(yf[g].var(dim=0).mean()))
    rnd = []
    rng = np.random.default_rng(0)
    for _ in range(len(loc)):
        g = torch.from_numpy(rng.choice(n_tr, size=k, replace=False))
        rnd.append(float(yf[g].var(dim=0).mean()))
    out["P1"]["knn_neighborhood_target_var"] = float(np.mean(loc))
    out["P1"]["random_group_target_var"] = float(np.mean(rnd))
    print("[P1]", json.dumps(out["P1"]), flush=True)

    # ---------------- models
    ck2 = torch.load(args.stage2_ckpt, map_location="cpu")
    ck1 = torch.load(args.stage1_ckpt, map_location="cpu")
    prior = _build_prior(cfg).to(device).eval()
    prior.load_state_dict(_state(ck2["ema_prior"]))
    dit2 = _build_dit(cfg, bx.num_assets, bx.num_sectors).to(device).eval()
    dit2.load_state_dict(_state(ck2["ema_dit"]))
    dit1 = _build_dit(cfg, bx.num_assets, bx.num_sectors).to(device).eval()
    dit1.load_state_dict(_state(ck1["ema_dit"]))
    models = {"exp_a": (dit1, None), "stage2": (dit2, prior)}

    va_idx = torch.linspace(0, len(va) - 1, args.n).round().long()
    tr_idx = torch.linspace(0, n_tr - 1, args.n).round().long()
    y_tr_all, _ = yf, mf
    for name, (dit, pr) in models.items():
        res = {}
        for split, cache, idx in (("val", va, va_idx), ("train", tr, tr_idx)):
            ens, var_t = rollout_traj(dit, pr, cache, idx, args.M, device)
            yv, mv = flat_future(cache, idx)
            e = ens.reshape(len(idx), args.M, -1) * mv[:, None, :]
            # P2: distance (RMS per active coord) to nearest TRAIN future, excluding the window's
            # own neighbourhood (|date gap| < H) so shared target days don't count as memorization
            d_idx = cache.date_idx[idx].numpy()
            denom = mv.sum(dim=1).clamp_min(1)
            def nn_dist(v, i):
                ok = torch.from_numpy(np.abs(dates - d_idx[i]) >= H)
                diff = (y_tr_all[ok] * mv[i] - v[None]) ** 2
                return float(torch.sqrt(diff.sum(1).min() / denom[i]))
            gen_nn = np.mean([nn_dist(e[i, j], i) for i in range(len(idx)) for j in range(0, args.M, 8)])
            real_nn = np.mean([nn_dist(yv[i] * mv[i], i) for i in range(len(idx))])
            # distance of samples to the window's OWN realized target vs to random other targets
            own = float(torch.sqrt(((e - yv[:, None]) ** 2).sum(-1) / denom[:, None]).mean())
            perm = torch.roll(torch.arange(len(idx)), 7)
            other = float(torch.sqrt(((e - (yv[perm] * mv)[:, None]) ** 2).sum(-1) / denom[:, None]).mean())
            pooled_y2 = float((yv ** 2).sum() / mv.sum())
            res[split] = {
                "var_traj": [round(v, 4) for v in var_t],
                "final_cond_var": var_t[-1], "pooled_target_second_moment": pooled_y2,
                "nn_train_dist_generated": float(gen_nn), "nn_train_dist_real": float(real_nn),
                "dist_to_own_target": own, "dist_to_other_target": other,
            }
            print(f"[{name} {split}] Var z_t {np.round(var_t[::4], 3)} | E[y^2] {pooled_y2:.3f} | "
                  f"NN-train dist gen {gen_nn:.3f} vs real {real_nn:.3f} | own {own:.3f} other {other:.3f}", flush=True)
        if pr is not None:
            with torch.no_grad():
                sig2 = []
                for s in range(0, len(va_idx), 16):
                    sub = va_idx[s:s + 16]
                    c = va.ctx(sub, device)
                    _, sg = pr.dist_params(c)
                    msk = (va.tmask_patch[sub].to(device) & c.asset_mask[:, None, :, None]).float()
                    sig2.append(float((sg.pow(2) * msk).sum() / msk.sum()))
            res["val"]["prior_mean_sigma2"] = float(np.mean(sig2))
        out[name] = res
    json.dump(out, open(os.path.join(args.out, "dispersion_probes.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
