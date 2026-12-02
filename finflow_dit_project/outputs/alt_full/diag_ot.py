"""One-off diagnostic: why does KL-masked local OT fall back on NIFTY 50?"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.train_stage1 import build_panel_and_splits
from finflow_dit.training.alternating import load_stage2_bundle, neighborhood_groups, as_mixture
from finflow_dit.flow.losses import kl_masked_local_ot_coupling

cfg = json.load(open("configs/stage1_stage2.json"))
dev = torch.device("cuda")
panel, splits = build_panel_and_splits(cfg)
bx = load_stage2_bundle(cfg, panel, splits, "outputs/stage2_centered/stage2_matched_checkpoint.pt", dev)
mix = as_mixture(bx.prior.eval(), 1.0)
groups, _ = neighborhood_groups(bx.train_cache.global_emb, torch.arange(len(bx.train_cache)), 32,
                                bx.context_mean, np.random.default_rng(0), num_anchors=200)
for delta in (0.05, 0.10):
    for iters in (60, 300):
        no_feas, marg, ok, feas_rate, offd = 0, 0, 0, [], []
        for g in groups:
            ctx = bx.train_cache.ctx(g, dev); y = bx.train_cache.y_patch[g].to(dev)
            u = mix.symmetric_kl_upper_bound(ctx)
            eye = torch.eye(len(g), dtype=torch.bool, device=dev)
            feas_rate.append(float(((u <= delta) & ~eye).float().sum() / (len(g) * (len(g) - 1))))
            torch.manual_seed(0)
            xi = mix.sample_detached(ctx)
            _, _, _, d = kl_masked_local_ot_coupling(xi, y, ctx, mix, delta_context=delta, num_iters=iters,
                                                     context_mean=bx.context_mean)
            if d["fallback"] == 0: ok += 1; offd.append(d["off_diag_rate"])
            elif d["marginal_err"] == 0.0: no_feas += 1
            else: marg += 1
        print(f"delta={delta} iters={iters}: ok={ok} no_feasible_offdiag={no_feas} sinkhorn_not_converged={marg} "
              f"| feasible off-diag pair rate {np.mean(feas_rate):.3f} | off-diag match rate when ok {np.mean(offd):.3f}")
