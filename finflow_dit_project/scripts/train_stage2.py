"""Stage 2: Static Conditional Source Prior with true frozen-context local
neighborhood SW2 / Sinkhorn matching, matched EMA initialization from Stage 1,
Experiment R (Direct Prior-Only Forecasting, 0 ODE NFE + end-to-end latency),
and Static-Prior CFM evaluated with Common Random Numbers across Euler/Heun/RK4.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from finflow_dit.data.dataset import FinancialTrajectoryDataset, unpatchify
from finflow_dit.flow.losses import (
    cfm_loss,
    compute_context_mean,
    context_knn,
    gaussian_prior_nll,
    local_sinkhorn_divergence,
    sample_flow_time,
    sliced_wasserstein_2,
)
from finflow_dit.flow.metrics import (
    FactoredVariogramScore,
    interval_coverage_and_width,
    marginal_crps,
    per_horizon_lw_corr_error,
    point_forecast_metrics,
    stylized_facts_and_vol_diagnostics,
    unbiased_energy_score,
)
from finflow_dit.flow.ode_solvers import chunked_ode_rollout, nfe_to_steps
from finflow_dit.models.market_encoder import MarketContext, MarketEncoder, assert_frozen_eval, freeze_encoder
from finflow_dit.models.patched_dit import EMAWrapper, PatchedFlowDiT
from finflow_dit.models.source_prior import ConditionalSourcePrior
from scripts.train_stage1 import (
    build_panel_and_splits,
    generate_common_base_noise,
    resolve_device,
    set_seed,
)


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    stage_cfg: Dict[str, Any],
    num_epochs: int,
) -> Optional[torch.optim.lr_scheduler.CosineAnnealingLR]:
    """Per-epoch cosine decay matching Stage 1 (`lr_schedule`: "cosine" | "constant")."""
    if stage_cfg.get("lr_schedule", "cosine") == "constant":
        return None
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(num_epochs), 1), eta_min=float(stage_cfg.get("eta_min", 1e-5))
    )


@torch.no_grad()
def compute_train_context_mean(
    encoder: MarketEncoder,
    train_dataset: FinancialTrajectoryDataset,
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 0,
) -> torch.Tensor:
    """Streaming (1, d_h) FP32 mean of frozen-encoder `global_emb` over the FULL
    training split. O(d_h) memory, so it scales to arbitrarily many windows.
    Must be computed once, frozen, and stored in every downstream checkpoint.
    """
    assert_frozen_eval(encoder)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=num_workers)
    total: Optional[torch.Tensor] = None
    count = 0
    for batch in loader:
        ctx = encoder(
            batch["past_x"].to(device),
            batch["adj"].to(device),
            batch["sector_ids"].to(device),
            asset_mask=batch["asset_mask"].to(device),
        )
        g = ctx.global_emb.detach().double()
        total = g.sum(dim=0, keepdim=True) if total is None else total + g.sum(dim=0, keepdim=True)
        count += int(g.shape[0])
    if total is None or count == 0:
        raise ValueError("Cannot compute train context mean on an empty training split.")
    return (total / float(count)).float().cpu()


@torch.no_grad()
def build_local_context_neighbors(
    encoder: MarketEncoder,
    dataset: FinancialTrajectoryDataset,
    device: torch.device,
    neighborhood_size: int = 24,
    batch_size: int = 64,
    context_mean: Optional[torch.Tensor] = None,
    knn_chunk_size: int = 4096,
) -> Tuple[torch.Tensor, MarketContext, torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Precompute frozen-context caches and cosine k-NN local neighborhood indices
    STRICTLY using training historical context `global_emb` (zero target leakage).

    `context_mean` must be the frozen TRAIN-split mean from `compute_train_context_mean`.
    If omitted (unit tests only), the mean of `dataset` itself is used.

    Returns:
      nn_idx:          (N_train, B_g) LongTensor of neighbor dataset positions
      all_ctx:         MarketContext cached on CPU for all N_train active items
      all_y_patch:     (N_train, H_p, N, p) FloatTensor on CPU
      all_tmask_patch: (N_train, H_p, N, p) BoolTensor on CPU
      knn_diag:        {knn_mean_cos_sim, all_pairs_mean_cos_sim, knn_separation_gap}
    """
    assert_frozen_eval(encoder)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    stocks_list, glob_list, mask_list, y_list, tm_list = [], [], [], [], []
    for batch in loader:
        ctx = encoder(
            batch["past_x"].to(device),
            batch["adj"].to(device),
            batch["sector_ids"].to(device),
            asset_mask=batch["asset_mask"].to(device),
        )
        stocks_list.append(ctx.stocks.cpu())
        glob_list.append(ctx.global_emb.cpu())
        mask_list.append(ctx.asset_mask.cpu())
        y_list.append(batch["future_y_patch"].cpu())
        tm_list.append(batch["target_mask_patch"].cpu())

    all_stocks = torch.cat(stocks_list, dim=0)
    all_glob = torch.cat(glob_list, dim=0)
    all_mask = torch.cat(mask_list, dim=0)
    all_y = torch.cat(y_list, dim=0)
    all_tm = torch.cat(tm_list, dim=0)

    if context_mean is None:
        context_mean = compute_context_mean(all_glob)
    _, nn_idx, knn_diag = context_knn(
        all_glob, k=neighborhood_size, context_mean=context_mean, chunk_size=knn_chunk_size
    )

    all_ctx = MarketContext(stocks=all_stocks, global_emb=all_glob, asset_mask=all_mask)
    return nn_idx, all_ctx, all_y, all_tm, knn_diag


@torch.no_grad()
def evaluate_experiment_r_direct_prior(
    encoder: MarketEncoder,
    prior: ConditionalSourcePrior,
    val_loader: DataLoader,
    variogram_fn: FactoredVariogramScore,
    device: torch.device,
    patch_size: int,
    num_samples: int,
    crn_seed: int = 1042,
    base_eps_list: Optional[List[torch.Tensor]] = None,
) -> Dict[str, float]:
    """Experiment R: Direct Prior-Only Forecasting (0 ODE NFE, full end-to-end latency)."""
    assert_frozen_eval(encoder)
    prior.eval()
    if base_eps_list is None:
        base_eps_list = generate_common_base_noise(val_loader, num_samples=num_samples, seed=crn_seed)

    t0 = time.perf_counter()
    all_ens, all_true, all_tmask, all_prior_vol, sat_records, all_scale = [], [], [], [], [], []
    ind_disps = []

    for b_idx, batch in enumerate(val_loader):
        past_x = batch["past_x"].to(device)
        adj = batch["adj"].to(device)
        sec = batch["sector_ids"].to(device)
        mask = batch["asset_mask"].to(device)
        y_true = batch["future_y_norm"].to(device)
        y_patch = batch["future_y_patch"].to(device)
        t_mask = batch["target_mask"].to(device)
        t_mask_patch = batch["target_mask_patch"].to(device)

        ctx = encoder(past_x, adj, sec, asset_mask=mask)
        xi_ens = prior.sample_with_eps(ctx, base_eps_list[b_idx].to(device))
        ens_y = unpatchify(xi_ens, patch_size=patch_size)

        # Target-masked independent-coupling displacement E[||Y - xi||^2 / D_active]
        tm_f = t_mask_patch.unsqueeze(1).float()
        denom = tm_f.sum(dim=(2, 3, 4)).clamp_min(1.0)
        disp = ((xi_ens - y_patch.unsqueeze(1)).pow(2) * tm_f).sum(dim=(2, 3, 4)) / denom
        ind_disps.append(disp.mean(dim=1).cpu())

        all_ens.append(ens_y.cpu())
        all_true.append(y_true.cpu())
        all_tmask.append(t_mask.cpu())
        all_prior_vol.append(prior.horizon_aggregated_scale(ctx).cpu())
        all_scale.append(batch["scale_t"].float().cpu())
        sat_records.append(prior.boundary_saturation_stats(ctx))

    wall_sec = time.perf_counter() - t0
    ens_cat = torch.cat(all_ens, dim=0)
    true_cat = torch.cat(all_true, dim=0)
    tmask_cat = torch.cat(all_tmask, dim=0)
    prior_vol_cat = torch.cat(all_prior_vol, dim=0)

    es = float(unbiased_energy_score(ens_cat, true_cat, target_mask=tmask_cat).item())
    _, vs_dict = variogram_fn(ens_cat, true_cat, target_mask=tmask_cat)
    metrics = {
        "ode_nfe": 0,
        "end_to_end_eval_wall_sec": float(wall_sec),
        "independent_coupling_displacement": float(torch.cat(ind_disps, dim=0).mean().item()),
        "energy_score": es,
        "crps": marginal_crps(ens_cat, true_cat, target_mask=tmask_cat),
        "lw_corr_fro_err": per_horizon_lw_corr_error(ens_cat, true_cat, target_mask=tmask_cat),
        "prior_sigma_mean": float(np.mean([r["sigma_mean"] for r in sat_records])),
        "prior_frac_near_min": float(np.mean([r["frac_near_min"] for r in sat_records])),
        "prior_frac_near_max": float(np.mean([r["frac_near_max"] for r in sat_records])),
    }
    metrics.update(vs_dict)
    metrics.update(interval_coverage_and_width(ens_cat, true_cat, alpha=0.10, target_mask=tmask_cat))
    metrics.update(interval_coverage_and_width(ens_cat, true_cat, alpha=0.50, target_mask=tmask_cat))
    metrics.update(point_forecast_metrics(ens_cat, true_cat, target_mask=tmask_cat))
    metrics.update(
        stylized_facts_and_vol_diagnostics(
            ens_cat,
            true_cat,
            prior_horizon_scale=prior_vol_cat,
            target_mask=tmask_cat,
            scale_t=torch.cat(all_scale, dim=0),
        )
    )
    return metrics


@torch.no_grad()
def evaluate_prior_plus_cfm(
    encoder: MarketEncoder,
    prior: ConditionalSourcePrior,
    dit: PatchedFlowDiT,
    val_loader: DataLoader,
    variogram_fn: FactoredVariogramScore,
    device: torch.device,
    patch_size: int,
    num_samples: int,
    solvers: list,
    nfe_budgets: list,
    chunk_size: int,
    use_bf16: bool,
    crn_seed: int = 1042,
    base_eps_list: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate (encoder, prior, dit) across Euler/Heun/RK4 and NFE budgets using
    Common Random Numbers (CRN) mapped through the prior's reparameterization.
    """
    assert_frozen_eval(encoder)
    prior.eval()
    dit.eval()
    if base_eps_list is None:
        base_eps_list = generate_common_base_noise(val_loader, num_samples=num_samples, seed=crn_seed)

    out: Dict[str, Dict[str, float]] = {}
    for solver in solvers:
        for nfe in nfe_budgets:
            try:
                steps = nfe_to_steps(solver, nfe)
            except ValueError:
                continue

            t0 = time.perf_counter()
            all_ens, all_true, all_tmask, all_straight = [], [], [], []

            for b_idx, batch in enumerate(val_loader):
                past_x = batch["past_x"].to(device)
                adj = batch["adj"].to(device)
                sec = batch["sector_ids"].to(device)
                mask = batch["asset_mask"].to(device)
                y_true = batch["future_y_norm"].to(device)
                t_mask = batch["target_mask"].to(device)

                ctx = encoder(past_x, adj, sec, asset_mask=mask)
                xi_ens = prior.sample_with_eps(ctx, base_eps_list[b_idx].to(device))
                z1_ens, actual_nfe, straight = chunked_ode_rollout(
                    vel_net=dit,
                    xi_0_ens=xi_ens,
                    ctx=ctx,
                    sector_ids=sec,
                    solver=solver,
                    num_steps=steps,
                    chunk_size=chunk_size,
                    return_straightness=True,
                    use_bf16_autocast=use_bf16,
                )
                all_ens.append(unpatchify(z1_ens, patch_size=patch_size).cpu())
                all_true.append(y_true.cpu())
                all_tmask.append(t_mask.cpu())
                if straight is not None:
                    all_straight.append(straight.cpu())

            wall_sec = time.perf_counter() - t0
            ens_cat = torch.cat(all_ens, dim=0)
            true_cat = torch.cat(all_true, dim=0)
            tmask_cat = torch.cat(all_tmask, dim=0)
            es = float(unbiased_energy_score(ens_cat, true_cat, target_mask=tmask_cat).item())
            _, vs_dict = variogram_fn(ens_cat, true_cat, target_mask=tmask_cat)
            m = {
                "ode_nfe": int(actual_nfe),
                "eval_wall_sec": float(wall_sec),
                "energy_score": es,
                "crps": marginal_crps(ens_cat, true_cat, target_mask=tmask_cat),
                "lw_corr_fro_err": per_horizon_lw_corr_error(ens_cat, true_cat, target_mask=tmask_cat),
                "straightness_cost": float(torch.cat(all_straight, dim=0).mean().item()),
            }
            m.update(vs_dict)
            m.update(interval_coverage_and_width(ens_cat, true_cat, alpha=0.10, target_mask=tmask_cat))
            m.update(interval_coverage_and_width(ens_cat, true_cat, alpha=0.50, target_mask=tmask_cat))
            m.update(point_forecast_metrics(ens_cat, true_cat, target_mask=tmask_cat))
            out[f"{solver}_nfe{nfe}"] = m
    return out


def run_stage2(cfg: Dict[str, Any], stage1_ckpt: str) -> Dict[str, Any]:
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])
    use_bf16 = bool(cfg.get("use_bf16_autocast", False) and device.type == "cuda")

    panel, splits = build_panel_and_splits(cfg)
    dcfg, mcfg, s2 = cfg["data"], cfg["model"], cfg["stage2"]
    os.makedirs(s2["out_dir"], exist_ok=True)

    # Load MATCHED Stage 1 EMA encoder & EMA DiT (identical pair evaluated in Stage 1)
    ckpt = torch.load(stage1_ckpt, map_location=device)
    num_assets = int(ckpt["num_assets"])
    num_sectors = int(ckpt["num_sectors"])

    encoder = MarketEncoder(
        num_assets=num_assets,
        num_sectors=num_sectors,
        lookback=dcfg["lookback"],
        in_features=mcfg["in_features"],
        d_h=mcfg["d_h"],
        temp_layers=mcfg["temp_layers"],
        temp_heads=mcfg["temp_heads"],
        gnn_layers=mcfg["gnn_layers"],
        gnn_heads=mcfg["gnn_heads"],
        dropout=mcfg["dropout"],
    ).to(device)
    enc_state = ckpt["ema_encoder"]["model"] if "ema_encoder" in ckpt else ckpt["encoder"]
    encoder.load_state_dict(enc_state)
    freeze_encoder(encoder)
    assert_frozen_eval(encoder)

    prior_train_ds = FinancialTrajectoryDataset(
        panel,
        splits["train"],
        lookback=dcfg["lookback"],
        horizon=dcfg["horizon"],
        patch_size=dcfg["patch_size"],
        stride=dcfg.get("block_a_stride", 5),
    )
    full_train_ds = FinancialTrajectoryDataset(
        panel, splits["train"], lookback=dcfg["lookback"], horizon=dcfg["horizon"], patch_size=dcfg["patch_size"]
    )
    val_ds = FinancialTrajectoryDataset(
        panel, splits["val"], lookback=dcfg["lookback"], horizon=dcfg["horizon"], patch_size=dcfg["patch_size"]
    )

    cfm_loader = DataLoader(full_train_ds, batch_size=s2["batch_size"], shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=s2["batch_size"], shuffle=False, drop_last=False)
    variogram_fn = FactoredVariogramScore(horizon=dcfg["horizon"], num_assets=num_assets, seed=cfg["seed"])

    # Common base noise shared across Experiment R and all Stage 2 solver/NFE budgets
    crn_eps_list = generate_common_base_noise(
        val_loader, num_samples=s2["eval_ensemble_size"], seed=cfg["seed"] + 1000
    )

    # Frozen TRAIN-split global_emb mean (P0 #1): computed once over the full stride-1
    # training split, reused for every k-NN rebuild and persisted for Stages 3-5.
    train_global_mean = compute_train_context_mean(
        encoder, full_train_ds, device=device, batch_size=max(s2["batch_size"], 32)
    )
    knn_chunk_size = int(s2.get("knn_chunk_size", 4096))

    # 1. Train Static Conditional Source Prior (NLL + Local Context-Neighborhood SW2 / Sinkhorn)
    prior = ConditionalSourcePrior(
        horizon=dcfg["horizon"],
        patch_size=dcfg["patch_size"],
        d_h=mcfg["d_h"],
        hidden_dim=mcfg["prior_hidden_dim"],
        sigma_min=mcfg["prior_sigma_min"],
        sigma_max=mcfg["prior_sigma_max"],
    ).to(device)
    ema_prior = EMAWrapper(prior, decay=s2["ema_prior_decay"])
    prior_opt = torch.optim.AdamW(prior.parameters(), lr=s2["prior_lr"], weight_decay=s2["weight_decay"])
    prior_sched = build_cosine_scheduler(prior_opt, s2, s2["prior_epochs"])

    dist_scope = s2.get("dist_scope", "local")
    num_groups_per_step = int(s2.get("num_groups_per_step", 4))
    neighborhood_size = int(s2.get("neighborhood_size", 24))
    rng = np.random.default_rng(cfg["seed"])

    prior_history = []
    for epoch in range(1, s2["prior_epochs"] + 1):
        assert_frozen_eval(encoder)
        prior_train_ds.set_random_offset(rng)
        prior.train()
        ep_nll, ep_dist = [], []
        knn_diag = {"knn_mean_cos_sim": float("nan"), "all_pairs_mean_cos_sim": float("nan"), "knn_separation_gap": float("nan")}

        if dist_scope == "local":
            nn_idx, all_ctx, all_y, all_tm, knn_diag = build_local_context_neighbors(
                encoder=encoder,
                dataset=prior_train_ds,
                device=device,
                neighborhood_size=neighborhood_size,
                batch_size=max(s2["batch_size"], 32),
                context_mean=train_global_mean,
                knn_chunk_size=knn_chunk_size,
            )
            n_items = len(prior_train_ds)
            anchor_perm = rng.permutation(n_items)

            for start in range(0, n_items, num_groups_per_step):
                anchors = anchor_perm[start : start + num_groups_per_step]
                anchor_t = torch.from_numpy(anchors).long()
                ctx_a = all_ctx.index_select(anchor_t).to(device)
                y_a = all_y[anchor_t].to(device)
                tm_a = all_tm[anchor_t].to(device)

                loss_nll = gaussian_prior_nll(prior, y_a, ctx_a, target_mask_patch=tm_a)

                if s2["lambda_dist"] > 0.0 and nn_idx.shape[1] >= 2:
                    group_losses = []
                    for a_id in anchors:
                        g_ids = nn_idx[int(a_id)]
                        ctx_g = all_ctx.index_select(g_ids).to(device)
                        y_g = all_y[g_ids].to(device)
                        tm_g = all_tm[g_ids].to(device)
                        xi_g = prior.rsample(ctx_g)  # attached for pathwise gradients
                        if s2["dist_loss_type"] == "sw2":
                            gl = sliced_wasserstein_2(
                                xi_g, y_g, num_projections=s2["sw2_projections"], target_mask_patch=tm_g
                            )
                        elif s2["dist_loss_type"] == "sinkhorn":
                            gl = local_sinkhorn_divergence(
                                xi_g, y_g, eps_ot=s2["sinkhorn_eps"], target_mask_patch=tm_g
                            )
                        else:
                            raise ValueError(f"Unsupported dist_loss_type: {s2['dist_loss_type']}")
                        group_losses.append(gl)
                    loss_dist = torch.stack(group_losses).mean()
                else:
                    loss_dist = torch.tensor(0.0, device=device)

                loss = s2["lambda_nll"] * loss_nll + s2["lambda_dist"] * loss_dist
                prior_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(prior.parameters(), max_norm=s2["grad_clip"])
                prior_opt.step()
                ema_prior.update(prior)

                ep_nll.append(float(loss_nll.item()))
                ep_dist.append(float(loss_dist.item()))

        elif dist_scope == "global_ablation":
            prior_loader = DataLoader(prior_train_ds, batch_size=s2["batch_size"], shuffle=True, drop_last=False)
            for batch in prior_loader:
                past_x = batch["past_x"].to(device)
                adj = batch["adj"].to(device)
                sec = batch["sector_ids"].to(device)
                mask = batch["asset_mask"].to(device)
                y_patch = batch["future_y_patch"].to(device)
                t_mask_patch = batch["target_mask_patch"].to(device)

                with torch.no_grad():
                    ctx = encoder(past_x, adj, sec, asset_mask=mask)

                loss_nll = gaussian_prior_nll(prior, y_patch, ctx, target_mask_patch=t_mask_patch)
                if s2["lambda_dist"] > 0.0 and y_patch.shape[0] >= 2:
                    xi_att = prior.rsample(ctx)
                    if s2["dist_loss_type"] == "sw2":
                        loss_dist = sliced_wasserstein_2(
                            xi_att, y_patch, num_projections=s2["sw2_projections"], target_mask_patch=t_mask_patch
                        )
                    elif s2["dist_loss_type"] == "sinkhorn":
                        loss_dist = local_sinkhorn_divergence(
                            xi_att, y_patch, eps_ot=s2["sinkhorn_eps"], target_mask_patch=t_mask_patch
                        )
                    else:
                        raise ValueError(f"Unsupported dist_loss_type: {s2['dist_loss_type']}")
                else:
                    loss_dist = torch.tensor(0.0, device=device)

                loss = s2["lambda_nll"] * loss_nll + s2["lambda_dist"] * loss_dist
                prior_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(prior.parameters(), max_norm=s2["grad_clip"])
                prior_opt.step()
                ema_prior.update(prior)

                ep_nll.append(float(loss_nll.item()))
                ep_dist.append(float(loss_dist.item()))
        else:
            raise ValueError(f"Unsupported stage2.dist_scope: {dist_scope}")

        cur_prior_lr = float(prior_opt.param_groups[0]["lr"])
        if prior_sched is not None:
            prior_sched.step()
        prior_history.append(
            {
                "epoch": epoch,
                "dist_scope": dist_scope,
                "lr": cur_prior_lr,
                "nll": float(np.mean(ep_nll)),
                "dist": float(np.mean(ep_dist)),
                "neighborhood_mean_cos_sim": float(knn_diag["knn_mean_cos_sim"]),
                "all_pairs_mean_cos_sim": float(knn_diag["all_pairs_mean_cos_sim"]),
                "knn_separation_gap": float(knn_diag["knn_separation_gap"]),
            }
        )
        print(
            f"[Stage 2 Prior ({dist_scope}) | Epoch {epoch:03d}/{s2['prior_epochs']}] "
            f"NLL: {np.mean(ep_nll):.5f} | Dist: {np.mean(ep_dist):.5f} | "
            f"kNN CosSim: {knn_diag['knn_mean_cos_sim']:.4f} | AllPairs: {knn_diag['all_pairs_mean_cos_sim']:.4f} | "
            f"LR: {cur_prior_lr:.2e}"
        )

    # 2. Evaluate Experiment R (Direct Prior-Only, 0 ODE NFE)
    frozen_prior = ema_prior.frozen_snapshot()
    exp_r_metrics = evaluate_experiment_r_direct_prior(
        encoder=encoder,
        prior=frozen_prior,
        val_loader=val_loader,
        variogram_fn=variogram_fn,
        device=device,
        patch_size=dcfg["patch_size"],
        num_samples=s2["eval_ensemble_size"],
        base_eps_list=crn_eps_list,
    )
    print(f"[Experiment R | 0 ODE NFE] EnergyScore={exp_r_metrics['energy_score']:.5f} | VS={exp_r_metrics['vs_total']:.5f}")

    # 3. Train Static-Prior CFM DiT initialized from MATCHED Stage 1 EMA DiT
    dit = PatchedFlowDiT(
        horizon=dcfg["horizon"],
        patch_size=dcfg["patch_size"],
        num_assets=num_assets,
        num_sectors=num_sectors,
        d_h=mcfg["d_h"],
        d_model=mcfg["d_model"],
        num_layers=mcfg["dit_layers"],
        num_heads=mcfg["dit_heads"],
        dropout=mcfg["dropout"],
    ).to(device)
    dit_state = ckpt["ema_dit"]["model"] if "ema_dit" in ckpt else ckpt["dit"]
    dit.load_state_dict(dit_state)
    ema_dit = EMAWrapper(dit, decay=s2["ema_dit_decay"])
    dit_opt = torch.optim.AdamW(dit.parameters(), lr=s2["dit_lr"], weight_decay=s2["weight_decay"])
    dit_sched = build_cosine_scheduler(dit_opt, s2, s2["static_cfm_epochs"])
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    cfm_history = []
    for epoch in range(1, s2["static_cfm_epochs"] + 1):
        assert_frozen_eval(encoder)
        dit.train()
        ep_cfm = []
        for batch in cfm_loader:
            past_x = batch["past_x"].to(device)
            adj = batch["adj"].to(device)
            sec = batch["sector_ids"].to(device)
            mask = batch["asset_mask"].to(device)
            y_patch = batch["future_y_patch"].to(device)
            t_mask_patch = batch["target_mask_patch"].to(device)

            with torch.no_grad():
                ctx = encoder(past_x, adj, sec, asset_mask=mask)
                xi_0 = frozen_prior.sample_detached(ctx)

            B = y_patch.shape[0]
            tau = sample_flow_time(B, device=device, mode="uniform")
            tau_v = tau.view(B, 1, 1, 1)
            z_tau = (1.0 - tau_v) * xi_0 + tau_v * y_patch
            u_target = y_patch - xi_0

            with autocast_ctx:
                v_pred = dit(z_tau, tau, ctx, sec)
                loss = cfm_loss(
                    v_pred, u_target, loss_type="mse", asset_mask=mask, target_mask_patch=t_mask_patch
                )

            dit_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dit.parameters(), max_norm=s2["grad_clip"])
            dit_opt.step()
            ema_dit.update(dit)
            ep_cfm.append(float(loss.item()))

        cur_dit_lr = float(dit_opt.param_groups[0]["lr"])
        if dit_sched is not None:
            dit_sched.step()
        cfm_history.append({"epoch": epoch, "lr": cur_dit_lr, "cfm_loss": float(np.mean(ep_cfm))})
        print(
            f"[Stage 2 Static-Prior CFM | Epoch {epoch:03d}/{s2['static_cfm_epochs']}] "
            f"CFM Loss: {np.mean(ep_cfm):.5f} | LR: {cur_dit_lr:.2e}"
        )

    eval_solvers = s2.get("eval_solvers", ["euler", "heun", "rk4"])
    static_cfm_metrics = evaluate_prior_plus_cfm(
        encoder=encoder,
        prior=frozen_prior,
        dit=ema_dit.ema_model,
        val_loader=val_loader,
        variogram_fn=variogram_fn,
        device=device,
        patch_size=dcfg["patch_size"],
        num_samples=s2["eval_ensemble_size"],
        solvers=eval_solvers,
        nfe_budgets=s2["eval_nfe_budgets"],
        chunk_size=s2["rollout_chunk_size"],
        use_bf16=use_bf16,
        base_eps_list=crn_eps_list,
    )

    ckpt_path = os.path.join(s2["out_dir"], "stage2_matched_checkpoint.pt")
    torch.save(
        {
            "config": cfg,
            "encoder": encoder.state_dict(),
            "prior": prior.state_dict(),
            "ema_prior": ema_prior.state_dict(),
            "dit": dit.state_dict(),
            "ema_dit": ema_dit.state_dict(),
            "train_global_mean": train_global_mean,
            "num_assets": num_assets,
            "num_sectors": num_sectors,
        },
        ckpt_path,
    )

    summary = {
        "prior_history": prior_history,
        "static_cfm_history": cfm_history,
        "exp_r_direct_prior_0_ode_nfe": exp_r_metrics,
        "static_prior_cfm_nfe_sweep": static_cfm_metrics,
        "checkpoint": ckpt_path,
    }
    with open(os.path.join(s2["out_dir"], "stage2_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[Stage 2 Complete] Saved matched checkpoint to {ckpt_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 2 Static Conditional Prior + Exp R + Static CFM.")
    parser.add_argument("--config", type=str, default="configs/smoke_n15.json")
    parser.add_argument("--stage1-ckpt", type=str, default="outputs/smoke_stage1/stage1_checkpoint.pt")
    args = parser.parse_args()
    with open(args.config, "r") as f:
        cfg = json.load(f)
    run_stage2(cfg, args.stage1_ckpt)


if __name__ == "__main__":
    main()
