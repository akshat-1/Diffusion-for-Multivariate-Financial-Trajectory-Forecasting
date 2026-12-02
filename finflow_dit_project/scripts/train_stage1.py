"""Stage 1: Baseline Direct Patched Conditional Flow Matching (Experiment A)
with matched (ema_encoder, ema_dit) pairing, Common Random Numbers (CRN)
across standardized Euler/Heun/RK4 NFE sweeps, masked source samples,
target-mask-aware losses/metrics, and Classical Baselines.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from finflow_dit.baselines.classical import HistoricalBlockBootstrap, MultivariateEWMABaseline
from finflow_dit.data.dataset import FinancialTrajectoryDataset, chronological_split_indices, unpatchify
from finflow_dit.data.preprocessing import (
    compute_past_only_features,
    generate_synthetic_market_data,
    load_market_panel_from_csv,
)
from finflow_dit.flow.losses import cfm_loss, sample_flow_time
from finflow_dit.flow.metrics import (
    ensemble_forecast_metrics,
    FactoredVariogramScore,
    interval_coverage_and_width,
    marginal_crps,
    per_horizon_lw_corr_error,
    point_forecast_metrics,
    stylized_facts_and_vol_diagnostics,
    unbiased_energy_score,
)
from finflow_dit.flow.ode_solvers import chunked_ode_rollout, nfe_to_steps
from finflow_dit.models.market_encoder import MarketEncoder
from finflow_dit.models.patched_dit import EMAWrapper, PatchedFlowDiT
from finflow_dit.models.source_prior import apply_asset_mask


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def build_panel_and_splits(cfg: Dict[str, Any]):
    dcfg = cfg["data"]
    if dcfg["source"] == "synthetic":
        raw = generate_synthetic_market_data(
            num_days=dcfg["num_days"],
            num_assets=dcfg["num_assets"],
            num_sectors=dcfg["num_sectors"],
            seed=cfg["seed"],
        )
    elif dcfg["source"] == "csv":
        if not dcfg.get("csv_path"):
            raise ValueError("data.csv_path must be set when data.source == 'csv'.")
        raw = load_market_panel_from_csv(dcfg["csv_path"])
    else:
        raise ValueError(f"Unsupported data.source: {dcfg['source']}")

    panel = compute_past_only_features(
        raw_data=raw,
        cal_prefix_days=dcfg["cal_prefix_days"],
        vol_window=dcfg["vol_window"],
        vol_floor_percentile=dcfg["vol_floor_percentile"],
    )
    splits = chronological_split_indices(
        num_days=len(panel.dates),
        cal_prefix_days=dcfg["cal_prefix_days"],
        lookback=dcfg["lookback"],
        horizon=dcfg["horizon"],
        train_frac=dcfg["train_frac"],
        val_frac=dcfg["val_frac"],
        purge_gap=dcfg["purge_gap"],
    )
    return panel, splits


def evaluate_ensemble_predictions(
    ens_y: torch.Tensor,
    true_y: torch.Tensor,
    variogram_fn: FactoredVariogramScore,
    target_mask: Optional[torch.Tensor] = None,
    scale_t: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    """Backward-compatible alias for `metrics.ensemble_forecast_metrics`."""
    return ensemble_forecast_metrics(ens_y, true_y, variogram_fn, target_mask=target_mask, scale_t=scale_t)


def generate_common_base_noise(
    val_loader: DataLoader,
    num_samples: int,
    seed: int,
) -> List[torch.Tensor]:
    """Pre-draw one deterministic base N(0, I) noise tensor per validation batch
    for Common Random Numbers (CRN) across all solvers and NFE budgets.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    eps_list = []
    for batch in val_loader:
        B, H_p, N, p = batch["future_y_patch"].shape
        eps = torch.randn((B, num_samples, H_p, N, p), generator=gen, dtype=torch.float32)
        eps_list.append(eps)
    return eps_list


@torch.no_grad()
def evaluate_cfm_nfe_sweep(
    encoder: MarketEncoder,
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
    crn_seed: int = 42,
    base_eps_list: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate matched (encoder, dit) across solvers and NFE budgets using
    Common Random Numbers (CRN) and strict inactive-asset source masking.
    """
    encoder.eval()
    dit.eval()
    if base_eps_list is None:
        base_eps_list = generate_common_base_noise(val_loader, num_samples=num_samples, seed=crn_seed)

    results: Dict[str, Dict[str, float]] = {}
    for solver in solvers:
        for nfe in nfe_budgets:
            try:
                steps = nfe_to_steps(solver, nfe)
            except ValueError:
                continue

            t0 = time.perf_counter()
            all_ens, all_true, all_tmask, all_scale, all_straight = [], [], [], [], []
            for b_idx, batch in enumerate(val_loader):
                past_x = batch["past_x"].to(device)
                adj = batch["adj"].to(device)
                sec = batch["sector_ids"].to(device)
                mask = batch["asset_mask"].to(device)
                y_true = batch["future_y_norm"].to(device)
                t_mask = batch["target_mask"].to(device)

                ctx = encoder(past_x, adj, sec, asset_mask=mask)
                # Common base noise masked strictly on inactive assets
                xi_0 = apply_asset_mask(base_eps_list[b_idx].to(device), mask)

                z1_ens, actual_nfe, straight = chunked_ode_rollout(
                    vel_net=dit,
                    xi_0_ens=xi_0,
                    ctx=ctx,
                    sector_ids=sec,
                    solver=solver,
                    num_steps=steps,
                    chunk_size=chunk_size,
                    return_straightness=True,
                    use_bf16_autocast=use_bf16,
                )
                ens_y = unpatchify(z1_ens, patch_size=patch_size)
                all_ens.append(ens_y.cpu())
                all_true.append(y_true.cpu())
                all_tmask.append(t_mask.cpu())
                all_scale.append(batch["scale_t"].float().cpu())
                if straight is not None:
                    all_straight.append(straight.cpu())

            wall_sec = time.perf_counter() - t0
            ens_cat = torch.cat(all_ens, dim=0)
            true_cat = torch.cat(all_true, dim=0)
            tmask_cat = torch.cat(all_tmask, dim=0)
            metrics = evaluate_ensemble_predictions(
                ens_cat, true_cat, variogram_fn, target_mask=tmask_cat, scale_t=torch.cat(all_scale, dim=0)
            )
            metrics["ode_nfe"] = int(actual_nfe)
            metrics["eval_wall_sec"] = float(wall_sec)
            if all_straight:
                metrics["straightness_cost"] = float(torch.cat(all_straight, dim=0).mean().item())
            results[f"{solver}_nfe{nfe}"] = metrics
    return results


def run_stage1(cfg: Dict[str, Any]) -> Dict[str, Any]:
    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])
    use_bf16 = bool(cfg.get("use_bf16_autocast", False) and device.type == "cuda")

    panel, splits = build_panel_and_splits(cfg)
    dcfg, mcfg, s1 = cfg["data"], cfg["model"], cfg["stage1"]
    os.makedirs(s1["out_dir"], exist_ok=True)

    train_ds = FinancialTrajectoryDataset(
        panel, splits["train"], lookback=dcfg["lookback"], horizon=dcfg["horizon"], patch_size=dcfg["patch_size"]
    )
    val_ds = FinancialTrajectoryDataset(
        panel, splits["val"], lookback=dcfg["lookback"], horizon=dcfg["horizon"], patch_size=dcfg["patch_size"]
    )
    train_loader = DataLoader(train_ds, batch_size=s1["batch_size"], shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=s1["batch_size"], shuffle=False, drop_last=False)

    num_assets = panel.log_returns.shape[1]
    num_sectors = int(panel.sector_ids.max()) + 1
    variogram_fn = FactoredVariogramScore(horizon=dcfg["horizon"], num_assets=num_assets, seed=cfg["seed"])

    # 1. Classical Baselines on Validation Split (target-mask-aware)
    val_true_y = torch.stack([val_ds[i]["future_y_norm"] for i in range(len(val_ds))], dim=0)
    val_tmask = torch.stack([val_ds[i]["target_mask"] for i in range(len(val_ds))], dim=0)
    val_scale = torch.stack([val_ds[i]["scale_t"] for i in range(len(val_ds))], dim=0).float()
    boot = HistoricalBlockBootstrap(panel, horizon=dcfg["horizon"], seed=cfg["seed"])
    ewma = MultivariateEWMABaseline(panel, lookback=dcfg["lookback"], horizon=dcfg["horizon"], seed=cfg["seed"])

    t0 = time.perf_counter()
    boot_ens = boot.sample_ensemble(splits["val"], num_samples=s1["eval_ensemble_size"])
    boot_metrics = evaluate_ensemble_predictions(boot_ens, val_true_y, variogram_fn, target_mask=val_tmask, scale_t=val_scale)
    boot_metrics["eval_wall_sec"] = float(time.perf_counter() - t0)

    t0 = time.perf_counter()
    ewma_ens = ewma.sample_ensemble(splits["val"], num_samples=s1["eval_ensemble_size"])
    ewma_metrics = evaluate_ensemble_predictions(ewma_ens, val_true_y, variogram_fn, target_mask=val_tmask, scale_t=val_scale)
    ewma_metrics["eval_wall_sec"] = float(time.perf_counter() - t0)

    # 2. Build MarketEncoder + PatchedFlowDiT with MATCHED EMA wrappers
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

    ema_encoder = EMAWrapper(encoder, decay=s1["ema_decay"])
    ema_dit = EMAWrapper(dit, decay=s1["ema_decay"])
    optimizer = torch.optim.AdamW(
        list(encoder.parameters()) + list(dit.parameters()),
        lr=s1["lr"],
        weight_decay=s1["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=s1["epochs"], eta_min=1e-5
    )

    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()

    train_history = []
    t_train_start = time.perf_counter()
    for epoch in range(1, s1["epochs"] + 1):
        encoder.train()
        dit.train()
        epoch_losses = []

        for batch in train_loader:
            past_x = batch["past_x"].to(device)
            adj = batch["adj"].to(device)
            sec = batch["sector_ids"].to(device)
            mask = batch["asset_mask"].to(device)
            y_patch = batch["future_y_patch"].to(device)
            t_mask_patch = batch["target_mask_patch"].to(device)

            B = y_patch.shape[0]
            # Strictly mask Gaussian source samples on inactive assets
            xi_0 = apply_asset_mask(torch.randn_like(y_patch), mask)
            tau = sample_flow_time(B, device=device, mode=s1["time_sampling"])
            tau_v = tau.view(B, 1, 1, 1)
            z_tau = (1.0 - tau_v) * xi_0 + tau_v * y_patch
            u_target = y_patch - xi_0

            with autocast_ctx:
                ctx = encoder(past_x, adj, sec, asset_mask=mask)
                v_pred = dit(z_tau, tau, ctx, sec)
                loss = cfm_loss(
                    v_pred,
                    u_target,
                    loss_type=s1["cfm_loss_type"],
                    asset_mask=mask,
                    target_mask_patch=t_mask_patch,
                )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(encoder.parameters()) + list(dit.parameters()), max_norm=s1["grad_clip"]
            )
            optimizer.step()
            ema_encoder.update(encoder)
            ema_dit.update(dit)
            epoch_losses.append(float(loss.item()))

        mean_loss = float(np.mean(epoch_losses))
        scheduler.step()
        train_history.append({"epoch": epoch, "cfm_loss": mean_loss})
        print(f"[Stage 1 | Epoch {epoch:03d}/{s1['epochs']}] CFM Loss: {mean_loss:.5f}")

    train_wall_sec = time.perf_counter() - t_train_start

    # 3. Standardized CRN NFE Sweep using MATCHED (ema_encoder, ema_dit)
    nfe_results = evaluate_cfm_nfe_sweep(
        encoder=ema_encoder.ema_model,
        dit=ema_dit.ema_model,
        val_loader=val_loader,
        variogram_fn=variogram_fn,
        device=device,
        patch_size=dcfg["patch_size"],
        num_samples=s1["eval_ensemble_size"],
        solvers=s1["eval_solvers"],
        nfe_budgets=s1["eval_nfe_budgets"],
        chunk_size=s1["rollout_chunk_size"],
        use_bf16=use_bf16,
        crn_seed=cfg["seed"] + 1000,
    )

    # 4. Save matched Stage 1 checkpoint (both online and matched EMA pairs)
    ckpt_path = os.path.join(s1["out_dir"], "stage1_checkpoint.pt")
    torch.save(
        {
            "config": cfg,
            "encoder": encoder.state_dict(),
            "ema_encoder": ema_encoder.state_dict(),
            "dit": dit.state_dict(),
            "ema_dit": ema_dit.state_dict(),
            "num_assets": num_assets,
            "num_sectors": num_sectors,
        },
        ckpt_path,
    )

    summary = {
        "train_wall_sec": float(train_wall_sec),
        "train_history": train_history,
        "baselines": {"historical_bootstrap": boot_metrics, "multivariate_ewma": ewma_metrics},
        "exp_a_gaussian_cfm_nfe_sweep": nfe_results,
        "checkpoint": ckpt_path,
    }
    with open(os.path.join(s1["out_dir"], "stage1_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[Stage 1 Complete] Saved matched checkpoint to {ckpt_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Stage 1 Baseline Patched CFM (Exp A).")
    parser.add_argument("--config", type=str, default="configs/smoke_n15.json")
    args = parser.parse_args()
    with open(args.config, "r") as f:
        cfg = json.load(f)
    run_stage1(cfg)


if __name__ == "__main__":
    main()
