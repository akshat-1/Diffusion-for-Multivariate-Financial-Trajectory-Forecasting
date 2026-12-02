"""FP32 ODE solvers (Euler, Heun, RK4) with standardized NFE accounting,
exact O(D)-memory discrete Heun constant-velocity straightness cost,
strict inactive-asset masking, chunked rollout execution, and fixed
multi-shape price-path reconstruction.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Optional, Tuple

import torch
import torch.nn as nn

from finflow_dit.models.market_encoder import MarketContext
from finflow_dit.models.source_prior import apply_asset_mask


SOLVER_NFE_PER_STEP = {"euler": 1, "heun": 2, "rk4": 4}


def nfe_to_steps(solver: str, nfe_budget: int) -> int:
    """Convert a target NFE budget into an exact step count for a fixed-step solver."""
    solver = solver.lower()
    if solver not in SOLVER_NFE_PER_STEP:
        raise ValueError(f"Unknown solver '{solver}'. Supported: {list(SOLVER_NFE_PER_STEP.keys())}.")
    per_step = SOLVER_NFE_PER_STEP[solver]
    if nfe_budget < per_step or (nfe_budget % per_step) != 0:
        raise ValueError(
            f"Solver '{solver}' uses {per_step} NFE/step; nfe_budget={nfe_budget} is incompatible."
        )
    return nfe_budget // per_step


def ode_rollout(
    vel_net: nn.Module,
    xi_0: torch.Tensor,            # (B, H_p, N, p)
    ctx: MarketContext,
    sector_ids: torch.Tensor,      # (B, N) or (N,)
    solver: str = "heun",
    num_steps: int = 8,
    return_straightness: bool = False,
    use_bf16_autocast: bool = False,
) -> Tuple[torch.Tensor, int, Optional[torch.Tensor]]:
    """Integrate dz/dtau = v_theta(z, tau, h_t) from tau=0 to tau=1 in strict FP32."""
    solver = solver.lower()
    if solver not in SOLVER_NFE_PER_STEP:
        raise ValueError(f"Unsupported solver: {solver}")
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")

    B, H_p, N, p = xi_0.shape
    device = xi_0.device
    # Always mask inactive asset source coordinates to identically 0.0
    z = apply_asset_mask(xi_0.float(), ctx.asset_mask)
    z0 = z
    dt = 1.0 / float(num_steps)
    nfe = 0

    if ctx.asset_mask is not None:
        active_denom = (ctx.asset_mask.float().sum(dim=1) * H_p * p).clamp_min(1.0)
    else:
        active_denom = None

    def _active_sq_mean(t: torch.Tensor) -> torch.Tensor:
        t_m = apply_asset_mask(t, ctx.asset_mask)
        if active_denom is not None:
            return t_m.pow(2).sum(dim=(1, 2, 3)) / active_denom
        return t_m.pow(2).mean(dim=(1, 2, 3))

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if (use_bf16_autocast and device.type == "cuda")
        else nullcontext()
    )

    def _eval_v(state: torch.Tensor, t_scalar: float) -> torch.Tensor:
        nonlocal nfe
        tau = torch.full((B,), t_scalar, device=device, dtype=torch.float32)
        with autocast_ctx:
            out = vel_net(state, tau, ctx, sector_ids)
        nfe += 1
        return apply_asset_mask(out.float(), ctx.asset_mask)

    sum_v_sq = torch.zeros(B, device=device, dtype=torch.float32) if return_straightness else None

    if solver == "euler":
        for m in range(num_steps):
            k1 = _eval_v(z, m * dt)
            z = z + dt * k1
            if sum_v_sq is not None:
                sum_v_sq = sum_v_sq + _active_sq_mean(k1)
        if sum_v_sq is not None:
            mean_v_sq = sum_v_sq / float(num_steps)
            disp_sq = _active_sq_mean(z - z0)
            straight = (mean_v_sq - disp_sq).clamp_min(0.0)
        else:
            straight = None

    elif solver == "heun":
        for m in range(num_steps):
            t0 = m * dt
            t1 = (m + 1) * dt
            k1 = _eval_v(z, t0)
            z_pred = z + dt * k1
            k2 = _eval_v(z_pred, t1)
            z = z + 0.5 * dt * (k1 + k2)
            if sum_v_sq is not None:
                sum_v_sq = sum_v_sq + _active_sq_mean(k1) + _active_sq_mean(k2)
        if sum_v_sq is not None:
            mean_v_sq = sum_v_sq / (2.0 * float(num_steps))
            disp_sq = _active_sq_mean(z - z0)
            straight = (mean_v_sq - disp_sq).clamp_min(0.0)
        else:
            straight = None

    elif solver == "rk4":
        for m in range(num_steps):
            t0 = m * dt
            tm = (m + 0.5) * dt
            t1 = (m + 1.0) * dt
            k1 = _eval_v(z, t0)
            k2 = _eval_v(z + 0.5 * dt * k1, tm)
            k3 = _eval_v(z + 0.5 * dt * k2, tm)
            k4 = _eval_v(z + dt * k3, t1)
            z = z + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if sum_v_sq is not None:
                step_v_sq = (
                    _active_sq_mean(k1)
                    + 2.0 * _active_sq_mean(k2)
                    + 2.0 * _active_sq_mean(k3)
                    + _active_sq_mean(k4)
                ) / 6.0
                sum_v_sq = sum_v_sq + step_v_sq
        if sum_v_sq is not None:
            mean_v_sq = sum_v_sq / float(num_steps)
            disp_sq = _active_sq_mean(z - z0)
            straight = (mean_v_sq - disp_sq).clamp_min(0.0)
        else:
            straight = None

    z = apply_asset_mask(z, ctx.asset_mask)
    return z, nfe, straight


@torch.no_grad()
def chunked_ode_rollout(
    vel_net: nn.Module,
    xi_0_ens: torch.Tensor,        # (B, M, H_p, N, p)
    ctx: MarketContext,
    sector_ids: torch.Tensor,      # (B, N) or (N,)
    solver: str = "heun",
    num_steps: int = 8,
    chunk_size: int = 128,
    return_straightness: bool = False,
    use_bf16_autocast: bool = False,
) -> Tuple[torch.Tensor, int, Optional[torch.Tensor]]:
    """Chunk B*M candidate rollouts to keep peak VRAM bounded on consumer GPUs."""
    B, M, H_p, N, p = xi_0_ens.shape
    xi_masked = apply_asset_mask(xi_0_ens, ctx.asset_mask)
    flat_xi = xi_masked.reshape(B * M, H_p, N, p)
    flat_ctx = ctx.repeat_interleave(M, dim=0)
    if sector_ids.ndim == 1:
        flat_sec = sector_ids.unsqueeze(0).expand(B * M, N)
    else:
        flat_sec = sector_ids.repeat_interleave(M, dim=0)

    total = B * M
    out_chunks = []
    straight_chunks = []
    nfe_per_call = 0

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        idx = torch.arange(start, end, device=flat_xi.device)
        z_chunk, nfe_c, st_chunk = ode_rollout(
            vel_net=vel_net,
            xi_0=flat_xi[start:end],
            ctx=flat_ctx.index_select(idx),
            sector_ids=flat_sec[start:end],
            solver=solver,
            num_steps=num_steps,
            return_straightness=return_straightness,
            use_bf16_autocast=use_bf16_autocast,
        )
        nfe_per_call = nfe_c
        out_chunks.append(z_chunk)
        if st_chunk is not None:
            straight_chunks.append(st_chunk)

    z1_ens = torch.cat(out_chunks, dim=0).view(B, M, H_p, N, p)
    straight_ens = torch.cat(straight_chunks, dim=0).view(B, M) if return_straightness else None
    return z1_ens, nfe_per_call, straight_ens


def reconstruct_price_paths(
    norm_returns: torch.Tensor,    # (H, N), (B, H, N), (B, M, H, N), or (..., H, N, 1)
    scale_t: torch.Tensor,         # (N,) or (B, N)
    last_price_t: torch.Tensor,    # (N,) or (B, N)
) -> torch.Tensor:
    """Convert generated normalized daily log returns into price trajectories.
    Cleanly broadcasts (N,) or (B, N) scales/prices over any (..., H, N) return tensor,
    including (B, M, H, N) ensembles where M != B.
    """
    if norm_returns.ndim >= 3 and norm_returns.shape[-1] == 1:
        norm_returns = norm_returns.squeeze(-1)

    scale = scale_t.float()
    price = last_price_t.float()
    # Insert singleton dimensions right before the asset axis (-1) until ranks match:
    # e.g. (B, N) -> (B, 1, N) for (B, H, N), or (B, 1, 1, N) for (B, M, H, N).
    while scale.ndim < norm_returns.ndim:
        scale = scale.unsqueeze(-2)
        price = price.unsqueeze(-2)

    raw_ret = norm_returns.float() * scale
    cum_ret = torch.cumsum(raw_ret, dim=-2)
    return price * torch.exp(cum_ret)
