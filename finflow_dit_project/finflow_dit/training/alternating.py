"""Stages 3-5 of the v4.3 spec on top of a frozen Stage 1 encoder and a Stage 2 matched pair.

  Stage 3 (`run_coupling_study`): same-context independent vs. KL-masked local OT coupling
          for source-matched CFM, trained on coherent context-neighborhood minibatches.
  Stage 4 (`run_rloo_check`): Block A alone against a frozen EMA DiT; verifies that the
          straightness policy gradient lowers validation straightness, multi-K rank
          stability, grad-norm ratio / clip rate, and Independent vs. Antithetic RLOO variance.
  Stage 5 (`run_alternating`): outer Block A / Block B loop (Exp G), the two-stage sequential
          baseline (Exp I, optionally FLOPs- or wall-clock-matched), lambda_straight = 0
          (Exp H), and the mandatory final rho = 1 calibration with matched checkpoints.

Because the encoder is frozen after Stage 1, every split is encoded ONCE into a
`ContextCache`; all training and validation reads from it (identical results to
re-encoding every step, without the encoder forward cost).
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from finflow_dit.data.dataset import FinancialTrajectoryDataset, unpatchify
from finflow_dit.flow.losses import (
    RunningEMAStd,
    cfm_loss,
    compute_context_mean,
    compute_rloo_loss,
    context_knn,
    gaussian_prior_nll,
    kl_masked_local_ot_coupling,
    local_sinkhorn_divergence,
    sample_flow_time,
    sliced_wasserstein_2,
)
from finflow_dit.flow.metrics import FactoredVariogramScore, ensemble_forecast_metrics
from finflow_dit.flow.ode_solvers import chunked_ode_rollout, nfe_to_steps
from finflow_dit.models.market_encoder import MarketContext, MarketEncoder, assert_frozen_eval, freeze_encoder
from finflow_dit.models.patched_dit import EMAWrapper, PatchedFlowDiT
from finflow_dit.models.source_prior import ConditionalSourcePrior, FrozenPriorMixture, apply_asset_mask

Source = Union[ConditionalSourcePrior, FrozenPriorMixture, None]

DEFAULT_ALT_CFG: Dict[str, Any] = {
    "out_dir": "outputs/alt",
    # Block B / CFM
    "coupling": "ot",                  # "independent" | "ot"
    "cfm_sampler": "neighborhood",     # "neighborhood" | "shuffle" (independent only)
    "cfm_group_size": 32,
    "cfm_groups_per_step": 1,
    "cfm_batch_size": 32,              # used by the "shuffle" sampler
    "ot_delta_context": 0.05,
    "ot_lambda_h": 0.25,
    "ot_eps": 0.10,
    "ot_iters": 60,
    "dit_lr": 2e-4,
    "eta_min": 1e-5,
    "ema_dit_decay": 0.999,
    "time_sampling": "uniform",
    # Block A / prior
    "prior_lr": 5e-4,
    "ema_prior_decay": 0.995,
    "block_a_stride": 5,
    "prior_group_size": 24,
    "prior_groups_per_step": 4,
    "lambda_nll": 1.0,
    "lambda_dist": 0.5,
    "dist_loss_type": "sw2",
    "sw2_projections": 256,
    "sinkhorn_eps": 0.10,
    "lambda_straight": "auto",         # float or "auto" (grad-norm-ratio calibration)
    "straight_grad_ratio_target": 0.5,
    "rloo_mode": "independent",        # "independent" | "antithetic_pair"
    "rloo_M": 20,
    "rloo_K": 8,
    "rloo_std_momentum": 0.95,
    "rloo_burnin_batches": 4,          # per Block A: warm running std + calibrate lambda_straight
    "kl_reference": "moving",          # "moving" | "standard_normal" (Exp F)
    "kl_delta": 0.03,
    "kl_dual": True,
    "beta_init": 1.0,
    "eta_beta": 0.5,
    "beta_min": 0.05,
    "beta_max": 50.0,
    # Outer loop
    "outer_iters": 6,
    "prior_epochs": 4,
    "generator_epochs": 5,
    "calibration_epochs": 6,
    "rho": 0.70,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    # Validation / diagnostics
    "val_ensemble_size": 16,
    "val_configs": [["heun", 4], ["heun", 8]],
    "select_config": "heun_nfe8",
    "eval_ensemble_size": 32,
    "eval_solvers": ["euler", "heun", "rk4"],
    "eval_nfe_budgets": [4, 8, 16, 32, 64],
    "rollout_chunk_size": 128,
    "eval_batch_size": 32,
    "straight_eval_items": 128,
    "straight_eval_samples": 4,
    "spearman_items": 48,
    "spearman_Ks": [4, 8, 16, 32],
    "mc_kl_pairs": 32,
    "mc_kl_samples": 128,
    # Stage 3 / Stage 4 standalone modes
    "coupling_study_epochs": 10,
    "coupling_study_modes": ["independent", "ot"],
    "rloo_check_epochs": 6,
    "rloo_variance_Ms": [20, 64, 128],
    "rloo_variance_modes": ["independent", "antithetic_pair"],
    "rloo_variance_repeats": 6,
    "rloo_variance_contexts": 4,
}


def resolve_alt_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    a = dict(DEFAULT_ALT_CFG)
    a.update(cfg.get("alt", {}))
    return a


# =============================================================================
# Frozen-context cache
# =============================================================================


@dataclass
class ContextCache:
    """Frozen-encoder outputs + targets for every window of one split (row = window)."""

    stocks: torch.Tensor          # (n, N, d_h)
    global_emb: torch.Tensor      # (n, d_h)
    asset_mask: torch.Tensor      # (n, N) bool
    sector_ids: torch.Tensor      # (n, N) long
    y_patch: torch.Tensor         # (n, H_p, N, p)
    tmask_patch: torch.Tensor     # (n, H_p, N, p) bool
    y_norm: torch.Tensor          # (n, H, N, 1)
    tmask: torch.Tensor           # (n, H, N) bool
    scale_t: torch.Tensor         # (n, N)
    date_idx: torch.Tensor        # (n,)

    def __len__(self) -> int:
        return int(self.global_emb.shape[0])

    def ctx(self, idx: torch.Tensor, device: torch.device) -> MarketContext:
        idx = idx.to(self.global_emb.device)
        return MarketContext(
            stocks=self.stocks[idx].to(device),
            global_emb=self.global_emb[idx].to(device),
            asset_mask=self.asset_mask[idx].to(device),
        )

    def take(self, idx: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
        idx = idx.to(self.global_emb.device)
        return {
            "sec": self.sector_ids[idx].to(device),
            "mask": self.asset_mask[idx].to(device),
            "y_patch": self.y_patch[idx].to(device),
            "tmask_patch": self.tmask_patch[idx].to(device),
        }

    @property
    def patch_shape(self) -> Tuple[int, int, int]:
        return tuple(self.y_patch.shape[1:])  # type: ignore[return-value]


@torch.no_grad()
def build_context_cache(
    encoder: MarketEncoder,
    dataset: FinancialTrajectoryDataset,
    device: torch.device,
    batch_size: int = 64,
    store_device: Optional[torch.device] = None,
) -> ContextCache:
    assert_frozen_eval(encoder)
    store = store_device or torch.device("cpu")
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    cols: Dict[str, List[torch.Tensor]] = {k: [] for k in ContextCache.__dataclass_fields__}
    for batch in loader:
        ctx = encoder(
            batch["past_x"].to(device),
            batch["adj"].to(device),
            batch["sector_ids"].to(device),
            asset_mask=batch["asset_mask"].to(device),
        )
        cols["stocks"].append(ctx.stocks.float().cpu())
        cols["global_emb"].append(ctx.global_emb.float().cpu())
        cols["asset_mask"].append(batch["asset_mask"].bool())
        cols["sector_ids"].append(batch["sector_ids"].long())
        cols["y_patch"].append(batch["future_y_patch"].float())
        cols["tmask_patch"].append(batch["target_mask_patch"].bool())
        cols["y_norm"].append(batch["future_y_norm"].float())
        cols["tmask"].append(batch["target_mask"].bool())
        cols["scale_t"].append(batch["scale_t"].float())
        cols["date_idx"].append(batch["date_idx"].long())
    return ContextCache(**{k: torch.cat(v, dim=0).to(store) for k, v in cols.items()})


def masked_displacement(xi: torch.Tensor, y: torch.Tensor, tmask_patch: torch.Tensor) -> torch.Tensor:
    """Per-window coupling displacement ||Y - xi||^2 / D_active over valid target coords."""
    m = tmask_patch.float()
    return ((y - xi).pow(2) * m).sum(dim=(1, 2, 3)) / m.sum(dim=(1, 2, 3)).clamp_min(1.0)


# =============================================================================
# Context neighborhoods
# =============================================================================


def neighborhood_groups(
    global_emb: torch.Tensor,
    positions: torch.Tensor,
    group_size: int,
    context_mean: torch.Tensor,
    rng: np.random.Generator,
    num_anchors: Optional[int] = None,
) -> Tuple[List[torch.Tensor], Dict[str, float]]:
    """Centered-cosine k-NN neighborhoods restricted to `positions` (cache row ids).

    Each returned group is (anchor, its k-1 nearest neighbors) as cache row ids, with
    the anchor first. Anchors are a random permutation of `positions` (each window is
    an anchor once per epoch unless `num_anchors` limits it).
    """
    positions = positions.long().cpu()
    _, nn_local, diag = context_knn(
        global_emb[positions].cpu(), k=group_size, context_mean=context_mean.cpu()
    )
    order = rng.permutation(len(positions))
    if num_anchors is not None:
        order = order[: int(num_anchors)]
    groups = [positions[nn_local[int(a)]] for a in order]
    return groups, diag


# =============================================================================
# Sources, evaluation, straightness diagnostics
# =============================================================================


def as_mixture(source: Union[ConditionalSourcePrior, FrozenPriorMixture], rho: float = 1.0) -> FrozenPriorMixture:
    if isinstance(source, FrozenPriorMixture):
        return source
    return FrozenPriorMixture(source, source, rho=rho)


def sample_source_with_eps(
    source: Source, ctx: MarketContext, eps: torch.Tensor, u: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """CRN sampling for a prior, a two-component mixture (component chosen by `u`), or N(0, I)."""
    if source is None:
        return apply_asset_mask(eps, ctx.asset_mask)
    if isinstance(source, FrozenPriorMixture):
        if u is None:
            raise ValueError("Mixture CRN sampling requires component uniforms `u`.")
        a = source.prior_new.sample_with_eps(ctx, eps)
        b = source.prior_old.sample_with_eps(ctx, eps)
        choose = (u < source.rho).view(*u.shape, *([1] * (eps.ndim - u.ndim)))
        return apply_asset_mask(torch.where(choose, a, b), ctx.asset_mask)
    return source.sample_with_eps(ctx, eps)


def _crn_noise(n: int, num_samples: int, patch_shape: Sequence[int], seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    eps = torch.randn((n, num_samples, *patch_shape), generator=gen)
    u = torch.rand((n, num_samples), generator=gen)
    return eps, u


@torch.no_grad()
def evaluate_forecast(
    source: Source,
    dit: Optional[nn.Module],
    cache: ContextCache,
    configs: Sequence[Tuple[str, int]],
    num_samples: int,
    variogram_fn: FactoredVariogramScore,
    device: torch.device,
    seed: int = 1042,
    chunk_size: int = 128,
    batch_size: int = 32,
    use_bf16: bool = False,
) -> Dict[str, Dict[str, float]]:
    """Proper-score evaluation with Common Random Numbers across all (solver, NFE) configs.

    `("prior_only", 0)` evaluates the source alone (Exp R, 0 ODE NFE).
    """
    if dit is not None:
        dit.eval()
    n = len(cache)
    eps_all, u_all = _crn_noise(n, num_samples, cache.patch_shape, seed)
    patch_size = cache.patch_shape[-1]
    out: Dict[str, Dict[str, float]] = {}

    for solver, nfe in configs:
        solver = str(solver).lower()
        steps = None if solver == "prior_only" else nfe_to_steps(solver, int(nfe))
        t0 = time.perf_counter()
        ens_list, straight_list = [], []
        actual_nfe = 0
        for start in range(0, n, batch_size):
            idx = torch.arange(start, min(start + batch_size, n))
            ctx = cache.ctx(idx, device)
            sec = cache.sector_ids[idx].to(device)
            xi = sample_source_with_eps(source, ctx, eps_all[idx].to(device), u_all[idx].to(device))
            if steps is None:
                z1 = xi
            else:
                z1, actual_nfe, st = chunked_ode_rollout(
                    vel_net=dit, xi_0_ens=xi, ctx=ctx, sector_ids=sec, solver=solver,
                    num_steps=steps, chunk_size=chunk_size, return_straightness=True,
                    use_bf16_autocast=use_bf16,
                )
                straight_list.append(st.cpu())
            ens_list.append(unpatchify(z1, patch_size=patch_size).cpu())
        wall = time.perf_counter() - t0
        ens = torch.cat(ens_list, dim=0)
        m = ensemble_forecast_metrics(ens, cache.y_norm, variogram_fn, target_mask=cache.tmask, scale_t=cache.scale_t)
        m["ode_nfe"] = int(actual_nfe)
        m["eval_wall_sec"] = float(wall)
        if straight_list:
            m["straightness_cost"] = float(torch.cat(straight_list).mean().item())
        key = "prior_only_nfe0" if steps is None else f"{solver}_nfe{nfe}"
        out[key] = m
    return out


def _even_subset(n: int, k: int) -> torch.Tensor:
    k = max(1, min(int(k), n))
    return torch.linspace(0, n - 1, k).round().long().unique()


@torch.no_grad()
def straightness_costs(
    source: Source,
    dit: nn.Module,
    cache: ContextCache,
    idx: torch.Tensor,
    num_samples: int,
    K: int,
    device: torch.device,
    seed: int,
    chunk_size: int = 128,
    use_bf16: bool = False,
) -> torch.Tensor:
    """(len(idx), num_samples) FP32 Heun straightness costs with CRN source noise."""
    dit.eval()
    eps, u = _crn_noise(len(idx), num_samples, cache.patch_shape, seed)
    out = []
    for start in range(0, len(idx), 32):
        sl = slice(start, start + 32)
        sub = idx[sl]
        ctx = cache.ctx(sub, device)
        xi = sample_source_with_eps(source, ctx, eps[sl].to(device), u[sl].to(device))
        _, _, st = chunked_ode_rollout(
            vel_net=dit, xi_0_ens=xi, ctx=ctx, sector_ids=cache.sector_ids[sub].to(device),
            solver="heun", num_steps=int(K), chunk_size=chunk_size, return_straightness=True,
            use_bf16_autocast=use_bf16,
        )
        out.append(st.cpu())
    return torch.cat(out, dim=0)


def mean_val_straightness(source: Source, dit: nn.Module, cache: ContextCache, a: Dict[str, Any],
                          device: torch.device, use_bf16: bool, seed: int = 4242) -> float:
    idx = _even_subset(len(cache), a["straight_eval_items"])
    c = straightness_costs(source, dit, cache, idx, a["straight_eval_samples"], a["rloo_K"], device, seed,
                           a["rollout_chunk_size"], use_bf16)
    return float(c.mean().item())


def multi_k_rank_correlation(source: Source, dit: nn.Module, cache: ContextCache, a: Dict[str, Any],
                             device: torch.device, use_bf16: bool, seed: int = 4343) -> Dict[str, float]:
    """Spearman rank correlation of C_straight^(K) across K (same xi for every K)."""
    idx = _even_subset(len(cache), a["spearman_items"])
    Ks = [int(k) for k in a["spearman_Ks"]]
    costs = {k: straightness_costs(source, dit, cache, idx, 2, k, device, seed, a["rollout_chunk_size"], use_bf16)
             .reshape(-1).numpy() for k in Ks}
    ref = max(Ks)
    out: Dict[str, float] = {f"mean_straight_K{k}": float(costs[k].mean()) for k in Ks}
    pair_rhos = []
    for i, ki in enumerate(Ks):
        for kj in Ks[i + 1:]:
            r = float(spearmanr(costs[ki], costs[kj]).statistic)
            pair_rhos.append(r)
            if kj == ref:
                out[f"spearman_K{ki}_vs_K{ref}"] = r
    out["spearman_min_pairwise"] = float(np.nanmin(pair_rhos)) if pair_rhos else float("nan")
    return out


@torch.no_grad()
def mc_mixture_kl_neighbors(mixture: FrozenPriorMixture, cache: ContextCache, context_mean: torch.Tensor,
                            a: Dict[str, Any], device: torch.device, seed: int = 4444) -> Dict[str, float]:
    """S-sample MC symmetric mixture KL between validation windows and their nearest neighbor."""
    if len(cache) < 2:
        return {"mc_sym_mixture_kl": float("nan"), "mc_sym_mixture_kl_se": float("nan")}
    _, nn_idx, _ = context_knn(cache.global_emb, k=2, context_mean=context_mean)
    anchors = _even_subset(len(cache), a["mc_kl_pairs"])
    torch.manual_seed(seed)
    mean, se = mixture.mc_symmetric_mixture_kl(
        cache.ctx(anchors, device), cache.ctx(nn_idx[anchors, 1], device), num_samples=int(a["mc_kl_samples"])
    )
    return {"mc_sym_mixture_kl": float(mean.mean().item()), "mc_sym_mixture_kl_se": float(se.mean().item())}


@torch.no_grad()
def prior_saturation(prior: ConditionalSourcePrior, cache: ContextCache, device: torch.device) -> Dict[str, float]:
    idx = _even_subset(len(cache), 256)
    return prior.boundary_saturation_stats(cache.ctx(idx, device))


# =============================================================================
# Compute accounting
# =============================================================================


@torch.no_grad()
def estimate_dit_fwd_flops_per_sample(dit: nn.Module, cache: ContextCache, device: torch.device) -> float:
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:  # pragma: no cover
        return float("nan")
    probe = copy.deepcopy(dit).eval()
    idx = torch.arange(min(2, len(cache)))
    ctx = cache.ctx(idx, device)
    z = torch.randn((len(idx), *cache.patch_shape), device=device)
    tau = torch.full((len(idx),), 0.5, device=device)
    with FlopCounterMode(display=False) as fc:
        probe(z, tau, ctx, cache.sector_ids[idx].to(device))
    return float(fc.get_total_flops()) / float(len(idx))


@dataclass
class ComputeMeter:
    """Training compute (validation excluded). FLOPs ~ F_fwd * (rollout_evals + 3 * train_samples);
    prior-network FLOPs are < 1% of DiT FLOPs and are not counted."""

    dit_fwd_flops_per_sample: float = float("nan")
    block_a_rollout_evals: int = 0     # per-sample frozen DiT forward evaluations (2KM per context)
    dit_train_samples: int = 0         # per-sample DiT forward+backward CFM evaluations
    prior_steps: int = 0
    dit_steps: int = 0
    wall: Dict[str, float] = field(default_factory=dict)
    peak_vram_bytes: int = 0

    def add_wall(self, phase: str, sec: float) -> None:
        self.wall[phase] = self.wall.get(phase, 0.0) + float(sec)

    @property
    def train_flops(self) -> float:
        return self.dit_fwd_flops_per_sample * (self.block_a_rollout_evals + 3.0 * self.dit_train_samples)

    @property
    def train_wall_sec(self) -> float:
        return float(sum(v for k, v in self.wall.items() if not k.startswith("val")))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dit_fwd_flops_per_sample": self.dit_fwd_flops_per_sample,
            "block_a_rollout_evals": self.block_a_rollout_evals,
            "dit_train_samples": self.dit_train_samples,
            "prior_steps": self.prior_steps,
            "dit_steps": self.dit_steps,
            "train_flops": self.train_flops,
            "train_wall_sec": self.train_wall_sec,
            "wall_by_phase": dict(self.wall),
            "peak_vram_gb": self.peak_vram_bytes / 1e9,
        }

    def poll_vram(self, device: torch.device) -> None:
        if device.type == "cuda":
            self.peak_vram_bytes = max(self.peak_vram_bytes, int(torch.cuda.max_memory_allocated(device)))


def cosine_lr(base_lr: float, eta_min: float, epoch: int, total_epochs: int) -> float:
    """Per-epoch cosine value, identical to CosineAnnealingLR stepped once per epoch."""
    T = max(int(total_epochs), 1)
    e = min(int(epoch), T)
    return float(eta_min + (base_lr - eta_min) * 0.5 * (1.0 + math.cos(math.pi * e / T)))


def set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for g in opt.param_groups:
        g["lr"] = lr


# =============================================================================
# Block B: source-matched CFM epoch
# =============================================================================


def run_cfm_epoch(
    dit: PatchedFlowDiT,
    ema_dit: EMAWrapper,
    opt: torch.optim.Optimizer,
    cache: ContextCache,
    source: FrozenPriorMixture,
    a: Dict[str, Any],
    rng: np.random.Generator,
    context_mean: torch.Tensor,
    meter: ComputeMeter,
    device: torch.device,
    use_bf16: bool = False,
    coupling: Optional[str] = None,
) -> Dict[str, float]:
    coupling = coupling or a["coupling"]
    sampler = a["cfm_sampler"]
    if coupling == "ot" and sampler != "neighborhood":
        raise ValueError("KL-masked local OT coupling requires cfm_sampler='neighborhood'.")
    dit.train()
    n = len(cache)

    if sampler == "neighborhood":
        gs = min(int(a["cfm_group_size"]), n)
        num_anchors = max(1, math.ceil(n / gs))  # ~one pass over the data per epoch
        groups, _ = neighborhood_groups(cache.global_emb, torch.arange(n), gs, context_mean, rng, num_anchors)
        G = int(a["cfm_groups_per_step"])
        batches = [groups[i:i + G] for i in range(0, len(groups), G)]
    elif sampler == "shuffle":
        perm = torch.from_numpy(rng.permutation(n)).long()
        bs = int(a["cfm_batch_size"])
        batches = [[perm[i:i + bs]] for i in range(0, n, bs)]
    else:
        raise ValueError(f"Unknown cfm_sampler: {sampler}")

    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else nullcontext()
    stats: Dict[str, List[float]] = {k: [] for k in
                                     ("cfm", "disp_pair", "disp_ind", "off_diag", "fallback", "marg_err", "pair_kl")}
    t0 = time.perf_counter()
    for groups_b in batches:
        idx = torch.cat(groups_b)
        sizes = [len(g) for g in groups_b]
        ctx = cache.ctx(idx, device)
        d = cache.take(idx, device)
        y, tm = d["y_patch"], d["tmask_patch"]

        with torch.no_grad():
            xi_0 = source.sample_detached(ctx)
            if coupling == "ot":
                pieces, off = [], 0
                for g in sizes:
                    sl = torch.arange(off, off + g, device=device)
                    xi_g, _, _, od = kl_masked_local_ot_coupling(
                        xi_0[sl], y[sl], ctx.index_select(sl), source,
                        delta_context=a["ot_delta_context"], lambda_h=a["ot_lambda_h"],
                        eps_ot=a["ot_eps"], num_iters=a["ot_iters"], context_mean=context_mean,
                    )
                    pieces.append(xi_g)
                    stats["off_diag"].append(od["off_diag_rate"])
                    stats["fallback"].append(od["fallback"])
                    if math.isfinite(od["marginal_err"]):
                        stats["marg_err"].append(od["marginal_err"])
                    stats["pair_kl"].append(od["pair_kl_bound"])
                    off += g
                xi_pair = torch.cat(pieces, dim=0)
            elif coupling == "independent":
                xi_pair = xi_0
            else:
                raise ValueError(f"Unknown coupling: {coupling}")
            stats["disp_pair"].append(float(masked_displacement(xi_pair, y, tm).mean().item()))
            stats["disp_ind"].append(float(masked_displacement(xi_0, y, tm).mean().item()))

        B = y.shape[0]
        tau = sample_flow_time(B, device=device, mode=a["time_sampling"])
        tau_v = tau.view(B, 1, 1, 1)
        z_tau = (1.0 - tau_v) * xi_pair + tau_v * y
        u_target = y - xi_pair
        with autocast_ctx:
            v_pred = dit(z_tau, tau, ctx, d["sec"])
            loss = cfm_loss(v_pred, u_target, loss_type="mse", asset_mask=d["mask"], target_mask_patch=tm)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dit.parameters(), max_norm=a["grad_clip"])
        opt.step()
        ema_dit.update(dit)
        meter.dit_train_samples += B
        meter.dit_steps += 1
        stats["cfm"].append(float(loss.item()))

    meter.add_wall("block_b", time.perf_counter() - t0)
    meter.poll_vram(device)
    out = {
        "cfm_loss": float(np.mean(stats["cfm"])),
        "transport_disp_coupled": float(np.mean(stats["disp_pair"])),
        "transport_disp_independent": float(np.mean(stats["disp_ind"])),
        "coupling": coupling,
        "steps": len(batches),
    }
    if coupling == "ot":
        out.update({
            "ot_off_diag_rate": float(np.mean(stats["off_diag"])),
            "ot_fallback_rate": float(np.mean(stats["fallback"])),
            "ot_marginal_err_max": float(np.max(stats["marg_err"])) if stats["marg_err"] else float("nan"),
            "ot_pair_kl_bound": float(np.mean(stats["pair_kl"])),
        })
    return out


# =============================================================================
# Block A: generator-coupled prior epoch
# =============================================================================


def _grad_norm(loss: torch.Tensor, params: List[nn.Parameter]) -> float:
    if not loss.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    sq = sum(float(g.detach().pow(2).sum().item()) for g in grads if g is not None)
    return math.sqrt(sq)


@torch.no_grad()
def straightness_rollout_costs(
    prior: ConditionalSourcePrior,
    dit_ref: nn.Module,
    ctx: MarketContext,
    sec: torch.Tensor,
    M: int,
    K: int,
    mode: str,
    chunk_size: int,
    use_bf16: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detached xi (R, M, ...) from the ONLINE prior and their frozen-DiT Heun straightness (R, M)."""
    mu, sigma = prior.dist_params(ctx)
    R = mu.shape[0]
    if mode == "antithetic_pair":
        half = torch.randn((R, M // 2, *mu.shape[1:]), device=mu.device)
        eps = torch.cat([half, -half], dim=1)
    else:
        eps = torch.randn((R, M, *mu.shape[1:]), device=mu.device)
    xi = apply_asset_mask(mu.unsqueeze(1) + sigma.unsqueeze(1) * eps, ctx.asset_mask).detach()
    _, _, costs = chunked_ode_rollout(
        vel_net=dit_ref, xi_0_ens=xi, ctx=ctx, sector_ids=sec, solver="heun", num_steps=K,
        chunk_size=chunk_size, return_straightness=True, use_bf16_autocast=use_bf16,
    )
    return xi, costs


def prepare_block_a(
    prior: ConditionalSourcePrior,
    dit_ref: nn.Module,
    cache: ContextCache,
    a: Dict[str, Any],
    state: Dict[str, Any],
    rng: np.random.Generator,
    meter: ComputeMeter,
    device: torch.device,
    use_bf16: bool = False,
) -> Dict[str, Any]:
    """Re-anchor the straightness estimator to a NEW frozen reference DiT.

    The cost scale of C_straight depends on v_ref, which changes after every Block B,
    so a running std (and a lambda_straight) carried over from the previous block is
    stale and can inflate advantages by orders of magnitude. At every Block A start:
      1. reset RunningEMAStd and warm it on `rloo_burnin_batches` rollout batches that are
         never used for a gradient step (the estimator still reads strictly past batches);
      2. if lambda_straight is "auto", set it so the mean ||grad(lam_s PG)|| equals
         `straight_grad_ratio_target` x mean ||grad(lam_nll NLL)|| over the same batches.
    No optimizer step is taken; the burn-in rollouts are charged to the compute meter.
    """
    state["running_std"] = RunningEMAStd(momentum=a["rloo_std_momentum"])
    mode_auto = a["lambda_straight"] == "auto"
    if not mode_auto:
        state["lambda_straight"] = float(a["lambda_straight"])
        if state["lambda_straight"] <= 0.0:
            return {"lambda_straight": 0.0, "burnin_batches": 0}

    params = [p for p in prior.parameters() if p.requires_grad]
    n_burn = max(1, int(a["rloo_burnin_batches"]))
    G = int(a["prior_groups_per_step"])
    M, K = int(a["rloo_M"]), int(a["rloo_K"])
    costs_seen, g_pgs, g_nlls = [], [], []
    for _ in range(n_burn):
        anchors = torch.from_numpy(rng.choice(len(cache), size=min(G, len(cache)), replace=False)).long()
        ctx = cache.ctx(anchors, device)
        d = cache.take(anchors, device)
        xi, costs = straightness_rollout_costs(prior, dit_ref, ctx, d["sec"], M, K, a["rloo_mode"],
                                               a["rollout_chunk_size"], use_bf16)
        meter.block_a_rollout_evals += int(xi.shape[0] * M * 2 * K)
        costs_seen.append(costs)
        if mode_auto and len(costs_seen) > 1:
            # Uses the std of PAST burn-in batches only, exactly like training.
            loss_pg, _ = compute_rloo_loss(prior, xi, ctx, costs, state["running_std"], mode=a["rloo_mode"])
            g_pgs.append(_grad_norm(loss_pg, params))
            loss_nll = gaussian_prior_nll(prior, d["y_patch"], ctx, target_mask_patch=d["tmask_patch"])
            g_nlls.append(_grad_norm(float(a["lambda_nll"]) * loss_nll, params))
        else:
            state["running_std"].update(costs)

    info: Dict[str, Any] = {"burnin_batches": n_burn, "burnin_cost_mean": float(torch.cat(costs_seen).mean().item()),
                            "running_std_after_burnin": state["running_std"].value}
    if mode_auto:
        g_pg, g_nll = float(np.mean(g_pgs)) if g_pgs else 0.0, float(np.mean(g_nlls)) if g_nlls else 0.0
        target = float(a["straight_grad_ratio_target"])
        lam = target * g_nll / g_pg if (g_pg > 0.0 and g_nll > 0.0) else 0.0
        state["lambda_straight"] = lam
        info.update({"grad_pg_unit": g_pg, "grad_nll": g_nll, "target_ratio": target, "lambda_straight": lam})
    else:
        info["lambda_straight"] = state["lambda_straight"]
    return info


def run_block_a_epoch(
    prior: ConditionalSourcePrior,
    ema_prior: EMAWrapper,
    kl_ref: ConditionalSourcePrior,
    dit_ref: nn.Module,
    opt: torch.optim.Optimizer,
    cache: ContextCache,
    a: Dict[str, Any],
    state: Dict[str, Any],
    rng: np.random.Generator,
    context_mean: torch.Tensor,
    meter: ComputeMeter,
    device: torch.device,
    use_bf16: bool = False,
) -> Dict[str, float]:
    """One strided Block A epoch. `state` carries beta, lambda_straight, running_std across epochs."""
    prior.train()
    dit_ref.eval()
    params = [p for p in prior.parameters() if p.requires_grad]
    stride = max(1, int(a["block_a_stride"]))
    offset = int(rng.integers(0, stride)) if stride > 1 else 0
    positions = torch.arange(len(cache))[offset::stride]
    gs = min(int(a["prior_group_size"]), len(positions))
    groups, knn_diag = neighborhood_groups(cache.global_emb, positions, gs, context_mean, rng)
    G = int(a["prior_groups_per_step"])
    M, K = int(a["rloo_M"]), int(a["rloo_K"])
    lam_nll, lam_dist = float(a["lambda_nll"]), float(a["lambda_dist"])

    rec: Dict[str, List[float]] = {k: [] for k in ("nll", "dist", "pg", "kl", "cost", "adv_abs", "grad_norm")}
    clip_hits = 0
    grad_ratio = float("nan")
    t0 = time.perf_counter()

    for s_idx in range(0, len(groups), G):
        step_groups = groups[s_idx:s_idx + G]
        anchors = torch.stack([g[0] for g in step_groups])
        ctx_a = cache.ctx(anchors, device)
        d_a = cache.take(anchors, device)

        # 1. Strictly proper per-coordinate Gaussian NLL on anchors
        loss_nll = gaussian_prior_nll(prior, d_a["y_patch"], ctx_a, target_mask_patch=d_a["tmask_patch"])

        # 2. Local distributional transport over each neighborhood (attached rsample)
        group_ctx_list = []
        if lam_dist > 0.0 and gs >= 2:
            gl = []
            for g in step_groups:
                ctx_g = cache.ctx(g, device)
                d_g = cache.take(g, device)
                group_ctx_list.append(ctx_g)
                xi_g = prior.rsample(ctx_g)
                if a["dist_loss_type"] == "sw2":
                    gl.append(sliced_wasserstein_2(xi_g, d_g["y_patch"], num_projections=a["sw2_projections"],
                                                   target_mask_patch=d_g["tmask_patch"]))
                elif a["dist_loss_type"] == "sinkhorn":
                    gl.append(local_sinkhorn_divergence(xi_g, d_g["y_patch"], eps_ot=a["sinkhorn_eps"],
                                                        target_mask_patch=d_g["tmask_patch"]))
                else:
                    raise ValueError(f"Unsupported dist_loss_type: {a['dist_loss_type']}")
            loss_dist = torch.stack(gl).mean()
        else:
            loss_dist = torch.zeros((), device=device)

        # 3. Generator-coupled straightness policy gradient (detached xi, frozen EMA DiT)
        if state["lambda_straight"] is None:
            raise RuntimeError("Call prepare_block_a() before run_block_a_epoch() to set lambda_straight.")
        use_pg = float(state["lambda_straight"]) > 0.0
        if use_pg:
            xi_pg, costs = straightness_rollout_costs(
                prior, dit_ref, ctx_a, d_a["sec"], M, K, a["rloo_mode"], a["rollout_chunk_size"], use_bf16
            )
            meter.block_a_rollout_evals += int(xi_pg.shape[0] * M * 2 * K)
            loss_pg, pg_info = compute_rloo_loss(prior, xi_pg, ctx_a, costs, state["running_std"], mode=a["rloo_mode"])
            rec["cost"].append(pg_info["rloo_cost_mean"])
            rec["adv_abs"].append(pg_info["rloo_adv_abs_mean"])
        else:
            loss_pg = torch.zeros((), device=device)

        # 4. Moving-reference per-coordinate KL trust region over all step contexts
        kl_ctx = MarketContext(
            stocks=torch.cat([ctx_a.stocks] + [c.stocks for c in group_ctx_list]),
            global_emb=torch.cat([ctx_a.global_emb] + [c.global_emb for c in group_ctx_list]),
            asset_mask=torch.cat([ctx_a.asset_mask] + [c.asset_mask for c in group_ctx_list]),
        )
        loss_kl = prior.kl_per_dim(kl_ref, kl_ctx).mean()

        # Live grad-norm ratio ||grad(lam_s * PG)|| / ||grad(lam_nll * NLL)|| on the first step
        lam_s = float(state["lambda_straight"] or 0.0)
        if use_pg and s_idx == 0:
            g_pg = _grad_norm(loss_pg, params)
            g_nll = _grad_norm(lam_nll * loss_nll, params) if lam_nll > 0 else 0.0
            grad_ratio = lam_s * g_pg / g_nll if g_nll > 0 else float("inf")
        loss = lam_nll * loss_nll + lam_dist * loss_dist + lam_s * loss_pg + float(state["beta"]) * loss_kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(params, max_norm=a["grad_clip"]).item())
        clip_hits += int(gn > float(a["grad_clip"]))
        opt.step()
        ema_prior.update(prior)
        meter.prior_steps += 1

        rec["nll"].append(float(loss_nll.item()))
        rec["dist"].append(float(loss_dist.item()))
        rec["pg"].append(float(loss_pg.item()))
        rec["kl"].append(float(loss_kl.item()))
        rec["grad_norm"].append(gn)

    meter.add_wall("block_a", time.perf_counter() - t0)
    meter.poll_vram(device)
    n_steps = max(1, len(rec["nll"]))
    epoch_kl = float(np.mean(rec["kl"])) if rec["kl"] else 0.0

    beta_before = float(state["beta"])
    if a["kl_dual"]:
        state["beta"] = float(np.clip(beta_before * math.exp(a["eta_beta"] * (epoch_kl - a["kl_delta"])),
                                      a["beta_min"], a["beta_max"]))
    return {
        "nll": float(np.mean(rec["nll"])),
        "dist": float(np.mean(rec["dist"])),
        "pg_loss": float(np.mean(rec["pg"])),
        "kl_per_dim": epoch_kl,
        "beta_used": beta_before,
        "beta_next": float(state["beta"]),
        "lambda_straight": float(state["lambda_straight"] or 0.0),
        "train_rollout_straight_mean": float(np.mean(rec["cost"])) if rec["cost"] else float("nan"),
        "rloo_adv_abs_mean": float(np.mean(rec["adv_abs"])) if rec["adv_abs"] else float("nan"),
        "grad_norm_mean": float(np.mean(rec["grad_norm"])),
        "clip_rate": clip_hits / n_steps,
        "grad_norm_ratio_pg_over_nll": grad_ratio,
        "steps": n_steps,
        "stride_offset": offset,
        "knn_mean_cos_sim": knn_diag["knn_mean_cos_sim"],
        "all_pairs_mean_cos_sim": knn_diag["all_pairs_mean_cos_sim"],
    }


# =============================================================================
# Bundle setup / checkpoints
# =============================================================================


@dataclass
class Bundle:
    cfg: Dict[str, Any]
    a: Dict[str, Any]
    device: torch.device
    use_bf16: bool
    encoder: MarketEncoder
    encoder_state: Dict[str, torch.Tensor]
    prior: ConditionalSourcePrior          # online prior (init = Stage 2 EMA prior)
    dit: PatchedFlowDiT                    # online DiT (init = Stage 2 EMA DiT)
    train_cache: ContextCache
    val_cache: ContextCache
    context_mean: torch.Tensor
    variogram_fn: FactoredVariogramScore
    num_assets: int
    num_sectors: int


def _build_prior(cfg: Dict[str, Any]) -> ConditionalSourcePrior:
    d, m = cfg["data"], cfg["model"]
    return ConditionalSourcePrior(horizon=d["horizon"], patch_size=d["patch_size"], d_h=m["d_h"],
                                  hidden_dim=m["prior_hidden_dim"], sigma_min=m["prior_sigma_min"],
                                  sigma_max=m["prior_sigma_max"])


def _build_dit(cfg: Dict[str, Any], num_assets: int, num_sectors: int) -> PatchedFlowDiT:
    d, m = cfg["data"], cfg["model"]
    return PatchedFlowDiT(horizon=d["horizon"], patch_size=d["patch_size"], num_assets=num_assets,
                          num_sectors=num_sectors, d_h=m["d_h"], d_model=m["d_model"], num_layers=m["dit_layers"],
                          num_heads=m["dit_heads"], dropout=m["dropout"])


def _build_encoder(cfg: Dict[str, Any], num_assets: int, num_sectors: int) -> MarketEncoder:
    d, m = cfg["data"], cfg["model"]
    return MarketEncoder(num_assets=num_assets, num_sectors=num_sectors, lookback=d["lookback"],
                         in_features=m["in_features"], d_h=m["d_h"], temp_layers=m["temp_layers"],
                         temp_heads=m["temp_heads"], gnn_layers=m["gnn_layers"], gnn_heads=m["gnn_heads"],
                         dropout=m["dropout"])


def load_stage2_bundle(cfg: Dict[str, Any], panel: Any, splits: Dict[str, np.ndarray], stage2_ckpt: str,
                       device: torch.device) -> Bundle:
    a = resolve_alt_cfg(cfg)
    dcfg = cfg["data"]
    ck = torch.load(stage2_ckpt, map_location="cpu")
    num_assets, num_sectors = int(ck["num_assets"]), int(ck["num_sectors"])

    encoder = _build_encoder(cfg, num_assets, num_sectors).to(device)
    encoder.load_state_dict(ck["encoder"])
    freeze_encoder(encoder)

    prior = _build_prior(cfg).to(device)
    prior.load_state_dict(ck["ema_prior"]["model"])
    dit = _build_dit(cfg, num_assets, num_sectors).to(device)
    dit.load_state_dict(ck["ema_dit"]["model"])

    mk = lambda idx: FinancialTrajectoryDataset(panel, idx, lookback=dcfg["lookback"], horizon=dcfg["horizon"],
                                                patch_size=dcfg["patch_size"])
    train_cache = build_context_cache(encoder, mk(splits["train"]), device)
    val_cache = build_context_cache(encoder, mk(splits["val"]), device)

    if "train_global_mean" in ck:
        context_mean = ck["train_global_mean"].float().cpu()
    else:
        print("[warn] Stage 2 checkpoint has no train_global_mean (pre-v4.3.2); recomputing on the train split.")
        context_mean = compute_context_mean(train_cache.global_emb)

    use_bf16 = bool(cfg.get("use_bf16_autocast", False) and device.type == "cuda")
    return Bundle(cfg=cfg, a=a, device=device, use_bf16=use_bf16, encoder=encoder,
                  encoder_state={k: v.detach().cpu().clone() for k, v in ck["encoder"].items()},
                  prior=prior, dit=dit, train_cache=train_cache, val_cache=val_cache, context_mean=context_mean,
                  variogram_fn=FactoredVariogramScore(horizon=dcfg["horizon"], num_assets=num_assets, seed=cfg["seed"]),
                  num_assets=num_assets, num_sectors=num_sectors)


def save_matched_pair(path: str, bx: Bundle, ema_prior: EMAWrapper, ema_dit: EMAWrapper, tag: str,
                      extra: Optional[Dict[str, Any]] = None) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "tag": tag,
        "config": bx.cfg,
        "encoder": bx.encoder_state,
        "ema_prior": ema_prior.state_dict(),
        "ema_dit": ema_dit.state_dict(),
        "train_global_mean": bx.context_mean,
        "num_assets": bx.num_assets,
        "num_sectors": bx.num_sectors,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)
    return path


def _json_dump(obj: Any, path: str) -> None:
    def _default(o: Any) -> Any:
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, torch.Tensor):
            return o.tolist()
        return str(o)

    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_default)
    os.replace(tmp, path)


def _val_configs(a: Dict[str, Any]) -> List[Tuple[str, int]]:
    return [(str(s), int(n)) for s, n in a["val_configs"]]


def _full_eval_configs(a: Dict[str, Any]) -> List[Tuple[str, int]]:
    cfgs: List[Tuple[str, int]] = [("prior_only", 0)]
    for s in a["eval_solvers"]:
        for n in a["eval_nfe_budgets"]:
            try:
                nfe_to_steps(s, int(n))
            except ValueError:
                continue
            cfgs.append((s, int(n)))
    return cfgs


def _brief(m: Dict[str, float]) -> str:
    keys = [("energy_score", "ES"), ("vs_total", "VS"), ("crps", "CRPS"), ("cov_90", "Cov90"),
            ("lw_corr_fro_err", "LW"), ("straightness_cost", "Straight")]
    return " | ".join(f"{lab} {m[k]:.4f}" for k, lab in keys if k in m and isinstance(m[k], float))


# =============================================================================
# Stage 3: coupling study
# =============================================================================


def run_coupling_study(bx: Bundle, out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Exp L: independent vs. KL-masked local OT coupling, identical init / sampler / budget."""
    a, dev = bx.a, bx.device
    out_dir = out_dir or a["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    source = as_mixture(copy.deepcopy(bx.prior).eval(), rho=1.0)
    epochs = int(a["coupling_study_epochs"])
    results: Dict[str, Any] = {"epochs": epochs}

    base_val = evaluate_forecast(source, bx.dit, bx.val_cache, _val_configs(a), a["val_ensemble_size"],
                                 bx.variogram_fn, dev, chunk_size=a["rollout_chunk_size"], use_bf16=bx.use_bf16)
    results["init_val"] = base_val
    results["init_val_straightness"] = mean_val_straightness(source, bx.dit, bx.val_cache, a, dev, bx.use_bf16)

    for mode in a["coupling_study_modes"]:
        torch.manual_seed(bx.cfg["seed"])
        rng = np.random.default_rng(bx.cfg["seed"])
        dit = copy.deepcopy(bx.dit)
        ema = EMAWrapper(dit, decay=a["ema_dit_decay"])
        opt = torch.optim.AdamW(dit.parameters(), lr=a["dit_lr"], weight_decay=a["weight_decay"])
        meter = ComputeMeter()
        hist = []
        for e in range(epochs):
            set_lr(opt, cosine_lr(a["dit_lr"], a["eta_min"], e, epochs))
            st = run_cfm_epoch(dit, ema, opt, bx.train_cache, source, a, rng, bx.context_mean, meter, dev,
                               bx.use_bf16, coupling=mode)
            st["epoch"] = e + 1
            st["lr"] = opt.param_groups[0]["lr"]
            hist.append(st)
            extra = (f" | OffDiag {st['ot_off_diag_rate']:.3f} | Fallback {st['ot_fallback_rate']:.3f}"
                     if mode == "ot" else "")
            print(f"[Stage 3 {mode:>11s} | Epoch {e + 1:03d}/{epochs}] CFM {st['cfm_loss']:.5f} | "
                  f"Disp(pi) {st['transport_disp_coupled']:.4f} vs Indep {st['transport_disp_independent']:.4f}{extra}")
        dit_eval = ema.ema_model
        val = evaluate_forecast(source, dit_eval, bx.val_cache, _val_configs(a), a["val_ensemble_size"],
                                bx.variogram_fn, dev, chunk_size=a["rollout_chunk_size"], use_bf16=bx.use_bf16)
        rec = {
            "history": hist,
            "val": val,
            "val_straightness_K": mean_val_straightness(source, dit_eval, bx.val_cache, a, dev, bx.use_bf16),
            "multi_k": multi_k_rank_correlation(source, dit_eval, bx.val_cache, a, dev, bx.use_bf16),
            "compute": meter.to_dict(),
        }
        results[mode] = rec
        print(f"[Stage 3 {mode} | val] {_brief(val[a['select_config']])} | ValStraight(K={a['rloo_K']}) "
              f"{rec['val_straightness_K']:.4f}")
        save_matched_pair(os.path.join(out_dir, f"stage3_{mode}_checkpoint.pt"), bx,
                          EMAWrapper(source.prior_new, decay=a["ema_prior_decay"]), ema, tag=f"stage3_{mode}")
        _json_dump(results, os.path.join(out_dir, "stage3_coupling_metrics.json"))

    results["mc_sym_mixture_kl"] = mc_mixture_kl_neighbors(source, bx.val_cache, bx.context_mean, a, dev)
    _json_dump(results, os.path.join(out_dir, "stage3_coupling_metrics.json"))
    return results


# =============================================================================
# Stage 4: straightness RLOO verification
# =============================================================================


def rloo_gradient_variance(
    prior: ConditionalSourcePrior,
    dit_ref: nn.Module,
    cache: ContextCache,
    a: Dict[str, Any],
    device: torch.device,
    use_bf16: bool,
    seed: int = 777,
) -> List[Dict[str, float]]:
    """Empirical score-function gradient variance (unit scale, unclipped) per (mode, M)."""
    prior = copy.deepcopy(prior).eval()
    for p in prior.parameters():
        p.requires_grad_(True)  # snapshots are frozen; re-enable to read score-function grads
    params = list(prior.parameters())
    idx = _even_subset(len(cache), a["rloo_variance_contexts"])
    ctx = cache.ctx(idx, device)
    sec = cache.sector_ids[idx].to(device)
    K = int(a["rloo_K"])
    rows = []
    for mode in a["rloo_variance_modes"]:
        for M in a["rloo_variance_Ms"]:
            M = int(M)
            if mode == "antithetic_pair" and (M < 4 or M % 2):
                continue
            torch.manual_seed(seed)
            grads, t0 = [], time.perf_counter()
            for _ in range(int(a["rloo_variance_repeats"])):
                xi, costs = straightness_rollout_costs(prior, dit_ref, ctx, sec, M, K, mode,
                                                       a["rollout_chunk_size"], use_bf16)
                loss, _ = compute_rloo_loss(prior, xi, ctx, costs, None, mode=mode)
                g = torch.autograd.grad(loss, params, allow_unused=True)
                grads.append(torch.cat([(gi if gi is not None else torch.zeros_like(p)).reshape(-1)
                                        for gi, p in zip(g, params)]).detach())
            wall = (time.perf_counter() - t0) / float(len(grads))
            G = torch.stack(grads)
            mean = G.mean(dim=0)
            var_trace = float(G.var(dim=0, unbiased=True).sum().item())
            rows.append({
                "mode": mode, "M": M,
                "grad_var_trace": var_trace,
                "grad_mean_sq_norm": float(mean.pow(2).sum().item()),
                "relative_variance": var_trace / max(float(mean.pow(2).sum().item()), 1e-30),
                "wall_sec_per_estimate": wall,
                "dit_evals_per_estimate": int(len(idx) * M * 2 * K),
            })
            print(f"[Stage 4 RLOO var | {mode:>15s} M={M:3d}] tr(Var)={var_trace:.4e} "
                  f"rel={rows[-1]['relative_variance']:.3f} | {wall:.2f}s/estimate")
    return rows


def run_rloo_check(bx: Bundle, out_dir: Optional[str] = None) -> Dict[str, Any]:
    """Block A alone vs. a frozen EMA DiT: does straightness on validation drop monotonically?"""
    a, dev = bx.a, bx.device
    out_dir = out_dir or a["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(bx.cfg["seed"])
    rng = np.random.default_rng(bx.cfg["seed"])

    prior = copy.deepcopy(bx.prior)
    ema_prior = EMAWrapper(prior, decay=a["ema_prior_decay"])
    prior_ref = ema_prior.frozen_snapshot()
    dit_ref = copy.deepcopy(bx.dit).eval()
    for p in dit_ref.parameters():
        p.requires_grad_(False)
    kl_ref = _build_prior(bx.cfg).to(dev).eval() if a["kl_reference"] == "standard_normal" else prior_ref
    opt = torch.optim.AdamW(prior.parameters(), lr=a["prior_lr"], weight_decay=a["weight_decay"])
    lam = a["lambda_straight"]
    state = {"beta": float(a["beta_init"]), "lambda_straight": None if lam == "auto" else float(lam),
             "running_std": RunningEMAStd(momentum=a["rloo_std_momentum"])}
    meter = ComputeMeter()

    calib = prepare_block_a(prior, dit_ref, bx.train_cache, a, state, rng, meter, dev, bx.use_bf16)
    state["lambda_straight_calibration"] = calib
    s0 = mean_val_straightness(prior_ref, dit_ref, bx.val_cache, a, dev, bx.use_bf16)
    hist = [{"epoch": 0, "val_straightness": s0}]
    print(f"[Stage 4 | Epoch 000] ValStraight(K={a['rloo_K']}) {s0:.5f}")
    epochs = int(a["rloo_check_epochs"])
    for e in range(epochs):
        st = run_block_a_epoch(prior, ema_prior, kl_ref, dit_ref, opt, bx.train_cache, a, state, rng,
                               bx.context_mean, meter, dev, bx.use_bf16)
        snap = ema_prior.frozen_snapshot()
        st["val_straightness"] = mean_val_straightness(snap, dit_ref, bx.val_cache, a, dev, bx.use_bf16)
        st["val_nll"] = float(-snap.log_prob_per_dim(bx.val_cache.y_patch.to(dev),
                                                     bx.val_cache.ctx(torch.arange(len(bx.val_cache)), dev),
                                                     target_mask_patch=bx.val_cache.tmask_patch.to(dev)).mean().item())
        st["epoch"] = e + 1
        hist.append(st)
        print(f"[Stage 4 | Epoch {e + 1:03d}/{epochs}] ValStraight {st['val_straightness']:.5f} | ValNLL "
              f"{st['val_nll']:.4f} | KL {st['kl_per_dim']:.4f} beta {st['beta_next']:.3f} | lam_s "
              f"{st['lambda_straight']:.3e} | GradRatio {st['grad_norm_ratio_pg_over_nll']:.3f} | Clip "
              f"{100 * st['clip_rate']:.1f}%")

    vals = [h["val_straightness"] for h in hist]
    snap = ema_prior.frozen_snapshot()
    results = {
        "history": hist,
        "lambda_straight_calibration": state.get("lambda_straight_calibration"),
        "val_straightness_monotone_nonincreasing": bool(all(b <= a_ + 1e-9 for a_, b in zip(vals, vals[1:]))),
        "val_straightness_rel_change": (vals[-1] - vals[0]) / max(vals[0], 1e-12),
        "multi_k": multi_k_rank_correlation(snap, dit_ref, bx.val_cache, a, dev, bx.use_bf16),
        "saturation": prior_saturation(snap, bx.val_cache, dev),
        "rloo_variance": rloo_gradient_variance(snap, dit_ref, bx.train_cache, a, dev, bx.use_bf16),
        "compute": meter.to_dict(),
    }
    mk = results["multi_k"]
    clip_mean = float(np.mean([h["clip_rate"] for h in hist[1:]])) if len(hist) > 1 else 0.0
    results["exit_gate"] = {
        "straightness_dropped": results["val_straightness_rel_change"] < 0.0,
        "spearman_min_pairwise_gt_0.85": bool(mk["spearman_min_pairwise"] > 0.85),
        "clip_rate_lt_10pct": bool(clip_mean < 0.10),
        "mean_clip_rate": clip_mean,
    }
    save_matched_pair(os.path.join(out_dir, "stage4_rloo_checkpoint.pt"), bx, ema_prior,
                      EMAWrapper(dit_ref, decay=a["ema_dit_decay"]), tag="stage4_rloo")
    _json_dump(results, os.path.join(out_dir, "stage4_rloo_metrics.json"))
    print(f"[Stage 4 | exit gate] {results['exit_gate']}")
    return results


# =============================================================================
# Stage 5: alternating loop (Exp G / H) and sequential baseline (Exp I)
# =============================================================================


def run_alternating(
    bx: Bundle,
    schedule: str = "alternating",
    out_dir: Optional[str] = None,
    tag: str = "exp_g",
    compute_budget: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Full outer loop + final rho = 1 calibration.

    schedule="alternating": B_outer x (prior_epochs Block A, generator_epochs Block B)   [Exp G / H]
    schedule="sequential":  1 x (B_outer*prior_epochs Block A, B_outer*generator_epochs Block B)
                            -> identical optimizer-step counts (Comparison A)          [Exp I]
    compute_budget={"train_flops": F} or {"train_wall_sec": T} extends the sequential Block B
    until the budget of a reference run is matched (Comparisons B1 / B2).
    """
    a, dev, seed = bx.a, bx.device, bx.cfg["seed"]
    out_dir = out_dir or os.path.join(a["out_dir"], tag)
    os.makedirs(out_dir, exist_ok=True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    outer = int(a["outer_iters"])
    pe, ge = int(a["prior_epochs"]), int(a["generator_epochs"])
    if schedule == "sequential":
        outer, pe, ge = 1, pe * outer, ge * outer
    elif schedule != "alternating":
        raise ValueError(f"Unknown schedule: {schedule}")

    prior = copy.deepcopy(bx.prior)
    dit = copy.deepcopy(bx.dit)
    ema_prior = EMAWrapper(prior, decay=a["ema_prior_decay"])
    ema_dit = EMAWrapper(dit, decay=a["ema_dit_decay"])
    prior_opt = torch.optim.AdamW(prior.parameters(), lr=a["prior_lr"], weight_decay=a["weight_decay"])
    dit_opt = torch.optim.AdamW(dit.parameters(), lr=a["dit_lr"], weight_decay=a["weight_decay"])
    standard_normal_ref = _build_prior(bx.cfg).to(dev).eval()
    lam = a["lambda_straight"]
    state = {"beta": float(a["beta_init"]), "lambda_straight": None if lam == "auto" else float(lam),
             "running_std": RunningEMAStd(momentum=a["rloo_std_momentum"])}
    meter = ComputeMeter(dit_fwd_flops_per_sample=estimate_dit_fwd_flops_per_sample(dit, bx.train_cache, dev))
    planned_b_epochs = outer * ge
    b_epoch_counter = 0
    sel = a["select_config"]
    best = {"score": float("inf"), "outer": -1}
    summary: Dict[str, Any] = {"tag": tag, "schedule": schedule, "outer_iters": outer, "prior_epochs": pe,
                               "generator_epochs": ge, "alt_config": a, "outer": []}
    straight_track: List[Dict[str, Any]] = []
    t_run = time.perf_counter()

    for b in range(outer):
        prior_ref = ema_prior.frozen_snapshot()
        dit_ref = ema_dit.frozen_snapshot()
        kl_ref = standard_normal_ref if a["kl_reference"] == "standard_normal" else prior_ref
        rec: Dict[str, Any] = {"outer": b, "block_a": [], "block_b": []}

        # ---------------- Block A (prior only) ----------------
        for p in dit.parameters():
            p.requires_grad_(False)
        for p in prior.parameters():
            p.requires_grad_(True)
        rec["block_a_calibration"] = prepare_block_a(prior, dit_ref, bx.train_cache, a, state, rng, meter, dev,
                                                     bx.use_bf16)
        print(f"[{tag} b={b} | Block A calibration] lam_s {rec['block_a_calibration']['lambda_straight']:.3e} | "
              f"burn-in cost {rec['block_a_calibration'].get('burnin_cost_mean', float('nan')):.4e}")
        for e in range(pe):
            st = run_block_a_epoch(prior, ema_prior, kl_ref, dit_ref, prior_opt, bx.train_cache, a, state, rng,
                                   bx.context_mean, meter, dev, bx.use_bf16)
            st["epoch"] = e + 1
            rec["block_a"].append(st)
            print(f"[{tag} b={b} | Block A {e + 1}/{pe}] NLL {st['nll']:.4f} | Dist {st['dist']:.4f} | KL "
                  f"{st['kl_per_dim']:.4f} -> beta {st['beta_next']:.3f} | TrainStraight "
                  f"{st['train_rollout_straight_mean']:.4f} | lam_s {st['lambda_straight']:.2e} | GradRatio "
                  f"{st['grad_norm_ratio_pg_over_nll']:.3f} | Clip {100 * st['clip_rate']:.1f}%")
        prior_new = ema_prior.frozen_snapshot()
        mixture = FrozenPriorMixture(prior_new, prior_ref, rho=a["rho"])

        t_v = time.perf_counter()
        c_after_a = mean_val_straightness(prior_new, dit_ref, bx.val_cache, a, dev, bx.use_bf16)
        meter.add_wall("val", time.perf_counter() - t_v)
        straight_track.append({"outer": b, "point": "after_block_A", "val_straightness": c_after_a})

        # ---------------- Block B (DiT only, source-matched) ----------------
        for p in prior.parameters():
            p.requires_grad_(False)
        for p in dit.parameters():
            p.requires_grad_(True)

        def _b_epoch(e_local: int, total: int) -> None:
            nonlocal b_epoch_counter
            set_lr(dit_opt, cosine_lr(a["dit_lr"], a["eta_min"], b_epoch_counter, total))
            st_b = run_cfm_epoch(dit, ema_dit, dit_opt, bx.train_cache, mixture, a, rng, bx.context_mean,
                                 meter, dev, bx.use_bf16)
            st_b["epoch"] = e_local + 1
            st_b["lr"] = dit_opt.param_groups[0]["lr"]
            rec["block_b"].append(st_b)
            b_epoch_counter += 1
            extra = (f" | OffDiag {st_b['ot_off_diag_rate']:.3f} Fallback {st_b['ot_fallback_rate']:.3f}"
                     if "ot_off_diag_rate" in st_b else "")
            print(f"[{tag} b={b} | Block B {e_local + 1}] CFM {st_b['cfm_loss']:.5f} | Disp(pi) "
                  f"{st_b['transport_disp_coupled']:.4f} (indep {st_b['transport_disp_independent']:.4f}) | LR "
                  f"{st_b['lr']:.2e}{extra}")

        _b_epoch(0, planned_b_epochs)
        if compute_budget and schedule == "sequential":
            # Comparison B: size the remaining Block B epochs to the reference run's compute.
            epoch_flops = meter.dit_fwd_flops_per_sample * 3.0 * len(bx.train_cache)
            epoch_wall = meter.wall["block_b"]
            if "train_flops" in compute_budget:
                remaining = max(0.0, compute_budget["train_flops"] - meter.train_flops)
                extra_epochs = int(round(remaining / max(epoch_flops, 1.0)))
            else:
                remaining = max(0.0, compute_budget["train_wall_sec"] - meter.train_wall_sec)
                extra_epochs = int(round(remaining / max(epoch_wall, 1e-6)))
            planned_b_epochs = 1 + extra_epochs
            summary["compute_matched_block_b_epochs"] = planned_b_epochs
            print(f"[{tag}] compute-matched sequential Block B: {planned_b_epochs} epochs")
        n_b = planned_b_epochs if schedule == "sequential" else ge
        for e in range(1, n_b):
            _b_epoch(e, planned_b_epochs)

        dit_new = ema_dit.frozen_snapshot()
        t_v = time.perf_counter()
        c_after_b = mean_val_straightness(prior_new, dit_new, bx.val_cache, a, dev, bx.use_bf16)
        straight_track.append({"outer": b, "point": "after_block_B", "val_straightness": c_after_b})
        val_new = evaluate_forecast(prior_new, dit_new, bx.val_cache, _val_configs(a), a["val_ensemble_size"],
                                    bx.variogram_fn, dev, chunk_size=a["rollout_chunk_size"], use_bf16=bx.use_bf16)
        val_mix = evaluate_forecast(mixture, dit_new, bx.val_cache, [_val_configs(a)[-1]], a["val_ensemble_size"],
                                    bx.variogram_fn, dev, chunk_size=a["rollout_chunk_size"], use_bf16=bx.use_bf16)
        rec.update({
            "val_straightness_after_A": c_after_a,
            "val_straightness_after_B": c_after_b,
            "val_P_new": val_new,
            "val_mixture": val_mix,
            "saturation": prior_saturation(prior_new, bx.val_cache, dev),
            "multi_k": multi_k_rank_correlation(prior_new, dit_new, bx.val_cache, a, dev, bx.use_bf16),
            "mc_kl": mc_mixture_kl_neighbors(mixture, bx.val_cache, bx.context_mean, a, dev),
        })
        meter.add_wall("val", time.perf_counter() - t_v)
        score = val_new[sel]["energy_score"]
        if score < best["score"]:
            best = {"score": score, "outer": b}
            save_matched_pair(os.path.join(out_dir, "pre_calibration.pt"), bx, ema_prior, ema_dit,
                              tag="pre_calibration", extra={"outer": b, "val": val_new})
        rec["is_best"] = best["outer"] == b
        rec["compute_so_far"] = meter.to_dict()
        summary["outer"].append(rec)
        summary["straightness_oscillation"] = straight_track
        _json_dump(summary, os.path.join(out_dir, f"{tag}_metrics.json"))
        print(f"[{tag} b={b} | val P_new {sel}] {_brief(val_new[sel])} | Straight A->B "
              f"{c_after_a:.4f} -> {c_after_b:.4f} | sat_min {rec['saturation']['frac_near_min']:.3f} "
              f"sat_max {rec['saturation']['frac_near_max']:.3f}")

    summary["pre_calibration_best"] = best
    summary["compute_before_calibration"] = meter.to_dict()

    # ---------------- Final rho = 1 calibration ----------------
    ck = torch.load(os.path.join(out_dir, "pre_calibration.pt"), map_location="cpu")
    prior_deploy = _build_prior(bx.cfg).to(dev)
    prior_deploy.load_state_dict(ck["ema_prior"]["model"])
    prior_deploy.eval()
    for p in prior_deploy.parameters():
        p.requires_grad_(False)
    dit_pre = _build_dit(bx.cfg, bx.num_assets, bx.num_sectors).to(dev)
    dit_pre.load_state_dict(ck["ema_dit"]["model"])
    dit_pre.eval()

    calib_dit = copy.deepcopy(dit_pre)
    for p in calib_dit.parameters():
        p.requires_grad_(True)
    calib_ema = EMAWrapper(calib_dit, decay=a["ema_dit_decay"])
    calib_opt = torch.optim.AdamW(calib_dit.parameters(), lr=a["dit_lr"], weight_decay=a["weight_decay"])
    deploy_source = as_mixture(prior_deploy, rho=1.0)
    ce = int(a["calibration_epochs"])
    calib_hist = []
    for e in range(ce):
        set_lr(calib_opt, cosine_lr(a["dit_lr"], a["eta_min"], e, ce))
        st = run_cfm_epoch(calib_dit, calib_ema, calib_opt, bx.train_cache, deploy_source, a, rng,
                           bx.context_mean, meter, dev, bx.use_bf16)
        st["epoch"] = e + 1
        calib_hist.append(st)
        print(f"[{tag} | Calibration rho=1 {e + 1}/{ce}] CFM {st['cfm_loss']:.5f}")
    ema_prior_deploy = EMAWrapper(prior_deploy, decay=a["ema_prior_decay"])
    save_matched_pair(os.path.join(out_dir, "post_calibration.pt"), bx, ema_prior_deploy, calib_ema,
                      tag="post_calibration")

    t_v = time.perf_counter()
    pre_val = evaluate_forecast(prior_deploy, dit_pre, bx.val_cache, _val_configs(a), a["val_ensemble_size"],
                                bx.variogram_fn, dev, chunk_size=a["rollout_chunk_size"], use_bf16=bx.use_bf16)
    post_val = evaluate_forecast(prior_deploy, calib_ema.ema_model, bx.val_cache, _val_configs(a),
                                 a["val_ensemble_size"], bx.variogram_fn, dev, chunk_size=a["rollout_chunk_size"],
                                 use_bf16=bx.use_bf16)
    choose_post = post_val[sel]["energy_score"] <= pre_val[sel]["energy_score"]
    final_dit = calib_ema.ema_model if choose_post else dit_pre
    final_dit_ema = calib_ema if choose_post else EMAWrapper(dit_pre, decay=a["ema_dit_decay"])
    deploy_tag = "post_calibration" if choose_post else "pre_calibration"
    deploy_path = save_matched_pair(os.path.join(out_dir, "deploy_checkpoint.pt"), bx, ema_prior_deploy,
                                    final_dit_ema, tag=f"deploy_from_{deploy_tag}")

    full = evaluate_forecast(prior_deploy, final_dit, bx.val_cache, _full_eval_configs(a), a["eval_ensemble_size"],
                             bx.variogram_fn, dev, chunk_size=a["rollout_chunk_size"], use_bf16=bx.use_bf16)
    meter.add_wall("val", time.perf_counter() - t_v)
    summary.update({
        "calibration_history": calib_hist,
        "val_pre_calibration": pre_val,
        "val_post_calibration": post_val,
        "deploy_choice": deploy_tag,
        "deploy_checkpoint": deploy_path,
        "final_val_sweep": full,
        "final_val_straightness": mean_val_straightness(prior_deploy, final_dit, bx.val_cache, a, dev, bx.use_bf16),
        "compute": meter.to_dict(),
        "total_wall_sec": time.perf_counter() - t_run,
    })
    _json_dump(summary, os.path.join(out_dir, f"{tag}_metrics.json"))
    print(f"[{tag} | deploy={deploy_tag}] {sel}: {_brief(full[sel])} | train FLOPs "
          f"{meter.train_flops:.3e} | train wall {meter.train_wall_sec:.0f}s")
    return summary
