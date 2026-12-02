"""Flow Matching, Prior NLL, Sliced Wasserstein-2, Debiased Local Sinkhorn Divergence,
KL-Constrained Masked Local OT Coupling, and Independent/Pair-Level Antithetic RLOO,
with full future target-validity masking support.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from finflow_dit.models.market_encoder import MarketContext
from finflow_dit.models.source_prior import ConditionalSourcePrior, FrozenPriorMixture


def sample_flow_time(
    batch_size: int,
    device: torch.device,
    mode: str = "uniform",
    logit_mean: float = 0.0,
    logit_std: float = 1.0,
) -> torch.Tensor:
    """Sample continuous flow time tau in (0, 1)."""
    if mode == "uniform":
        return torch.rand(batch_size, device=device, dtype=torch.float32)
    if mode == "logit_normal":
        s = torch.randn(batch_size, device=device, dtype=torch.float32) * logit_std + logit_mean
        return torch.sigmoid(s)
    raise ValueError(f"Unknown time sampling mode: {mode}")


def cfm_loss(
    v_pred: torch.Tensor,                              # (B, H_p, N, p)
    u_target: torch.Tensor,                            # (B, H_p, N, p)
    loss_type: str = "mse",
    huber_c: float = 2.5,
    asset_mask: Optional[torch.Tensor] = None,         # (B, N) bool
    target_mask_patch: Optional[torch.Tensor] = None,  # (B, H_p, N, p) bool
) -> torch.Tensor:
    """Per-coordinate Conditional Flow Matching loss (canonical MSE or Pseudo-Huber ablation),
    strictly masking invalid future target coordinates.
    """
    diff = v_pred.float() - u_target.float()
    if loss_type == "mse":
        elem = diff.pow(2)
    elif loss_type == "pseudo_huber":
        elem = torch.sqrt(diff.pow(2) + huber_c ** 2) - huber_c
    else:
        raise ValueError(f"Unsupported cfm loss_type: {loss_type}")

    if target_mask_patch is not None:
        m = target_mask_patch.bool()
        if asset_mask is not None:
            m = m & asset_mask[:, None, :, None].bool()
        m_f = m.float()
        denom = m_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
        return ((elem * m_f).sum(dim=(1, 2, 3)) / denom).mean()

    if asset_mask is not None:
        m_f = asset_mask[:, None, :, None].float()
        H_p, p = v_pred.shape[1], v_pred.shape[3]
        denom = (asset_mask.float().sum(dim=1) * H_p * p).clamp_min(1.0)
        return ((elem * m_f).sum(dim=(1, 2, 3)) / denom).mean()

    return elem.mean()


def gaussian_prior_nll(
    prior: ConditionalSourcePrior,
    y_patch: torch.Tensor,                             # (B, H_p, N, p)
    ctx: MarketContext,
    target_mask_patch: Optional[torch.Tensor] = None,  # (B, H_p, N, p) bool
) -> torch.Tensor:
    """Strictly proper per-coordinate Gaussian negative log-likelihood."""
    return -prior.log_prob_per_dim(y_patch.detach(), ctx, target_mask_patch=target_mask_patch).mean()


def sliced_wasserstein_2(
    xi_samples: torch.Tensor,                          # (B_g, H_p, N, p), attached rsample
    y_targets: torch.Tensor,                           # (B_g, H_p, N, p), detached targets
    num_projections: int = 256,
    generator: Optional[torch.Generator] = None,
    target_mask_patch: Optional[torch.Tensor] = None,  # (B_g, H_p, N, p) bool
) -> torch.Tensor:
    """Monte Carlo approximation of empirical Sliced Wasserstein-2 squared distance
    using exact 1D sorting along random unit-sphere directions.

    Complexity: O(L_proj * B_g * (D + log B_g)).
    When `target_mask_patch` is provided, invalid coordinates are zeroed in both
    source and target tensors before projection.
    """
    B_g = xi_samples.shape[0]
    x_t = xi_samples.float()
    y_t = y_targets.detach().float()
    if target_mask_patch is not None:
        m = target_mask_patch.to(x_t.dtype)
        x_t = x_t * m
        y_t = y_t * m

    x = x_t.reshape(B_g, -1)
    y = y_t.reshape(B_g, -1)
    D = x.shape[1]

    dirs = torch.randn((D, num_projections), device=x.device, dtype=torch.float32, generator=generator)
    dirs = F.normalize(dirs, p=2, dim=0)

    proj_x = x @ dirs
    proj_y = y @ dirs

    sort_x, _ = torch.sort(proj_x, dim=0)
    sort_y, _ = torch.sort(proj_y, dim=0)
    return (sort_x - sort_y).pow(2).mean()


def _entropic_ot_cost_log_domain(
    cost_matrix: torch.Tensor,
    eps_ot: float = 0.10,
    num_iters: int = 50,
) -> torch.Tensor:
    """Stabilized log-domain Sinkhorn OT_eps with uniform marginals a = b = 1/B_g."""
    B_g = cost_matrix.shape[0]
    log_a = torch.full((B_g,), -math.log(B_g), device=cost_matrix.device, dtype=torch.float32)
    log_b = log_a
    M = -cost_matrix.float() / float(eps_ot)

    f = torch.zeros(B_g, device=cost_matrix.device, dtype=torch.float32)
    g = torch.zeros(B_g, device=cost_matrix.device, dtype=torch.float32)

    for _ in range(num_iters):
        f = eps_ot * (log_a - torch.logsumexp(M + g.unsqueeze(0) / eps_ot, dim=1))
        g = eps_ot * (log_b - torch.logsumexp(M + f.unsqueeze(1) / eps_ot, dim=0))

    return f.mean() + g.mean()


def local_sinkhorn_divergence(
    xi_samples: torch.Tensor,                          # (B_g, H_p, N, p), attached rsample
    y_targets: torch.Tensor,                           # (B_g, H_p, N, p), detached
    eps_ot: float = 0.10,
    num_iters: int = 50,
    target_mask_patch: Optional[torch.Tensor] = None,  # (B_g, H_p, N, p) bool
) -> torch.Tensor:
    """Debiased Local Context-Neighborhood Sinkhorn Divergence S_eps(P, Q):
      S_eps(P, Q) = OT_eps(P, Q) - 0.5 * OT_eps(P, P) - 0.5 * OT_eps(Q, Q)
    using the IDENTICAL pure state ground cost c(x, y) = ||x - y||^2 / D across all 3 terms.
    """
    B_g = xi_samples.shape[0]
    x_t = xi_samples.float()
    y_t = y_targets.detach().float()
    if target_mask_patch is not None:
        m = target_mask_patch.to(x_t.dtype)
        x_t = x_t * m
        y_t = y_t * m

    x = x_t.reshape(B_g, -1)
    y = y_t.reshape(B_g, -1)
    D = float(x.shape[1])

    c_xy = torch.cdist(x, y, p=2).pow(2) / D
    c_xx = torch.cdist(x, x, p=2).pow(2) / D
    c_yy = torch.cdist(y, y, p=2).pow(2) / D

    ot_xy = _entropic_ot_cost_log_domain(c_xy, eps_ot=eps_ot, num_iters=num_iters)
    ot_xx = _entropic_ot_cost_log_domain(c_xx, eps_ot=eps_ot, num_iters=num_iters)
    ot_yy = _entropic_ot_cost_log_domain(c_yy, eps_ot=eps_ot, num_iters=num_iters)
    return (ot_xy - 0.5 * ot_xx - 0.5 * ot_yy).clamp_min(0.0)


@torch.no_grad()
def compute_context_mean(global_emb: torch.Tensor) -> torch.Tensor:
    """Frozen (1, d_h) FP32 mean of `global_emb` over the TRAINING split.

    The encoder's raw `global_emb` sits in a narrow cone (pairwise cosine ~0.98 on
    NIFTY 50), so cosine geometry is only informative after removing this DC offset.
    Compute it once on train, store it in checkpoints, and reuse it everywhere.
    """
    return global_emb.detach().float().mean(dim=0, keepdim=True)


@torch.no_grad()
def center_normalize_context(
    global_emb: torch.Tensor,
    context_mean: Optional[torch.Tensor],
) -> torch.Tensor:
    """Subtract the frozen train-split mean (if given) and L2-normalize."""
    g = global_emb.detach().float()
    if context_mean is not None:
        g = g - context_mean.to(device=g.device, dtype=g.dtype)
    return F.normalize(g, p=2, dim=-1)


@torch.no_grad()
def context_knn(
    global_emb: torch.Tensor,
    k: int,
    context_mean: Optional[torch.Tensor] = None,
    chunk_size: int = 4096,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    """Cosine k-NN over centered `global_emb`, row-chunked so peak memory is
    O(chunk_size * N_items) instead of O(N_items^2).

    Each row's neighbor list includes itself (similarity 1) at position 0.
    Compute is still O(N_items^2 * d_h); past a few million items swap this
    for an approximate index (e.g. FAISS IVF/HNSW) behind the same interface.

    Returns (top_sim (N, k), nn_idx (N, k) int64, diagnostics) where diagnostics has
      knn_mean_cos_sim:      mean similarity to the k-1 non-self neighbors
      all_pairs_mean_cos_sim: mean off-diagonal similarity over ALL pairs (exact, O(N d))
      knn_separation_gap:    knn_mean - all_pairs_mean (higher = more regime structure)
    """
    g = center_normalize_context(global_emb, context_mean)
    n = g.shape[0]
    k = min(int(k), n)
    sims, idxs = [], []
    for start in range(0, n, int(chunk_size)):
        s = g[start : start + int(chunk_size)] @ g.T
        ts, ti = torch.topk(s, k=k, dim=1, largest=True)
        sims.append(ts)
        idxs.append(ti)
    top_sim = torch.cat(sims, dim=0)
    nn_idx = torch.cat(idxs, dim=0)

    knn_mean = float(top_sim[:, 1:].mean().item()) if k > 1 else 1.0
    if n > 1:
        # sum_{i,j} g_i . g_j = ||sum_i g_i||^2, minus the n diagonal terms (unit norm).
        tot = float(g.sum(dim=0).pow(2).sum().item())
        all_pairs = (tot - float(n)) / float(n * (n - 1))
    else:
        all_pairs = 1.0
    return top_sim, nn_idx, {
        "knn_mean_cos_sim": knn_mean,
        "all_pairs_mean_cos_sim": all_pairs,
        "knn_separation_gap": knn_mean - all_pairs,
    }


@torch.no_grad()
def kl_masked_local_ot_coupling(
    xi_0: torch.Tensor,
    y_patch: torch.Tensor,
    ctx: MarketContext,
    source_mixture: FrozenPriorMixture,
    delta_context: float = 0.10,
    lambda_h: float = 0.25,
    eps_ot: float = 0.10,
    num_iters: int = 60,
    eps_scale: float = 1e-6,
    marginal_tol: float = 1e-4,
    context_mean: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, MarketContext, Dict[str, float]]:
    """KL-constrained local conditional OT approximation for Block B CFM pairing.

    `context_mean` is the frozen train-split `global_emb` mean (see
    `compute_context_mean`). It should always be supplied in training runs;
    without it the context cost C^ctx is computed on the raw, anisotropic embedding.
    """
    B_g = xi_0.shape[0]
    device = xi_0.device
    x = xi_0.detach().reshape(B_g, -1).float()
    y = y_patch.detach().reshape(B_g, -1).float()
    D = float(x.shape[1])

    u_sym = source_mixture.symmetric_kl_upper_bound(ctx)
    eye_mask = torch.eye(B_g, device=device, dtype=torch.bool)
    mask = (u_sym <= delta_context) | eye_mask
    off_diag_feasible = mask & (~eye_mask)

    if int(off_diag_feasible.sum().item()) == 0:
        return xi_0.detach(), y_patch.detach(), ctx, {
            "fallback": 1.0, "off_diag_rate": 0.0, "marginal_err": 0.0, "pair_kl_bound": 0.0
        }

    c_state = torch.cdist(x, y, p=2).pow(2) / D
    h_norm = center_normalize_context(ctx.global_emb, context_mean)
    c_ctx = torch.cdist(h_norm, h_norm, p=2).pow(2)

    med_state = max(float(c_state[off_diag_feasible].median().item()), eps_scale)
    med_ctx = max(float(c_ctx[off_diag_feasible].median().item()), eps_scale)
    cost = (c_state / med_state) + float(lambda_h) * (c_ctx / med_ctx)

    log_a = torch.full((B_g,), -math.log(B_g), device=device, dtype=torch.float32)
    log_K = torch.where(mask, -cost / float(eps_ot), torch.full_like(cost, float("-inf")))

    u = torch.zeros(B_g, device=device, dtype=torch.float32)
    v = torch.zeros(B_g, device=device, dtype=torch.float32)

    for _ in range(num_iters):
        u = log_a - torch.logsumexp(log_K + v.unsqueeze(0), dim=1)
        v = log_a - torch.logsumexp(log_K + u.unsqueeze(1), dim=0)

    if not (torch.isfinite(u).all() and torch.isfinite(v).all()):
        return xi_0.detach(), y_patch.detach(), ctx, {
            "fallback": 1.0, "off_diag_rate": 0.0, "marginal_err": float("nan"), "pair_kl_bound": 0.0
        }

    log_pi = log_K + u.unsqueeze(1) + v.unsqueeze(0)
    pi = torch.where(mask, torch.exp(log_pi), torch.zeros_like(log_pi))

    a_vec = torch.full((B_g,), 1.0 / B_g, device=device, dtype=torch.float32)
    marg_err = float((pi.sum(dim=1) - a_vec).abs().sum().item() + (pi.sum(dim=0) - a_vec).abs().sum().item())
    if not math.isfinite(marg_err) or marg_err > marginal_tol:
        return xi_0.detach(), y_patch.detach(), ctx, {
            "fallback": 1.0, "off_diag_rate": 0.0, "marginal_err": marg_err, "pair_kl_bound": 0.0
        }

    col_probs = (pi / a_vec.unsqueeze(0)).T.clamp_min(0.0)
    col_probs = col_probs / col_probs.sum(dim=1, keepdim=True).clamp_min(1e-12)
    src_idx = torch.multinomial(col_probs, num_samples=1).squeeze(-1)
    tgt_idx = torch.arange(B_g, device=device)

    off_diag_rate = float((src_idx != tgt_idx).float().mean().item())
    mean_pair_kl = float(u_sym[src_idx, tgt_idx].mean().item())

    xi_pair = xi_0[src_idx].detach()
    if ctx.asset_mask is not None:
        # Asset-support repair under point-in-time universes: target-inactive coords are
        # zeroed; coords active for target j but inactive for source i (so 0.0, not a
        # prior draw) fall back to the target's own same-context draw xi_0[j].
        tgt_m = ctx.asset_mask.bool()[:, None, :, None]
        src_m = ctx.asset_mask.bool()[src_idx][:, None, :, None]
        xi_pair = torch.where(src_m, xi_pair, xi_0.detach())
        xi_pair = torch.where(tgt_m, xi_pair, torch.zeros_like(xi_pair))

    return xi_pair, y_patch.detach(), ctx, {
        "fallback": 0.0,
        "off_diag_rate": off_diag_rate,
        "marginal_err": marg_err,
        "pair_kl_bound": mean_pair_kl,
    }


class RunningEMAStd:
    """Tracks running standard deviation strictly from past batches for RLOO scaling."""

    def __init__(self, momentum: float = 0.95, init_std: float = 1.0, eps: float = 1e-6) -> None:
        self.momentum = float(momentum)
        self.value = float(init_std)
        self.eps = float(eps)
        self._initialized = False

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> float:
        batch_std = float(x.detach().float().std(unbiased=True).item())
        if not math.isfinite(batch_std) or batch_std < self.eps:
            return self.value
        if not self._initialized:
            self.value = batch_std
            self._initialized = True
        else:
            self.value = self.momentum * self.value + (1.0 - self.momentum) * batch_std
        return self.value


def compute_rloo_loss(
    prior: ConditionalSourcePrior,
    xi_detached: torch.Tensor,
    ctx: MarketContext,
    costs: torch.Tensor,
    running_std: Optional[RunningEMAStd],
    mode: str = "independent",
    clip_adv: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Score-function RLOO surrogate loss for generator-dependent straightness.

    Strict invariants:
      1. Uses FULL JOINT summed log_prob_sum (not divided by D).
      2. When `running_std` is provided, reads PAST-BATCH scale BEFORE updating.
         Pass `running_std=None` for unscaled raw-cost RLOO (unit scale = 1.0).
      3. Unclipped by default (clip_adv=None) so gradient estimator is unbiased
         prior to outer optimizer gradient clipping.
      4. Supports 'independent' (canonical) and 'antithetic_pair' (pair-level LOO).
    """
    B, M, H_p, N, p = xi_detached.shape
    xi_det = xi_detached.detach()
    costs_det = costs.detach().float()

    past_scale = 1.0 if running_std is None else max(running_std.value, running_std.eps)

    if mode == "independent":
        if M < 2:
            raise ValueError("Independent RLOO requires M >= 2.")
        sum_c = costs_det.sum(dim=1, keepdim=True)
        baseline = (sum_c - costs_det) / float(M - 1)
        raw_adv = costs_det - baseline
    elif mode == "antithetic_pair":
        if M < 4 or (M % 2 != 0):
            raise ValueError("Pair-level antithetic RLOO requires even M >= 4.")
        M_p = M // 2
        c_pos = costs_det[:, :M_p]
        c_neg = costs_det[:, M_p:]
        c_bar = 0.5 * (c_pos + c_neg)
        sum_bar = c_bar.sum(dim=1, keepdim=True)
        b_pair = (sum_bar - c_bar) / float(M_p - 1)
        raw_adv = torch.cat([c_pos - b_pair, c_neg - b_pair], dim=1)
    else:
        raise ValueError(f"Unknown RLOO mode: {mode}")

    adv = raw_adv / past_scale
    if clip_adv is not None:
        adv = adv.clamp(-float(clip_adv), float(clip_adv))

    if running_std is not None:
        running_std.update(costs_det)

    flat_ctx = ctx.repeat_interleave(M, dim=0)
    log_p_sum = prior.log_prob_sum(xi_det.reshape(B * M, H_p, N, p), flat_ctx).view(B, M)
    loss = (adv.detach() * log_p_sum).mean()

    return loss, {
        "rloo_cost_mean": float(costs_det.mean().item()),
        "rloo_past_scale": float(past_scale),
        "rloo_adv_abs_mean": float(adv.abs().mean().item()),
    }
