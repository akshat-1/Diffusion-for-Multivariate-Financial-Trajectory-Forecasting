"""Differentiable *fair* (unbiased, M(M-1) denominator) proper scoring rules for training
ensemble generators directly on the forecast distribution (engression / AIFS-CRPS / FGN style),
instead of a per-sample regression target (MSE velocity) that is not a proper score for the
ensemble and is known to collapse spread.

All inputs are flattened: ens (B, M, D), y (B, D), mask (B, D) bool/float. Inactive coordinates
are zeroed in both ensemble and target, so they contribute nothing.
"""

from __future__ import annotations

from typing import Optional

import torch


def _apply_mask(ens: torch.Tensor, y: torch.Tensor, mask: Optional[torch.Tensor]):
    if mask is None:
        return ens, y, torch.full((ens.shape[0],), float(ens.shape[-1]), device=ens.device)
    m = mask.to(ens.dtype)
    return ens * m[:, None], y * m, m.sum(-1).clamp_min(1.0)


def _pair_offdiag(M: int, device) -> torch.Tensor:
    iu = torch.triu_indices(M, M, offset=1, device=device)
    return iu


def fair_energy_score(ens: torch.Tensor, y: torch.Tensor, mask: Optional[torch.Tensor] = None,
                      eps: float = 1e-12, ens_pair: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Unbiased energy score E||X - y|| - 1/2 E||X - X'||, per window / sqrt(D_active), mean
    over windows. Same normalisation as `metrics.unbiased_energy_score`; pairwise norms use a
    smooth sqrt (no NaN gradient at coincident members) over i<j pairs only.
    ens_pair: members for the spread term (default: ens). Used by mean-neutral training, where the
    distance-to-outcome term sees variance-corrected centred members but pairwise differences
    (which centring leaves unchanged) must come from the raw members to stay unbiased."""
    B, M, D = ens.shape
    if M < 2:
        raise ValueError("fair energy score needs M >= 2")
    e, yy, d_act = _apply_mask(ens.float(), y.float(), mask)
    scale = d_act.sqrt()
    t1 = torch.sqrt((e - yy[:, None]).pow(2).sum(-1) + eps).mean(1)
    ep = e if ens_pair is None else _apply_mask(ens_pair.float(), y.float(), mask)[0]
    iu = _pair_offdiag(M, ens.device)
    diff = ep[:, iu[0]] - ep[:, iu[1]]                               # (B, P, D)
    t2 = torch.sqrt(diff.pow(2).sum(-1) + eps).mean(1)               # E||X - X'|| over pairs
    return ((t1 - 0.5 * t2) / scale).mean()


def fair_crps(ens: torch.Tensor, y: torch.Tensor, mask: Optional[torch.Tensor] = None,
              ens_pair: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Unbiased (fair) CRPS averaged over active coordinates and windows."""
    B, M, D = ens.shape
    if M < 2:
        raise ValueError("fair CRPS needs M >= 2")
    e, yy, d_act = _apply_mask(ens.float(), y.float(), mask)
    t1 = (e - yy[:, None]).abs().mean(1)                            # (B, D)
    ep = e if ens_pair is None else _apply_mask(ens_pair.float(), y.float(), mask)[0]
    iu = _pair_offdiag(M, ens.device)
    t2 = (ep[:, iu[0]] - ep[:, iu[1]]).abs().mean(1)                 # (B, D)
    crps = t1 - 0.5 * t2
    if mask is not None:
        crps = crps * mask.to(crps.dtype)
    return (crps.sum(-1) / d_act).mean()
