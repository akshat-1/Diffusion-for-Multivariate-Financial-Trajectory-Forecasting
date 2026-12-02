"""Deployment inference: load a matched checkpoint and forecast from an origin date with NO
realized future (live use). Inputs are built strictly from panel rows <= t.

Supported checkpoints (all carry a matched encoder + EMA DiT):
  * Stage 5 `deploy_checkpoint.pt` / pre- & post-calibration pairs (adapted prior)
  * Stage 2 `stage2_matched_checkpoint.pt`                         (static prior)
  * Stage 1 `stage1_checkpoint.pt`                                  (N(0, I) source, Exp A)
  * FinFlow v2 score generator `es_anchor.pt` / `es_noanchor.pt`    (one-step, proper-score trained)
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch

from finflow_dit.baselines.classical import ewma_lw_factors
from finflow_dit.data.dataset import unpatchify
from finflow_dit.data.preprocessing import MarketPanel, compute_shrinkage_corr_matrix
from finflow_dit.flow.ode_solvers import chunked_ode_rollout, nfe_to_steps
from finflow_dit.models.market_encoder import MarketEncoder, freeze_encoder
from finflow_dit.models.patched_dit import PatchedFlowDiT
from finflow_dit.models.score_generator import AnchoredScoreGenerator, center_ensemble
from finflow_dit.models.source_prior import ConditionalSourcePrior, apply_asset_mask


def file_sha256(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


@dataclass
class DeployBundle:
    cfg: Dict[str, Any]
    encoder: MarketEncoder
    prior: Optional[ConditionalSourcePrior]   # None -> N(0, I) source (Stage 1 / Exp A)
    dit: Optional[PatchedFlowDiT]             # None for score generators
    num_assets: int
    num_sectors: int
    checkpoint_path: str
    checkpoint_sha256: str
    checkpoint_tag: str
    device: torch.device
    generator: Optional[AnchoredScoreGenerator] = None
    center: bool = False                      # v3 mean-neutral (skew-preserving) generator: centre the ensemble

    @property
    def model_id(self) -> str:
        return f"{self.checkpoint_tag}-{self.checkpoint_sha256[:12]}"


def load_deploy_bundle(ckpt_path: str, device: torch.device, cfg: Optional[Dict[str, Any]] = None) -> DeployBundle:
    ck = torch.load(ckpt_path, map_location="cpu")
    cfg = cfg or ck["config"]
    d, m = cfg["data"], cfg["model"]
    num_assets, num_sectors = int(ck["num_assets"]), int(ck["num_sectors"])

    encoder = MarketEncoder(num_assets=num_assets, num_sectors=num_sectors, lookback=d["lookback"],
                            in_features=m["in_features"], d_h=m["d_h"], temp_layers=m["temp_layers"],
                            temp_heads=m["temp_heads"], gnn_layers=m["gnn_layers"], gnn_heads=m["gnn_heads"],
                            dropout=m["dropout"], use_stock_emb=bool(ck.get("use_stock_emb", True)))
    # Matched pair: Stage 1 stores (ema_encoder, ema_dit); Stages 2/5 store the frozen
    # encoder (== Stage 1 ema_encoder) under "encoder" next to ema_prior / ema_dit.
    if "ema_prior" not in ck and "ema_encoder" in ck:
        enc_state = ck["ema_encoder"]["model"]
    else:
        enc_state = ck["encoder"]
    if "generator" in ck:
        encoder.load_state_dict(ck["encoder"])
        freeze_encoder(encoder)
        generator = AnchoredScoreGenerator(horizon=d["horizon"], patch_size=d["patch_size"], num_assets=num_assets,
                                           num_sectors=num_sectors, d_h=m["d_h"], d_model=m["d_model"],
                                           num_layers=m["dit_layers"], num_heads=m["dit_heads"],
                                           dropout=m["dropout"], anchor=bool(ck["anchor"]),
                                           use_stock_emb=bool(ck.get("use_stock_emb", True)),
                                           symmetric=bool(ck.get("symmetric", False)))
        generator.load_state_dict(ck["generator"])
        generator.eval()
        for p in generator.parameters():
            p.requires_grad_(False)
        tag = str(ck.get("tag", "scoregen_anchor" if ck["anchor"] else "scoregen_noanchor"))
        return DeployBundle(cfg=cfg, encoder=encoder.to(device), prior=None, dit=None, num_assets=num_assets,
                            num_sectors=num_sectors, checkpoint_path=ckpt_path,
                            checkpoint_sha256=file_sha256(ckpt_path), checkpoint_tag=tag, device=device,
                            generator=generator.to(device), center=bool(ck.get("center", False)))
    encoder.load_state_dict(enc_state)
    freeze_encoder(encoder)

    prior = None
    if "ema_prior" in ck:
        prior = ConditionalSourcePrior(horizon=d["horizon"], patch_size=d["patch_size"], d_h=m["d_h"],
                                       hidden_dim=m["prior_hidden_dim"], sigma_min=m["prior_sigma_min"],
                                       sigma_max=m["prior_sigma_max"])
        prior.load_state_dict(ck["ema_prior"]["model"])
        prior.eval()
        for p in prior.parameters():
            p.requires_grad_(False)

    dit = PatchedFlowDiT(horizon=d["horizon"], patch_size=d["patch_size"], num_assets=num_assets,
                         num_sectors=num_sectors, d_h=m["d_h"], d_model=m["d_model"], num_layers=m["dit_layers"],
                         num_heads=m["dit_heads"], dropout=m["dropout"])
    dit.load_state_dict(ck["ema_dit"]["model"])
    dit.eval()
    for p in dit.parameters():
        p.requires_grad_(False)

    tag = str(ck.get("tag", "stage2" if prior is not None else "stage1_exp_a"))
    return DeployBundle(cfg=cfg, encoder=encoder.to(device), prior=None if prior is None else prior.to(device),
                        dit=dit.to(device), num_assets=num_assets, num_sectors=num_sectors,
                        checkpoint_path=ckpt_path, checkpoint_sha256=file_sha256(ckpt_path),
                        checkpoint_tag=tag, device=device)


def build_origin_inputs(panel: MarketPanel, t: int, lookback: int) -> Dict[str, torch.Tensor]:
    """Model inputs for origin t using ONLY rows <= t (identical to FinancialTrajectoryDataset's
    past-side fields, but valid at the live edge where no future exists)."""
    if t - lookback + 1 < 0:
        raise ValueError(f"Origin t={t} has fewer than lookback={lookback} past rows.")
    if t >= len(panel.dates):
        raise ValueError(f"Origin t={t} beyond panel end ({len(panel.dates)} rows).")
    ret_win = panel.log_returns[t - lookback + 1: t + 1]
    val_win = panel.return_valid[t - lookback + 1: t + 1]
    adj = compute_shrinkage_corr_matrix(ret_win, asset_mask=panel.asset_mask[t], valid_mask=val_win)
    std, chol = ewma_lw_factors(panel, t, lookback)
    return {
        "past_x": torch.from_numpy(panel.features[t - lookback + 1: t + 1].copy())[None],
        "adj": torch.from_numpy(np.asarray(adj).copy())[None],
        "sector_ids": torch.from_numpy(panel.sector_ids.copy())[None],
        "asset_mask": torch.from_numpy(panel.asset_mask[t].copy())[None],
        "scale_t": torch.from_numpy(panel.rolling_scale[t].copy())[None],
        "last_price_t": torch.from_numpy(panel.close_prices[t].copy())[None],
        # past-only EWMA/LW scaffold for score generators (same factors as their training)
        "ewma_std": torch.from_numpy(std.astype(np.float32))[None],
        "ewma_chol": torch.from_numpy(chol.astype(np.float32))[None],
    }


@torch.no_grad()
def sample_forecast(
    bundle: DeployBundle,
    inputs: Dict[str, torch.Tensor],
    num_samples: int = 256,
    solver: str = "heun",
    nfe: int = 8,
    seed: int = 0,
    chunk_size: int = 128,
) -> torch.Tensor:
    """(M, H, N) normalized log-return ensemble for one origin. solver='prior_only' -> 0 ODE NFE."""
    dev = bundle.device
    ctx = bundle.encoder(inputs["past_x"].to(dev), inputs["adj"].to(dev), inputs["sector_ids"].to(dev),
                         asset_mask=inputs["asset_mask"].to(dev))
    d = bundle.cfg["data"]
    H_p, p = d["horizon"] // d["patch_size"], d["patch_size"]
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    if bundle.generator is not None:
        H, N = d["horizon"], bundle.num_assets
        z = torch.randn((1, num_samples, H, N), generator=gen)
        xi = torch.randn((1, num_samples, H, N), generator=gen)
        std, chol = inputs["ewma_std"].to(dev), inputs["ewma_chol"].to(dev)
        sec = inputs["sector_ids"].to(dev)
        parts = [bundle.generator(z[:, c:c + chunk_size].to(dev), xi[:, c:c + chunk_size].to(dev), ctx, sec, std, chol)
                 for c in range(0, num_samples, chunk_size)]
        x = torch.cat(parts, dim=1)
        if bundle.center:
            x = center_ensemble(x)
        return x[0].float().cpu()                                          # (M, H, N)
    eps = torch.randn((1, num_samples, H_p, bundle.num_assets, p), generator=gen).to(dev)
    xi = bundle.prior.sample_with_eps(ctx, eps) if bundle.prior is not None else apply_asset_mask(eps, ctx.asset_mask)
    if solver == "prior_only":
        if bundle.prior is None:
            raise ValueError("prior_only forecasting needs a checkpoint with a trained prior.")
        z1 = xi
    else:
        z1, _, _ = chunked_ode_rollout(vel_net=bundle.dit, xi_0_ens=xi, ctx=ctx,
                                       sector_ids=inputs["sector_ids"].to(dev), solver=solver,
                                       num_steps=nfe_to_steps(solver, nfe), chunk_size=chunk_size)
    return unpatchify(z1, patch_size=p)[0].squeeze(-1).float().cpu()  # (M, H, N)


def summarize_forecast(
    ens_norm: np.ndarray,              # (M, H, N) normalized
    scale_t: np.ndarray,               # (N,)
    last_price: np.ndarray,            # (N,)
    asset_mask: np.ndarray,            # (N,) bool
    tickers: Sequence[str],
    horizons: Sequence[int] = (1, 5, 10, 20),
    quantiles: Sequence[float] = (0.05, 0.25, 0.5, 0.75, 0.95),
) -> Dict[str, Any]:
    """Human-readable per-asset summary in PHYSICAL units: cumulative log-return quantiles,
    implied price quantiles, P(up), and 5% VaR / ES of the cumulative return per horizon."""
    phys = ens_norm.astype(np.float64) * scale_t[None, None, :]
    cum = np.cumsum(phys, axis=1)                                     # (M, H, N)
    out: Dict[str, Any] = {}
    for i, tk in enumerate(tickers):
        if not bool(asset_mask[i]):
            out[str(tk)] = {"active": False}
            continue
        rec: Dict[str, Any] = {"active": True, "last_price": float(last_price[i]), "horizons": {}}
        for h in horizons:
            if h > cum.shape[1]:
                continue
            c = cum[:, h - 1, i]
            qs = np.quantile(c, quantiles)
            var5 = float(np.quantile(c, 0.05))
            rec["horizons"][str(h)] = {
                "cum_logret_quantiles": {f"q{int(q * 100):02d}": float(v) for q, v in zip(quantiles, qs)},
                "price_quantiles": {f"q{int(q * 100):02d}": float(last_price[i] * np.exp(v)) for q, v in zip(quantiles, qs)},
                "mean_cum_logret": float(c.mean()),
                "prob_up": float((c > 0).mean()),
                "var05_cum_logret": var5,
                "es05_cum_logret": float(c[c <= var5].mean()),
            }
        out[str(tk)] = rec
    return out
