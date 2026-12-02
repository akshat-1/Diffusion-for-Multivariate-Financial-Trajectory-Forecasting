"""Direct Patched Conditional Flow Matching DiT (v_theta) with joint 2D
spatiotemporal self-attention, cross-attention to stock context tokens,
AdaLN-Zero conditioning, zero-initialized velocity head, and EMA wrapper.
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from finflow_dit.models.market_encoder import MarketContext


class SinusoidalTimeEmbedding(nn.Module):
    """Continuous flow-time embedding for tau in [0, 1]."""

    def __init__(self, dim: int, scale: float = 1000.0) -> None:
        super().__init__()
        self.dim = dim
        self.scale = scale

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(0, half, device=tau.device, dtype=torch.float32) / max(half, 1)
        )
        args = (tau.float() * self.scale).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb.to(tau.dtype)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(x1) * x2))


class AdaLNZeroDiTBlock(nn.Module):
    """DiT block: Joint Spatiotemporal Self-Attention -> Cross-Attention to h_stocks -> SwiGLU."""

    def __init__(self, d_model: int, d_h: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)

        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, kdim=d_h, vdim=d_h, batch_first=True
        )

        self.norm3 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.ffn = SwiGLU(d_model, hidden_dim=int(d_model * 8 / 3), dropout=dropout)

        # 9 modulation parameters: (shift, scale, gate) x 3 sublayers
        self.ada_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 9 * d_model),
        )
        nn.init.zeros_(self.ada_mod[1].weight)
        nn.init.zeros_(self.ada_mod[1].bias)

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,                                   # (B, T_tok, d_model)
        c_cond: torch.Tensor,                              # (B, d_model)
        ctx_stocks: torch.Tensor,                          # (B, N, d_h)
        tok_key_pad_mask: Optional[torch.Tensor] = None,   # (B, T_tok) True = ignore
        stock_key_pad_mask: Optional[torch.Tensor] = None, # (B, N) True = ignore
    ) -> torch.Tensor:
        s1, sc1, g1, s2, sc2, g2, s3, sc3, g3 = self.ada_mod(c_cond).chunk(9, dim=-1)

        h1 = self._modulate(self.norm1(x), s1, sc1)
        sa_out, _ = self.self_attn(h1, h1, h1, key_padding_mask=tok_key_pad_mask, need_weights=False)
        x = x + g1.unsqueeze(1) * sa_out

        h2 = self._modulate(self.norm2(x), s2, sc2)
        ca_out, _ = self.cross_attn(
            h2, ctx_stocks, ctx_stocks, key_padding_mask=stock_key_pad_mask, need_weights=False
        )
        x = x + g2.unsqueeze(1) * ca_out

        h3 = self._modulate(self.norm3(x), s3, sc3)
        x = x + g3.unsqueeze(1) * self.ffn(h3)
        return x


class PatchedFlowDiT(nn.Module):
    """Conditional Flow Matching DiT operating directly on (B, H_p, N, p) return patches."""

    def __init__(
        self,
        horizon: int = 20,
        patch_size: int = 4,
        num_assets: int = 50,
        num_sectors: int = 8,
        d_h: int = 128,
        d_model: int = 128,
        num_layers: int = 6,
        num_heads: int = 8,
        dropout: float = 0.1,
        in_mult: int = 1,
        out_mult: int = 1,
        use_stock_emb: bool = True,
    ) -> None:
        """in_mult/out_mult: channels per patch element in/out (1 = plain velocity field; the
        score generator uses extra input channels and a (log-gain, shift) output pair)."""
        super().__init__()
        if horizon % patch_size != 0:
            raise ValueError(f"horizon ({horizon}) must be divisible by patch_size ({patch_size}).")
        self.horizon = horizon
        self.patch_size = patch_size
        self.num_patches = horizon // patch_size
        self.num_assets = num_assets
        self.d_model = d_model

        self.in_mult, self.out_mult = int(in_mult), int(out_mult)
        self.in_proj = nn.Linear(patch_size * self.in_mult, d_model)
        self.patch_emb = nn.Embedding(self.num_patches, d_model)
        self.use_stock_emb = bool(use_stock_emb)   # False -> asset-identity-free (see MarketEncoder)
        self.stock_emb = nn.Embedding(num_assets, d_model)
        self.sector_emb = nn.Embedding(num_sectors, d_model)

        self.time_emb = nn.Sequential(
            SinusoidalTimeEmbedding(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(d_h, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.blocks = nn.ModuleList(
            [AdaLNZeroDiTBlock(d_model, d_h, num_heads, dropout=dropout) for _ in range(num_layers)]
        )

        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 2 * d_model))
        nn.init.zeros_(self.final_ada[1].weight)
        nn.init.zeros_(self.final_ada[1].bias)

        self.out_proj = nn.Linear(d_model, patch_size * self.out_mult)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(
        self,
        z_tau: torch.Tensor,          # (B, H_p, N, p * in_mult)
        tau: torch.Tensor,            # (B,) in [0, 1]
        ctx: MarketContext,
        sector_ids: torch.Tensor,     # (B, N) or (N,)
    ) -> torch.Tensor:
        B, H_p, N, _ = z_tau.shape
        p = self.patch_size * self.out_mult
        device = z_tau.device
        if sector_ids.ndim == 1:
            sector_ids = sector_ids.unsqueeze(0).expand(B, N)

        # Tokenize (B, H_p, N, p) -> (B, H_p, N, d_model)
        h = self.in_proj(z_tau)
        p_idx = torch.arange(H_p, device=device).view(1, H_p, 1)
        s_idx = torch.arange(N, device=device).view(1, 1, N)
        h = h + self.patch_emb(p_idx) + self.sector_emb(sector_ids).unsqueeze(1)
        if self.use_stock_emb:
            h = h + self.stock_emb(s_idx)
        x = h.reshape(B, H_p * N, self.d_model)

        c_cond = self.time_emb(tau) + self.global_proj(ctx.global_emb)

        tok_pad_mask = None
        stock_pad_mask = None
        if ctx.asset_mask is not None and not bool(ctx.asset_mask.all()):
            stock_pad_mask = ~ctx.asset_mask  # (B, N)
            tok_pad_mask = stock_pad_mask.unsqueeze(1).expand(B, H_p, N).reshape(B, H_p * N)

        for blk in self.blocks:
            x = blk(
                x,
                c_cond,
                ctx.stocks,
                tok_key_pad_mask=tok_pad_mask,
                stock_key_pad_mask=stock_pad_mask,
            )

        shift, scale = self.final_ada(c_cond).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        v = self.out_proj(x).view(B, H_p, N, p)
        if ctx.asset_mask is not None:
            v = v * ctx.asset_mask[:, None, :, None].to(v.dtype)
        return v


class EMAWrapper:
    """Maintains a detached, strictly eval-mode EMA copy with standard step warmup."""

    def __init__(self, model: nn.Module, decay: float = 0.995, warmup: bool = True) -> None:
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.num_updates = 0
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, online_model: nn.Module) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates)) if self.warmup else self.decay
        for p_ema, p_on in zip(self.ema_model.parameters(), online_model.parameters()):
            p_ema.data.mul_(d).add_(p_on.data, alpha=1.0 - d)
        for b_ema, b_on in zip(self.ema_model.buffers(), online_model.buffers()):
            b_ema.data.copy_(b_on.data)

    def frozen_snapshot(self) -> nn.Module:
        snap = copy.deepcopy(self.ema_model)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)
        return snap

    def state_dict(self):
        return {"decay": self.decay, "warmup": self.warmup, "num_updates": self.num_updates, "model": self.ema_model.state_dict()}

    def load_state_dict(self, state):
        self.decay = float(state["decay"])
        self.warmup = bool(state.get("warmup", True))
        self.num_updates = int(state.get("num_updates", 0))
        self.ema_model.load_state_dict(state["model"])
        self.ema_model.eval()
