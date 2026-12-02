"""Historical market representation encoder E_phi:
  1. Per-asset Temporal Transformer with attention pooling
  2. Signed-edge Shrinkage GATv2 cross-stock graph encoder
  3. Global AttentionPool + stock/sector fusion -> MarketContext
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MarketContext:
    """Structured conditioning bundle produced by MarketEncoder."""

    stocks: torch.Tensor                  # (B, N, d_h)
    global_emb: torch.Tensor              # (B, d_h)
    asset_mask: Optional[torch.Tensor] = None  # (B, N) bool

    def repeat_interleave(self, repeats: int, dim: int = 0) -> "MarketContext":
        return MarketContext(
            stocks=self.stocks.repeat_interleave(repeats, dim=dim),
            global_emb=self.global_emb.repeat_interleave(repeats, dim=dim),
            asset_mask=None if self.asset_mask is None else self.asset_mask.repeat_interleave(repeats, dim=dim),
        )

    def detach(self) -> "MarketContext":
        return MarketContext(
            stocks=self.stocks.detach(),
            global_emb=self.global_emb.detach(),
            asset_mask=None if self.asset_mask is None else self.asset_mask.detach(),
        )

    def index_select(self, idx: torch.Tensor) -> "MarketContext":
        return MarketContext(
            stocks=self.stocks[idx],
            global_emb=self.global_emb[idx],
            asset_mask=None if self.asset_mask is None else self.asset_mask[idx],
        )

    def to(self, device: torch.device) -> "MarketContext":
        return MarketContext(
            stocks=self.stocks.to(device),
            global_emb=self.global_emb.to(device),
            asset_mask=None if self.asset_mask is None else self.asset_mask.to(device),
        )


class AttentionPool1D(nn.Module):
    """Learned attention pooling over a sequence axis (B, S, D) -> (B, D)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(dim, dim // 2),
            nn.Tanh(),
            nn.Linear(dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        logits = self.scorer(x).squeeze(-1)  # (B, S)
        if mask is not None:
            logits = logits.masked_fill(~mask, -1e9)
        weights = F.softmax(logits, dim=-1)
        return torch.einsum("bs,bsd->bd", weights, x)


class SignedEdgeGATv2Layer(nn.Module):
    """Multi-head GATv2 layer over a dense N x N shrinkage correlation graph
    with explicit signed edge channels: [pos_corr, neg_corr, abs_corr, is_self].
    """

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.w_src = nn.Linear(dim, dim, bias=False)
        self.w_dst = nn.Linear(dim, dim, bias=False)
        self.w_edge = nn.Linear(4, dim, bias=False)
        self.attn_vec = nn.Parameter(torch.empty(num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn_vec)

        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,          # (B, N, D)
        adj: torch.Tensor,        # (B, N, N) signed shrinkage correlation in [-1, 1]
        asset_mask: Optional[torch.Tensor] = None,  # (B, N) bool
    ) -> torch.Tensor:
        B, N, D = x.shape
        H, Dh = self.num_heads, self.head_dim

        h = self.norm1(x)
        # Signed 4-channel edge features
        pos_e = F.relu(adj)
        neg_e = F.relu(-adj)
        abs_e = adj.abs()
        eye = torch.eye(N, device=adj.device, dtype=adj.dtype).unsqueeze(0).expand(B, N, N)
        edge_feat = torch.stack([pos_e, neg_e, abs_e, eye], dim=-1)  # (B, N, N, 4)

        q = self.w_dst(h).view(B, N, H, Dh)         # target node i
        k = self.w_src(h).view(B, N, H, Dh)         # source node j
        e = self.w_edge(edge_feat).view(B, N, N, H, Dh)

        # GATv2 dynamic attention: a^T LeakyReLU(W_dst h_i + W_src h_j + W_e e_{ij})
        pair = F.leaky_relu(q[:, :, None, :, :] + k[:, None, :, :, :] + e, negative_slope=0.2)
        logits = torch.einsum("bijhd,hd->bihj", pair, self.attn_vec)  # (B, N, H, N)

        if asset_mask is not None:
            # Mask inactive source nodes j
            key_mask = ~asset_mask[:, None, None, :]  # (B, 1, 1, N)
            logits = logits.masked_fill(key_mask, -1e9)

        attn = self.drop(F.softmax(logits, dim=-1))  # (B, N, H, N)
        v = self.v_proj(h).view(B, N, H, Dh)
        agg = torch.einsum("bihj,bjhd->bihd", attn, v).reshape(B, N, D)
        x = x + self.drop(self.out_proj(agg))
        x = x + self.ffn(self.norm2(x))
        if asset_mask is not None:
            x = x * asset_mask.unsqueeze(-1).to(x.dtype)
        return x


class MarketEncoder(nn.Module):
    """Historical financial representation encoder E_phi."""

    def __init__(
        self,
        num_assets: int,
        num_sectors: int,
        lookback: int = 60,
        in_features: int = 12,
        d_h: int = 128,
        temp_layers: int = 2,
        temp_heads: int = 4,
        gnn_layers: int = 2,
        gnn_heads: int = 4,
        dropout: float = 0.1,
        use_stock_emb: bool = True,
    ) -> None:
        super().__init__()
        self.num_assets = num_assets
        self.lookback = lookback
        self.d_h = d_h

        self.in_proj = nn.Linear(in_features, d_h)
        self.time_pos = nn.Parameter(torch.randn(1, lookback, d_h) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_h,
            nhead=temp_heads,
            dim_feedforward=d_h * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(
            enc_layer, num_layers=temp_layers, enable_nested_tensor=False
        )
        self.temporal_pool = AttentionPool1D(d_h)

        self.gnn_blocks = nn.ModuleList(
            [SignedEdgeGATv2Layer(d_h, num_heads=gnn_heads, dropout=dropout) for _ in range(gnn_layers)]
        )
        self.global_pool = AttentionPool1D(d_h)
        self.global_mlp = nn.Sequential(
            nn.LayerNorm(d_h),
            nn.Linear(d_h, d_h * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_h * 2, d_h),
        )

        # use_stock_emb=False -> asset-identity-free (permutation-equivariant across stocks within a
        # sector), required to pool training data across universes; the table is kept for state-dict compat
        self.use_stock_emb = bool(use_stock_emb)
        self.stock_emb = nn.Embedding(num_assets, d_h)
        self.sector_emb = nn.Embedding(num_sectors, d_h)
        self.fusion_norm = nn.LayerNorm(d_h)

    def forward(
        self,
        past_x: torch.Tensor,                      # (B, L, N, F)
        adj: torch.Tensor,                         # (B, N, N)
        sector_ids: torch.Tensor,                  # (B, N) or (N,)
        asset_mask: Optional[torch.Tensor] = None, # (B, N) bool
    ) -> MarketContext:
        B, L, N, F_in = past_x.shape
        if sector_ids.ndim == 1:
            sector_ids = sector_ids.unsqueeze(0).expand(B, N)

        # 1. Per-asset Temporal Transformer: (B*N, L, d_h)
        x_seq = past_x.permute(0, 2, 1, 3).reshape(B * N, L, F_in)
        h_seq = self.in_proj(x_seq) + self.time_pos[:, :L, :]
        h_seq = self.temporal_transformer(h_seq)
        u_t = self.temporal_pool(h_seq).view(B, N, self.d_h)

        if asset_mask is not None:
            u_t = u_t * asset_mask.unsqueeze(-1).to(u_t.dtype)

        # 2. Signed-edge Shrinkage GATv2
        v_t = u_t
        for gnn in self.gnn_blocks:
            v_t = gnn(v_t, adj, asset_mask=asset_mask)

        # 3. Global market-context pooling
        g_t = self.global_pool(v_t, mask=asset_mask)
        h_global = self.global_mlp(g_t)

        # 4. Stock-level fusion with asset & sector identity embeddings
        h_stocks = u_t + v_t + self.sector_emb(sector_ids)
        if self.use_stock_emb:
            h_stocks = h_stocks + self.stock_emb(torch.arange(N, device=past_x.device).unsqueeze(0).expand(B, N))
        h_stocks = self.fusion_norm(h_stocks)
        if asset_mask is not None:
            h_stocks = h_stocks * asset_mask.unsqueeze(-1).to(h_stocks.dtype)

        return MarketContext(stocks=h_stocks, global_emb=h_global, asset_mask=asset_mask)


def freeze_encoder(encoder: nn.Module) -> None:
    """Permanently freeze MarketEncoder in strict deterministic eval mode."""
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)


def assert_frozen_eval(encoder: nn.Module) -> None:
    """Guard ensuring frozen encoder never silently re-enters training mode."""
    if encoder.training:
        raise RuntimeError("Frozen MarketEncoder is in training mode! Call freeze_encoder(encoder).")
    if any(p.requires_grad for p in encoder.parameters()):
        raise RuntimeError("Frozen MarketEncoder still has parameters with requires_grad=True!")
