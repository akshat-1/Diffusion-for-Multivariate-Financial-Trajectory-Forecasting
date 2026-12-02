"""Chronological dataset splits with strict V4.3 calibration-origin separation
(t_min = T_cal + L), boundary purge gaps, lossless temporal patching (p in {1, 2, 4}),
future target-validity masks M^{target}_{t,h,i}, and epoch-strided window sampling.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from finflow_dit.data.preprocessing import MarketPanel, compute_shrinkage_corr_matrix


def patchify(y: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Lossless temporal patching: (..., H, N, 1) or (..., H, N) -> (..., H_p, N, p)."""
    if y.ndim >= 3 and y.shape[-1] == 1:
        y = y.squeeze(-1)
    H, N = y.shape[-2], y.shape[-1]
    if H % patch_size != 0:
        raise ValueError(f"Horizon H={H} must be divisible by patch_size={patch_size}.")
    H_p = H // patch_size
    prefix = y.shape[:-2]
    return y.reshape(*prefix, H_p, patch_size, N).transpose(-2, -1).contiguous()


def unpatchify(y_patch: torch.Tensor, patch_size: Optional[int] = None) -> torch.Tensor:
    """Exact inverse of patchify: (..., H_p, N, p) -> (..., H, N, 1)."""
    H_p, N, p = y_patch.shape[-3], y_patch.shape[-2], y_patch.shape[-1]
    if patch_size is not None and p != patch_size:
        raise ValueError(f"Expected patch_size={patch_size}, got tensor last dim {p}.")
    prefix = y_patch.shape[:-3]
    return y_patch.transpose(-2, -1).contiguous().reshape(*prefix, H_p * p, N, 1)


def chronological_split_indices(
    num_days: int,
    cal_prefix_days: int,
    lookback: int,
    horizon: int,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
    purge_gap: int = 25,
) -> Dict[str, np.ndarray]:
    """Construct chronological train/val/test prediction-origin indices with:
      - Strict V4.3 first origin t_min = cal_prefix_days + lookback (so lookback never
        overlaps the read-only calibration prefix).
      - Mandatory boundary purge gaps (>= horizon) so no target window crosses splits.
    """
    if purge_gap < horizon:
        raise ValueError(f"purge_gap ({purge_gap}) must be >= horizon ({horizon}) to prevent target overlap.")

    t_min = max(cal_prefix_days + lookback, lookback - 1)
    t_max = num_days - horizon - 1
    all_t = np.arange(t_min, t_max + 1, dtype=np.int64)
    total = len(all_t)
    if total < 3 * purge_gap + 15:
        raise ValueError(
            f"Not enough valid origins ({total}) for splits with t_min={t_min}, purge_gap={purge_gap}."
        )

    n_train = int(total * train_frac)
    n_val = int(total * val_frac)

    train_idx = all_t[:n_train]
    val_start = n_train + purge_gap
    val_end = val_start + n_val
    val_idx = all_t[val_start:val_end]
    test_start = val_end + purge_gap
    test_idx = all_t[test_start:]

    if len(val_idx) == 0 or len(test_idx) == 0:
        raise ValueError("Empty validation or test split; increase num_days or adjust fractions.")

    assert train_idx[0] >= cal_prefix_days + lookback, "Training origin violates t >= T_cal + L!"
    assert train_idx[-1] + horizon < val_idx[0], "Train target window overlaps Val!"
    assert val_idx[-1] + horizon < test_idx[0], "Val target window overlaps Test!"

    return {"train": train_idx, "val": val_idx, "test": test_idx}


class FinancialTrajectoryDataset(Dataset):
    """Rolling-window multivariate financial trajectory dataset.

    All future targets Y_t are normalized strictly using past-only rolling scale s_{i,t}
    estimated at prediction origin t, and accompanied by explicit per-day future target
    validity masks `target_mask` (H, N) and `target_mask_patch` (H_p, N, p).
    """

    def __init__(
        self,
        panel: MarketPanel,
        origin_indices: np.ndarray,
        lookback: int = 60,
        horizon: int = 20,
        patch_size: int = 4,
        stride: int = 1,
        precompute_adj: bool = True,
    ) -> None:
        if horizon % patch_size != 0:
            raise ValueError(f"horizon ({horizon}) must be divisible by patch_size ({patch_size}).")
        self.panel = panel
        self.base_origins = np.asarray(origin_indices, dtype=np.int64)
        self.lookback = lookback
        self.horizon = horizon
        self.patch_size = patch_size
        self.stride = max(1, int(stride))
        self.offset = 0
        self._active_origins = self.base_origins[self.offset :: self.stride]

        self._adj_cache: Dict[int, np.ndarray] = {}
        if precompute_adj:
            for t in self.base_origins:
                self._adj_cache[int(t)] = self._build_adj(int(t))

    def set_random_offset(self, rng: Optional[np.random.Generator] = None) -> int:
        """Randomize starting offset in {0, ..., stride - 1} for strided epochs."""
        if self.stride <= 1:
            self.offset = 0
        else:
            if rng is None:
                self.offset = int(np.random.randint(0, self.stride))
            else:
                self.offset = int(rng.integers(0, self.stride))
        self._active_origins = self.base_origins[self.offset :: self.stride]
        return self.offset

    def _build_adj(self, t: int) -> np.ndarray:
        ret_win = self.panel.log_returns[t - self.lookback + 1 : t + 1]
        val_win = self.panel.return_valid[t - self.lookback + 1 : t + 1]
        mask_t = self.panel.asset_mask[t]
        return compute_shrinkage_corr_matrix(ret_win, asset_mask=mask_t, valid_mask=val_win)

    def __len__(self) -> int:
        return len(self._active_origins)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        t = int(self._active_origins[idx])
        past_x = self.panel.features[t - self.lookback + 1 : t + 1]  # (L, N, 12)
        if t in self._adj_cache:
            adj = self._adj_cache[t]
        else:
            adj = self._build_adj(t)
            self._adj_cache[t] = adj

        scale_t = self.panel.rolling_scale[t]                        # (N,)
        last_price_t = self.panel.close_prices[t]                    # (N,)
        mask_t = self.panel.asset_mask[t]                            # (N,) origin availability

        # Future target validity requires both active asset at origin t AND genuinely observed future return
        future_raw = self.panel.log_returns[t + 1 : t + 1 + self.horizon]       # (H, N)
        future_ret_valid = self.panel.return_valid[t + 1 : t + 1 + self.horizon] # (H, N)
        target_mask = future_ret_valid & mask_t[None, :]                        # (H, N) bool

        future_norm = np.where(target_mask, future_raw / scale_t[None, :], 0.0)
        future_raw_clean = np.where(target_mask, future_raw, 0.0)

        future_norm_t = torch.from_numpy(future_norm.astype(np.float32)).unsqueeze(-1)     # (H, N, 1)
        future_raw_t = torch.from_numpy(future_raw_clean.astype(np.float32)).unsqueeze(-1) # (H, N, 1)
        future_patch_t = patchify(future_norm_t, self.patch_size)                          # (H_p, N, p)

        target_mask_t = torch.from_numpy(target_mask.copy())                               # (H, N) bool
        target_mask_patch_t = patchify(target_mask_t.float(), self.patch_size).bool()      # (H_p, N, p) bool

        return {
            "past_x": torch.from_numpy(past_x.copy()),
            "adj": torch.from_numpy(adj.copy()),
            "future_y_patch": future_patch_t,
            "future_y_norm": future_norm_t,
            "future_y_raw": future_raw_t,
            "target_mask": target_mask_t,
            "target_mask_patch": target_mask_patch_t,
            "scale_t": torch.from_numpy(scale_t.copy()),
            "last_price_t": torch.from_numpy(last_price_t.copy()),
            "asset_mask": torch.from_numpy(mask_t.copy()),
            "sector_ids": torch.from_numpy(self.panel.sector_ids.copy()),
            "date_idx": torch.tensor(t, dtype=torch.long),
        }
