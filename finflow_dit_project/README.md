# FinFlow-DiT (v4.3): Direct Patched Flow Matching for Multivariate Financial Forecasting

Clean PyTorch implementation of **Stage 1** (Baseline Direct Patched Conditional Flow Matching DiT, Experiment A + Classical Baselines) and **Stage 2** (Static Conditional Factorized Gaussian Prior + Direct Prior-Only Experiment R at 0 ODE NFE + Static-Prior CFM), with Stage 3–4 building blocks (KL-constrained masked log-domain Sinkhorn OT coupling and unbiased Independent / Pair-Level Antithetic RLOO) unit-tested and ready to extend.

## Project Structure

```text
finflow_dit_project/
├── configs/
│   ├── smoke_n15.json              # Fast dev prototyping config (N=15 assets)
│   └── stage1_stage2.json          # Full benchmark config (N=50 assets, L=60, H=20)
├── finflow_dit/
│   ├── data/
│   │   ├── preprocessing.py        # Adjusted returns, cal-prefix s_min, 12 causal features, LW corr
│   │   └── dataset.py              # Chronological purged splits, lossless patching p in {1,2,4}
│   ├── models/
│   │   ├── market_encoder.py       # Temporal Transformer + Signed-Edge GATv2 + AttentionPool
│   │   ├── patched_dit.py          # Joint 2D Spatiotemporal DiT + AdaLN-Zero + EMAWrapper
│   │   └── source_prior.py         # Dual-head bounded Gaussian prior + FrozenPriorMixture
│   ├── flow/
│   │   ├── ode_solvers.py          # FP32 Euler/Heun/RK4 + exact Heun straightness + chunking
│   │   ├── losses.py               # CFM MSE/Huber, NLL, SW2, Sinkhorn, Masked OT, RLOO
│   │   └── metrics.py              # Unbiased ES, 3-subset Variogram, CRPS, coverage, LW corr
│   └── baselines/
│       └── classical.py            # Historical Block Bootstrap + Multivariate EWMA baseline
├── scripts/
│   ├── train_stage1.py             # Exp A (Gaussian CFM) + Classical Baselines + NFE sweep
│   └── train_stage2.py             # Frozen encoder + Static Prior + Exp R (0 ODE NFE) + Exp B/C
└── tests/
    └── test_engineering_gates.py   # Mandatory engineering gates (leakage, math, gradients, smoke)
```

## Quick Start

1. **Install dependencies** (PyTorch 2.1+ recommended):
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Mandatory Engineering Gates** (zero-leakage perturbation, lossless patching, exact $\mathcal{N}(0,I)$ init, FP32 Heun straightness identity, frozen `.eval()` determinism, masked Sinkhorn convergence/fallback, RLOO gradient flow, and Stage 1–2 smoke round-trip):
   ```bash
   python tests/test_engineering_gates.py
   ```

3. **Run Stage 1 (Baseline Patched CFM + Classical Baselines + NFE Sweep):**
   ```bash
   python scripts/train_stage1.py --config configs/smoke_n15.json
   ```

4. **Run Stage 2 (Frozen Encoder + Static Prior + Experiment R at 0 ODE NFE + Static-Prior CFM):**
   ```bash
   python scripts/train_stage2.py \
     --config configs/smoke_n15.json \
     --stage1-ckpt outputs/smoke_stage1/stage1_checkpoint.pt
   ```

## Using Real Equity Data (NSE / Yahoo Finance)

Provide a long-format CSV with columns `date,ticker,sector_id,open,high,low,close,volume` and set `"source": "csv"` and `"csv_path": "/path/to/equities.csv"` inside `configs/stage1_stage2.json`. Missing days per asset are automatically tracked via `asset_mask`.
