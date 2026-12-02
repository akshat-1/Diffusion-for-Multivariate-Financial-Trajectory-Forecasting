"""Mandatory Engineering Gate Suite (16 Gates) for FinFlow-DiT v4.3.1.

Verifies every mathematical invariant, zero-leakage requirement, missing-data /
inactive-asset masking rule, matched EMA pairing, local context-neighborhood SW2,
analytic RLOO unbiasedness, Common Random Numbers, price reconstruction shapes,
and Stage 1 + Stage 2 checkpoint round-trip.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from finflow_dit.data.dataset import (
    FinancialTrajectoryDataset,
    chronological_split_indices,
    patchify,
    unpatchify,
)
from finflow_dit.data.preprocessing import (
    compute_past_only_features,
    compute_shrinkage_corr_matrix,
    generate_synthetic_market_data,
    load_market_panel_from_csv,
)
from finflow_dit.flow.losses import (
    RunningEMAStd,
    center_normalize_context,
    compute_context_mean,
    context_knn,
    compute_rloo_loss,
    kl_masked_local_ot_coupling,
    local_sinkhorn_divergence,
    sliced_wasserstein_2,
)
from finflow_dit.flow.metrics import (
    FactoredVariogramScore,
    interval_coverage_and_width,
    marginal_crps,
    physical_risk_metrics,
    point_forecast_metrics,
    stylized_facts_and_vol_diagnostics,
    unbiased_energy_score,
)
from finflow_dit.flow.ode_solvers import chunked_ode_rollout, ode_rollout, reconstruct_price_paths
from finflow_dit.models.market_encoder import (
    MarketContext,
    MarketEncoder,
    assert_frozen_eval,
    freeze_encoder,
)
from finflow_dit.models.patched_dit import EMAWrapper, PatchedFlowDiT
from finflow_dit.models.source_prior import (
    ConditionalSourcePrior,
    FrozenPriorMixture,
    apply_asset_mask,
)
from scripts.train_stage1 import evaluate_cfm_nfe_sweep, generate_common_base_noise, build_panel_and_splits, run_stage1
from finflow_dit.inference import build_origin_inputs, load_deploy_bundle, sample_forecast
from scripts.live_forecast import drop_incomplete_session, integrity_checks
from finflow_dit.live import Ledger, diebold_mariano, realized_targets, score_ensemble
from finflow_dit.training.alternating import (
    ComputeMeter,
    as_mixture,
    build_context_cache,
    cosine_lr,
    evaluate_forecast,
    load_stage2_bundle,
    neighborhood_groups,
    prepare_block_a,
    resolve_alt_cfg,
    run_alternating,
)
from scripts.train_stage2 import build_local_context_neighbors, compute_train_context_mean, run_stage2


class _ConstantVelocityNet(nn.Module):
    def __init__(self, c: torch.Tensor) -> None:
        super().__init__()
        self.c = c

    def forward(self, z, tau, ctx, sector_ids):
        return self.c.expand_as(z)


class _CurvedVelocityNet(nn.Module):
    def forward(self, z, tau, ctx, sector_ids):
        return torch.sin(tau.view(-1, 1, 1, 1) * 3.14159265) * 2.0 + 0.5 * z


class _RecordingZeroVelNet(nn.Module):
    """Records initial z0 seen at tau=0 to verify Common Random Numbers across solvers."""

    def __init__(self) -> None:
        super().__init__()
        self.recorded_z0 = []

    def forward(self, z, tau, ctx, sector_ids):
        if float(tau[0].item()) == 0.0:
            self.recorded_z0.append(z.detach().cpu().clone())
        return torch.zeros_like(z)


class TestMandatoryEngineeringGates(unittest.TestCase):
    def test_01_strict_zero_leakage_perturbation(self) -> None:
        """Perturbing raw market data strictly after date t must change X_t,
        s_{i,t}, vol_floor, and shrinkage correlation A_t by identically 0.0.
        """
        raw = generate_synthetic_market_data(num_days=400, num_assets=10, num_sectors=3, seed=7)
        t_origin = 260
        cal_prefix = 120
        lookback = 60

        raw_perturbed = {k: v.copy() for k, v in raw.items()}
        for col in ("open", "high", "low", "close", "volume"):
            raw_perturbed[col][t_origin + 1 :] *= 3.7

        p1 = compute_past_only_features(raw, cal_prefix_days=cal_prefix, vol_window=20)
        p2 = compute_past_only_features(raw_perturbed, cal_prefix_days=cal_prefix, vol_window=20)

        np.testing.assert_array_equal(p1.vol_floor, p2.vol_floor)
        np.testing.assert_array_equal(p1.rolling_scale[: t_origin + 1], p2.rolling_scale[: t_origin + 1])
        np.testing.assert_array_equal(p1.features[: t_origin + 1], p2.features[: t_origin + 1])

        adj1 = compute_shrinkage_corr_matrix(p1.log_returns[t_origin - lookback + 1 : t_origin + 1])
        adj2 = compute_shrinkage_corr_matrix(p2.log_returns[t_origin - lookback + 1 : t_origin + 1])
        np.testing.assert_array_equal(adj1, adj2)

    def test_02_lossless_patching_all_sizes(self) -> None:
        """unpatchify(patchify(Y)) == Y identically for patch sizes 1, 2, 4."""
        y = torch.randn(4, 20, 15, 1)
        for p in (1, 2, 4):
            y_p = patchify(y, patch_size=p)
            self.assertEqual(y_p.shape, (4, 20 // p, 15, p))
            y_rec = unpatchify(y_p, patch_size=p)
            self.assertTrue(torch.equal(y, y_rec))

    def test_03_prior_exact_standard_normal_init_and_bounds(self) -> None:
        """Dual-head prior initializes to exact N(0, I) and stays strictly within [sigma_min, sigma_max]."""
        prior = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=32, hidden_dim=32, sigma_min=0.2, sigma_max=4.0)
        ctx = MarketContext(stocks=torch.randn(4, 15, 32), global_emb=torch.randn(4, 32))
        mu, sigma = prior.dist_params(ctx)
        self.assertLess(mu.abs().max().item(), 1e-6)
        self.assertLess((sigma - 1.0).abs().max().item(), 1e-6)

        with torch.no_grad():
            prior.scale_head.weight.fill_(100.0)
        _, sig_ext = prior.dist_params(ctx)
        self.assertGreaterEqual(sig_ext.min().item(), 0.2)
        self.assertLessEqual(sig_ext.max().item(), 4.0)

    def test_04_fp32_heun_straightness_exact_zero_on_constant_field(self) -> None:
        """Discrete Heun straightness cost is 0 on constant velocity and > 0 on curved velocity."""
        xi_0 = torch.randn(3, 5, 10, 4)
        ctx = MarketContext(stocks=torch.randn(3, 10, 16), global_emb=torch.randn(3, 16))
        sec = torch.zeros(3, 10, dtype=torch.long)

        const_v = _ConstantVelocityNet(torch.randn(1, 5, 10, 4))
        z1, nfe, c_str = ode_rollout(const_v, xi_0, ctx, sec, solver="heun", num_steps=8, return_straightness=True)
        self.assertEqual(nfe, 16)
        self.assertLess(c_str.max().item(), 1e-6)
        self.assertLess((z1 - (xi_0 + const_v.c)).abs().max().item(), 1e-5)

        curved_v = _CurvedVelocityNet()
        _, _, c_curv = ode_rollout(curved_v, xi_0, ctx, sec, solver="heun", num_steps=8, return_straightness=True)
        self.assertGreater(c_curv.min().item(), 1e-3)

    def test_05_frozen_encoder_deterministic_eval(self) -> None:
        """Frozen encoder enforces eval mode and produces bit-identical contexts across calls."""
        enc = MarketEncoder(num_assets=10, num_sectors=3, lookback=30, d_h=32, temp_layers=1, gnn_layers=1, dropout=0.3)
        freeze_encoder(enc)
        assert_frozen_eval(enc)
        x = torch.randn(2, 30, 10, 12)
        adj = torch.eye(10).unsqueeze(0).expand(2, 10, 10)
        sec = torch.arange(10) % 3
        c1 = enc(x, adj, sec)
        c2 = enc(x, adj, sec)
        self.assertTrue(torch.equal(c1.stocks, c2.stocks))
        self.assertTrue(torch.equal(c1.global_emb, c2.global_emb))

    def test_06_masked_sinkhorn_convergence_and_fallback(self) -> None:
        """Masked log-domain Sinkhorn converges (< 1e-4 marginal error) and falls back cleanly on empty mask."""
        torch.manual_seed(0)
        p_new = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=16, hidden_dim=16)
        p_old = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=16, hidden_dim=16)
        mix = FrozenPriorMixture(p_new, p_old, rho=0.7)
        B_g = 12
        ctx = MarketContext(stocks=torch.randn(B_g, 8, 16), global_emb=torch.randn(B_g, 16))
        xi = mix.sample_detached(ctx)
        y = torch.randn_like(xi)

        xi_p, y_p, ctx_p, diag = kl_masked_local_ot_coupling(xi, y, ctx, mix, delta_context=1.0)
        self.assertEqual(diag["fallback"], 0.0)
        self.assertLess(diag["marginal_err"], 1e-4)
        self.assertTrue(torch.equal(y_p, y))
        self.assertTrue(torch.equal(ctx_p.global_emb, ctx.global_emb))

        xi_fb, _, _, diag_fb = kl_masked_local_ot_coupling(xi, y, ctx, mix, delta_context=-1.0)
        self.assertEqual(diag_fb["fallback"], 1.0)
        self.assertTrue(torch.equal(xi_fb, xi))

        kl_mean, _ = mix.mc_symmetric_mixture_kl(ctx, ctx, num_samples=32)
        self.assertLess(kl_mean.abs().max().item(), 1e-5)

        xi_att = p_new.rsample(ctx)
        sw2 = sliced_wasserstein_2(xi_att, y, num_projections=32)
        sd = local_sinkhorn_divergence(xi_att, y, eps_ot=0.1, num_iters=25)
        self.assertGreaterEqual(sw2.item(), 0.0)
        self.assertGreaterEqual(sd.item(), 0.0)

    def test_07_rloo_gradient_flow_and_past_batch_std_order(self) -> None:
        """Both Independent RLOO and Pair-Level Antithetic RLOO yield non-zero mu & sigma grads
        and update RunningEMAStd strictly AFTER reading past_scale.
        """
        torch.manual_seed(1)
        for mode in ("independent", "antithetic_pair"):
            prior = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=16, hidden_dim=16)
            ctx = MarketContext(stocks=torch.randn(2, 6, 16), global_emb=torch.randn(2, 16))
            M = 8
            if mode == "independent":
                xi = prior.sample_detached(ctx, num_samples=M)
            else:
                mu, sig = prior.dist_params(ctx)
                eps = torch.randn((2, M // 2, *mu.shape[1:]))
                xi = (mu.unsqueeze(1) + sig.unsqueeze(1) * torch.cat([eps, -eps], dim=1)).detach()

            costs = xi.pow(2).mean(dim=(2, 3, 4)) + 0.5 * xi.mean(dim=(2, 3, 4))
            r_std = RunningEMAStd(init_std=2.5)
            loss, info = compute_rloo_loss(prior, xi, ctx, costs, r_std, mode=mode)
            self.assertAlmostEqual(info["rloo_past_scale"], 2.5, places=6)
            self.assertNotAlmostEqual(r_std.value, 2.5, places=4)

            loss.backward()
            self.assertGreater(prior.mu_head.bias.grad.abs().sum().item(), 1e-6)
            self.assertGreater(prior.scale_head.bias.grad.abs().sum().item(), 1e-6)

    def test_08_stage1_and_stage2_end_to_end_smoke(self) -> None:
        """Full end-to-end smoke run of Stage 1 (Exp A + baselines) and Stage 2 (Exp R + Static CFM)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(REPO_ROOT / "configs" / "smoke_n15.json", "r") as f:
                cfg = json.load(f)
            cfg["device"] = "cpu"
            cfg["use_bf16_autocast"] = False
            cfg["stage1"]["epochs"] = 1
            cfg["stage1"]["out_dir"] = os.path.join(tmpdir, "s1")
            cfg["stage2"]["prior_epochs"] = 1
            cfg["stage2"]["static_cfm_epochs"] = 1
            cfg["stage2"]["out_dir"] = os.path.join(tmpdir, "s2")

            s1_res = run_stage1(cfg)
            self.assertTrue(os.path.isfile(s1_res["checkpoint"]))
            self.assertIn("heun_nfe8", s1_res["exp_a_gaussian_cfm_nfe_sweep"])

            s2_res = run_stage2(cfg, s1_res["checkpoint"])
            self.assertTrue(os.path.isfile(s2_res["checkpoint"]))
            self.assertEqual(s2_res["exp_r_direct_prior_0_ode_nfe"]["ode_nfe"], 0)
            self.assertIn("euler_nfe4", s2_res["static_prior_cfm_nfe_sweep"])
            self.assertIn("heun_nfe8", s2_res["static_prior_cfm_nfe_sweep"])

    def test_09_inactive_asset_zero_invariant(self) -> None:
        """Inactive assets produce identically 0.0 source samples and 0.0 final ODE trajectories."""
        torch.manual_seed(2)
        B, M, N, d_h = 3, 6, 10, 16
        mask = torch.ones((B, N), dtype=torch.bool)
        mask[:, -2:] = False  # last 2 assets inactive

        ctx = MarketContext(stocks=torch.randn(B, N, d_h), global_emb=torch.randn(B, d_h), asset_mask=mask)
        prior = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=d_h, hidden_dim=16)
        dit = PatchedFlowDiT(horizon=20, patch_size=4, num_assets=N, num_sectors=3, d_h=d_h, d_model=16, num_layers=1, num_heads=4)
        sec = torch.arange(N) % 3

        # Prior rsample and sample_detached must be 0 on inactive assets
        xi_r = prior.rsample(ctx)
        xi_d = prior.sample_detached(ctx, num_samples=M)
        self.assertEqual(xi_r[:, :, -2:, :].abs().max().item(), 0.0)
        self.assertEqual(xi_d[:, :, :, -2:, :].abs().max().item(), 0.0)

        # Even if unmasked Stage-1 Gaussian noise is passed into chunked_ode_rollout, output is 0 on inactive assets
        raw_gauss = torch.randn((B, M, 5, N, 4))
        z1_ens, _, _ = chunked_ode_rollout(dit, raw_gauss, ctx, sec, solver="heun", num_steps=4, chunk_size=8)
        self.assertEqual(z1_ens[:, :, :, -2:, :].abs().max().item(), 0.0)

        # Mixture sample_detached also strictly 0 on inactive assets
        mix = FrozenPriorMixture(prior, prior, rho=0.5)
        xi_m = mix.sample_detached(ctx, num_samples=M)
        self.assertEqual(xi_m[:, :, :, -2:, :].abs().max().item(), 0.0)

    def test_10_mask_aware_metric_invariance(self) -> None:
        """Replacing masked-out coordinates with 1e5 must not change any mask-aware metric."""
        torch.manual_seed(3)
        B, M, H, N = 4, 10, 20, 8
        ens = torch.randn(B, M, H, N)
        true_y = torch.randn(B, H, N)
        t_mask = torch.ones((B, H, N), dtype=torch.bool)
        t_mask[:, :, -2:] = False
        t_mask[0, 10:, 0] = False  # mid-horizon delisting

        ens_corrupt = ens.clone()
        true_corrupt = true_y.clone()
        ens_corrupt[~t_mask.unsqueeze(1).expand_as(ens)] = 1e5
        true_corrupt[~t_mask] = -1e5

        vs_fn = FactoredVariogramScore(horizon=H, num_assets=N, num_cross_pairs=200, seed=99)

        es1 = unbiased_energy_score(ens, true_y, target_mask=t_mask).item()
        es2 = unbiased_energy_score(ens_corrupt, true_corrupt, target_mask=t_mask).item()
        self.assertAlmostEqual(es1, es2, places=5)

        vs1, _ = vs_fn(ens, true_y, target_mask=t_mask)
        vs2, _ = vs_fn(ens_corrupt, true_corrupt, target_mask=t_mask)
        self.assertAlmostEqual(vs1.item(), vs2.item(), places=5)

        crps1 = marginal_crps(ens, true_y, target_mask=t_mask)
        crps2 = marginal_crps(ens_corrupt, true_corrupt, target_mask=t_mask)
        self.assertAlmostEqual(crps1, crps2, places=5)

        cov1 = interval_coverage_and_width(ens, true_y, alpha=0.10, target_mask=t_mask)
        cov2 = interval_coverage_and_width(ens_corrupt, true_corrupt, alpha=0.10, target_mask=t_mask)
        self.assertAlmostEqual(cov1["cov_90"], cov2["cov_90"], places=6)
        self.assertAlmostEqual(cov1["width_90"], cov2["width_90"], places=5)

        pt1 = point_forecast_metrics(ens, true_y, target_mask=t_mask)
        pt2 = point_forecast_metrics(ens_corrupt, true_corrupt, target_mask=t_mask)
        self.assertAlmostEqual(pt1["mean_rmse"], pt2["mean_rmse"], places=5)
        self.assertAlmostEqual(pt1["dir_acc"], pt2["dir_acc"], places=6)

    def test_11_csv_no_bfill_and_future_target_validity(self) -> None:
        """CSV loader must never bfill future prices backward and must mark suspended/delisted
        future days as False in target_mask rather than fabricating zero returns.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            num_days = 260
            dates = pd.bdate_range("2020-01-01", periods=num_days).strftime("%Y-%m-%d")
            rng = np.random.default_rng(11)
            rows = []
            for tk_idx, tk in enumerate(["AAA", "BBB", "CCC"]):
                p = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=num_days)))
                for d_i, dt in enumerate(dates):
                    # Asset BBB has leading missing days (IPO at day 30)
                    if tk == "BBB" and d_i < 30:
                        continue
                    # Asset CCC is suspended/missing on future days 215..220
                    if tk == "CCC" and 215 <= d_i <= 220:
                        continue
                    rows.append({
                        "date": dt, "ticker": tk, "sector_id": tk_idx % 2,
                        "open": p[d_i], "high": p[d_i] * 1.01, "low": p[d_i] * 0.99,
                        "close": p[d_i], "volume": 1e6,
                    })
            csv_path = os.path.join(tmpdir, "test_equities.csv")
            pd.DataFrame(rows).to_csv(csv_path, index=False)

            raw = load_market_panel_from_csv(csv_path)
            # BBB leading 30 days must remain NaN (no bfill!) and asset_mask/return_valid False
            self.assertTrue(np.isnan(raw["close"][:30, 1]).all())
            self.assertFalse(raw["asset_mask"][:30, 1].any())
            self.assertFalse(raw["return_valid"][:31, 1].any())  # day 30 has no prior day 29 close

            panel = compute_past_only_features(raw, cal_prefix_days=100, vol_window=20)
            # Features for BBB before IPO must be strictly 0.0
            self.assertEqual(np.abs(panel.features[:30, 1, :]).max(), 0.0)

            # Dataset origin t=210 looks ahead to days 211..230; CCC missing 215..220 -> return_valid False on 215..221
            ds = FinancialTrajectoryDataset(panel, np.array([210]), lookback=60, horizon=20, patch_size=4)
            item = ds[0]
            t_mask = item["target_mask"]  # (20, 3) covering t+1=211 .. t+20=230
            # Indices 4..10 correspond to days 215..221 (day 221 has missing prev day 220)
            self.assertFalse(t_mask[4:11, 2].any().item())
            self.assertTrue(t_mask[0:4, 2].all().item())
            self.assertTrue(t_mask[11:, 2].all().item())

    def test_12_calibration_origin_t_min_strict(self) -> None:
        """First training origin must satisfy t >= cal_prefix_days + lookback (strict V4.3)."""
        splits = chronological_split_indices(
            num_days=800, cal_prefix_days=252, lookback=60, horizon=20, purge_gap=25
        )
        self.assertGreaterEqual(int(splits["train"][0]), 252 + 60)

    def test_13_matched_ema_checkpoint_consistency(self) -> None:
        """Stage 1 saves matched (ema_encoder, ema_dit) and Stage 2 initializes encoder from ema_encoder."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(REPO_ROOT / "configs" / "smoke_n15.json", "r") as f:
                cfg = json.load(f)
            cfg["device"] = "cpu"
            cfg["use_bf16_autocast"] = False
            cfg["stage1"]["epochs"] = 1
            cfg["stage1"]["out_dir"] = os.path.join(tmpdir, "s1")
            cfg["stage2"]["prior_epochs"] = 1
            cfg["stage2"]["static_cfm_epochs"] = 1
            cfg["stage2"]["out_dir"] = os.path.join(tmpdir, "s2")

            s1_res = run_stage1(cfg)
            ckpt1 = torch.load(s1_res["checkpoint"], map_location="cpu")
            self.assertIn("ema_encoder", ckpt1)
            self.assertIn("ema_dit", ckpt1)

            s2_res = run_stage2(cfg, s1_res["checkpoint"])
            ckpt2 = torch.load(s2_res["checkpoint"], map_location="cpu")
            # Frozen encoder stored in Stage 2 must match Stage 1 ema_encoder bit-for-bit
            for k in ckpt1["ema_encoder"]["model"]:
                self.assertTrue(torch.equal(ckpt1["ema_encoder"]["model"][k], ckpt2["encoder"][k]))

    def test_14_local_sw2_grouping_and_backward_grads(self) -> None:
        """build_local_context_neighbors groups near contexts together and SW2 backward reaches mu & scale."""
        torch.manual_seed(5)
        raw = generate_synthetic_market_data(num_days=320, num_assets=8, num_sectors=2, seed=5)
        panel = compute_past_only_features(raw, cal_prefix_days=80, vol_window=20)
        ds = FinancialTrajectoryDataset(panel, np.arange(140, 180), lookback=60, horizon=20, patch_size=4)
        enc = MarketEncoder(num_assets=8, num_sectors=2, lookback=60, d_h=16, temp_layers=1, gnn_layers=1)
        freeze_encoder(enc)

        nn_idx, all_ctx, all_y, all_tm, knn_diag = build_local_context_neighbors(
            enc, ds, device=torch.device("cpu"), neighborhood_size=10
        )
        mean_cos = knn_diag["knn_mean_cos_sim"]
        self.assertEqual(nn_idx.shape, (len(ds), 10))
        # Every anchor must be its own closest neighbor at index 0
        self.assertTrue(torch.equal(nn_idx[:, 0], torch.arange(len(ds))))
        self.assertGreater(mean_cos, 0.5)
        # Neighborhoods must be tighter than the population average
        self.assertGreater(knn_diag["knn_separation_gap"], 0.0)

        # Passing the frozen train mean explicitly reproduces the default (self-mean) result here
        train_mean = compute_train_context_mean(enc, ds, device=torch.device("cpu"))
        self.assertEqual(train_mean.shape, (1, 16))
        self.assertTrue(torch.allclose(train_mean, compute_context_mean(all_ctx.global_emb), atol=1e-5))
        nn_idx2, _, _, _, _ = build_local_context_neighbors(
            enc, ds, device=torch.device("cpu"), neighborhood_size=10, context_mean=train_mean, knn_chunk_size=7
        )
        self.assertTrue(torch.equal(nn_idx2[:, 0], torch.arange(len(ds))))

        prior = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=16, hidden_dim=16)
        g_ids = nn_idx[0]
        ctx_g = all_ctx.index_select(g_ids)
        y_g = all_y[g_ids]
        tm_g = all_tm[g_ids]
        xi_g = prior.rsample(ctx_g)
        loss = sliced_wasserstein_2(xi_g, y_g, num_projections=64, target_mask_patch=tm_g)
        loss.backward()
        self.assertGreater(prior.mu_head.bias.grad.abs().sum().item(), 1e-6)
        self.assertGreater(prior.scale_head.bias.grad.abs().sum().item(), 1e-6)

    def test_15_analytic_rloo_unbiasedness(self) -> None:
        """Verify Independent and Pair-Level Antithetic RLOO match analytic gradients
        on quadratic Gaussian cost C(xi) = (1/D) ||xi - c||^2.
          E[C(xi)] = (1/D) sum_d ((mu_d - c_d)^2 + sigma_d^2)
          dE[C]/dmu_d = (2/D)(mu_d - c_d),   dE[C]/dsigma_d = (2/D) sigma_d.
        """
        torch.manual_seed(123)
        H_p, N, p = 2, 2, 2  # D = 8 for fast high-precision Monte Carlo check
        D = float(H_p * N * p)
        target_c = torch.linspace(-1.2, 1.4, int(D)).view(1, 1, H_p, N, p)

        for mode in ("independent", "antithetic_pair"):
            prior = ConditionalSourcePrior(horizon=H_p * p, patch_size=p, d_h=8, hidden_dim=8, sigma_min=0.2, sigma_max=4.0)
            with torch.no_grad():
                prior.mu_head.bias.copy_(torch.linspace(-0.5, 0.6, H_p * p))
                prior.scale_head.bias.fill_(0.1)  # away from init so sigma != 1

            ctx = MarketContext(stocks=torch.zeros(1, N, 8), global_emb=torch.zeros(1, 8))
            mu, sig = prior.dist_params(ctx)
            # Compute analytic gradient wrt mu_head.bias and scale_head.bias via autograd on exact E[C]
            exact_ec = ((mu - target_c.squeeze(1)).pow(2) + sig.pow(2)).mean()
            exact_g_mu, exact_g_sig = torch.autograd.grad(exact_ec, (prior.mu_head.bias, prior.scale_head.bias))

            # Average unclipped, unscaled RLOO over 1,500 Monte Carlo draws (M=16)
            num_trials, M = 1500, 16
            ctx_batch = ctx.repeat_interleave(num_trials, dim=0)
            with torch.no_grad():
                mu_b, sig_b = prior.dist_params(ctx_batch)
                if mode == "independent":
                    eps = torch.randn((num_trials, M, H_p, N, p))
                else:
                    e_half = torch.randn((num_trials, M // 2, H_p, N, p))
                    eps = torch.cat([e_half, -e_half], dim=1)
                xi = (mu_b.unsqueeze(1) + sig_b.unsqueeze(1) * eps).detach()
                costs = (xi - target_c).pow(2).mean(dim=(2, 3, 4))  # (num_trials, M)

            prior.zero_grad(set_to_none=True)
            loss, _ = compute_rloo_loss(prior, xi, ctx_batch, costs, running_std=None, mode=mode, clip_adv=None)
            loss.backward()

            est_g_mu = prior.mu_head.bias.grad
            est_g_sig = prior.scale_head.bias.grad
            self.assertLess((est_g_mu - exact_g_mu).abs().max().item(), 0.06)
            self.assertLess((est_g_sig - exact_g_sig).abs().max().item(), 0.06)

    def test_16_crn_nfe_sweep_and_price_reconstruction_shapes(self) -> None:
        """Verify CRN reuses identical base noise across Euler/Heun/RK4 budgets and
        reconstruct_price_paths broadcasts cleanly for (H,N), (B,H,N), (B,M,H,N), (B,M,H,N,1).
        """
        # A. Price reconstruction across shapes including M != B
        B, M, H, N = 2, 5, 20, 7
        scale_bn = torch.full((B, N), 0.02)
        price_bn = torch.full((B, N), 100.0)
        scale_n = torch.full((N,), 0.02)
        price_n = torch.full((N,), 100.0)

        p_hn = reconstruct_price_paths(torch.zeros(H, N), scale_n, price_n)
        self.assertEqual(p_hn.shape, (H, N))
        self.assertTrue(torch.allclose(p_hn, torch.full((H, N), 100.0)))

        p_bhn = reconstruct_price_paths(torch.zeros(B, H, N), scale_bn, price_bn)
        self.assertEqual(p_bhn.shape, (B, H, N))

        p_bmhn = reconstruct_price_paths(torch.zeros(B, M, H, N), scale_bn, price_bn)
        self.assertEqual(p_bmhn.shape, (B, M, H, N))

        p_bmhn1 = reconstruct_price_paths(torch.zeros(B, M, H, N, 1), scale_bn, price_bn)
        self.assertEqual(p_bmhn1.shape, (B, M, H, N))

        # B. Common Random Numbers reuse across solvers and NFE budgets
        raw = generate_synthetic_market_data(num_days=300, num_assets=6, num_sectors=2, seed=9)
        panel = compute_past_only_features(raw, cal_prefix_days=80, vol_window=20)
        val_ds = FinancialTrajectoryDataset(panel, np.arange(140, 144), lookback=60, horizon=20, patch_size=4)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=4, shuffle=False)
        enc = MarketEncoder(num_assets=6, num_sectors=2, lookback=60, d_h=16, temp_layers=1, gnn_layers=1)
        freeze_encoder(enc)
        rec_vel = _RecordingZeroVelNet()
        vs_fn = FactoredVariogramScore(horizon=20, num_assets=6, num_cross_pairs=50)

        evaluate_cfm_nfe_sweep(
            encoder=enc,
            dit=rec_vel,
            val_loader=val_loader,
            variogram_fn=vs_fn,
            device=torch.device("cpu"),
            patch_size=4,
            num_samples=4,
            solvers=["euler", "heun", "rk4"],
            nfe_budgets=[4, 8],
            chunk_size=32,
            use_bf16=False,
            crn_seed=777,
        )
        # Every solver/budget combination must have started from the exact same initial z0 tensor
        self.assertEqual(len(rec_vel.recorded_z0), 6)
        for z0_call in rec_vel.recorded_z0[1:]:
            self.assertTrue(torch.equal(rec_vel.recorded_z0[0], z0_call))

    def test_17_ema_wrapper_warmup_and_state_roundtrip(self) -> None:
        """EMAWrapper warmup ramps decay, and state_dict/load_state_dict preserves
        num_updates + warmup so a resumed EMA continues bit-identically."""
        torch.manual_seed(17)
        online = nn.Linear(4, 3)
        ema = EMAWrapper(online, decay=0.999, warmup=True)

        # Warmup: first update uses d = min(0.999, 2/11) -> EMA moves most of the way to online
        with torch.no_grad():
            online.weight.add_(1.0)
        ema.update(online)
        d1 = 2.0 / 11.0
        self.assertEqual(ema.num_updates, 1)
        expected = d1 * (online.weight - 1.0) + (1.0 - d1) * online.weight
        self.assertTrue(torch.allclose(ema.ema_model.weight, expected, atol=1e-6))

        for _ in range(4):
            with torch.no_grad():
                online.weight.add_(0.1)
            ema.update(online)
        state = ema.state_dict()
        self.assertEqual(state["num_updates"], 5)
        self.assertTrue(state["warmup"])

        # Restore into a fresh wrapper built from a DIFFERENT model init
        restored = EMAWrapper(nn.Linear(4, 3), decay=0.5, warmup=False)
        restored.load_state_dict(state)
        self.assertEqual(restored.num_updates, 5)
        self.assertTrue(restored.warmup)
        self.assertEqual(restored.decay, 0.999)
        self.assertFalse(restored.ema_model.training)

        # Continued updates must match the original wrapper exactly
        for _ in range(3):
            with torch.no_grad():
                online.weight.add_(0.05)
            ema.update(online)
            restored.update(online)
        for a, b in zip(ema.ema_model.parameters(), restored.ema_model.parameters()):
            self.assertTrue(torch.equal(a, b))

        # warmup=False uses the constant decay from step 1
        flat = EMAWrapper(nn.Linear(4, 3), decay=0.9, warmup=False)
        src = nn.Linear(4, 3)
        before = flat.ema_model.weight.clone()
        flat.update(src)
        self.assertTrue(torch.allclose(flat.ema_model.weight, 0.9 * before + 0.1 * src.weight, atol=1e-6))

    def test_18_centered_knn_separates_regimes_under_dc_offset(self) -> None:
        """With a large shared DC offset (raw cos ~ 1 for all pairs), centered cosine
        k-NN must still recover the two opposing regimes; uncentered k-NN must not be
        needed to pass. Chunked k-NN must equal dense k-NN."""
        torch.manual_seed(18)
        d, n_per = 32, 40
        direction = F.normalize(torch.randn(d), dim=0)
        regime_a = direction + 0.05 * torch.randn(n_per, d)
        regime_b = -direction + 0.05 * torch.randn(n_per, d)
        dc = 50.0 * F.normalize(torch.randn(d), dim=0)
        g = torch.cat([regime_a, regime_b], dim=0) + dc
        labels = torch.cat([torch.zeros(n_per), torch.ones(n_per)]).long()

        # Raw embedding is a tight cone, as observed on NIFTY 50
        raw_unit = F.normalize(g, dim=-1)
        self.assertGreater(float((raw_unit @ raw_unit.T).mean()), 0.99)

        mean = compute_context_mean(g)
        k = 10
        top_sim, nn_idx, diag = context_knn(g, k=k, context_mean=mean, chunk_size=13)
        self.assertTrue(torch.equal(nn_idx[:, 0], torch.arange(2 * n_per)))
        same_regime = (labels[nn_idx] == labels[:, None]).float().mean().item()
        self.assertEqual(same_regime, 1.0)
        self.assertLess(diag["all_pairs_mean_cos_sim"], 0.1)
        self.assertGreater(diag["knn_mean_cos_sim"], 0.9)
        self.assertGreater(diag["knn_separation_gap"], 0.8)

        # Exact all-pairs identity vs dense computation
        gc = center_normalize_context(g, mean)
        dense = gc @ gc.T
        n = dense.shape[0]
        dense_off = (dense.sum() - dense.diagonal().sum()) / (n * (n - 1))
        self.assertAlmostEqual(diag["all_pairs_mean_cos_sim"], float(dense_off), places=4)

        # Chunked top-k == dense top-k
        dense_sim, _ = torch.topk(dense, k=k, dim=1)
        self.assertTrue(torch.allclose(top_sim, dense_sim, atol=1e-5))

    def test_19_ot_context_cost_uses_frozen_train_mean(self) -> None:
        """kl_masked_local_ot_coupling with `context_mean` is invariant to a shared DC
        offset in global_emb (same pairing under the same RNG), and still satisfies the
        marginal tolerance."""
        torch.manual_seed(19)
        p_new = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=16, hidden_dim=16)
        p_old = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=16, hidden_dim=16)
        mix = FrozenPriorMixture(p_new, p_old, rho=0.7)
        B_g = 12
        stocks = torch.randn(B_g, 8, 16)
        g = torch.randn(B_g, 16)
        ctx = MarketContext(stocks=stocks, global_emb=g)
        xi = mix.sample_detached(ctx)
        y = torch.randn_like(xi)

        dc = 25.0 * torch.ones(1, 16)
        # The KL mask depends on the prior heads (which see the raw embedding), so fix
        # it by using a permissive delta; this isolates the C^ctx term.
        torch.manual_seed(123)
        xi_a, _, _, diag_a = kl_masked_local_ot_coupling(
            xi, y, ctx, mix, delta_context=1e9, context_mean=compute_context_mean(g)
        )
        ctx_dc = MarketContext(stocks=stocks, global_emb=g + dc)
        torch.manual_seed(123)
        xi_b, _, _, diag_b = kl_masked_local_ot_coupling(
            xi, y, ctx_dc, mix, delta_context=1e9, context_mean=compute_context_mean(g + dc)
        )
        self.assertEqual(diag_a["fallback"], 0.0)
        self.assertLess(diag_a["marginal_err"], 1e-4)
        self.assertTrue(torch.equal(xi_a, xi_b))
        self.assertEqual(diag_a["off_diag_rate"], diag_b["off_diag_rate"])

    def test_20_physical_risk_metrics_use_rolling_scale(self) -> None:
        """Physical drawdown/VaR rescale normalized returns by s_{i,t}: a known
        monotone loss path gives the exact drawdown, and masked days are ignored."""
        B, M, H, N = 2, 3, 20, 2
        y_norm = torch.full((B, H, N), -1.0)            # -1 normalized unit per day
        scale = torch.tensor([[0.01, 0.02], [0.01, 0.02]])
        ens = y_norm.unsqueeze(1).expand(B, M, H, N).clone()

        out = stylized_facts_and_vol_diagnostics(ens, y_norm, scale_t=scale)
        exp_dd = float(np.mean([1.0 - np.exp(-0.01 * H), 1.0 - np.exp(-0.02 * H)]))
        self.assertAlmostEqual(out["real_max_drawdown_mean"], exp_dd, places=6)
        self.assertAlmostEqual(out["gen_max_drawdown_mean"], exp_dd, places=6)
        # Legacy normalized proxy is unchanged by scale
        self.assertIn("gen_norm_max_drawdown_mean", out)
        self.assertNotIn("gen_max_drawdown_mean", stylized_facts_and_vol_diagnostics(ens, y_norm))

        # Masking the second half of the horizon halves the cumulative loss
        tm = torch.ones(B, H, N, dtype=torch.bool)
        tm[:, H // 2 :, :] = False
        out_m = physical_risk_metrics(ens.numpy().astype(np.float64), y_norm.numpy().astype(np.float64), scale, tm.numpy())
        exp_dd_m = float(np.mean([1.0 - np.exp(-0.01 * H / 2), 1.0 - np.exp(-0.02 * H / 2)]))
        self.assertAlmostEqual(out_m["real_max_drawdown_mean"], exp_dd_m, places=6)
        self.assertAlmostEqual(out_m["real_cum_var05"], float(np.quantile([-0.1, -0.2, -0.1, -0.2], 0.05)), places=6)

    def test_21_ot_coupling_asset_support_repair(self) -> None:
        """OT pairing never leaks a source's 0.0 (inactive) coords into an active target
        coordinate, and target-inactive coords are exactly 0.0."""
        torch.manual_seed(21)
        p = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=16, hidden_dim=16)
        mix = FrozenPriorMixture(p, p, rho=1.0)
        B_g, N = 10, 6
        am = torch.ones(B_g, N, dtype=torch.bool)
        am[:5, 0] = False          # asset 0 inactive for the first half of the group
        am[5:, 5] = False          # asset 5 inactive for the second half
        ctx = MarketContext(stocks=torch.randn(B_g, N, 16), global_emb=torch.randn(B_g, 16), asset_mask=am)
        xi = mix.sample_detached(ctx)
        y = apply_asset_mask(torch.randn_like(xi), am)
        xi_p, _, _, diag = kl_masked_local_ot_coupling(xi, y, ctx, mix, delta_context=1e9, lambda_h=0.0)
        self.assertEqual(diag["fallback"], 0.0)
        self.assertGreater(diag["off_diag_rate"], 0.0)
        tgt = am[:, None, :, None].expand_as(xi_p)
        self.assertTrue(torch.all(xi_p[~tgt] == 0.0))
        self.assertTrue(torch.all(xi_p[tgt] != 0.0))

    def test_22_context_cache_and_neighborhood_groups(self) -> None:
        """ContextCache rows equal direct frozen-encoder outputs; neighborhood groups stay
        inside the requested positions, start with their anchor, and cover each anchor once."""
        torch.manual_seed(22)
        raw = generate_synthetic_market_data(num_days=320, num_assets=8, num_sectors=2, seed=22)
        panel = compute_past_only_features(raw, cal_prefix_days=80, vol_window=20)
        ds = FinancialTrajectoryDataset(panel, np.arange(140, 190), lookback=60, horizon=20, patch_size=4)
        enc = MarketEncoder(num_assets=8, num_sectors=2, lookback=60, d_h=16, temp_layers=1, gnn_layers=1)
        freeze_encoder(enc)
        cache = build_context_cache(enc, ds, torch.device("cpu"), batch_size=7)
        self.assertEqual(len(cache), len(ds))
        item = ds[13]
        ctx = enc(item["past_x"][None], item["adj"][None], item["sector_ids"][None], asset_mask=item["asset_mask"][None])
        self.assertTrue(torch.allclose(cache.global_emb[13], ctx.global_emb[0], atol=1e-5))
        self.assertTrue(torch.equal(cache.y_patch[13], item["future_y_patch"]))

        positions = torch.arange(len(cache))[2::5]
        groups, _ = neighborhood_groups(cache.global_emb, positions, 4, compute_context_mean(cache.global_emb),
                                        np.random.default_rng(0))
        self.assertEqual(len(groups), len(positions))
        pos_set = set(positions.tolist())
        anchors = sorted(int(g[0]) for g in groups)
        self.assertEqual(anchors, sorted(pos_set))
        for g in groups:
            self.assertEqual(len(g), 4)
            self.assertTrue(set(g.tolist()) <= pos_set)

    def test_23_block_a_burnin_reanchors_rloo_scale_and_lambda(self) -> None:
        """prepare_block_a resets the running cost std against the CURRENT reference DiT
        (no stale scale from a previous block), auto-calibrates lambda_straight to the
        target grad-norm ratio, and skips rollouts entirely when lambda_straight = 0."""
        torch.manual_seed(23)
        raw = generate_synthetic_market_data(num_days=320, num_assets=6, num_sectors=2, seed=23)
        panel = compute_past_only_features(raw, cal_prefix_days=80, vol_window=20)
        ds = FinancialTrajectoryDataset(panel, np.arange(140, 180), lookback=60, horizon=20, patch_size=4)
        enc = MarketEncoder(num_assets=6, num_sectors=2, lookback=60, d_h=16, temp_layers=1, gnn_layers=1)
        freeze_encoder(enc)
        cache = build_context_cache(enc, ds, torch.device("cpu"))
        prior = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=16, hidden_dim=16)
        dit = PatchedFlowDiT(horizon=20, patch_size=4, num_assets=6, num_sectors=2, d_h=16, d_model=32,
                             num_layers=1, num_heads=4, dropout=0.0)
        with torch.no_grad():  # non-trivial velocity field so straightness costs are non-zero
            for prm in dit.parameters():
                prm.add_(0.05 * torch.randn_like(prm))
        dit.eval()
        a = resolve_alt_cfg({"alt": {"rloo_M": 6, "rloo_K": 2, "prior_groups_per_step": 3,
                                     "rloo_burnin_batches": 4, "rollout_chunk_size": 64}})
        stale = RunningEMAStd()
        stale.update(torch.tensor([1e3, -1e3, 5e2]))  # deliberately stale, huge scale
        state = {"beta": 1.0, "lambda_straight": None, "running_std": stale}
        meter = ComputeMeter()
        info = prepare_block_a(prior, dit, cache, a, state, np.random.default_rng(0), meter, torch.device("cpu"))
        self.assertIsNot(state["running_std"], stale)
        self.assertLess(state["running_std"].value, 10.0)
        self.assertGreater(info["lambda_straight"], 0.0)
        self.assertAlmostEqual(info["lambda_straight"] * info["grad_pg_unit"] / info["grad_nll"], 0.5, places=6)
        self.assertEqual(meter.block_a_rollout_evals, 4 * 3 * 6 * 2 * 2)

        a0 = dict(a, lambda_straight=0.0)
        meter0 = ComputeMeter()
        info0 = prepare_block_a(prior, dit, cache, a0, state, np.random.default_rng(0), meter0, torch.device("cpu"))
        self.assertEqual(info0["lambda_straight"], 0.0)
        self.assertEqual(meter0.block_a_rollout_evals, 0)

    def test_24_cosine_schedule_and_crn_forecast_determinism(self) -> None:
        """Manual per-epoch cosine equals CosineAnnealingLR; evaluate_forecast is CRN-deterministic
        and a rho=1 mixture is identical to its prior."""
        opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=7, eta_min=1e-5)
        for e in range(7):
            self.assertAlmostEqual(opt.param_groups[0]["lr"], cosine_lr(2e-4, 1e-5, e, 7), places=12)
            opt.step()
            sched.step()

        torch.manual_seed(24)
        raw = generate_synthetic_market_data(num_days=300, num_assets=6, num_sectors=2, seed=24)
        panel = compute_past_only_features(raw, cal_prefix_days=80, vol_window=20)
        ds = FinancialTrajectoryDataset(panel, np.arange(140, 150), lookback=60, horizon=20, patch_size=4)
        enc = MarketEncoder(num_assets=6, num_sectors=2, lookback=60, d_h=16, temp_layers=1, gnn_layers=1)
        freeze_encoder(enc)
        cache = build_context_cache(enc, ds, torch.device("cpu"))
        prior = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=16, hidden_dim=16).eval()
        dit = PatchedFlowDiT(horizon=20, patch_size=4, num_assets=6, num_sectors=2, d_h=16, d_model=32,
                             num_layers=1, num_heads=4, dropout=0.0).eval()
        vs = FactoredVariogramScore(horizon=20, num_assets=6, num_cross_pairs=50)
        kw = dict(configs=[("heun", 4), ("prior_only", 0)], num_samples=4, variogram_fn=vs,
                  device=torch.device("cpu"), seed=5)
        r1 = evaluate_forecast(prior, dit, cache, **kw)
        r2 = evaluate_forecast(prior, dit, cache, **kw)
        r3 = evaluate_forecast(as_mixture(prior, rho=1.0), dit, cache, **kw)
        for k in ("heun_nfe4", "prior_only_nfe0"):
            self.assertEqual(r1[k]["energy_score"], r2[k]["energy_score"])
            self.assertAlmostEqual(r1[k]["energy_score"], r3[k]["energy_score"], places=6)
        self.assertEqual(r1["prior_only_nfe0"]["ode_nfe"], 0)

    def test_25_stage5_alternating_and_sequential_smoke(self) -> None:
        """Stage 5 end-to-end: alternating and sequential runs share optimizer-step counts
        (Comparison A), save matched pre/post-calibration + deploy pairs, and the deploy
        checkpoint reloads to the identical validation score."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(REPO_ROOT / "configs" / "smoke_n15.json", "r") as f:
                cfg = json.load(f)
            cfg["device"] = "cpu"
            cfg["use_bf16_autocast"] = False
            cfg["stage1"].update({"epochs": 1, "out_dir": os.path.join(tmpdir, "s1")})
            cfg["stage2"].update({"prior_epochs": 1, "static_cfm_epochs": 1, "out_dir": os.path.join(tmpdir, "s2")})
            cfg["alt"].update({"out_dir": os.path.join(tmpdir, "alt"), "outer_iters": 2})
            s1 = run_stage1(cfg)
            s2 = run_stage2(cfg, s1["checkpoint"])
            panel, splits = build_panel_and_splits(cfg)
            bx = load_stage2_bundle(cfg, panel, splits, s2["checkpoint"], torch.device("cpu"))
            self.assertTrue(torch.equal(bx.context_mean, torch.load(s2["checkpoint"])["train_global_mean"]))

            g = run_alternating(bx, schedule="alternating", tag="exp_g")
            i = run_alternating(bx, schedule="sequential", tag="exp_i")
            cg, ci = g["compute_before_calibration"], i["compute_before_calibration"]
            self.assertEqual(len(g["outer"]), 2)
            self.assertEqual(len(i["outer"]), 1)
            self.assertEqual(cg["dit_steps"], ci["dit_steps"])
            self.assertEqual(cg["prior_steps"], ci["prior_steps"])
            self.assertEqual(len(g["straightness_oscillation"]), 4)
            for rec in g["outer"]:
                self.assertIn("val_mixture", rec)
                self.assertIn("val_P_new", rec)

            run_dir = os.path.join(tmpdir, "alt", "exp_g")
            for name in ("pre_calibration.pt", "post_calibration.pt", "deploy_checkpoint.pt"):
                ck = torch.load(os.path.join(run_dir, name), map_location="cpu")
                for key in ("encoder", "ema_prior", "ema_dit", "train_global_mean"):
                    self.assertIn(key, ck)

            # Deploy checkpoint reloads to the identical validation score
            ck = torch.load(g["deploy_checkpoint"], map_location="cpu")
            prior = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=cfg["model"]["d_h"],
                                           hidden_dim=cfg["model"]["prior_hidden_dim"]).eval()
            prior.load_state_dict(ck["ema_prior"]["model"])
            dit = PatchedFlowDiT(horizon=20, patch_size=4, num_assets=bx.num_assets, num_sectors=bx.num_sectors,
                                 d_h=cfg["model"]["d_h"], d_model=cfg["model"]["d_model"],
                                 num_layers=cfg["model"]["dit_layers"], num_heads=cfg["model"]["dit_heads"],
                                 dropout=cfg["model"]["dropout"]).eval()
            dit.load_state_dict(ck["ema_dit"]["model"])
            sel = bx.a["select_config"]
            solver, nfe = sel.split("_nfe")
            re = evaluate_forecast(prior, dit, bx.val_cache, [(solver, int(nfe))], bx.a["eval_ensemble_size"],
                                   bx.variogram_fn, torch.device("cpu"), chunk_size=bx.a["rollout_chunk_size"])
            self.assertAlmostEqual(re[sel]["energy_score"], g["final_val_sweep"][sel]["energy_score"], places=5)

    @staticmethod
    def _dated_panel(seed: int, num_days: int = 320, num_assets: int = 6):
        raw = generate_synthetic_market_data(num_days=num_days, num_assets=num_assets, num_sectors=2, seed=seed)
        panel = compute_past_only_features(raw, cal_prefix_days=80, vol_window=20)
        panel.dates = pd.bdate_range("2020-01-01", periods=num_days).strftime("%Y-%m-%d").to_numpy()
        return panel

    def test_26_origin_inputs_match_training_dataset(self) -> None:
        """Live inference inputs (built with NO future rows) are bit-identical to the
        training dataset's past-side fields for every historical origin."""
        panel = self._dated_panel(26)
        origins = np.arange(140, 160)
        ds = FinancialTrajectoryDataset(panel, origins, lookback=60, horizon=20, patch_size=4)
        for i, t in enumerate(origins):
            item = ds[i]
            inp = build_origin_inputs(panel, int(t), lookback=60)
            for k_live, k_ds in (("past_x", "past_x"), ("adj", "adj"), ("sector_ids", "sector_ids"),
                                 ("asset_mask", "asset_mask"), ("scale_t", "scale_t"), ("last_price_t", "last_price_t")):
                self.assertTrue(torch.equal(inp[k_live][0], item[k_ds]), f"{k_live} differs at t={t}")
        # The live edge (no future rows at all) must still build
        inp = build_origin_inputs(panel, len(panel.dates) - 1, lookback=60)
        self.assertEqual(inp["past_x"].shape[1], 60)

    def test_27_realized_targets_align_with_dataset_and_partial_masking(self) -> None:
        """Realized live targets equal the dataset's future_y_norm for a matured origin; a
        partially matured origin exposes exactly the realized days and masks the rest."""
        panel = self._dated_panel(27)
        t = 150
        ds = FinancialTrajectoryDataset(panel, np.array([t]), lookback=60, horizon=20, patch_size=4)
        item = ds[0]
        scale, amask = panel.rolling_scale[t].astype(np.float64), panel.asset_mask[t]
        tgt = realized_targets(panel, str(panel.dates[t]), 20, scale, amask)
        self.assertEqual(tgt["h_realized"], 20)
        self.assertTrue(np.array_equal(tgt["mask"], item["target_mask"].numpy()))
        self.assertTrue(np.allclose(tgt["y_norm"], item["future_y_norm"].squeeze(-1).numpy().astype(np.float64), atol=1e-5))
        self.assertEqual(tgt["realized_dates"][0], str(panel.dates[t + 1]))

        t_edge = len(panel.dates) - 1 - 7          # only 7 future sessions exist
        tgt_p = realized_targets(panel, str(panel.dates[t_edge]), 20,
                                 panel.rolling_scale[t_edge].astype(np.float64), panel.asset_mask[t_edge])
        self.assertEqual(tgt_p["h_realized"], 7)
        self.assertFalse(tgt_p["mask"][7:].any())
        self.assertTrue(np.all(tgt_p["y_norm"][7:] == 0.0))
        with self.assertRaises(KeyError):
            realized_targets(panel, "1999-01-01", 20, scale, amask)

        # Scoring a perfect point-mass ensemble on realized days beats a shifted one
        ens_good = np.repeat(tgt_p["y_norm"][None], 8, axis=0) + 1e-3 * np.random.default_rng(0).standard_normal((8, 20, 6))
        ens_bad = ens_good + 2.0
        g = score_ensemble(ens_good, tgt_p["y_norm"], tgt_p["mask"], scale, None, 7)
        b = score_ensemble(ens_bad, tgt_p["y_norm"], tgt_p["mask"], scale, None, 7)
        self.assertLess(g["energy_score"], b["energy_score"])
        self.assertEqual(score_ensemble(ens_good, tgt_p["y_norm"], np.zeros_like(tgt_p["mask"]), scale, None, 0), {})

    def test_28_ledger_is_write_once_and_roundtrips(self) -> None:
        """A registered forecast can never be overwritten; contents round-trip exactly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            led = Ledger(tmpdir)
            ens = {"model": np.random.default_rng(1).standard_normal((4, 20, 3)).astype(np.float32),
                   "bootstrap": np.zeros((4, 20, 3), dtype=np.float32), "ewma": np.ones((4, 20, 3), dtype=np.float32)}
            args = dict(scale_t=np.array([0.01, 0.02, 0.03]), last_price=np.array([10.0, 20.0, 30.0]),
                        asset_mask=np.array([True, True, False]), tickers=["A.NS", "B.NS", "C.NS"],
                        meta={"checkpoint_sha256": "abc"})
            path = led.write("m1", "2026-12-01", ens, **args)
            with self.assertRaises(FileExistsError):
                led.write("m1", "2026-12-01", ens, **args)
            rec = Ledger.load(path)
            self.assertTrue(np.array_equal(rec["ens_model"], ens["model"]))
            self.assertEqual([str(x) for x in rec["tickers"]], ["A.NS", "B.NS", "C.NS"])
            self.assertEqual(rec["meta"]["checkpoint_sha256"], "abc")
            self.assertEqual(rec["meta"]["origin_date"], "2026-12-01")
            led.write("m1", "2026-12-02", ens, **args)
            self.assertEqual([r["origin_date"] for r in led.records()], ["2026-12-01", "2026-12-02"])
            with open(os.path.join(tmpdir, "index.jsonl")) as f:
                self.assertEqual(len(f.readlines()), 2)

    def test_29_diebold_mariano_hac(self) -> None:
        """DM: no evidence for identical-in-distribution losses, strong negative statistic
        when model A is uniformly better, and HAC widens the test under overlap."""
        rng = np.random.default_rng(29)
        n, H = 400, 20
        base = rng.standard_normal(n)
        same = diebold_mariano(base + 0.01 * rng.standard_normal(n), base, H)
        self.assertGreater(same["p_value"], 0.01)
        better = diebold_mariano(base - 0.5 + 0.1 * rng.standard_normal(n), base, H)
        self.assertLess(better["dm_stat"], -5.0)
        self.assertLess(better["p_value"], 1e-6)
        self.assertTrue(better["reliable"])
        # Overlapping (moving-average) loss differentials: HAC must give a smaller |stat| than iid
        e = rng.standard_normal(n + H)
        d = np.convolve(e, np.ones(H) / H, mode="valid")[:n] + 0.05
        hac = diebold_mariano(d, np.zeros(n), H)
        iid = diebold_mariano(d, np.zeros(n), 1)
        self.assertLess(abs(hac["dm_stat"]), abs(iid["dm_stat"]))
        self.assertFalse(diebold_mariano([1.0, 2.0], [1.0, 1.0], H)["reliable"])

    def test_30_deploy_bundle_loading_and_forecast_sampling(self) -> None:
        """Stage 2/5-style (with prior) and Stage 1-style (N(0,I), ema_encoder) checkpoints load;
        sampling is seed-deterministic, (M, H, N)-shaped, and exactly 0 on inactive assets."""
        torch.manual_seed(30)
        with open(REPO_ROOT / "configs" / "smoke_n15.json") as f:
            cfg = json.load(f)
        m, N, S = cfg["model"], 6, 2
        enc = MarketEncoder(num_assets=N, num_sectors=S, lookback=60, in_features=m["in_features"], d_h=m["d_h"],
                            temp_layers=m["temp_layers"], temp_heads=m["temp_heads"], gnn_layers=m["gnn_layers"],
                            gnn_heads=m["gnn_heads"], dropout=m["dropout"])
        prior = ConditionalSourcePrior(horizon=20, patch_size=4, d_h=m["d_h"], hidden_dim=m["prior_hidden_dim"])
        dit = PatchedFlowDiT(horizon=20, patch_size=4, num_assets=N, num_sectors=S, d_h=m["d_h"], d_model=m["d_model"],
                             num_layers=m["dit_layers"], num_heads=m["dit_heads"], dropout=m["dropout"])
        with torch.no_grad():
            for prm in list(dit.parameters()) + list(prior.parameters()):
                prm.add_(0.02 * torch.randn_like(prm))
        panel = self._dated_panel(30, num_assets=N)
        t = 200
        panel.asset_mask[t, 3] = False                     # one inactive asset at the origin
        inputs = build_origin_inputs(panel, t, lookback=60)
        with tempfile.TemporaryDirectory() as tmpdir:
            p2 = os.path.join(tmpdir, "s2.pt")
            torch.save({"config": cfg, "encoder": enc.state_dict(), "ema_prior": {"model": prior.state_dict()},
                        "ema_dit": {"model": dit.state_dict()}, "num_assets": N, "num_sectors": S, "tag": "t"}, p2)
            b2 = load_deploy_bundle(p2, torch.device("cpu"))
            self.assertIsNotNone(b2.prior)
            self.assertEqual(len(b2.checkpoint_sha256), 64)
            e1 = sample_forecast(b2, inputs, num_samples=8, solver="heun", nfe=4, seed=11)
            e2 = sample_forecast(b2, inputs, num_samples=8, solver="heun", nfe=4, seed=11)
            e3 = sample_forecast(b2, inputs, num_samples=8, solver="heun", nfe=4, seed=12)
            self.assertEqual(tuple(e1.shape), (8, 20, N))
            self.assertTrue(torch.equal(e1, e2))
            self.assertFalse(torch.equal(e1, e3))
            self.assertTrue(torch.all(e1[:, :, 3] == 0.0))
            ep = sample_forecast(b2, inputs, num_samples=8, solver="prior_only", seed=11)
            self.assertTrue(torch.all(ep[:, :, 3] == 0.0))

            p1 = os.path.join(tmpdir, "s1.pt")
            torch.save({"config": cfg, "encoder": {"bogus": torch.zeros(1)}, "ema_encoder": {"model": enc.state_dict()},
                        "ema_dit": {"model": dit.state_dict()}, "num_assets": N, "num_sectors": S}, p1)
            b1 = load_deploy_bundle(p1, torch.device("cpu"))  # must pick ema_encoder, not the online encoder
            self.assertIsNone(b1.prior)
            self.assertEqual(tuple(sample_forecast(b1, inputs, num_samples=4, nfe=4).shape), (4, 20, N))
            with self.assertRaises(ValueError):
                sample_forecast(b1, inputs, num_samples=4, solver="prior_only")

    def test_31_live_guards_incomplete_session_and_history_integrity(self) -> None:
        """Today's bar is dropped before the session is final; the integrity check passes for an
        appended panel and fails when the calibration-prefix history is revised."""
        from datetime import datetime
        from zoneinfo import ZoneInfo
        ist = ZoneInfo("Asia/Kolkata")
        df = pd.DataFrame({"date": ["2026-11-27", "2026-11-30"], "ticker": ["A", "A"]})
        self.assertEqual(list(drop_incomplete_session(df, datetime(2026, 11, 30, 14, 0, tzinfo=ist))["date"]), ["2026-11-27"])
        self.assertEqual(len(drop_incomplete_session(df, datetime(2026, 11, 30, 16, 5, tzinfo=ist))), 2)

        raw = generate_synthetic_market_data(num_days=320, num_assets=6, num_sectors=2, seed=31)
        live = compute_past_only_features(raw, cal_prefix_days=80, vol_window=20)
        cut = {k: (v[:280] if isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == 320 else v) for k, v in raw.items()}
        train = compute_past_only_features(cut, cal_prefix_days=80, vol_window=20)
        ok = integrity_checks(live, train, t=319)
        self.assertTrue(ok["vol_floor_ok"] and ok["history_ok"])

        revised = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in raw.items()}
        revised["close"][10:40] *= np.linspace(1.0, 1.3, 30)[:, None]   # vendor history revision in the prefix
        live_rev = compute_past_only_features(revised, cal_prefix_days=80, vol_window=20)
        bad = integrity_checks(live_rev, train, t=319)
        self.assertFalse(bad["vol_floor_ok"] and bad["history_ok"])


    def test_32_calibration_rank_pit_spread_calibrator_and_sde(self) -> None:
        """Rank PIT is uniform for a calibrated ensemble even at M=8 (quantile coverage is not);
        SpreadCalibrator recovers a known under-dispersion; churn=0 SDE == Euler ODE."""
        from finflow_dit.calibration import CalibAccumulator, SpreadCalibrator, rank_pit, sde_rollout

        g = torch.Generator().manual_seed(32)
        B, M, H, N = 400, 8, 4, 5
        ens = torch.randn((B, M, H, N), generator=g)
        y = torch.randn((B, H, N), generator=g)
        mask = torch.ones((B, H, N), dtype=torch.bool)
        acc = CalibAccumulator(horizon=H)
        acc.update(ens, y, mask, torch.ones((B, N)), g)
        rep = acc.report()
        self.assertAlmostEqual(rep["pit_cov90"], 0.90, delta=0.02)
        self.assertLess(rep["q_cov90_fullM"], 0.82)            # finite-M quantile bias at M=8
        self.assertAlmostEqual(rep["spread_skill_ratio"], 1.0, delta=0.05)
        u = rank_pit(ens, y, g)
        self.assertTrue(bool(((u > 0) & (u < 1)).all()))

        # Spread shrunk by 1/k_true per lead day -> fit recovers k_true; the mean is untouched
        k_true = torch.tensor([1.0, 1.3, 1.6, 2.0])
        ens_u = torch.randn((B, 64, H, N), generator=g) / k_true.view(1, 1, H, 1)
        cal = SpreadCalibrator.fit(ens_u, y, mask, k_min=0.5, k_max=3.0)
        for kf, kt in zip(cal.k, k_true.tolist()):
            self.assertAlmostEqual(kf, kt, delta=0.12 * kt)
        fixed = cal.apply(ens_u)
        self.assertTrue(torch.allclose(fixed.mean(dim=1), ens_u.mean(dim=1), atol=1e-5))
        rt = SpreadCalibrator.from_dict(json.loads(json.dumps(cal.to_dict())))
        self.assertTrue(np.allclose(rt.apply(ens_u.numpy()), fixed.numpy(), atol=1e-6))

        # churn = 0 is exactly the Euler probability-flow ODE
        dit = PatchedFlowDiT(horizon=8, patch_size=4, num_assets=3, num_sectors=2, d_h=16, d_model=32,
                             num_layers=1, num_heads=4, dropout=0.0).eval()
        ctx = MarketContext(stocks=torch.randn(2, 3, 16), global_emb=torch.randn(2, 16),
                            asset_mask=torch.tensor([[True, True, False], [True, True, True]]))
        sec = torch.tensor([[0, 1, 1], [0, 1, 1]])
        xi = torch.randn(2, 2, 3, 4)
        z_ode, _, _ = ode_rollout(dit, xi, ctx, sec, solver="euler", num_steps=6)
        z_sde = sde_rollout(dit, xi, ctx, sec, torch.zeros_like(xi), torch.ones_like(xi), num_steps=6, churn=0.0)
        self.assertTrue(torch.allclose(z_ode, z_sde, atol=1e-5))
        self.assertTrue(bool((z_sde[0, :, 2] == 0).all()))

    def test_33_lowrank_prior_exact_masked_density_and_warm_start(self) -> None:
        """Woodbury log-density equals torch MultivariateNormal on the active subset of every lead
        day; zero loadings reproduce the diagonal prior; sample covariance matches D + L L^T."""
        from finflow_dit.models.lowrank_prior import LowRankSourcePrior

        torch.manual_seed(33)
        B, N, d_h = 3, 5, 16
        base = ConditionalSourcePrior(horizon=8, patch_size=4, d_h=d_h, hidden_dim=16)
        for prm in base.parameters():
            nn.init.normal_(prm, std=0.3)
        lr = LowRankSourcePrior(horizon=8, patch_size=4, d_h=d_h, hidden_dim=16, rank=2)
        missing, unexpected = lr.load_state_dict(base.state_dict(), strict=False)
        self.assertEqual(unexpected, [])
        self.assertTrue(all(k.startswith("factor_head") for k in missing))
        ctx = MarketContext(stocks=torch.randn(B, N, d_h), global_emb=torch.randn(B, d_h),
                            asset_mask=torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 1, 1], [1, 0, 1, 1, 0]]).bool())
        x = torch.randn(B, 2, N, 4)
        tm = torch.rand(B, 2, N, 4) > 0.2
        self.assertTrue(torch.allclose(lr.log_prob_sum(x, ctx, tm), base.log_prob_sum(x, ctx, tm), atol=1e-4))
        eps = torch.randn(B, 7, 2, N, 4)
        self.assertTrue(torch.allclose(lr.sample_with_eps(ctx, eps, z=torch.randn(B, 7, 2, 4, 2)),
                                       base.sample_with_eps(ctx, eps), atol=1e-6))

        nn.init.normal_(lr.factor_head.weight, std=0.4)
        mu, sig, L = lr.full_params(ctx)
        lp = lr.log_prob_sum(x, ctx, tm)
        m = tm & ctx.asset_mask[:, None, :, None]
        for b in range(B):
            ref = 0.0
            for h in range(2):
                for j in range(4):
                    a = m[b, h, :, j]
                    if a.any():
                        cov = torch.diag(sig[b, h, a, j] ** 2) + L[b, h, a, j] @ L[b, h, a, j].T
                        ref += torch.distributions.MultivariateNormal(mu[b, h, a, j], cov).log_prob(x[b, h, a, j])
            self.assertAlmostEqual(float(lp[b]), float(ref), places=3)

        big = torch.randn(1, 40000, 2, N, 4)
        smp = lr.sample_with_eps(ctx.index_select(torch.tensor([0])), big)[0, :, 0, :, 0]   # day 0, all assets
        cov_emp = torch.cov(smp.T)
        cov_true = torch.diag(sig[0, 0, :, 0] ** 2) + L[0, 0, :, 0] @ L[0, 0, :, 0].T
        self.assertLess(float((cov_emp - cov_true).abs().max()), 0.06 * float(cov_true.abs().max()) + 0.02)
        self.assertTrue(bool((lr.sample_with_eps(ctx, eps)[2, :, :, 1] == 0).all()))

    def test_34_synthetic_oracle_is_calibrated_and_aligned(self) -> None:
        """Oracle futures continue the simulated state exactly: realized next-day returns have a
        uniform rank PIT under the oracle ensemble; market params are path-independent."""
        from finflow_dit.calibration import rank_pit
        from finflow_dit.data.synthetic_oracle import FactorGarchMarket

        mk = FactorGarchMarket(num_assets=6, num_sectors=2, param_seed=3)
        a, b = mk.simulate(700, path_seed=1), mk.simulate(700, path_seed=1)
        self.assertTrue(np.array_equal(a["close"], b["close"]))
        self.assertFalse(np.array_equal(a["close"], mk.simulate(700, path_seed=2)["close"]))
        self.assertTrue(np.allclose(np.diff(np.log(a["close"]), axis=0), a["true_returns"][1:], atol=1e-10))
        origins = np.arange(50, 690, 2)
        ens = np.stack([mk.oracle_futures(a["mkt_var"][t], a["mkt_ret"][t], 3, 200, seed=int(t)) for t in origins])
        y = np.stack([a["true_returns"][t + 1: t + 4] for t in origins])
        u = rank_pit(torch.from_numpy(ens), torch.from_numpy(y), torch.Generator().manual_seed(0))
        cov90 = float(((u > 0.05) & (u < 0.95)).float().mean())
        self.assertAlmostEqual(cov90, 0.90, delta=0.03)



class TestScoreGeneratorGates(unittest.TestCase):
    def test_35_fair_scores_anchor_identity_and_ewma_refactor(self):
        from finflow_dit.baselines.classical import MultivariateEWMABaseline, ewma_lw_factors
        from finflow_dit.flow.metrics import marginal_crps, unbiased_energy_score
        from finflow_dit.flow.proper_scores import fair_crps, fair_energy_score
        from finflow_dit.models.score_generator import AnchoredScoreGenerator, ewma_base, patchify_ens, unpatchify_ens
        from finflow_dit.data.synthetic_oracle import FactorGarchMarket

        g = torch.Generator().manual_seed(0)
        B, M, H, N = 3, 5, 8, 6
        ens, y = torch.randn(B, M, H, N, generator=g), torch.randn(B, H, N, generator=g)
        m = torch.ones(B, H, N, dtype=torch.bool)
        self.assertAlmostEqual(float(fair_energy_score(ens.reshape(B, M, -1), y.reshape(B, -1), m.reshape(B, -1))),
                               float(unbiased_energy_score(ens, y, target_mask=m)), places=4)
        self.assertAlmostEqual(float(fair_crps(ens.reshape(B, M, -1), y.reshape(B, -1), m.reshape(B, -1))),
                               marginal_crps(ens, y, target_mask=m), places=4)
        # gradients finite even with coincident members
        e2 = ens.clone().requires_grad_(True)
        e2.data[:, 1] = e2.data[:, 0]
        fair_energy_score(e2.reshape(B, M, -1), y.reshape(B, -1)).backward()
        self.assertTrue(torch.isfinite(e2.grad).all())
        # patch layout matches the dataset's patchify, and round-trips
        x = torch.randn(B, M, H, N, generator=g)
        self.assertTrue(torch.equal(patchify_ens(x, 4), patchify(x[..., None], 4)))
        self.assertTrue(torch.equal(unpatchify_ens(patchify_ens(x, 4)), x))

        # EWMA factors: the refactored baseline is unchanged, and the anchored generator at init == scaffold
        mk = FactorGarchMarket(num_assets=N, num_sectors=2, param_seed=1)
        raw = mk.simulate(400, path_seed=3)
        for k in ("mkt_var", "mkt_ret", "true_returns"):
            raw.pop(k)
        panel = compute_past_only_features(raw, cal_prefix_days=100, vol_window=20)
        t = 300
        std, chol = ewma_lw_factors(panel, t, 60)
        z = np.random.default_rng(42).standard_normal(size=(7, H, N))
        ref = np.einsum("mhi,ji->mhj", z, chol) * std[None, None] * panel.asset_mask[t][None, None]
        out = MultivariateEWMABaseline(panel, lookback=60, horizon=H, seed=42).sample_ensemble(np.array([t]), 7)[0]
        self.assertTrue(np.allclose(out.numpy(), ref, atol=1e-5))
        st, ch = torch.tensor(std, dtype=torch.float32)[None], torch.tensor(chol, dtype=torch.float32)[None]
        zt = torch.tensor(z, dtype=torch.float32)[None]
        self.assertTrue(torch.allclose(ewma_base(zt, st, ch)[0], torch.tensor(ref, dtype=torch.float32), atol=1e-5))

        gen = AnchoredScoreGenerator(horizon=H, patch_size=4, num_assets=N, num_sectors=2, d_h=16, d_model=16,
                                     num_layers=1, num_heads=2, anchor=True).eval()
        ctx = MarketContext(stocks=torch.randn(1, N, 16), global_emb=torch.randn(1, 16),
                            asset_mask=torch.ones(1, N, dtype=torch.bool))
        xi = torch.randn_like(zt)
        with torch.no_grad():
            got = gen(zt, xi, ctx, torch.arange(N) % 2, st, ch)
        self.assertTrue(torch.allclose(got, ewma_base(zt, st, ch), atol=1e-5))


    def test_36_score_generator_deploy_path(self):
        from finflow_dit.baselines.classical import ewma_lw_factors
        from finflow_dit.data.synthetic_oracle import FactorGarchMarket
        from finflow_dit.models.score_generator import AnchoredScoreGenerator, ewma_base

        N, S, H, L = 6, 2, 8, 20
        mk = FactorGarchMarket(num_assets=N, num_sectors=S, param_seed=2)
        raw = mk.simulate(300, path_seed=5)
        for k in ("mkt_var", "mkt_ret", "true_returns"):
            raw.pop(k)
        panel = compute_past_only_features(raw, cal_prefix_days=100, vol_window=20)
        cfg = {"data": {"horizon": H, "patch_size": 4, "lookback": L},
               "model": {"in_features": 12, "d_h": 16, "d_model": 16, "temp_layers": 1, "temp_heads": 2,
                         "gnn_layers": 1, "gnn_heads": 2, "dit_layers": 1, "dit_heads": 2, "dropout": 0.0}}
        m = cfg["model"]
        enc = MarketEncoder(num_assets=N, num_sectors=S, lookback=L, in_features=12, d_h=16, temp_layers=1,
                            temp_heads=2, gnn_layers=1, gnn_heads=2, dropout=0.0)
        gen = AnchoredScoreGenerator(horizon=H, patch_size=4, num_assets=N, num_sectors=S, d_h=16, d_model=16,
                                     num_layers=1, num_heads=2, dropout=0.0, anchor=True)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "g.pt")
            torch.save({"encoder": enc.state_dict(), "generator": gen.state_dict(), "anchor": True, "config": cfg,
                        "num_assets": N, "num_sectors": S}, path)
            bundle = load_deploy_bundle(path, torch.device("cpu"))
        self.assertIsNotNone(bundle.generator)
        self.assertTrue(bundle.model_id.startswith("scoregen_anchor"))
        t = 250
        inputs = build_origin_inputs(panel, t, L)
        std, chol = ewma_lw_factors(panel, t, L)
        self.assertTrue(np.allclose(inputs["ewma_std"][0].numpy(), std, atol=1e-6))
        ens = sample_forecast(bundle, inputs, num_samples=10, seed=7, chunk_size=4)
        self.assertEqual(tuple(ens.shape), (10, H, N))
        g = torch.Generator().manual_seed(7)
        z = torch.randn((1, 10, H, N), generator=g)
        ref = ewma_base(z, inputs["ewma_std"], inputs["ewma_chol"])[0]   # zero-init head == scaffold
        self.assertTrue(torch.allclose(ens, ref, atol=1e-5))


    def test_37_symmetric_generator_is_odd_and_identity_free(self):
        from finflow_dit.models.score_generator import AnchoredScoreGenerator, ewma_base

        torch.manual_seed(0)
        B, M, H, N = 2, 3, 8, 5
        gen = AnchoredScoreGenerator(horizon=H, patch_size=4, num_assets=N, num_sectors=2, d_h=16, d_model=16,
                                     num_layers=1, num_heads=2, dropout=0.0, anchor=True, symmetric=True,
                                     use_stock_emb=False).eval()
        A = torch.randn(B, N, N) * 0.3 + torch.eye(N)
        chol = torch.linalg.cholesky(A @ A.transpose(1, 2))
        std = torch.rand(B, N) + 0.5
        ctx = MarketContext(stocks=torch.randn(B, N, 16), global_emb=torch.randn(B, 16),
                            asset_mask=torch.ones(B, N, dtype=torch.bool))
        sec = torch.arange(N) % 2
        z, xi = torch.randn(B, M, H, N), torch.randn(B, M, H, N)
        with torch.no_grad():
            self.assertTrue(torch.allclose(gen(z, xi, ctx, sec, std, chol), ewma_base(z, std, chol), atol=1e-5))
            for p_ in gen.parameters():          # move off the zero-init head
                p_.add_(0.05 * torch.randn_like(p_))
            x_pos = gen(z, xi, ctx, sec, std, chol)
            x_neg = gen(-z, -xi, ctx, sec, std, chol)
        self.assertGreater(float((x_pos - ewma_base(z, std, chol)).abs().max()), 1e-3)
        self.assertTrue(torch.allclose(x_pos, -x_neg, atol=1e-5))   # odd => conditional law symmetric, mean 0
        # identity-free: permuting the stocks (inputs, context rows, sectors) permutes the output
        perm = torch.tensor([3, 0, 4, 1, 2])
        inp = torch.randn(1, 2, N, 12)
        c1 = MarketContext(stocks=ctx.stocks[:1], global_emb=ctx.global_emb[:1], asset_mask=ctx.asset_mask[:1])
        cp = MarketContext(stocks=ctx.stocks[:1, perm], global_emb=ctx.global_emb[:1], asset_mask=ctx.asset_mask[:1])
        with torch.no_grad():
            out = gen.net(inp, torch.zeros(1), c1, sec.unsqueeze(0))
            out_p = gen.net(inp[:, :, perm], torch.zeros(1), cp, sec[perm].unsqueeze(0))
        self.assertTrue(torch.allclose(out[:, :, perm], out_p, atol=1e-4))


    def test_38_centred_score_unbiased_and_bootstrap_anchor(self):
        from scripts.train_score_generator import WithFactors, Factors, loss_fn
        from finflow_dit.models.score_generator import AnchoredScoreGenerator
        from finflow_dit.data.synthetic_oracle import FactorGarchMarket
        from finflow_dit.data.dataset import FinancialTrajectoryDataset

        # (a) centred training score with M=4 matches the score of the true zero-mean law in
        #     expectation; the old fully-rescaled variant (pairs rescaled too) is biased low
        g = torch.Generator().manual_seed(0)
        B, M, H, N, sig = 4000, 4, 4, 3, 1.3
        y = torch.randn(B, H, N, generator=g) * sig
        mu = 0.7
        ens = mu + torch.randn(B, M, H, N, generator=g) * sig            # drifted ensemble
        tm = torch.ones(B, H, N, dtype=torch.bool)
        ref, _ = loss_fn(ens - mu, y, tm, 1.0, 0.5)                        # oracle-centred
        cen, _ = loss_fn(ens, y, tm, 1.0, 0.5, center=True)
        c = ens - ens.mean(1, keepdim=True)
        old, _ = loss_fn(c * (M / (M - 1)) ** 0.5, y, tm, 1.0, 0.5)       # the earlier biased variant
        self.assertAlmostEqual(float(cen), float(ref), delta=0.01)
        self.assertLess(float(old), float(ref) - 0.02)

        # (b) bootstrap anchor: generator with an external base == base at init
        gen = AnchoredScoreGenerator(horizon=8, patch_size=4, num_assets=5, num_sectors=2, d_h=16, d_model=16,
                                     num_layers=1, num_heads=2, dropout=0.0, anchor=True, use_stock_emb=False).eval()
        ctx = MarketContext(stocks=torch.randn(2, 5, 16), global_emb=torch.randn(2, 16),
                            asset_mask=torch.ones(2, 5, dtype=torch.bool))
        base = torch.randn(2, 3, 8, 5)
        with torch.no_grad():
            out = gen(torch.randn(2, 3, 8, 5), torch.randn(2, 3, 8, 5), ctx, torch.arange(5) % 2,
                      torch.ones(2, 5), torch.eye(5).expand(2, 5, 5), base=base)
        self.assertTrue(torch.allclose(out, base, atol=1e-6))

        # (c) bootstrap blocks attached to training items are strictly past and s_t-normalised
        mk = FactorGarchMarket(num_assets=5, num_sectors=2, param_seed=1)
        raw = mk.simulate(400, path_seed=2)
        for k in ("mkt_var", "mkt_ret", "true_returns"):
            raw.pop(k)
        panel = compute_past_only_features(raw, cal_prefix_days=100, vol_window=20)
        t = 300
        ds = FinancialTrajectoryDataset(panel, np.array([t]), lookback=20, horizon=8, patch_size=4)
        item = WithFactors(ds, Factors(panel, np.array([t]), 20), panel=panel, boot_M=6)[0]
        blk = item["boot"].numpy() * panel.rolling_scale[t][None, None]
        for b in blk:   # each block must equal some past window r[s:s+8] with s+7 <= t
            hits = [s for s in range(1, t - 7 + 1) if np.allclose(panel.log_returns[s:s + 8], b, atol=1e-5)]
            self.assertTrue(len(hits) >= 1)


    def test_39_realized_targets_align_by_ticker(self):
        from types import SimpleNamespace
        from finflow_dit.live import realized_targets

        # latest panel columns [B, X, A]; ledger asked for [A, B, C] (C delisted since registration)
        T = 10
        lr = np.arange(T * 3, dtype=float).reshape(T, 3) / 100.0
        panel = SimpleNamespace(dates=np.array([f"2026-01-{i + 1:02d}" for i in range(T)]), log_returns=lr,
                                return_valid=np.ones((T, 3), dtype=bool))
        cols = np.array([2, 0, -1])
        out = realized_targets(panel, "2026-01-03", 4, np.ones(3), np.ones(3, dtype=bool), cols=cols)
        self.assertEqual(out["y_norm"].shape, (4, 3))
        self.assertTrue(np.allclose(out["y_norm"][:, 0], lr[3:7, 2]))     # A
        self.assertTrue(np.allclose(out["y_norm"][:, 1], lr[3:7, 0]))     # B
        self.assertFalse(out["mask"][:, 2].any())                          # C masked, never mis-aligned
        self.assertTrue(np.all(out["y_norm"][:, 2] == 0.0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
