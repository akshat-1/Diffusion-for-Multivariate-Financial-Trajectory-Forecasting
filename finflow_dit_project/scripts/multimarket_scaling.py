"""Real-data scaling of the EWMA-anchored proper-score generator across pooled markets.

Does held-out performance improve as independent training data grows? Training pools of 1, 2
and 4 markets (all origins whose 20-day targets end <= --train-end); checkpoint selection on
the pooled window [--select-start, --select-end]; evaluation on origins >= --eval-start:
  * held-out market (never trained on, default Japan)           -> cross-market generalisation
  * the trained markets' own future                                -> time out-of-sample
Each model is compared with EWMA and the block bootstrap on the same windows (ES, CRPS,
rank-PIT coverage, spread-skill, 20d VaR breaches; DM vs EWMA). The asset-identity-free variant
(no per-column stock embeddings) is the one that can pool universes; `p1_idemb` is the same
1-market run WITH identity embeddings, to show what that costs.

  python scripts/multimarket_scaling.py               # downloads long histories once
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import ConcatDataset  # noqa: E402

from finflow_dit.calibration import SpreadCalibrator  # noqa: E402
from finflow_dit.baselines.classical import HistoricalBlockBootstrap, MultivariateEWMABaseline  # noqa: E402
from finflow_dit.data.preprocessing import compute_past_only_features, load_market_panel_from_csv  # noqa: E402
from finflow_dit.live import diebold_mariano  # noqa: E402
from finflow_dit.models.market_encoder import MarketEncoder, freeze_encoder  # noqa: E402
from finflow_dit.models.score_generator import center_ensemble  # noqa: E402
from finflow_dit.training.alternating import build_context_cache  # noqa: E402
from scripts.cross_market_eval import build_universe_panel, download  # noqa: E402
from scripts.diagnose_calibration import score, subset_cache  # noqa: E402
from scripts.eval_score_generator import per_window  # noqa: E402
from scripts.synthetic_scaling import dataset, summary  # noqa: E402
from scripts.train_score_generator import Factors, WithFactors, generate, train  # noqa: E402
from scripts.train_stage1 import resolve_device  # noqa: E402

ARMS = {  # name -> (training markets, use_stock_emb). All arms are odd-symmetric (mean-neutral).
    "p1": (["nifty50"], False),
    "p1_idemb": (["nifty50"], True),
    "p2": (["nifty50", "us_large"], False),
    "p4": (["nifty50", "us_large", "europe_large", "india_next50"], False),
    # v3: mean-neutral but skew-preserving (centred training with the corrected fair score), not odd-symmetric
    "p2_skew": (["nifty50", "us_large"], False),
    "p2_boot": (["nifty50", "us_large"], False),
    "p4_boot": (["nifty50", "us_large", "europe_large", "india_next50"], False),
    "p4_skew": (["nifty50", "us_large", "europe_large", "india_next50"], False),
    # 9-market pool (Japan still held out): does v3 keep improving with ~2x more independent futures?
    "p9_skew": (["nifty50", "us_large", "europe_large", "india_next50", "uk_large", "hk_large", "korea_large",
                 "australia_large", "canada_large"], False),
}
# per-arm generator variant: (symmetric, centred training/eval, anchor kind)
VARIANT = {"p2_skew": (False, True, "ewma"), "p2_boot": (False, True, "bootstrap"),
           "p4_boot": (False, True, "bootstrap"),
           "p4_skew": (False, True, "ewma"), "p9_skew": (False, True, "ewma")}
DEFAULT_VARIANT = (True, False, "ewma")


def load_market(name, data_dir, start, dcfg, N, nifty_csv):
    if name == "nifty50":
        raw = load_market_panel_from_csv(nifty_csv)
        panel = compute_past_only_features(raw, cal_prefix_days=dcfg["cal_prefix_days"], vol_window=dcfg["vol_window"],
                                           vol_floor_percentile=dcfg["vol_floor_percentile"])
        return panel
    csv = os.path.join(data_dir, f"{name}.csv")
    if not os.path.exists(csv):
        print(f"[data] downloading {name} from {start}", flush=True)
        download(name, start, csv, N)
    return build_universe_panel(name, csv, dcfg, N)[0]


def origins_between(panel, dcfg, first_date, last_target_date=None, last_origin_date=None):
    H = dcfg["horizon"]
    dates = np.array([str(d)[:10] for d in panel.dates])
    lo = dcfg["cal_prefix_days"] + dcfg["lookback"]
    t = np.arange(lo, len(dates) - H)
    keep = dates[t] >= first_date
    if last_target_date is not None:
        keep &= dates[t + H] <= last_target_date
    if last_origin_date is not None:
        keep &= dates[t] <= last_origin_date
    return t[keep]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--arms", default="p1,p1_idemb,p2,p4")
    ap.add_argument("--heldout", default="japan_large")
    ap.add_argument("--data-dir", default="data/cross_market_long")
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--train-end", default="2023-08-31", help="last TARGET date of training windows")
    ap.add_argument("--select-start", default="2023-10-02")
    ap.add_argument("--select-end", default="2024-09-11", help="last target date of selection windows")
    ap.add_argument("--eval-start", default="2024-09-19")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--M-eval", type=int, default=64)
    ap.add_argument("--M", type=int, default=4, help="training members per context")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--out", default="outputs/multimarket_scaling")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.data_dir, exist_ok=True)
    cfg = json.load(open(args.config))
    dcfg, H, N, S = cfg["data"], cfg["data"]["horizon"], cfg["data"]["num_assets"], cfg["data"]["num_sectors"]
    device = resolve_device(cfg["device"])
    res_path = os.path.join(args.out, "results.json")
    results = json.load(open(res_path)) if os.path.exists(res_path) else {}

    markets = sorted({m for a in args.arms.split(",") for m in ARMS[a][0]} | {args.heldout})
    panels = {m: load_market(m, args.data_dir, args.start, dcfg, N, dcfg["csv_path"]) for m in markets}
    split = {}
    for m, p in panels.items():
        tr = origins_between(p, dcfg, "1900-01-01", last_target_date=args.train_end)
        se = origins_between(p, dcfg, args.select_start, last_target_date=args.select_end)
        ev = origins_between(p, dcfg, args.eval_start)
        split[m] = {"train": tr, "select": se[::3], "eval": ev}
        print(f"[data] {m}: {int(p.asset_mask[-1].sum())} active stocks | train {len(tr)} | select {len(se[::3])} "
              f"| eval {len(ev)}", flush=True)
    facs = {m: {k: Factors(panels[m], v, dcfg["lookback"]) for k, v in split[m].items()} for m in markets}
    # NIFTY 50 after 2024-09 is the project's untouched chronological test split: train-only here
    eval_markets = [m for m in markets if m != "nifty50"]
    eval_ds = {m: dataset(panels[m], split[m]["eval"], dcfg) for m in eval_markets}

    # baselines on every eval set (computed once)
    missing = [m for m in eval_markets if m not in results.get("baselines", {})]
    if missing:   # baselines are cached per market; only new markets are computed
        enc0 = MarketEncoder(num_assets=N, num_sectors=S, lookback=dcfg["lookback"], in_features=cfg["model"]["in_features"],
                             d_h=cfg["model"]["d_h"]).to(device)
        freeze_encoder(enc0)
        results.setdefault("baselines", {}); results.setdefault("_es_windows", {})
        for m in missing:
            dummy = build_context_cache(enc0, eval_ds[m], device)
            rec, wins = {}, {}
            for bname, smp in (("ewma", MultivariateEWMABaseline(panels[m], lookback=dcfg["lookback"], horizon=H, seed=42)),
                               ("bootstrap", HistoricalBlockBootstrap(panels[m], horizon=H, seed=42))):
                e = smp.sample_ensemble(split[m]["eval"], args.M_eval).to(torch.float16)
                rec[bname] = summary(score(e, dummy, device))
                wins[bname] = per_window(e, dummy, device)[0].tolist()
                if bname == "ewma":   # EWMA with per-horizon spread fitted on THIS market's past selection window
                    sel_ds = dataset(panels[m], split[m]["select"], dcfg)
                    sc = build_context_cache(enc0, sel_ds, device)
                    se = smp.sample_ensemble(split[m]["select"], args.M_eval)
                    cal = SpreadCalibrator.fit(se, sc.y_norm.squeeze(-1), sc.tmask)
                    ek = cal.apply(e.float()).to(torch.float16)
                    rec["ewma_cal"] = {**summary(score(ek, dummy, device)), "k": [round(float(x), 3) for x in cal.k]}
                    wins["ewma_cal"] = per_window(ek, dummy, device)[0].tolist()
                if bname == "bootstrap":   # zero-mean bootstrap: same drift treatment as the model
                    ec = center_ensemble(e.float()).to(torch.float16)
                    rec["bootstrap_centered"] = summary(score(ec, dummy, device))
                    wins["bootstrap_centered"] = per_window(ec, dummy, device)[0].tolist()
            results["baselines"][m], results["_es_windows"][m] = rec, wins
            print(f"[baselines] {m}: {rec}", flush=True)
        json.dump(results, open(res_path, "w"), indent=2)

    targs = SimpleNamespace(steps=args.steps, batch=args.batch, M=args.M, lr=args.lr, ema=0.995, lam_crps=1.0,
                            lam_cum=0.5, log_every=args.log_every)
    for arm in args.arms.split(","):
        if arm in results:
            print(f"[skip] {arm}")
            continue
        mk, idemb = ARMS[arm]
        sym, center, anchor_kind = VARIANT.get(arm, DEFAULT_VARIANT)
        boot = anchor_kind == "bootstrap"
        train_ds = ConcatDataset([WithFactors(dataset(panels[m], split[m]["train"], dcfg), facs[m]["train"],
                                              panel=panels[m], boot_M=args.M if boot else 0) for m in mk])
        sel = {m: (dataset(panels[m], split[m]["select"], dcfg), facs[m]["select"]) for m in mk}
        samplers = {m: HistoricalBlockBootstrap(panels[m], horizon=H, seed=7) for m in markets}

        def base_fn_for(m):
            if not boot:
                return None
            return lambda dates, M_: samplers[m].sample_ensemble(dates.numpy(), M_)

        def select_fn(e, g_):
            vals = []
            for m, (d, f) in sel.items():
                c = build_context_cache(e, d, device)
                ens_s = generate(g_, c, f, 16, device, seed=11, center=center, base_fn=base_fn_for(m))
                vals.append(score(ens_s, c, device)["energy_score"])
            return float(np.mean(vals))

        n_tr = len(train_ds)
        print(f"[{arm}] markets {mk} | train windows {n_tr} (~{n_tr / H:.0f} independent futures) | "
              f"stock_emb={idemb} symmetric={sym} center={center} anchor={anchor_kind}", flush=True)
        targs.center = center
        enc, gen, hist, wall, best = train(cfg, None, None, None, targs, True, device, select_fn=select_fn, ds=train_ds,
                                           num_assets=N, num_sectors=S, use_stock_emb=idemb, symmetric=sym)
        rec = {"markets": mk, "use_stock_emb": idemb, "symmetric": sym, "center": center, "anchor": anchor_kind, "train_windows": n_tr, "independent_futures": round(n_tr / H, 1),
               "best_step": best, "train_wall_sec": round(wall, 1), "history": hist, "eval": {}}
        for m in eval_markets:
            c = build_context_cache(enc, eval_ds[m], device)
            ens = generate(gen, c, facs[m]["eval"], args.M_eval, device, center=center, base_fn=base_fn_for(m))
            r = summary(score(ens, c, device))
            es_w = per_window(ens, c, device)[0]
            for bname in ("ewma", "ewma_cal", "bootstrap", "bootstrap_centered"):
                dm = diebold_mariano(es_w, np.array(results["_es_windows"][m][bname]), H)
                r[f"es_minus_{bname}"] = round(dm["mean_diff"], 5)
                r[f"dm_p_vs_{bname}"] = round(dm["p_value"], 4)
            r["role"] = "heldout_market" if m == args.heldout else ("trained_market_future" if m in mk else "unseen_market")
            rec["eval"][m] = r
            print(f"[{arm}] {m} ({r['role']}): {r}", flush=True)
        torch.save({"encoder": enc.state_dict(), "generator": gen.state_dict(), "anchor": True, "use_stock_emb": idemb,
                    "config": cfg, "num_assets": N, "num_sectors": S, "best_step": best, "markets": mk, "symmetric": sym, "center": center, "anchor_kind": anchor_kind,
                    "tag": f"scoregen_mm_{arm}"}, os.path.join(args.out, f"{arm}.pt"))
        results[arm] = rec
        json.dump(results, open(res_path, "w"), indent=2)
        del enc, gen, train_ds
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
