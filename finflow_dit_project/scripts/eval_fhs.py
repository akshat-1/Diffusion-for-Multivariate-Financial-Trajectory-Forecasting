"""Filtered historical simulation vs EWMA / bootstrap on the multimarket_scaling eval windows."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, torch
from finflow_dit.baselines.classical import FilteredHistoricalSimulation
from finflow_dit.live import diebold_mariano
from finflow_dit.models.market_encoder import MarketEncoder, freeze_encoder
from finflow_dit.training.alternating import build_context_cache
from scripts.multimarket_scaling import load_market, origins_between
from scripts.diagnose_calibration import score
from scripts.eval_score_generator import per_window
from scripts.synthetic_scaling import dataset, summary
from scripts.train_stage1 import resolve_device

cfg = json.load(open("configs/stage1_stage2.json")); d = cfg["data"]; dev = resolve_device("auto")
res = json.load(open("outputs/multimarket_scaling/results.json"))
enc0 = MarketEncoder(num_assets=50, num_sectors=8, lookback=d["lookback"], in_features=12, d_h=128).to(dev); freeze_encoder(enc0)
out = {}
for m in ["japan_large", "us_large", "europe_large", "india_next50"]:
    p = load_market(m, "data/cross_market_long", "2014-01-01", d, 50, d["csv_path"])
    ev = origins_between(p, d, "2024-09-19")
    c = build_context_cache(enc0, dataset(p, ev, d), dev)
    e = FilteredHistoricalSimulation(p, lookback=d["lookback"], horizon=20, seed=42).sample_ensemble(ev, 64).to(torch.float16)
    r = summary(score(e, c, dev)); w = per_window(e, c, dev)[0]
    for b in ("ewma", "bootstrap_centered"):
        dm = diebold_mariano(w, np.array(res["_es_windows"][m][b]), 20)
        r[f"es_minus_{b}"] = round(dm["mean_diff"], 5); r[f"p_vs_{b}"] = round(dm["p_value"], 4)
    r["ewma_es"] = res["baselines"][m]["ewma"]["energy_score"]; r["boot0_es"] = res["baselines"][m]["bootstrap_centered"]["energy_score"]
    out[m] = r
    print(m, {k: r[k] for k in ("energy_score", "ewma_es", "boot0_es", "pit_cov90", "spread_skill_ratio", "cum20d_var05_breach", "es_minus_ewma", "p_vs_ewma", "es_minus_bootstrap_centered", "p_vs_bootstrap_centered")}, flush=True)
json.dump(out, open("outputs/multimarket_scaling/fhs_baseline.json", "w"), indent=2)
