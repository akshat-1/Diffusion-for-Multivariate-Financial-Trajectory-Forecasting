"""Score and report the cross-market live ledgers (forecasting only, NO trading).

Forecasts are registered write-once by `scripts/cross_market_eval.py --latest-only`, one ledger per
universe under ledger_cross_market/<universe>/. This script scores every registered forecast
against the realized returns in the latest downloaded data (partial horizons included), then
aggregates final forecasts per model with Diebold-Mariano tests vs the stored bootstrap / EWMA
baselines. Assets are aligned by ticker name, since universe membership can drift between
downloads (a delisted ticker is masked, never mis-aligned).

  python scripts/cross_market_live.py score report            # uses data/cross_market/*.csv
  python scripts/cross_market_live.py score report --download # refresh prices first
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from finflow_dit.data.preprocessing import compute_past_only_features, load_market_panel_from_csv  # noqa: E402
from finflow_dit.data.universes import LIVE_UNIVERSES  # noqa: E402
from finflow_dit.live import Ledger, aggregate_report, score_ledger  # noqa: E402


def latest_panel(name: str, data_dir: str, dcfg, download: bool, start: str):
    csv = os.path.join(data_dir, f"{name}.csv")
    if download or not os.path.exists(csv):
        from scripts.cross_market_eval import download as dl
        dl(name, start, csv, dcfg["num_assets"])
    raw = load_market_panel_from_csv(csv)      # every ticker in the file; ledger columns aligned by name
    return compute_past_only_features(raw, cal_prefix_days=dcfg["cal_prefix_days"], vol_window=dcfg["vol_window"],
                                      vol_floor_percentile=dcfg["vol_floor_percentile"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Score / report cross-market live ledgers.")
    ap.add_argument("commands", nargs="+", choices=["score", "report"])
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--universes", default=",".join(LIVE_UNIVERSES))
    ap.add_argument("--ledger", default="ledger_cross_market")
    ap.add_argument("--data-dir", default="data/cross_market")
    ap.add_argument("--start", default="2022-09-01")
    ap.add_argument("--download", action="store_true")
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    H = cfg["data"]["horizon"]
    summary = {}
    for name in args.universes.split(","):
        root = os.path.join(args.ledger, name)
        if not os.path.isdir(root):
            print(f"[{name}] no ledger yet")
            continue
        scores_path = os.path.join(root, "scores_latest.json")
        if "score" in args.commands:
            panel = latest_panel(name, args.data_dir, cfg["data"], args.download, args.start)
            rows = score_ledger(Ledger(root), panel, horizon=H, align_by_ticker=True)
            json.dump(rows, open(scores_path, "w"), indent=2)
            n_final = sum(r["final"] for r in rows)
            print(f"[{name}] scored {len(rows)} forecasts ({n_final} final, {len(rows) - n_final} partial) "
                  f"against data to {str(panel.dates[-1])[:10]}")
        if "report" in args.commands:
            if not os.path.exists(scores_path):
                print(f"[{name}] no scores yet (run `score` first)")
                continue
            rep = aggregate_report(json.load(open(scores_path)), horizon=H)
            json.dump(rep, open(os.path.join(root, "report.json"), "w"), indent=2)
            summary[name] = rep
            for model_id, r in rep.items():
                print(f"[{name}] {model_id}: {r['n_forecasts']} forecasts ({r['n_final']} final, {r['n_pending']} pending)")
                for key, m in r["mean_scores_final"].items():
                    print(f"    {key:<10s} ES {m.get('energy_score', float('nan')):.4f} | CRPS {m.get('crps', float('nan')):.4f}"
                          f" | Cov90 {m.get('cov_90', float('nan')):.3f}")
                for tname, t in r["diebold_mariano"].items():
                    flag = "" if t["reliable"] else "  (too few final forecasts to trust)"
                    print(f"    DM {tname}: diff {t['mean_diff']:+.4f} p {t['p_value']:.3f} n={t['n']}{flag}")
    if summary:
        json.dump(summary, open(os.path.join(args.ledger, "report_all.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
