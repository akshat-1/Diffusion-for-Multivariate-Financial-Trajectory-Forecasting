"""Stages 3-5 CLI: coupling study, straightness RLOO check, alternating loop and baselines.

Examples:
  # Stage 3 (Exp L): independent vs. KL-masked local OT coupling
  python scripts/train_alternating.py --mode coupling --stage2-ckpt outputs/stage2_centered/stage2_matched_checkpoint.pt

  # Stage 4: Block A straightness RLOO verification against the frozen EMA DiT
  python scripts/train_alternating.py --mode rloo_check --stage2-ckpt ...

  # Stage 5: Exp G (alternating), Exp H (lambda_straight = 0), Exp I (sequential, step-matched)
  python scripts/train_alternating.py --mode alternating --tag exp_g --stage2-ckpt ...
  python scripts/train_alternating.py --mode alternating --tag exp_h --set lambda_straight=0 --stage2-ckpt ...
  python scripts/train_alternating.py --mode sequential  --tag exp_i --stage2-ckpt ...
  # Exp I compute-matched to Exp G (FLOPs: B1, or wall-clock: B2)
  python scripts/train_alternating.py --mode sequential --tag exp_i_flops \
      --match-compute-from outputs/alt_full/exp_g/exp_g_metrics.json --match flops --stage2-ckpt ...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from finflow_dit.training.alternating import (  # noqa: E402
    load_stage2_bundle,
    run_alternating,
    run_coupling_study,
    run_rloo_check,
)
from scripts.train_stage1 import build_panel_and_splits, resolve_device, set_seed  # noqa: E402


def _parse_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def apply_overrides(cfg: Dict[str, Any], overrides: list) -> Dict[str, Any]:
    cfg.setdefault("alt", {})
    for item in overrides or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"--set expects key=value, got '{item}'")
        cfg["alt"][key.strip()] = _parse_value(raw.strip())
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description="FinFlow-DiT Stages 3-5.")
    ap.add_argument("--config", default="configs/stage1_stage2.json")
    ap.add_argument("--stage2-ckpt", required=True)
    ap.add_argument("--mode", choices=["coupling", "rloo_check", "alternating", "sequential"], required=True)
    ap.add_argument("--tag", default=None, help="run name for alternating/sequential (default exp_g / exp_i)")
    ap.add_argument("--out-dir", default=None, help="overrides alt.out_dir")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any alt.* hyperparameter (JSON values), repeatable")
    ap.add_argument("--match-compute-from", default=None, help="reference *_metrics.json for compute parity")
    ap.add_argument("--match", choices=["flops", "wall"], default="flops")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    cfg = apply_overrides(cfg, args.set)
    if args.out_dir:
        cfg["alt"]["out_dir"] = args.out_dir

    set_seed(cfg["seed"])
    device = resolve_device(cfg["device"])
    panel, splits = build_panel_and_splits(cfg)
    bx = load_stage2_bundle(cfg, panel, splits, args.stage2_ckpt, device)
    print(f"[setup] device={device} | train windows={len(bx.train_cache)} | val windows={len(bx.val_cache)} | "
          f"assets={bx.num_assets}")

    if args.mode == "coupling":
        run_coupling_study(bx)
    elif args.mode == "rloo_check":
        run_rloo_check(bx)
    else:
        tag = args.tag or ("exp_g" if args.mode == "alternating" else "exp_i")
        budget = None
        if args.match_compute_from:
            if args.mode != "sequential":
                raise ValueError("--match-compute-from only applies to --mode sequential (Exp I).")
            with open(args.match_compute_from) as f:
                ref_all = json.load(f)
            # Exclude the final rho=1 calibration: both runs spend it identically afterwards.
            ref = ref_all.get("compute_before_calibration", ref_all["compute"])
            budget = {"train_flops": ref["train_flops"]} if args.match == "flops" else {
                "train_wall_sec": ref["train_wall_sec"]}
            print(f"[setup] compute parity target: {budget}")
        run_alternating(bx, schedule=args.mode, tag=tag, compute_budget=budget)


if __name__ == "__main__":
    main()
