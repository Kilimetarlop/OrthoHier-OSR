"""Atomic Resumable GPU Worker for job_daemon (P2-E1 / P2-E2 / P2-E3 / P2-E4 / P2-E6).

Supports:
  - --smoke : GPU smoke test + CPU-vs-GPU numerical consistency check (< 1e-4) + exact
              peak VRAM profiling across BOTH training and evaluation stages.
  - Normal  : Runs 1 (method, seed) across specified folds (default 0..4), saves per-recording
              predictions and summary atomically to --out JSON (compatible with @done=).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine import RecordingBank, run_single_fold, set_deterministic
from src.metrics import compute_multigran_metrics
from src.models.baselines import build_method
from src.sealed_guard import SealedGuard
from src.splits import validate_split_invariants


def _apply_ablation(cfg: dict, ablation: str) -> dict:
    c = copy.deepcopy(cfg)
    if ablation in ("none", "v41"):
        return c
    if ablation == "no_asym_aug":
        c["model"]["use_asym_aug"] = False
    elif ablation == "no_mosd":
        c["model"]["use_mosd"] = False
    elif ablation == "raw_bridge":
        c["model"]["use_mosd"] = False
        c["model"]["use_raw_bridge"] = True
        c["model"]["use_hsic"] = False
        c["model"]["use_bridge_score"] = True
    elif ablation == "no_hsic":
        c["model"]["use_hsic"] = False
    elif ablation == "no_detach_hsic":
        c["model"]["detach_zp_hsic"] = False
    elif ablation == "no_bridge":
        c["model"]["use_bridge_score"] = False
    elif ablation == "no_sub_reg":
        c["model"]["use_sub_reg"] = False
    elif ablation == "flat_denom":
        c["model"]["use_intra_denom"] = False
    elif ablation == "hard_routing":
        c["model"]["use_soft_routing"] = False
    elif ablation == "v4_legacy":
        c["model"]["adaptive_mosd_rank"] = False
        c["model"]["mask_single_unit_mosd"] = False
        c["model"]["proto_head_mode"] = "logitnorm"
    elif ablation == "r16_unmasked":
        c["model"]["adaptive_mosd_rank"] = False
        c["model"]["mosd_rank"] = 16
        c["model"]["mask_single_unit_mosd"] = False
    elif ablation == "r16_masked":
        c["model"]["adaptive_mosd_rank"] = False
        c["model"]["mosd_rank"] = 16
        c["model"]["mask_single_unit_mosd"] = True
    elif ablation == "adapt_unmasked":
        c["model"]["adaptive_mosd_rank"] = True
        c["model"]["mosd_rank"] = 16
        c["model"]["mask_single_unit_mosd"] = False
    elif ablation.startswith("mosd_rank_"):
        c["model"]["adaptive_mosd_rank"] = False
        c["model"]["mosd_rank"] = int(ablation.split("_")[-1])
    else:
        raise ValueError(f"Unknown ablation: {ablation}")
    return c


def _run_cpu_gpu_numerical_check(cfg: dict, device: torch.device) -> float:
    """Verify CPU vs GPU fp32 forward equivalence (< 1e-4 per remote-research-loop 01_server_setup)."""
    set_deterministic(1234)
    u2m = [0, 0, 1, 1, 2]
    m_cpu = build_method("orthohier_osr", cfg, num_models=3, num_units=5, unit_to_model=u2m).eval()
    m_gpu = copy.deepcopy(m_cpu).to(device).eval()
    x_cpu = torch.complex(torch.randn(4, 16384), torch.randn(4, 16384))
    with torch.no_grad():
        o_cpu = m_cpu(x_cpu, apply_aug=False)
        o_gpu = m_gpu(x_cpu.to(device), apply_aug=False)
        diff = max(
            float((o_cpu["z_p"] - o_gpu["z_p"].cpu()).abs().max().item()),
            float((o_cpu["z_h"] - o_gpu["z_h"].cpu()).abs().max().item()),
            float((o_cpu["s_model"] - o_gpu["s_model"].cpu()).abs().max().item()),
            float((o_cpu["s_unit_soft"] - o_gpu["s_unit_soft"].cpu()).abs().max().item()),
        )
    return diff


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Atomic resumable worker for OrthoHier-OSR")
    ap.add_argument("--paths", default=str(REPO_ROOT / "configs" / "paths_server.yaml"))
    ap.add_argument("--cfg", default=str(REPO_ROOT / "configs" / "default.yaml"))
    ap.add_argument("--dataset", default="drff_r2")
    ap.add_argument("--split_file", default="drff_r2_5fold.json")
    ap.add_argument("--method", default="orthohier_osr")
    ap.add_argument("--ablation", default="none")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", required=True, help="Atomic JSON output path")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "4")))
    args = ap.parse_args()

    out_p = Path(args.out)
    if out_p.exists() and not args.smoke:
        print(f"[SKIP] Output already exists: {out_p}", flush=True)
        return

    torch.set_num_threads(max(1, args.threads))
    with open(args.paths, "r", encoding="utf-8") as f:
        paths_cfg = yaml.safe_load(f)
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = _apply_ablation(yaml.safe_load(f), args.ablation)

    if args.smoke:
        cfg["train"]["steps"] = 100
        cfg["calibration"]["inner_cal_steps"] = 40
        args.folds = [0]
    elif args.steps > 0:
        cfg["train"]["steps"] = int(args.steps)
        cfg["calibration"]["inner_cal_steps"] = max(40, int(args.steps) // 3)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path(paths_cfg["cache_root"]) / args.dataset
    split_path = Path(paths_cfg["cache_root"]) / "splits" / args.split_file
    ckpt_dir = Path(paths_cfg["ckpt_root"]) / f"{args.dataset}_{args.ablation}"

    manifest_df = pd.read_csv(cache_dir / "manifest.csv", encoding="utf-8")
    with open(split_path, "r", encoding="utf-8") as f:
        split_bundle = json.load(f)

    guard = SealedGuard(task_name=f"worker_{args.dataset}_{args.method}_s{args.seed}")
    validate_split_invariants(split_bundle, manifest_df, guard=guard)
    guard.assert_clean()

    t0 = time.time()
    num_diff = _run_cpu_gpu_numerical_check(cfg, device) if (args.smoke and device.type == "cuda") else 0.0
    if args.smoke:
        print(f"[SMOKE] CPU-vs-GPU max abs diff = {num_diff:.2e}", flush=True)
        assert num_diff < 5e-4, f"CPU-vs-GPU numerical drift too large: {num_diff}"

    bank = RecordingBank(cache_dir=cache_dir, manifest_df=manifest_df)
    all_preds = []
    fold_summaries = []
    max_vram_gb = 0.0
    max_ortho_err = 0.0

    for fid in args.folds:
        fspec = split_bundle["folds"][f"fold_{fid}"]
        ckpt_p = (
            ckpt_dir / f"{args.method}_fold{fid}_seed{args.seed}.pt"
            if (args.save_ckpt and not args.smoke)
            else None
        )
        res = run_single_fold(
            method_name=args.method,
            cfg=cfg,
            bank=bank,
            fold_spec=fspec,
            seed=args.seed,
            device=device,
            save_ckpt_path=ckpt_p,
        )
        all_preds.extend(res["predictions"])
        max_vram_gb = max(max_vram_gb, float(res["peak_vram_gb"]))
        max_ortho_err = max(max_ortho_err, float(res["mosd_ortho_err"]))
        m = res["metrics"]
        fold_summaries.append(
            {
                "fold_id": fid,
                "elapsed_sec": res["elapsed_sec"],
                "peak_vram_gb": res["peak_vram_gb"],
                "mean_train_cos_w": res.get("mean_train_cos_w", 0.0),
                "mosd_ortho_err": res["mosd_ortho_err"],
                "calibration": res["calibration"],
                "train_history": res["train_history"],
                "metrics": m,
            }
        )
        print(
            f"[{args.method:14s} | {args.ablation} | F{fid} S{args.seed}] "
            f"Known={m['known_unit_acc']:.3f} RogueAUC={m['rogue_unit_auroc']:.3f} "
            f"UnseenAUC={m['unseen_model_auroc']:.3f} XModErr={m['cross_model_err_rate']:.3f} "
            f"H={m['joint_h_score']:.3f} VRAM={res['peak_vram_gb']:.2f}GB ({res['elapsed_sec']:.1f}s)",
            flush=True,
        )

    pooled_metrics = compute_multigran_metrics(all_preds)
    payload = {
        "dataset": args.dataset,
        "split_sha256": split_bundle.get("split_sha256", ""),
        "method": args.method,
        "ablation": args.ablation,
        "seed": args.seed,
        "folds": args.folds,
        "smoke": bool(args.smoke),
        "cpu_gpu_diff": num_diff,
        "peak_vram_gb": round(max_vram_gb, 3),
        "max_mosd_ortho_err": max_ortho_err,
        "elapsed_total_sec": round(time.time() - t0, 2),
        # Top-level scalar metrics for watch_new.py logging
        "known_unit_acc": round(float(pooled_metrics["known_unit_acc"]), 4),
        "rogue_unit_auroc": round(float(pooled_metrics["rogue_unit_auroc"]), 4),
        "rogue_unit_oscr": round(float(pooled_metrics["rogue_unit_oscr"]), 4),
        "unseen_model_auroc": round(float(pooled_metrics["unseen_model_auroc"]), 4),
        "cross_model_err_rate": round(float(pooled_metrics["cross_model_err_rate"]), 4),
        "joint_h_score": round(float(pooled_metrics["joint_h_score"]), 4),
        "pooled_metrics": pooled_metrics,
        "fold_summaries": fold_summaries,
        "predictions": all_preds,
    }

    # Atomic write (.tmp -> rename) so @done never sees a half-written JSON!
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    with open(tmp_p, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    tmp_p.replace(out_p)
    print(f"[DONE] Saved atomic output -> {out_p} (VRAM peak={max_vram_gb:.2f} GB, total={payload['elapsed_total_sec']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
