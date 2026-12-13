"""P2-E1: Week-1 Go/No-Go Gate on DRFF-R2 (5-Fold Cross-Day Multi-Granularity).

Head-to-head comparison:
  OrthoHier-OSR vs {Energy, OpenMax, ARPL, GE-OSR, Naive-Cascade}

Evaluates with physical-unit cluster bootstrap 95% CI (L-P08-06) and outputs the
pre-registered 4-quadrant Go/No-Go gate verdict (L-P17-31).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine import RecordingBank, run_single_fold
from src.metrics import (
    classify_four_quadrant_gate,
    compute_multigran_metrics,
    hierarchical_unit_cluster_bootstrap,
    paired_unit_cluster_bootstrap,
)
from src.sealed_guard import SealedGuard
from src.splits import validate_split_invariants

REPORT_KEYS = (
    "known_unit_acc",
    "known_model_acc",
    "cross_model_err_rate",
    "cross_model_err_share",
    "unseen_model_auroc",
    "unseen_model_oscr",
    "unseen_model_tur95",
    "rogue_unit_auroc",
    "rogue_unit_auroc_macro_model",
    "rogue_unit_oscr",
    "rogue_unit_tur95",
    "auth_correct_accept_rate",
    "rogue_reject_rate",
    "rogue_false_accept_rate",
    "unseen_reject_rate",
    "joint_h_score",
    "three_way_macro_f1",
)


def main() -> None:
    ap = argparse.ArgumentParser(description="P2-E1 Go/No-Go Gate Runner on DRFF-R2")
    ap.add_argument("--paths", default=str(REPO_ROOT / "configs" / "paths_server.yaml"))
    ap.add_argument("--cfg", default=str(REPO_ROOT / "configs" / "default.yaml"))
    ap.add_argument("--gate_cfg", default=str(REPO_ROOT / "configs" / "p2_e1_gate.yaml"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--methods", nargs="*", default=None, help="Override method list")
    ap.add_argument("--folds", nargs="*", type=int, default=None, help="Override folds")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="Override seeds")
    ap.add_argument("--steps", type=int, default=0, help="Override training steps")
    args = ap.parse_args()

    with open(args.paths, "r", encoding="utf-8") as f:
        paths_cfg = yaml.safe_load(f)
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.gate_cfg, "r", encoding="utf-8") as f:
        gate_cfg = yaml.safe_load(f)

    if args.steps > 0:
        cfg["train"]["steps"] = int(args.steps)
        cfg["calibration"]["inner_cal_steps"] = max(20, int(args.steps) // 3)

    methods: List[str] = args.methods if args.methods else list(gate_cfg["methods"])
    folds: List[int] = args.folds if args.folds is not None else list(gate_cfg["folds"])
    seeds: List[int] = args.seeds if args.seeds is not None else list(gate_cfg["seeds"])

    cache_dir = Path(paths_cfg["cache_root"]) / "drff_r2"
    split_path = Path(paths_cfg["cache_root"]) / "splits" / "drff_r2_5fold.json"
    log_dir = Path(paths_cfg["log_root"]) / "p2_e1_gate"
    ckpt_dir = Path(paths_cfg["ckpt_root"]) / "p2_e1_gate"
    table_dir = Path(paths_cfg["results_root"]) / "tables"
    log_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.read_csv(cache_dir / "manifest.csv", encoding="utf-8")
    with open(split_path, "r", encoding="utf-8") as f:
        split_bundle = json.load(f)

    # Hard zero-leakage & sealed re-validation before any GPU compute
    guard = SealedGuard(task_name="P2-E1_gate_drffr2")
    validate_split_invariants(split_bundle, manifest_df, guard=guard)
    guard.assert_clean()

    device = torch.device(args.device)
    bank = RecordingBank(cache_dir=cache_dir, manifest_df=manifest_df)
    print(f"[P2-E1] Device={device} | Methods={methods} | Folds={folds} | Seeds={seeds}", flush=True)

    all_preds_by_method: Dict[str, List[Dict[str, object]]] = {m: [] for m in methods}
    run_logs: List[Dict[str, object]] = []
    t_global = time.time()

    for method in methods:
        for fid in folds:
            fold_spec = split_bundle["folds"][f"fold_{fid}"]
            for seed in seeds:
                ckpt_p = ckpt_dir / f"{method}_fold{fid}_seed{seed}.pt" if method == "orthohier_osr" else None
                res = run_single_fold(
                    method_name=method,
                    cfg=cfg,
                    bank=bank,
                    fold_spec=fold_spec,
                    seed=seed,
                    device=device,
                    save_ckpt_path=ckpt_p,
                )
                all_preds_by_method[method].extend(res["predictions"])
                run_meta = {k: v for k, v in res.items() if k != "predictions"}
                run_logs.append(run_meta)
                m_out = res["metrics"]
                print(
                    f"  [{method:14s} | F{fid} | S{seed}] "
                    f"KnownAcc={m_out['known_unit_acc']:.3f} | "
                    f"RogueAUC={m_out['rogue_unit_auroc']:.3f} | "
                    f"UnseenAUC={m_out['unseen_model_auroc']:.3f} | "
                    f"XModErr={m_out['cross_model_err_rate']:.3f} | "
                    f"H={m_out['joint_h_score']:.3f} | "
                    f"VRAM={res['peak_vram_gb']:.2f}GB | {res['elapsed_sec']:.1f}s",
                    flush=True,
                )

        # Persist per-recording predictions immediately per method (L-P17-21)
        pred_file = log_dir / f"preds_{method}.json"
        with open(pred_file, "w", encoding="utf-8") as f:
            json.dump(all_preds_by_method[method], f, indent=2, ensure_ascii=False)

    # Hierarchical physical-unit cluster bootstrap 95% CI per method
    n_boot = int(cfg["eval"]["bootstrap_resamples"])
    b_seed = int(cfg["eval"]["bootstrap_seed"])
    summary_by_method: Dict[str, Dict[str, Dict[str, float]]] = {}
    for method in methods:
        summary_by_method[method] = hierarchical_unit_cluster_bootstrap(
            all_preds_by_method[method],
            metric_keys=REPORT_KEYS,
            n_resamples=n_boot,
            seed=b_seed,
        )

    # Automated Go/No-Go Gate Evaluation (Four-Quadrant Naming per L-P17-31)
    gate_report: Dict[str, object] = {}
    if "orthohier_osr" in all_preds_by_method:
        flat_cands = [m for m in ("energy", "openmax", "arpl", "ge_osr") if m in summary_by_method]
        if flat_cands:
            best_flat = max(flat_cands, key=lambda m: summary_by_method[m]["rogue_unit_auroc"]["point"])
            paired_flat = paired_unit_cluster_bootstrap(
                all_preds_by_method["orthohier_osr"],
                all_preds_by_method[best_flat],
                metric_keys=("rogue_unit_auroc", "rogue_unit_oscr", "cross_model_err_rate", "joint_h_score"),
                n_resamples=n_boot,
                seed=b_seed,
            )
            g_auc = float(gate_cfg["gates"]["vs_best_flat_rogue_auroc_pp"]) / 100.0
            g_oscr = float(gate_cfg["gates"]["vs_best_flat_rogue_oscr_pp"]) / 100.0
            r_auc = paired_flat["rogue_unit_auroc"]
            r_oscr = paired_flat["rogue_unit_oscr"]
            xm_o = summary_by_method["orthohier_osr"]["cross_model_err_rate"]["point"]
            xm_f = summary_by_method[best_flat]["cross_model_err_rate"]["point"]
            xm_rel_drop = (xm_f - xm_o) / max(xm_f, 1e-8)

            gate_report["vs_best_flat"] = {
                "best_flat_baseline": best_flat,
                "paired_deltas": paired_flat,
                "rogue_auroc_verdict": classify_four_quadrant_gate(r_auc["delta"], r_auc["ci95_lo"], r_auc["ci95_hi"], g_auc),
                "rogue_oscr_verdict": classify_four_quadrant_gate(r_oscr["delta"], r_oscr["ci95_lo"], r_oscr["ci95_hi"], g_oscr),
                "cross_model_err_rel_drop": float(xm_rel_drop),
            }

        if "naive_cascade" in all_preds_by_method:
            paired_cas = paired_unit_cluster_bootstrap(
                all_preds_by_method["orthohier_osr"],
                all_preds_by_method["naive_cascade"],
                metric_keys=("joint_h_score", "rogue_unit_auroc", "unseen_model_auroc", "known_unit_acc"),
                n_resamples=n_boot,
                seed=b_seed,
            )
            g_h = float(gate_cfg["gates"]["vs_naive_cascade_joint_hscore_pp"]) / 100.0
            rh = paired_cas["joint_h_score"]
            gate_report["vs_naive_cascade"] = {
                "paired_deltas": paired_cas,
                "joint_h_score_verdict": classify_four_quadrant_gate(rh["delta"], rh["ci95_lo"], rh["ci95_hi"], g_h),
            }

    final_payload = {
        "experiment": "P2-E1",
        "dataset": "drff_r2",
        "split_sha256": split_bundle.get("split_sha256", ""),
        "folds": folds,
        "seeds": seeds,
        "elapsed_total_sec": round(time.time() - t_global, 1),
        "summary_by_method": summary_by_method,
        "gate_report": gate_report,
        "runs": run_logs,
    }
    with open(log_dir / "p2_e1_report.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2, ensure_ascii=False)
    with open(table_dir / "p2_e1_gate_drffr2.json", "w", encoding="utf-8") as f:
        json.dump(final_payload, f, indent=2, ensure_ascii=False)

    # Export human-readable CSV table
    csv_path = table_dir / "p2_e1_gate_drffr2.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        cols = ["method"] + [f"{k}_{s}" for k in REPORT_KEYS for s in ("point", "ci95_lo", "ci95_hi")]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for m in methods:
            row = {"method": m}
            for k in REPORT_KEYS:
                row[f"{k}_point"] = round(summary_by_method[m][k]["point"], 4)
                row[f"{k}_ci95_lo"] = round(summary_by_method[m][k]["ci95_lo"], 4)
                row[f"{k}_ci95_hi"] = round(summary_by_method[m][k]["ci95_hi"], 4)
            w.writerow(row)

    print("\n=== P2-E1 GO/NO-GO GATE SUMMARY ===", flush=True)
    print(json.dumps(gate_report, indent=2, ensure_ascii=False), flush=True)
    print(f"[P2-E1] Saved CSV table -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
