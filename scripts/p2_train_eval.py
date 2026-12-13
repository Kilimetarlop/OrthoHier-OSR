"""Unified Multi-Dataset & Ablation Training/Evaluation Entry (P2-E2 ~ P2-E6).

Supports:
  - P2-E2: DRFF-R2 full 11 baselines + dataset4 dual-frequency stress test
  - P2-E3: DRFF-R1 5-fold cross-height + R2->R1 unseen 3 models (Mavic Air / Mavic Mini / Mini SE)
  - P2-E4: DroneRFb-DIR strict parent-disjoint IN->IN and IN->OUT (NLOS)
  - P2-E5: Tampere_Drone_RF cross-brand unseen-model extrapolation (using frozen DRFF-R2 ckpts)
  - P2-E6: Module & MOSD rank ablations (no_asym_aug, no_mosd, no_hsic, no_sub_reg,
           flat_denom, hard_routing, mosd_rank_2/4/8/16)
"""
from __future__ import annotations

import argparse
import copy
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
    compute_auroc,
    compute_tur_at_tkr,
    hierarchical_unit_cluster_bootstrap,
)
from src.models.baselines import ALL_METHODS, build_method
from src.models.sn_hro import CalibrationState, DECISION_AUTHORIZED_UNIT, DECISION_UNKNOWN_MODEL, route_3way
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


def apply_ablation(cfg: Dict[str, object], ablation: str) -> Dict[str, object]:
    c = copy.deepcopy(cfg)
    if ablation == "none":
        return c
    if ablation == "no_asym_aug":
        c["model"]["use_asym_aug"] = False
    elif ablation == "no_mosd":
        c["model"]["use_mosd"] = False
    elif ablation == "no_hsic":
        c["model"]["use_hsic"] = False
    elif ablation == "no_sub_reg":
        c["model"]["use_sub_reg"] = False
    elif ablation == "flat_denom":
        c["model"]["use_intra_denom"] = False
    elif ablation == "hard_routing":
        c["model"]["use_soft_routing"] = False
    elif ablation.startswith("mosd_rank_"):
        c["model"]["mosd_rank"] = int(ablation.split("_")[-1])
    else:
        raise ValueError(f"Unknown ablation preset: {ablation}")
    return c


def eval_external_unseen_models(
    ckpt_paths: List[Path],
    cfg: Dict[str, object],
    src_cache_dir: Path,
    src_split_bundle: Dict[str, object],
    ext_cache_dir: Path,
    ext_filter_col: str = "",
    device: torch.device = torch.device("cpu"),
) -> Dict[str, object]:
    """Evaluate frozen DRFF-R2 checkpoints against external unseen models (Tampere or R1 unique 3)."""
    src_man = pd.read_csv(src_cache_dir / "manifest.csv", encoding="utf-8")
    ext_man = pd.read_csv(ext_cache_dir / "manifest.csv", encoding="utf-8")
    if ext_filter_col:
        ext_man = ext_man[ext_man[ext_filter_col].astype(str).str.lower() == "true"].copy()

    src_bank = RecordingBank(src_cache_dir, src_man)
    ext_bank = RecordingBank(ext_cache_dir, ext_man)
    n_win_eval = int(cfg["data"]["n_win_eval"])

    fold_results = []
    for cp in ckpt_paths:
        blob = torch.load(cp, map_location=device, weights_only=False)
        fid = int(blob["fold_id"])
        model = build_method(
            method_name=str(blob["method"]),
            cfg=cfg,
            num_models=len(blob["known_models"]),
            num_units=len(blob["known_units"]),
            unit_to_model=blob["unit_to_model"],
        ).to(device)
        model.load_state_dict(blob["state_dict"])
        model.eval()

        cal_d = blob["calibration"]
        cal = CalibrationState(
            tau_model=float(cal_d["tau_model"]),
            tau_model_tkr95=float(cal_d["tau_model_tkr95"]),
            tau_unit_by_model={int(k): float(v) for k, v in cal_d["tau_unit_by_model"].items()},
        )

        # Known anchor scores from source fold's held-out authorized d3 recordings
        known_recs = src_split_bundle["folds"][f"fold_{fid}"]["test_known_recs"]
        km_scores = []
        for rid in known_recs:
            w = torch.from_numpy(src_bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            km_scores.append(float(model.score_recording(w)["s_model"]))

        ext_sm, ext_su, ext_pm, ext_pu = [], [], [], []
        for rid in ext_man["rec_id"].tolist():
            w = torch.from_numpy(ext_bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            sc = model.score_recording(w)
            ext_sm.append(float(sc["s_model"]))
            ext_su.append(float(sc["s_unit"]))
            ext_pm.append(int(sc["pred_model"]))
            ext_pu.append(int(sc["pred_unit"]))

        routed = route_3way(
            np.asarray(ext_sm), np.asarray(ext_su), np.asarray(ext_pm), np.asarray(ext_pu), cal
        )
        dec = routed["decision"]
        fold_results.append(
            {
                "ckpt": cp.name,
                "fold_id": fid,
                "n_ext_recs": len(ext_sm),
                "unseen_auroc": compute_auroc(np.asarray(km_scores), np.asarray(ext_sm)),
                "unseen_tur95": compute_tur_at_tkr(np.asarray(km_scores), np.asarray(ext_sm), 0.95),
                "unseen_model_reject_rate": float(np.mean(dec == DECISION_UNKNOWN_MODEL)),
                "authorized_penetration_rate": float(np.mean(dec == DECISION_AUTHORIZED_UNIT)),
            }
        )

    return {
        "n_ckpts": len(fold_results),
        "mean_unseen_auroc": float(np.mean([r["unseen_auroc"] for r in fold_results])),
        "mean_unseen_tur95": float(np.mean([r["unseen_tur95"] for r in fold_results])),
        "mean_reject_rate": float(np.mean([r["unseen_model_reject_rate"] for r in fold_results])),
        "mean_penetration_rate": float(np.mean([r["authorized_penetration_rate"] for r in fold_results])),
        "per_ckpt": fold_results,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="OrthoHier-OSR Unified Multi-Dataset Runner (P2-E2..E6)")
    ap.add_argument("--task", required=True, choices=["p2_e2", "p2_e3", "p2_e3_cross", "p2_e4_in2in", "p2_e4_in2out", "p2_e5", "p2_e6_ablation"])
    ap.add_argument("--paths", default=str(REPO_ROOT / "configs" / "paths_server.yaml"))
    ap.add_argument("--cfg", default=str(REPO_ROOT / "configs" / "default.yaml"))
    ap.add_argument("--methods", nargs="+", default=list(ALL_METHODS))
    ap.add_argument("--ablation", default="none")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 102, 202])
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.paths, "r", encoding="utf-8") as f:
        paths_cfg = yaml.safe_load(f)
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = apply_ablation(yaml.safe_load(f), args.ablation)
    if args.steps > 0:
        cfg["train"]["steps"] = int(args.steps)
        cfg["calibration"]["inner_cal_steps"] = max(20, int(args.steps) // 3)

    cache_root = Path(paths_cfg["cache_root"])
    log_root = Path(paths_cfg["log_root"]) / f"{args.task}_{args.ablation}"
    ckpt_root = Path(paths_cfg["ckpt_root"]) / f"{args.task}_{args.ablation}"
    table_root = Path(paths_cfg["results_root"]) / "tables"
    log_root.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    table_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # External cross-dataset unseen-model evaluations (P2-E3 cross & P2-E5 Tampere)
    if args.task in ("p2_e3_cross", "p2_e5"):
        r2_ckpt_dir = Path(paths_cfg["ckpt_root"]) / "p2_e1_gate"
        ckpts = sorted(r2_ckpt_dir.glob("orthohier_osr_*.pt"))
        assert ckpts, f"No frozen DRFF-R2 OrthoHier-OSR checkpoints found in {r2_ckpt_dir}"
        with open(cache_root / "splits" / "drff_r2_5fold.json", "r", encoding="utf-8") as f:
            r2_splits = json.load(f)
        ext_dir = cache_root / ("drff_r1" if args.task == "p2_e3_cross" else "tampere")
        flt = "is_r1_unique_model" if args.task == "p2_e3_cross" else ""
        res = eval_external_unseen_models(ckpts, cfg, cache_root / "drff_r2", r2_splits, ext_dir, flt, device)
        out_p = table_root / f"{args.task}_results.json"
        with open(out_p, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2, ensure_ascii=False)
        print(json.dumps(res, indent=2, ensure_ascii=False), flush=True)
        return

    task_map = {
        "p2_e2": ("drff_r2", "drff_r2_5fold.json"),
        "p2_e6_ablation": ("drff_r2", "drff_r2_5fold.json"),
        "p2_e3": ("drff_r1", "drff_r1_5fold.json"),
        "p2_e4_in2in": ("dronerfb_dir", "dronerfb_dir_in2in_5fold.json"),
        "p2_e4_in2out": ("dronerfb_dir", "dronerfb_dir_in2out_5fold.json"),
    }
    ds_name, split_fn = task_map[args.task]
    cache_dir = cache_root / ds_name
    manifest_df = pd.read_csv(cache_dir / "manifest.csv", encoding="utf-8")
    with open(cache_root / "splits" / split_fn, "r", encoding="utf-8") as f:
        split_bundle = json.load(f)

    guard = SealedGuard(task_name=f"{args.task}_{args.ablation}")
    validate_split_invariants(split_bundle, manifest_df, guard=guard)
    guard.assert_clean()

    bank = RecordingBank(cache_dir, manifest_df)
    summary_by_method = {}
    t0 = time.time()

    for method in args.methods:
        preds: List[Dict[str, object]] = []
        for fid in args.folds:
            fspec = split_bundle["folds"][f"fold_{fid}"]
            for seed in args.seeds:
                ckpt_p = ckpt_root / f"{method}_fold{fid}_seed{seed}.pt" if method == "orthohier_osr" else None
                res = run_single_fold(method, cfg, bank, fspec, seed, device, save_ckpt_path=ckpt_p)
                preds.extend(res["predictions"])
                m_out = res["metrics"]
                print(
                    f"[{args.task}/{args.ablation} | {method:14s} | F{fid} S{seed}] "
                    f"Known={m_out['known_unit_acc']:.3f} RogueAUC={m_out['rogue_unit_auroc']:.3f} "
                    f"UnseenAUC={m_out['unseen_model_auroc']:.3f} H={m_out['joint_h_score']:.3f}",
                    flush=True,
                )
        with open(log_root / f"preds_{method}.json", "w", encoding="utf-8") as f:
            json.dump(preds, f, indent=2, ensure_ascii=False)
        summary_by_method[method] = hierarchical_unit_cluster_bootstrap(
            preds,
            metric_keys=REPORT_KEYS,
            n_resamples=int(cfg["eval"]["bootstrap_resamples"]),
            seed=int(cfg["eval"]["bootstrap_seed"]),
        )

    out_json = table_root / f"{args.task}_{args.ablation}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "task": args.task,
                "ablation": args.ablation,
                "dataset": ds_name,
                "split_sha256": split_bundle.get("split_sha256", ""),
                "elapsed_sec": round(time.time() - t0, 1),
                "summary_by_method": summary_by_method,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"[{args.task}] Complete -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
