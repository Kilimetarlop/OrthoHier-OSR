"""Unified Frozen-Checkpoint Cross-Condition, Cross-Dataset, Cross-Brand & AirID Causal Evaluator.

Covers 4 evaluation suites using strictly frozen DRFF-R2 v4 checkpoints (zero retraining / zero leakage):
  1. P2-E2-ds4    : DRFF-R2 dataset4 Dual-Frequency stress test (cross-mode hover -> dual-freq!)
  2. P2-E3-cross  : DRFF-R2 -> DRFF-R1 unique 3 unseen models (mavic_air, mavic_mini, mini_se ONLY)
  3. P2-E5-tampere: DRFF-R2 -> Tampere_Drone_RF cross-brand unseen models (all 10 + non-DJI 3 brands)
  4. P2-E6-airid  : AirID_GENESYS causal physical disentanglement probe across ALL frozen checkpoints
                    (leave-one-scenario-out Ridge R^2 on amp_db & phase_deg across alpha in {0.1, 1, 10})
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine import RecordingBank
from src.metrics import (
    compute_auroc,
    compute_multigran_metrics,
    compute_tur_at_tkr,
    hierarchical_unit_cluster_bootstrap,
)
from src.models.baselines import FlatUnitOSRBaseline, NaiveCascadeBaseline, NaiveCascadePlusBaseline, build_method
from src.models.orthohier_osr import OrthoHierOSR
from src.models.sn_hro import (
    CalibrationState,
    DECISION_AUTHORIZED_UNIT,
    DECISION_UNKNOWN_MODEL,
    route_3way,
)


def _load_frozen_checkpoint(ckpt_path: Path, cfg: dict, device: torch.device) -> Tuple[torch.nn.Module, dict, CalibrationState]:
    import copy
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    eff_cfg = copy.deepcopy(cfg)
    if "model_cfg" in blob:
        eff_cfg["model"] = copy.deepcopy(blob["model_cfg"])
    else:
        # Backward compatibility for pre-v4.1 frozen checkpoints (fixed rank=16, logitnorm)
        eff_cfg.setdefault("model", {})["adaptive_mosd_rank"] = False
        eff_cfg["model"]["mask_single_unit_mosd"] = False
        eff_cfg["model"]["proto_head_mode"] = "logitnorm"
    model = build_method(
        method_name=str(blob["method"]),
        cfg=eff_cfg,
        num_models=len(blob["known_models"]),
        num_units=len(blob["known_units"]),
        unit_to_model=blob["unit_to_model"],
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    if isinstance(model, OrthoHierOSR) and "enrolled_unit_mean" in blob:
        model.head.enroll_gallery(blob["enrolled_unit_mean"], blob.get("enrolled_subcenters"))
    elif isinstance(model, NaiveCascadePlusBaseline) and "enrolled_unit_mean" in blob:
        model.enroll_gallery(blob["enrolled_unit_mean"], blob.get("enrolled_subcenters"))
    elif isinstance(model, FlatUnitOSRBaseline):
        if "unit_centroids" in blob:
            model._unit_centroids = blob["unit_centroids"]
        if "weibull_params" in blob:
            model._weibull_params = blob["weibull_params"]
        if "score_mu" in blob:
            model._score_mu = float(blob["score_mu"])
            model._score_sd = float(blob["score_sd"])
    elif isinstance(model, NaiveCascadeBaseline) and "unit_centroids" in blob:
        model._unit_centroids = blob["unit_centroids"]
    model.eval()

    cd = blob["calibration"]
    cal = CalibrationState(
        tau_model=float(cd["tau_model"]),
        tau_model_tkr95=float(cd["tau_model_tkr95"]),
        tau_unit_by_model={int(k): float(v) for k, v in cd["tau_unit_by_model"].items()},
    )
    return model, blob, cal


def eval_ds4_dual_freq(
    ckpt_paths: List[Path],
    cfg: dict,
    r2_cache_dir: Path,
    r2_splits: dict,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate frozen ds3-trained checkpoints on DRFF-R2 dataset4 dual-frequency recordings."""
    man = pd.read_csv(r2_cache_dir / "manifest.csv", encoding="utf-8")
    ds4_df = man[man["subset"] == "ds4"].copy()
    bank = RecordingBank(r2_cache_dir, man)
    n_win = int(cfg["data"]["n_win_eval"])

    all_preds: List[dict] = []
    for cp in ckpt_paths:
        model, blob, cal = _load_frozen_checkpoint(cp, cfg, device)
        fid = int(blob["fold_id"])
        seed = int(blob["seed"])
        method = str(blob["method"])
        known_models = list(blob["known_models"])
        known_units = list(blob["known_units"])
        km_set = set(known_models)
        ku_set = set(known_units)

        raw = []
        for _, row in ds4_df.iterrows():
            rid = str(row["rec_id"])
            mod = str(row["model"])
            unit = str(row["unit"])
            if unit in ku_set:
                role = "authorized"
            elif mod in km_set:
                role = "rogue"
            else:
                role = "unseen_model"
            w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win)).to(device)
            sc = model.score_recording(w)
            raw.append(
                {
                    "rec_id": rid,
                    "fold_id": fid,
                    "seed": seed,
                    "method": method,
                    "true_role": role,
                    "true_model": mod,
                    "true_unit": unit,
                    "acquisition_group": str(row["acquisition_group"]),
                    "s_model": float(sc["s_model"]),
                    "s_unit": float(sc["s_unit"]),
                    "pred_model_idx": int(sc["pred_model"]),
                    "pred_unit_idx": int(sc["pred_unit"]),
                    "pred_model": known_models[int(sc["pred_model"])],
                    "pred_unit": known_units[int(sc["pred_unit"])],
                }
            )
        routed = route_3way(
            np.array([r["s_model"] for r in raw]),
            np.array([r["s_unit"] for r in raw]),
            np.array([r["pred_model_idx"] for r in raw]),
            np.array([r["pred_unit_idx"] for r in raw]),
            cal=cal,
        )
        for i, r in enumerate(raw):
            r["decision_3way"] = int(routed["decision"][i])
            fm_i, fu_i = int(routed["final_model"][i]), int(routed["final_unit"][i])
            r["final_model"] = known_models[fm_i] if fm_i >= 0 else "__UNKNOWN_MODEL__"
            r["final_unit"] = known_units[fu_i] if fu_i >= 0 else "__REJECTED__"
        all_preds.extend(raw)

    keys = (
        "known_unit_acc", "known_model_acc", "cross_model_err_rate", "cross_model_err_share",
        "unseen_model_auroc", "rogue_vs_unseen_auroc", "rogue_unit_auroc", "rogue_unit_oscr",
        "auth_correct_accept_rate", "rogue_reject_rate", "rogue_false_accept_rate",
        "unseen_reject_rate", "joint_h_score", "strict_3way_h_score", "three_way_macro_f1",
    )
    boot = hierarchical_unit_cluster_bootstrap(all_preds, metric_keys=keys, n_resamples=1000, seed=2026)
    return {
        "n_ckpts": len(ckpt_paths),
        "n_ds4_recs_per_fold": int(len(ds4_df)),
        "pooled_metrics": compute_multigran_metrics(all_preds),
        "bootstrap_95ci": boot,
    }


def eval_external_unseen(
    ckpt_paths: List[Path],
    cfg: dict,
    src_cache_dir: Path,
    src_splits: dict,
    ext_cache_dir: Path,
    ext_filter_fn=None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, object]:
    """Evaluate frozen DRFF-R2 checkpoints against external unseen-model datasets (R1 unique 3 or Tampere)."""
    src_man = pd.read_csv(src_cache_dir / "manifest.csv", encoding="utf-8")
    ext_man = pd.read_csv(ext_cache_dir / "manifest.csv", encoding="utf-8")
    if ext_filter_fn is not None:
        ext_man = ext_filter_fn(ext_man).copy()

    src_bank = RecordingBank(src_cache_dir, src_man)
    ext_bank = RecordingBank(ext_cache_dir, ext_man)
    n_win = int(cfg["data"]["n_win_eval"])

    per_ckpt = []
    for cp in ckpt_paths:
        model, blob, cal = _load_frozen_checkpoint(cp, cfg, device)
        fid = int(blob["fold_id"])
        fspec = src_splits["folds"][f"fold_{fid}"]

        auth_sm, rog_sm = [], []
        for rid in fspec["test_known_recs"]:
            w = torch.from_numpy(src_bank.get_windows(rid, max_windows=n_win)).to(device)
            auth_sm.append(float(model.score_recording(w)["s_model"]))
        for rid in fspec["test_rogue_recs"]:
            w = torch.from_numpy(src_bank.get_windows(rid, max_windows=n_win)).to(device)
            rog_sm.append(float(model.score_recording(w)["s_model"]))

        ext_sm, ext_su, ext_pm, ext_pu = [], [], [], []
        for rid in ext_man["rec_id"].tolist():
            w = torch.from_numpy(ext_bank.get_windows(rid, max_windows=n_win)).to(device)
            sc = model.score_recording(w)
            ext_sm.append(float(sc["s_model"]))
            ext_su.append(float(sc["s_unit"]))
            ext_pm.append(int(sc["pred_model"]))
            ext_pu.append(int(sc["pred_unit"]))

        routed = route_3way(
            np.asarray(ext_sm), np.asarray(ext_su), np.asarray(ext_pm), np.asarray(ext_pu), cal
        )
        dec = routed["decision"]
        km_all = np.asarray(auth_sm + rog_sm, dtype=np.float64)
        au_arr = np.asarray(auth_sm, dtype=np.float64)
        ext_arr = np.asarray(ext_sm, dtype=np.float64)
        per_ckpt.append(
            {
                "ckpt": cp.name,
                "fold_id": fid,
                "seed": int(blob["seed"]),
                "n_ext_recs": len(ext_sm),
                "auroc_knownmod_vs_ext": compute_auroc(km_all, ext_arr),
                "auroc_auth_vs_ext": compute_auroc(au_arr, ext_arr),
                "tur95_knownmod_vs_ext": compute_tur_at_tkr(km_all, ext_arr, 0.95),
                "unseen_model_reject_rate": float(np.mean(dec == DECISION_UNKNOWN_MODEL)),
                "any_reject_rate": float(np.mean(dec != DECISION_AUTHORIZED_UNIT)),
                "auth_penetration_rate": float(np.mean(dec == DECISION_AUTHORIZED_UNIT)),
            }
        )

    def _agg(k: str) -> Dict[str, float]:
        vals = [r[k] for r in per_ckpt]
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    return {
        "n_ckpts": len(per_ckpt),
        "n_ext_recs": int(len(ext_man)),
        "ext_models": sorted(ext_man["model"].astype(str).unique().tolist()),
        "auroc_knownmod_vs_ext": _agg("auroc_knownmod_vs_ext"),
        "auroc_auth_vs_ext": _agg("auroc_auth_vs_ext"),
        "tur95_knownmod_vs_ext": _agg("tur95_knownmod_vs_ext"),
        "unseen_model_reject_rate": _agg("unseen_model_reject_rate"),
        "any_reject_rate": _agg("any_reject_rate"),
        "auth_penetration_rate": _agg("auth_penetration_rate"),
        "per_ckpt": per_ckpt,
    }


def _ridge_group_cv_r2(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float = 1.0) -> float:
    uniq_g = sorted(set(groups.tolist()))
    if len(uniq_g) < 2 or float(np.std(y)) < 1e-8:
        return float("nan")
    preds = np.zeros_like(y, dtype=np.float64)
    d = X.shape[1]
    eye = np.eye(d, dtype=np.float64)
    for g in uniq_g:
        te = groups == g
        tr = ~te
        X_tr, y_tr = X[tr].astype(np.float64), y[tr].astype(np.float64)
        X_te = X[te].astype(np.float64)
        mu_x = X_tr.mean(axis=0, keepdims=True)
        mu_y = y_tr.mean()
        Xc = X_tr - mu_x
        w = np.linalg.solve(Xc.T @ Xc + alpha * eye, Xc.T @ (y_tr - mu_y))
        preds[te] = (X_te - mu_x) @ w + mu_y
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def eval_airid_probe_multi(
    ckpt_paths: List[Path],
    cfg: dict,
    airid_cache_dir: Path,
    device: torch.device,
) -> Dict[str, object]:
    """Leave-one-scenario-out Ridge R^2 physical disentanglement probe across ALL frozen checkpoints."""
    df = pd.read_csv(airid_cache_dir / "manifest.csv", encoding="utf-8")
    bank = RecordingBank(airid_cache_dir, df)
    n_win = int(cfg["data"]["n_win_eval"])
    y_amp = df["amp_db"].astype(np.float64).to_numpy()
    y_ph = df["phase_deg"].astype(np.float64).to_numpy()
    grps = df["scenario"].astype(str).to_numpy()

    alphas = (0.1, 1.0, 10.0)
    per_ckpt = []
    for cp in ckpt_paths:
        model, blob, _ = _load_frozen_checkpoint(cp, cfg, device)
        zps, zhs, zhps = [], [], []
        for rid in df["rec_id"].tolist():
            w = torch.from_numpy(bank.get_windows(str(rid), max_windows=n_win)).to(device)
            sc = model.score_recording(w)
            zps.append(sc["z_p"])
            zhs.append(sc["z_h"])
            zhps.append(sc.get("z_h_perp_pred", sc["z_h"]))
        Zp, Zh, Zhp = np.stack(zps), np.stack(zhs), np.stack(zhps)
        row = {"ckpt": cp.name, "fold_id": int(blob["fold_id"]), "seed": int(blob["seed"])}
        for a in alphas:
            tag = f"a{a}"
            row[f"amp_zp_{tag}"] = _ridge_group_cv_r2(Zp, y_amp, grps, alpha=a)
            row[f"amp_zh_{tag}"] = _ridge_group_cv_r2(Zh, y_amp, grps, alpha=a)
            row[f"amp_zhp_{tag}"] = _ridge_group_cv_r2(Zhp, y_amp, grps, alpha=a)
            row[f"ph_zp_{tag}"] = _ridge_group_cv_r2(Zp, y_ph, grps, alpha=a)
            row[f"ph_zh_{tag}"] = _ridge_group_cv_r2(Zh, y_ph, grps, alpha=a)
            row[f"ph_zhp_{tag}"] = _ridge_group_cv_r2(Zhp, y_ph, grps, alpha=a)
        per_ckpt.append(row)

    summary = {"n_ckpts": len(per_ckpt), "n_airid_recs": int(len(df)), "n_scenarios": int(len(set(grps)))}
    for a in alphas:
        tag = f"a{a}"
        summary[f"alpha_{a}"] = {
            k: {"mean": float(np.mean([r[k] for r in per_ckpt])), "std": float(np.std([r[k] for r in per_ckpt]))}
            for k in (f"amp_zp_{tag}", f"amp_zh_{tag}", f"amp_zhp_{tag}", f"ph_zp_{tag}", f"ph_zh_{tag}", f"ph_zhp_{tag}")
        }
    summary["per_ckpt"] = per_ckpt
    return summary


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Evaluate frozen DRFF-R2 checkpoints on ds4, R1-cross, Tampere, AirID")
    ap.add_argument("--paths", default=str(REPO_ROOT / "configs" / "paths_server.yaml"))
    ap.add_argument("--cfg", default=str(REPO_ROOT / "configs" / "default.yaml"))
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--methods", nargs="+", default=["orthohier_osr", "naive_cascade_plus"])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths_cfg = yaml.safe_load(open(args.paths, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.cfg, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_root = Path(paths_cfg["cache_root"])
    ckpt_dir = Path(args.ckpt_dir)
    r2_splits = json.loads((cache_root / "splits" / "drff_r2_5fold.json").read_text(encoding="utf-8"))

    report: Dict[str, object] = {"ckpt_dir": str(ckpt_dir), "methods": {}}
    for m in args.methods:
        ckpts = sorted(ckpt_dir.glob(f"{m}_fold*_seed*.pt"))
        if not ckpts:
            print(f"[WARN] No checkpoints found for {m} in {ckpt_dir}", flush=True)
            continue
        m_rep: Dict[str, object] = {}
        print(f"=== Evaluating {m} ({len(ckpts)} frozen checkpoints) ===", flush=True)
        # 1. P2-E2-ds4 dual-frequency
        m_rep["p2_e2_ds4"] = eval_ds4_dual_freq(ckpts, cfg, cache_root / "drff_r2", r2_splits, device)
        pm_ds4 = m_rep["p2_e2_ds4"]["pooled_metrics"]
        print(
            f"  [ds4] Known={pm_ds4['known_unit_acc']:.4f} XMod={pm_ds4['cross_model_err_rate']:.4f} "
            f"RogAUC={pm_ds4['rogue_unit_auroc']:.4f} UnsAUC={pm_ds4['unseen_model_auroc']:.4f} "
            f"H={pm_ds4['joint_h_score']:.4f} StrictH={pm_ds4['strict_3way_h_score']:.4f}",
            flush=True,
        )
        # 2. P2-E3-cross: R2 -> R1 unique 3 models ONLY
        if (cache_root / "drff_r1" / "manifest.csv").exists():
            m_rep["p2_e3_r2_to_r1_unique3"] = eval_external_unseen(
                ckpts, cfg, cache_root / "drff_r2", r2_splits, cache_root / "drff_r1",
                ext_filter_fn=lambda df: df[df["is_r1_unique_model"].astype(str).str.lower() == "true"],
                device=device,
            )
            r1x = m_rep["p2_e3_r2_to_r1_unique3"]
            print(
                f"  [R2->R1 unique3] AUROC(KM)={r1x['auroc_knownmod_vs_ext']['mean']:.4f}+-{r1x['auroc_knownmod_vs_ext']['std']:.4f} "
                f"AUROC(Auth)={r1x['auroc_auth_vs_ext']['mean']:.4f} Rej={r1x['unseen_model_reject_rate']['mean']:.4f} Pen={r1x['auth_penetration_rate']['mean']:.4f}",
                flush=True,
            )
        # 3. P2-E5: Tampere all 10 & non-DJI cross-brand ONLY (Parrot / Yuneec)
        if (cache_root / "tampere" / "manifest.csv").exists():
            m_rep["p2_e5_tampere_all"] = eval_external_unseen(
                ckpts, cfg, cache_root / "drff_r2", r2_splits, cache_root / "tampere",
                ext_filter_fn=None, device=device,
            )
            m_rep["p2_e5_tampere_nondji"] = eval_external_unseen(
                ckpts, cfg, cache_root / "drff_r2", r2_splits, cache_root / "tampere",
                ext_filter_fn=lambda df: df[~df["model"].astype(str).str.lower().str.contains("dji|mavic|phantom|inspire|mini|spark|air")],
                device=device,
            )
            ta = m_rep["p2_e5_tampere_all"]
            tn = m_rep["p2_e5_tampere_nondji"]
            print(
                f"  [Tampere All] AUROC(KM)={ta['auroc_knownmod_vs_ext']['mean']:.4f} Rej={ta['unseen_model_reject_rate']['mean']:.4f} Pen={ta['auth_penetration_rate']['mean']:.4f}",
                flush=True,
            )
            print(
                f"  [Tampere Non-DJI] AUROC(KM)={tn['auroc_knownmod_vs_ext']['mean']:.4f} Rej={tn['unseen_model_reject_rate']['mean']:.4f} Pen={tn['auth_penetration_rate']['mean']:.4f} models={tn['ext_models']}",
                flush=True,
            )
        # 4. P2-E6: AirID physical disentanglement probe across all frozen ckpts
        if (cache_root / "airid" / "manifest.csv").exists() and m in ("orthohier_osr", "naive_cascade_plus"):
            m_rep["p2_e6_airid"] = eval_airid_probe_multi(ckpts, cfg, cache_root / "airid", device)
            a1 = m_rep["p2_e6_airid"]["alpha_1.0"]
            print(
                f"  [AirID a=1.0] amp R2: zp={a1['amp_zp_a1.0']['mean']:.4f} zh={a1['amp_zh_a1.0']['mean']:.4f} zhp={a1['amp_zhp_a1.0']['mean']:.4f} | "
                f"ph R2: zp={a1['ph_zp_a1.0']['mean']:.4f} zh={a1['ph_zh_a1.0']['mean']:.4f} zhp={a1['ph_zhp_a1.0']['mean']:.4f}",
                flush=True,
            )
        report["methods"][m] = m_rep

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] Saved cross-dataset & AirID evaluation -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
