"""P2-E6: Causal Physical Disentanglement Probe on AirID_GENESYS.

Evaluates a frozen OrthoHier-OSR model on over-the-air DJI M100 + B200mini IQ signals
with ground-truth injected amplitude (dB) and phase (deg) I/Q imbalance.
Uses scenario-grouped cross-validated Ridge linear probes to prove:
  - R^2(z_h^perp -> injected I/Q imbalance) is HIGH (captures genuine hardware impairment)
  - R^2(z_p      -> injected I/Q imbalance) is NEAR ZERO (protocol branch is hardware-invariant)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine import RecordingBank
from src.models.baselines import build_method


def _ridge_group_cv_r2(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float = 1.0) -> float:
    """GroupKFold-style leave-one-scenario-out Ridge regression R^2 (no sklearn dependency required)."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description="P2-E6 AirID Physical Orthogonal Disentanglement Probe")
    ap.add_argument("--ckpt", required=True, help="Frozen OrthoHier-OSR checkpoint path")
    ap.add_argument("--paths", default=str(REPO_ROOT / "configs" / "paths_server.yaml"))
    ap.add_argument("--cfg", default=str(REPO_ROOT / "configs" / "default.yaml"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    with open(args.paths, "r", encoding="utf-8") as f:
        paths_cfg = yaml.safe_load(f)
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device)
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_method(
        method_name="orthohier_osr",
        cfg=cfg,
        num_models=len(blob["known_models"]),
        num_units=len(blob["known_units"]),
        unit_to_model=blob["unit_to_model"],
    ).to(device)
    model.load_state_dict(blob["state_dict"])
    model.eval()

    airid_dir = Path(paths_cfg["cache_root"]) / "airid"
    df = pd.read_csv(airid_dir / "manifest.csv", encoding="utf-8")
    bank = RecordingBank(airid_dir, df)
    n_win_eval = int(cfg["data"]["n_win_eval"])

    z_p_list, z_h_list, z_hp_list = [], [], []
    amps, phases, scenarios = [], [], []
    for _, row in df.iterrows():
        w = torch.from_numpy(bank.get_windows(str(row["rec_id"]), max_windows=n_win_eval)).to(device)
        sc = model.score_recording(w)
        z_p_list.append(sc["z_p"])
        z_h_list.append(sc["z_h"])
        z_hp_list.append(sc["z_h_perp_pred"])
        amps.append(float(row["amp_db"]))
        phases.append(float(row["phase_deg"]))
        scenarios.append(str(row["scenario"]))

    Zp = np.stack(z_p_list)
    Zh = np.stack(z_h_list)
    Zhp = np.stack(z_hp_list)
    y_amp = np.asarray(amps, dtype=np.float64)
    y_ph = np.asarray(phases, dtype=np.float64)
    grps = np.asarray(scenarios)

    report = {
        "ckpt": str(args.ckpt),
        "n_airid_recordings": int(len(df)),
        "n_scenarios": int(len(set(scenarios))),
        "probe_amp_db_r2": {
            "z_p_protocol": _ridge_group_cv_r2(Zp, y_amp, grps),
            "z_h_raw_hw": _ridge_group_cv_r2(Zh, y_amp, grps),
            "z_h_perp_ortho_hw": _ridge_group_cv_r2(Zhp, y_amp, grps),
        },
        "probe_phase_deg_r2": {
            "z_p_protocol": _ridge_group_cv_r2(Zp, y_ph, grps),
            "z_h_raw_hw": _ridge_group_cv_r2(Zh, y_ph, grps),
            "z_h_perp_ortho_hw": _ridge_group_cv_r2(Zhp, y_ph, grps),
        },
    }
    out_dir = Path(paths_cfg["results_root"]) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "p2_e6_airid_disentangle.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
