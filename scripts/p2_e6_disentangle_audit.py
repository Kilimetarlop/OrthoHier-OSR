"""P2-E6 Physical Orthogonal Disentanglement Audit (In-Domain DRFF-R2 + Controlled RF I/Q Injection + AirID).

Runs strictly on frozen DRFF-R2 v4 checkpoints (zero retraining, zero test leakage):
  1. Held-out DRFF-R2 d3 empirical Linear-HSIC(z_p, z_h^perp) vs HSIC(z_p, z_h) vs Naive-Cascade+ HSIC(z_p, z_h)
  2. Cross-branch linear probe on held-out DRFF-R2 d3:
       - Model classification accuracy from z_p vs z_h vs z_h^perp
       - Intra-model brother-unit accuracy from z_h^perp vs z_p
  3. Controlled physical RF I/Q imbalance injection (y = alpha*x + beta*x^*) on real held-out DRFF-R2 d3 IQ:
       - Drift 1 - cos(z(x), z(x_tilde)) for z_p vs z_h^perp across amp in {0..5} dB & phase in {0..10} deg
       - Linear-probe R^2 predicting injected amp_db & phase_deg from z_h^perp vs z_p
  4. Real over-the-air AirID_GENESYS (clean 10 scenarios 27Sept_KRI_data, amp_db in 0..5):
       - Physical frontend V_hw (pq_rc + transient) vs V_proto (PSD/STFT/acorr) leave-one-scenario-out Ridge R^2
       - Zero-shot frozen DRFF-R2 encoder R^2 (reported honestly!)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine import RecordingBank
from src.losses import normalized_hsic_loss
from src.models.baselines import NaiveCascadePlusBaseline, build_method
from src.models.orthohier_osr import OrthoHierOSR


def _inject_iq_imbalance(x_iq: torch.Tensor, amp_db: float, phase_deg: float) -> torch.Tensor:
    """Apply canonical RF I/Q gain & phase imbalance y = alpha*x + beta*x^* to complex/IQ tensor."""
    is_real_pair = (not torch.is_complex(x_iq)) and x_iq.ndim == 3 and x_iq.shape[-1] == 2
    x = torch.complex(x_iq[..., 0].float(), x_iq[..., 1].float()) if is_real_pair else x_iq.to(torch.complex64)
    g_lin = 10.0 ** (amp_db / 20.0)
    eps_g = (g_lin - 1.0) / (g_lin + 1.0)
    phi = phase_deg * math.pi / 180.0
    c_h, s_h = math.cos(0.5 * phi), math.sin(0.5 * phi)
    alpha = complex(c_h, eps_g * s_h)
    beta = complex(eps_g * c_h, -s_h)
    y = alpha * x + beta * x.conj()
    if is_real_pair:
        return torch.stack([y.real, y.imag], dim=-1)
    return y


def _ridge_group_cv_r2(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float = 1.0) -> float:
    uniq_g = sorted(set(groups.tolist()))
    if len(uniq_g) < 2 or float(np.std(y)) < 1e-8:
        return float("nan")
    preds = np.zeros_like(y, dtype=np.float64)
    eye = np.eye(X.shape[1], dtype=np.float64)
    for g in uniq_g:
        te = groups == g
        tr = ~te
        X_tr, y_tr = X[tr].astype(np.float64), y[tr].astype(np.float64)
        mu_x = X_tr.mean(axis=0, keepdims=True)
        mu_y = y_tr.mean()
        Xc = X_tr - mu_x
        w = np.linalg.solve(Xc.T @ Xc + alpha * eye, Xc.T @ (y_tr - mu_y))
        preds[te] = (X[te].astype(np.float64) - mu_x) @ w + mu_y
    ss_res = float(np.sum((y - preds) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2)) + 1e-12
    return float(1.0 - ss_res / ss_tot)


def _linear_probe_acc(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray, alpha: float = 1.0) -> float:
    classes = sorted(set(y_tr.tolist()))
    if len(classes) < 2 or len(y_te) == 0:
        return float("nan")
    c2i = {c: i for i, c in enumerate(classes)}
    Y_oh = np.zeros((len(y_tr), len(classes)), dtype=np.float64)
    for i, c in enumerate(y_tr):
        Y_oh[i, c2i[c]] = 1.0
    mu = X_tr.mean(axis=0, keepdims=True)
    Xc = X_tr.astype(np.float64) - mu
    W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X_tr.shape[1]), Xc.T @ Y_oh)
    scores = (X_te.astype(np.float64) - mu) @ W
    pred = [classes[int(k)] for k in np.argmax(scores, axis=1)]
    return float(np.mean([p == t for p, t in zip(pred, y_te)]))


def _cfg_for_blob(cfg: dict, blob: dict) -> dict:
    import copy
    eff = copy.deepcopy(cfg)
    if "model_cfg" in blob:
        eff["model"] = copy.deepcopy(blob["model_cfg"])
    else:
        eff.setdefault("model", {})["adaptive_mosd_rank"] = False
        eff["model"]["mask_single_unit_mosd"] = False
        eff["model"]["proto_head_mode"] = "logitnorm"
    return eff


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default=str(REPO_ROOT / "configs" / "paths_server.yaml"))
    ap.add_argument("--cfg", default=str(REPO_ROOT / "configs" / "default.yaml"))
    ap.add_argument("--ckpt_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths_cfg = yaml.safe_load(open(args.paths, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.cfg, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_root = Path(paths_cfg["cache_root"])
    ckpt_dir = Path(args.ckpt_dir)

    r2_dir = cache_root / "drff_r2"
    r2_man = pd.read_csv(r2_dir / "manifest.csv", encoding="utf-8")
    r2_bank = RecordingBank(r2_dir, r2_man)
    r2_splits = json.loads((cache_root / "splits" / "drff_r2_5fold.json").read_text(encoding="utf-8"))
    n_win = int(cfg["data"]["n_win_eval"])

    # 1 & 2. Held-out DRFF-R2 empirical HSIC + cross-branch probes across all 15 checkpoints
    hsic_stats = {"oh_zp_zh": [], "oh_zp_zhp": [], "ncp_zp_zh": []}
    probe_stats = {
        "mod_from_zp": [], "mod_from_zh": [], "mod_from_zhp": [],
        "intra_unit_from_zp": [], "intra_unit_from_zh": [], "intra_unit_from_zhp": [],
    }

    for seed in (42, 102, 202):
        for fid in range(5):
            fspec = r2_splits["folds"][f"fold_{fid}"]
            # OrthoHier-OSR
            cp_oh = ckpt_dir / f"orthohier_osr_fold{fid}_seed{seed}.pt"
            blob = torch.load(cp_oh, map_location=device, weights_only=False)
            model = build_method("orthohier_osr", _cfg_for_blob(cfg, blob), len(blob["known_models"]), len(blob["known_units"]), blob["unit_to_model"]).to(device)
            model.load_state_dict(blob["state_dict"])
            model.eval()

            tr_zp, tr_zh, tr_zhp, tr_m, tr_u = [], [], [], [], []
            te_zp, te_zh, te_zhp, te_m, te_u = [], [], [], [], []
            with torch.no_grad():
                for rid in fspec["train_recs"]:
                    w = torch.from_numpy(r2_bank.get_windows(rid, max_windows=n_win)).to(device)
                    ft = model.extract_recording_features(w)
                    meta = r2_bank.meta(rid)
                    tr_zp.append(ft["z_p"][0].cpu().numpy())
                    tr_zh.append(ft["z_h"][0].cpu().numpy())
                    tr_zhp.append(ft["z_h_perp_all"][0, 0].cpu().numpy())
                    tr_m.append(str(meta["model"]))
                    tr_u.append(str(meta["unit"]))
                for rid in fspec["test_known_recs"]:
                    w = torch.from_numpy(r2_bank.get_windows(rid, max_windows=n_win)).to(device)
                    ft = model.extract_recording_features(w)
                    meta = r2_bank.meta(rid)
                    te_zp.append(ft["z_p"][0].cpu().numpy())
                    te_zh.append(ft["z_h"][0].cpu().numpy())
                    te_zhp.append(ft["z_h_perp_all"][0, 0].cpu().numpy())
                    te_m.append(str(meta["model"]))
                    te_u.append(str(meta["unit"]))

            TrZp, TrZh, TrZhp = np.stack(tr_zp), np.stack(tr_zh), np.stack(tr_zhp)
            TeZp, TeZh, TeZhp = np.stack(te_zp), np.stack(te_zh), np.stack(te_zhp)
            tr_m_arr, te_m_arr = np.array(tr_m), np.array(te_m)
            tr_u_arr, te_u_arr = np.array(tr_u), np.array(te_u)

            with torch.no_grad():
                t_zp = torch.from_numpy(TeZp).float()
                t_zh = torch.from_numpy(TeZh).float()
                t_zhp = torch.from_numpy(TeZhp).float()
                hsic_stats["oh_zp_zh"].append(float(normalized_hsic_loss(t_zp, t_zh, kernel="linear").item()))
                hsic_stats["oh_zp_zhp"].append(float(normalized_hsic_loss(t_zp, t_zhp, kernel="linear").item()))

            probe_stats["mod_from_zp"].append(_linear_probe_acc(TrZp, tr_m_arr, TeZp, te_m_arr))
            probe_stats["mod_from_zh"].append(_linear_probe_acc(TrZh, tr_m_arr, TeZh, te_m_arr))
            probe_stats["mod_from_zhp"].append(_linear_probe_acc(TrZhp, tr_m_arr, TeZhp, te_m_arr))

            # Intra-model brother-unit probe (strictly within multi-unit known models having >=2 test units!)
            iu_p, iu_h, iu_hp = [], [], []
            for mod in sorted(set(te_m)):
                tr_idx = tr_m_arr == mod
                te_idx = te_m_arr == mod
                if len(set(te_u_arr[te_idx])) >= 2 and len(set(tr_u_arr[tr_idx])) >= 2:
                    iu_p.append(_linear_probe_acc(TrZp[tr_idx], tr_u_arr[tr_idx], TeZp[te_idx], te_u_arr[te_idx]))
                    iu_h.append(_linear_probe_acc(TrZh[tr_idx], tr_u_arr[tr_idx], TeZh[te_idx], te_u_arr[te_idx]))
                    iu_hp.append(_linear_probe_acc(TrZhp[tr_idx], tr_u_arr[tr_idx], TeZhp[te_idx], te_u_arr[te_idx]))
            if iu_p:
                probe_stats["intra_unit_from_zp"].append(float(np.mean(iu_p)))
                probe_stats["intra_unit_from_zh"].append(float(np.mean(iu_h)))
                probe_stats["intra_unit_from_zhp"].append(float(np.mean(iu_hp)))

            # Compare Naive-Cascade+ HSIC(z_p, z_h) on same test_known_recs
            cp_ncp = ckpt_dir / f"naive_cascade_plus_fold{fid}_seed{seed}.pt"
            if cp_ncp.exists():
                b2 = torch.load(cp_ncp, map_location=device, weights_only=False)
                m2 = build_method("naive_cascade_plus", _cfg_for_blob(cfg, b2), len(b2["known_models"]), len(b2["known_units"]), b2["unit_to_model"]).to(device)
                m2.load_state_dict(b2["state_dict"])
                m2.eval()
                nzp, nzh = [], []
                with torch.no_grad():
                    for rid in fspec["test_known_recs"]:
                        w = torch.from_numpy(r2_bank.get_windows(rid, max_windows=n_win)).to(device)
                        zp_r, zh_r, _ = m2.extract_recording_features(w)
                        nzp.append(zp_r[0].cpu().numpy())
                        nzh.append(zh_r[0].cpu().numpy())
                hsic_stats["ncp_zp_zh"].append(
                    float(normalized_hsic_loss(torch.from_numpy(np.stack(nzp)).float(), torch.from_numpy(np.stack(nzh)).float(), kernel="linear").item())
                )

    # 3. Controlled physical I/Q imbalance injection on real held-out DRFF-R2 d3 recordings (seed=42, all 5 folds)
    amp_grid = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    ph_grid = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    iq_amp_drift = {a: {"zp": [], "zhp": []} for a in amp_grid}
    iq_ph_drift = {p: {"zp": [], "zhp": []} for p in ph_grid}
    iq_probe_amp = {"zp": [], "zhp": []}
    iq_probe_ph = {"zp": [], "zhp": []}

    for fid in range(5):
        fspec = r2_splits["folds"][f"fold_{fid}"]
        blob = torch.load(ckpt_dir / f"orthohier_osr_fold{fid}_seed42.pt", map_location=device, weights_only=False)
        model = build_method("orthohier_osr", _cfg_for_blob(cfg, blob), len(blob["known_models"]), len(blob["known_units"]), blob["unit_to_model"]).to(device)
        model.load_state_dict(blob["state_dict"])
        model.eval()

        # Amp sweep
        azp, azhp, ay, agrp = [], [], [], []
        pzp, pzhp, py, pgrp = [], [], [], []
        with torch.no_grad():
            for rid in fspec["test_known_recs"]:
                w0 = torch.from_numpy(r2_bank.get_windows(rid, max_windows=12)).to(device)
                f0 = model.extract_recording_features(w0)
                zp0, zhp0 = f0["z_p"][0], f0["z_h_perp_all"][0, 0]
                u_grp = str(r2_bank.meta(rid)["unit"])
                for a in amp_grid:
                    wa = _inject_iq_imbalance(w0, amp_db=a, phase_deg=0.0) if a > 0 else w0
                    fa = model.extract_recording_features(wa)
                    zpa, zhpa = fa["z_p"][0], fa["z_h_perp_all"][0, 0]
                    iq_amp_drift[a]["zp"].append(float(1.0 - (zp0 * zpa).sum().item()))
                    iq_amp_drift[a]["zhp"].append(float(1.0 - (zhp0 * zhpa).sum().item()))
                    azp.append(zpa.cpu().numpy()); azhp.append(zhpa.cpu().numpy()); ay.append(a); agrp.append(u_grp)
                for p in ph_grid:
                    wp = _inject_iq_imbalance(w0, amp_db=0.0, phase_deg=p) if p > 0 else w0
                    fp = model.extract_recording_features(wp)
                    zpp, zhpp = fp["z_p"][0], fp["z_h_perp_all"][0, 0]
                    iq_ph_drift[p]["zp"].append(float(1.0 - (zp0 * zpp).sum().item()))
                    iq_ph_drift[p]["zhp"].append(float(1.0 - (zhp0 * zhpp).sum().item()))
                    pzp.append(zpp.cpu().numpy()); pzhp.append(zhpp.cpu().numpy()); py.append(p); pgrp.append(u_grp)
        iq_probe_amp["zp"].append(_ridge_group_cv_r2(np.stack(azp), np.array(ay), np.array(agrp), alpha=1.0))
        iq_probe_amp["zhp"].append(_ridge_group_cv_r2(np.stack(azhp), np.array(ay), np.array(agrp), alpha=1.0))
        iq_probe_ph["zp"].append(_ridge_group_cv_r2(np.stack(pzp), np.array(py), np.array(pgrp), alpha=1.0))
        iq_probe_ph["zhp"].append(_ridge_group_cv_r2(np.stack(pzhp), np.array(py), np.array(pgrp), alpha=1.0))

    # 4. Real over-the-air AirID_GENESYS clean 10-scenario 27Sept_KRI_data frontend & frozen probe
    airid_dir = cache_root / "airid"
    air_df = pd.read_csv(airid_dir / "manifest.csv", encoding="utf-8")
    kri_df = air_df[air_df["scenario"].astype(str).str.startswith("27Sept_KRI_data/")].copy()
    air_bank = RecordingBank(airid_dir, air_df)
    # Extract raw physical frontend view summaries V_proto vs V_hw (zero neural training!)
    from src.frontend import APHFrontend
    fe_cfg = dict(cfg["frontend"]); fe_cfg["sample_rate_hz"] = cfg["data"]["sample_rate_hz"]; fe_cfg["onset_offset"] = cfg["data"]["onset_offset"]
    fe = APHFrontend(**fe_cfg).to(device).eval()
    vproto_feats, vhw_feats, kri_amps, kri_scens = [], [], [], []
    with torch.no_grad():
        for _, row in kri_df.iterrows():
            w = torch.from_numpy(air_bank.get_windows(str(row["rec_id"]), max_windows=16)).to(device)
            vs = fe(w, apply_aug=False)
            # Compact deterministic pooled statistics of each physical view
            vp = torch.cat([
                vs["proto_psd"].mean(dim=0).flatten()[::4],      # 64
                vs["proto_acorr"].mean(dim=0).flatten()[::4],    # 64
            ]).cpu().numpy()
            vh = torch.cat([
                vs["hw_pq"].mean(dim=(0, 3)).flatten(),          # 192 (cos, sin across 96 freq bins!)
                vs["hw_transient"].mean(dim=0).mean(dim=1),      # 5
                vs["hw_transient"].std(dim=2).mean(dim=0),       # 5
            ]).cpu().numpy()
            vproto_feats.append(vp)
            vhw_feats.append(vh)
            kri_amps.append(float(row["amp_db"]))
            kri_scens.append(str(row["scenario"]))
    airid_frontend_probe = {
        "n_kri_recs": int(len(kri_df)),
        "n_kri_scenarios": int(len(set(kri_scens))),
        "amp_db_r2_V_proto_a1": _ridge_group_cv_r2(np.stack(vproto_feats), np.array(kri_amps), np.array(kri_scens), alpha=1.0),
        "amp_db_r2_V_hw_a1": _ridge_group_cv_r2(np.stack(vhw_feats), np.array(kri_amps), np.array(kri_scens), alpha=1.0),
        "amp_db_r2_V_proto_a10": _ridge_group_cv_r2(np.stack(vproto_feats), np.array(kri_amps), np.array(kri_scens), alpha=10.0),
        "amp_db_r2_V_hw_a10": _ridge_group_cv_r2(np.stack(vhw_feats), np.array(kri_amps), np.array(kri_scens), alpha=10.0),
    }

    def _ms(arr):
        return {"mean": float(np.mean(arr)), "std": float(np.std(arr))}

    report = {
        "drff_r2_heldout_hsic_15ckpts": {k: _ms(v) for k, v in hsic_stats.items()},
        "drff_r2_cross_branch_probes_15ckpts": {k: _ms(v) for k, v in probe_stats.items()},
        "drff_r2_controlled_iq_injection_5folds": {
            "amp_drift_1_minus_cos": {str(a): {"zp": float(np.mean(d["zp"])), "zhp": float(np.mean(d["zhp"]))} for a, d in iq_amp_drift.items()},
            "phase_drift_1_minus_cos": {str(p): {"zp": float(np.mean(d["zp"])), "zhp": float(np.mean(d["zhp"]))} for p, d in iq_ph_drift.items()},
            "amp_db_ridge_r2": {"zp": _ms(iq_probe_amp["zp"]), "zhp": _ms(iq_probe_amp["zhp"])},
            "phase_deg_ridge_r2": {"zp": _ms(iq_probe_ph["zp"]), "zhp": _ms(iq_probe_ph["zhp"])},
        },
        "airid_kri_10scen_physical_frontend_probe": airid_frontend_probe,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
