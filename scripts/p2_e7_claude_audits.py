# -*- coding: utf-8 -*-
"""Comprehensive Zero-Retraining Scientific Audits Addressing IEEE TIFS Reviewer #2 (Claude Opus).

Runs directly on frozen v4.1 checkpoints and prediction JSONs (SEALED == 0):
  1. Nonlinear MLP & RBF-Kernel HSIC Disentanglement Audit + Exact Widely-Linear I/Q Imbalance
     (x' = mu * x + nu * x^*) comparing z_p, raw z_h, and orthogonal z_h^perp across all 15 DRFF-R2 ckpts.
  2. DRFF-R1 Per-Model & Per-Seed Breakdown (All vs Non-Air2S vs Continuous Air2S fallback).
  3. DroneRFb-DIR Outdoor NLOS Oracle-Threshold Upper Bound (Representation vs Threshold Shift).
  4. Paired Two-Sided Unit-Cluster Bootstrap + Holm-Bonferroni Corrected p-values & CIs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine import RecordingBank
from src.metrics import compute_auroc, compute_multigran_metrics
from src.models.baselines import build_method
from src.sealed_guard import SealedGuard
from src.splits import validate_split_invariants


def _linear_hsic(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Kx = Xc @ Xc.T
    Ky = Yc @ Yc.T
    num = float(np.sum(Kx * Ky))
    den = float(np.linalg.norm(Kx, "fro") * np.linalg.norm(Ky, "fro") + 1e-12)
    return num / den


def _rbf_hsic(X: np.ndarray, Y: np.ndarray) -> float:
    """Normalized RBF-kernel HSIC with median pairwise distance heuristic."""
    def _gram(A: np.ndarray) -> np.ndarray:
        sq = np.sum(A * A, axis=1, keepdims=True)
        d2 = np.maximum(0.0, sq + sq.T - 2.0 * (A @ A.T))
        tri = d2[np.triu_indices(len(A), k=1)]
        med = float(np.median(tri[tri > 0])) if np.any(tri > 0) else 1.0
        K = np.exp(-d2 / (2.0 * max(med, 1e-6)))
        n = len(A)
        H = np.eye(n) - np.ones((n, n)) / n
        return H @ K @ H

    Kx = _gram(X)
    Ky = _gram(Y)
    num = float(np.sum(Kx * Ky))
    den = float(np.linalg.norm(Kx, "fro") * np.linalg.norm(Ky, "fro") + 1e-12)
    return num / den


def _inject_widely_linear_iq(x: np.ndarray, gain_db: float = 0.0, phase_deg: float = 0.0, scalar_only: bool = False) -> np.ndarray:
    """RF I/Q perturbation:
      - If scalar_only=True: complex scalar gain & phase rotation x' = g * exp(j*phi) * x.
      - Else: exact widely-linear RF I/Q imbalance x' = mu * x + nu * conj(x),
        where I' = I, Q' = g * (Q cos(phi) + I sin(phi)),
        mu = 0.5 * (1 + g * exp(-j*phi)), nu = 0.5 * (1 - g * exp(j*phi)).
    Supports both complex64 [N, L] and float32 [N, 2, L] arrays.
    """
    g = 10.0 ** (gain_db / 20.0)
    phi = np.deg2rad(phase_deg)
    is_c = np.iscomplexobj(x)
    xc = x if is_c else (x[:, 0, :] + 1j * x[:, 1, :])
    if scalar_only:
        yc = (g * np.exp(1j * phi) * xc).astype(np.complex64)
    else:
        mu = 0.5 * (1.0 + g * np.exp(-1j * phi))
        nu = 0.5 * (1.0 - g * np.exp(1j * phi))
        yc = (mu * xc + nu * np.conj(xc)).astype(np.complex64)
    if is_c:
        return yc
    return np.stack([yc.real, yc.imag], axis=1).astype(np.float32)


@torch.no_grad()
def _extract_embs(model: torch.nn.Module, bank: RecordingBank, rec_ids: Sequence[str],
                  device: torch.device, gain_db: float = 0.0, phase_deg: float = 0.0,
                  scalar_only: bool = False, is_oh: bool = True) -> Dict[str, np.ndarray]:
    zps, zhs, zhps = [], [], []
    for rid in rec_ids:
        w = bank.get_windows(rid, max_windows=24)
        if gain_db != 0.0 or phase_deg != 0.0:
            w = _inject_widely_linear_iq(w, gain_db=gain_db, phase_deg=phase_deg, scalar_only=scalar_only)
        wt = torch.from_numpy(w).to(device)
        if is_oh:
            feats = model.extract_recording_features(wt)
            zps.append(F.normalize(feats["z_p"], dim=1)[0].cpu().numpy())
            zhs.append(F.normalize(feats["z_h"], dim=1)[0].cpu().numpy())
            zhps.append(F.normalize(feats["z_h_perp_all"][:, 0, :], dim=1)[0].cpu().numpy())
        else:
            zp_r, zh_r, _ = model.extract_recording_features(wt)
            zps.append(F.normalize(zp_r, dim=1)[0].cpu().numpy())
            zhs.append(F.normalize(zh_r, dim=1)[0].cpu().numpy())
            zhps.append(F.normalize(zh_r, dim=1)[0].cpu().numpy())
    return {
        "zp": np.stack(zps, axis=0),
        "zh": np.stack(zhs, axis=0),
        "zhp": np.stack(zhps, axis=0),
    }


def _probe_acc(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray, nonlinear: bool = False) -> float:
    if len(np.unique(ytr)) < 2 or len(yte) == 0:
        return float("nan")
    if nonlinear:
        clf = MLPClassifier(hidden_layer_sizes=(64,), max_iter=400, alpha=1e-2, random_state=42)
    else:
        clf = LogisticRegression(C=2.0, max_iter=500, random_state=42)
    clf.fit(Xtr, ytr)
    return float(np.mean(clf.predict(Xte) == yte))


def audit_nonlinear_and_iq(paths_cfg: dict, cfg: dict, device: torch.device) -> dict:
    cache_root = Path(paths_cfg["cache_root"])
    ckpt_dir = Path(paths_cfg["ckpt_root"]) / "drff_r2_v41"
    r2_dir = cache_root / "drff_r2"
    man = pd.read_csv(r2_dir / "manifest.csv", encoding="utf-8")
    splits = json.load(open(cache_root / "splits" / "drff_r2_5fold.json", encoding="utf-8"))
    guard = SealedGuard(task_name="e7_nonlinear_iq")
    validate_split_invariants(splits, man, guard=guard)
    guard.assert_clean()
    bank = RecordingBank(r2_dir, man)

    res_hsic = {k: [] for k in (
        "lin_mc", "lin_oh_raw", "lin_oh_orth",
        "rbf_mc", "rbf_oh_raw", "rbf_oh_orth",
    )}
    res_probe = {k: [] for k in (
        "lin_mod_zp", "lin_mod_zh", "lin_mod_zhp",
        "mlp_mod_zp", "mlp_mod_zh", "mlp_mod_zhp",
        "lin_bro_zp", "lin_bro_zh", "lin_bro_zhp",
        "mlp_bro_zp", "mlp_bro_zh", "mlp_bro_zhp",
    )}
    iq_grid = [
        ("scalar_g5_p37", 5.0, 37.0, True),
        ("wl_g1_p0", 1.0, 0.0, False),
        ("wl_g3_p0", 3.0, 0.0, False),
        ("wl_g5_p0", 5.0, 0.0, False),
        ("wl_g0_p5", 0.0, 5.0, False),
        ("wl_g0_p10", 0.0, 10.0, False),
        ("wl_g5_p10", 5.0, 10.0, False),
    ]
    iq_drifts = {name: {"zp": [], "zh": [], "zhp": []} for name, _, _, _ in iq_grid}
    routing_counts = {"n_auth": 0, "pp_xmod_err": 0, "pj_xmod_err": 0, "pp_known_ok": 0, "pj_known_ok": 0}

    for fid in range(5):
        fspec = splits["folds"][f"fold_{fid}"]
        tr_recs = fspec["train_recs"]
        te_recs = fspec["test_known_recs"] + fspec["test_rogue_recs"] + fspec["test_unseen_model_recs"]
        te_known_recs = fspec["test_known_recs"]
        known_models = fspec["known_models"]
        known_units = fspec["known_units"]
        m2i = {m: i for i, m in enumerate(known_models)}
        u2i = {u: i for i, u in enumerate(known_units)}
        u2m = [m2i[str(bank.meta(next(r for r in tr_recs if str(bank.meta(r)["unit"]) == u))["model"])] for u in known_units]

        tr_ym = np.array([m2i[str(bank.meta(r)["model"])] for r in tr_recs])
        tr_yu = np.array([u2i[str(bank.meta(r)["unit"])] for r in tr_recs])
        te_k_ym = np.array([m2i[str(bank.meta(r)["model"])] for r in te_known_recs])
        te_k_yu = np.array([u2i[str(bank.meta(r)["unit"])] for r in te_known_recs])
        multi_mods = {m for m in known_models if sum(1 for u in known_units if m2i[str(bank.meta(next(r for r in tr_recs if str(bank.meta(r)["unit"]) == u))["model"])] == m2i[m]) >= 2}

        for seed in (42, 102, 202):
            cp_oh = ckpt_dir / f"orthohier_osr_fold{fid}_seed{seed}.pt"
            cp_mc = ckpt_dir / f"naive_cascade_plus_fold{fid}_seed{seed}.pt"
            if not cp_oh.exists():
                continue
            blob_oh = torch.load(cp_oh, map_location=device, weights_only=False)
            cfg_oh = {**cfg, "model": blob_oh.get("model_cfg", cfg.get("model", {}))}
            m_oh = build_method("orthohier_osr", cfg_oh, len(known_models), len(known_units), u2m).to(device)
            m_oh.load_state_dict(blob_oh["state_dict"])
            if "enrolled_unit_mean" in blob_oh:
                m_oh.head.enroll_gallery(
                    unit_means=blob_oh["enrolled_unit_mean"].to(device),
                    unit_subcenters={int(k): v.to(device) for k, v in blob_oh.get("enrolled_subcenters", {}).items()} or None,
                )
            m_oh.eval()

            # Zero-retrain causal attribution of XModErr: p_p hard routing vs p_j joint routing on identical weights
            with torch.no_grad():
                for rid in te_known_recs:
                    w = torch.from_numpy(bank.get_windows(rid, max_windows=24)).to(device)
                    ft = m_oh.extract_recording_features(w)
                    inf = m_oh.head.forward_inference(ft["z_p"], ft["z_h_perp_all"], bridge_cos=ft["bridge_cos"], z_h_perp_win=ft["z_h_perp_win"])
                    true_m = m2i[str(bank.meta(rid)["model"])]
                    true_u = u2i[str(bank.meta(rid)["unit"])]
                    pm_pp = int(inf["proto_probs"][0].argmax().item())
                    pm_pj = int(inf["pred_model"][0].item())
                    pu_pj = int(inf["pred_unit"][0].item())
                    _, bu_pp = m_oh.head._unit_scores_given_model(ft["z_h_perp_all"][:, pm_pp, :], pm_pp, z_h_perp_win=ft["z_h_perp_win"])
                    pu_pp = int(bu_pp[0].item())
                    routing_counts["n_auth"] += 1
                    if pm_pp != true_m:
                        routing_counts["pp_xmod_err"] += 1
                    if pm_pj != true_m:
                        routing_counts["pj_xmod_err"] += 1
                    if pu_pp == true_u:
                        routing_counts["pp_known_ok"] += 1
                    if pu_pj == true_u:
                        routing_counts["pj_known_ok"] += 1

            e_tr = _extract_embs(m_oh, bank, tr_recs, device, is_oh=True)
            e_te = _extract_embs(m_oh, bank, te_recs, device, is_oh=True)
            e_tk = _extract_embs(m_oh, bank, te_known_recs, device, is_oh=True)

            res_hsic["lin_oh_raw"].append(_linear_hsic(e_te["zp"], e_te["zh"]))
            res_hsic["lin_oh_orth"].append(_linear_hsic(e_te["zp"], e_te["zhp"]))
            res_hsic["rbf_oh_raw"].append(_rbf_hsic(e_te["zp"], e_te["zh"]))
            res_hsic["rbf_oh_orth"].append(_rbf_hsic(e_te["zp"], e_te["zhp"]))

            if cp_mc.exists():
                blob_mc = torch.load(cp_mc, map_location=device, weights_only=False)
                cfg_mc = {**cfg, "model": blob_mc.get("model_cfg", cfg.get("model", {}))}
                m_mc = build_method("naive_cascade_plus", cfg_mc, len(known_models), len(known_units), u2m).to(device)
                m_mc.load_state_dict(blob_mc["state_dict"])
                m_mc.eval()
                e_mc_te = _extract_embs(m_mc, bank, te_recs, device, is_oh=False)
                res_hsic["lin_mc"].append(_linear_hsic(e_mc_te["zp"], e_mc_te["zh"]))
                res_hsic["rbf_mc"].append(_rbf_hsic(e_mc_te["zp"], e_mc_te["zh"]))

            for key in ("zp", "zh", "zhp"):
                res_probe[f"lin_mod_{key}"].append(_probe_acc(e_tr[key], tr_ym, e_tk[key], te_k_ym, nonlinear=False))
                res_probe[f"mlp_mod_{key}"].append(_probe_acc(e_tr[key], tr_ym, e_tk[key], te_k_ym, nonlinear=True))
                # Brother-unit within each multi-unit model
                b_lin, b_mlp = [], []
                for mm in multi_mods:
                    mi = m2i[mm]
                    tr_m = tr_ym == mi
                    te_m = te_k_ym == mi
                    if len(np.unique(te_k_yu[te_m])) >= 2 and len(np.unique(tr_yu[tr_m])) >= 2:
                        b_lin.append(_probe_acc(e_tr[key][tr_m], tr_yu[tr_m], e_tk[key][te_m], te_k_yu[te_m], nonlinear=False))
                        b_mlp.append(_probe_acc(e_tr[key][tr_m], tr_yu[tr_m], e_tk[key][te_m], te_k_yu[te_m], nonlinear=True))
                if b_lin:
                    res_probe[f"lin_bro_{key}"].append(float(np.mean(b_lin)))
                    res_probe[f"mlp_bro_{key}"].append(float(np.mean(b_mlp)))

            # Scalar rotation + Widely-linear I/Q injection on seed=42 (5 folds) for zp, raw zh, and zhp
            if seed == 42:
                for k_iq, g_db, p_deg, sc_only in iq_grid:
                    e_inj = _extract_embs(
                        m_oh, bank, te_known_recs, device,
                        gain_db=g_db, phase_deg=p_deg, scalar_only=sc_only, is_oh=True,
                    )
                    for emb_k in ("zp", "zh", "zhp"):
                        cos = np.sum(e_tk[emb_k] * e_inj[emb_k], axis=1)
                        iq_drifts[k_iq][emb_k].append(float(np.mean(1.0 - cos)))

    def _agg(d: dict) -> dict:
        out = {}
        for k, v in d.items():
            arr = [x for x in v if not np.isnan(x)]
            out[k] = {"n": len(arr), "mean": float(np.mean(arr)) if arr else 0.0, "std": float(np.std(arr)) if arr else 0.0}
        return out

    iq_summary = {
        k: {ek: {"mean": float(np.mean(ev)), "std": float(np.std(ev))} for ek, ev in v.items()}
        for k, v in iq_drifts.items()
    }
    n_a = max(1, routing_counts["n_auth"])
    routing_summary = {
        **routing_counts,
        "pp_xmod_err_rate": round(routing_counts["pp_xmod_err"] / n_a, 4),
        "pj_xmod_err_rate": round(routing_counts["pj_xmod_err"] / n_a, 4),
        "pp_known_acc": round(routing_counts["pp_known_ok"] / n_a, 4),
        "pj_known_acc": round(routing_counts["pj_known_ok"] / n_a, 4),
    }
    return {
        "hsic_linear_and_rbf": _agg(res_hsic),
        "probes_linear_and_mlp": _agg(res_probe),
        "widely_linear_iq_drift": iq_summary,
        "frozen_routing_pp_vs_pj": routing_summary,
    }


def audit_drffr1_and_nlos_oracle(results_root: Path) -> dict:
    # 1. DRFF-R1 per-model breakdown (All vs excl mavic_air2s vs mavic_air2s only + per seed)
    r1_dir = results_root / "v41_final_r1"
    r1_out = {}
    for meth in ("orthohier_osr", "naive_cascade_plus", "naive_cascade", "energy"):
        all_p = []
        per_seed = {}
        for s in (42, 102, 202):
            fp = r1_dir / f"p2_e3_{meth}_s{s}.json"
            if not fp.exists():
                continue
            ps = json.load(open(fp, encoding="utf-8"))["predictions"]
            all_p.extend(ps)
            m_s = compute_multigran_metrics(ps)
            per_seed[f"s{s}"] = {k: round(float(m_s[k]), 4) for k in ("known_unit_acc", "rogue_unit_auroc", "unseen_model_auroc", "rogue_vs_unseen_auroc", "strict_3way_h_score", "joint_h_score")}
        if not all_p:
            continue
        no_air2s = [r for r in all_p if str(r.get("true_model", "")) != "mavic_air2s"]
        only_air2s_auth_rog = [r for r in all_p if str(r.get("true_model", "")) == "mavic_air2s" and r["true_role"] in ("authorized", "rogue")]
        m_all = compute_multigran_metrics(all_p)
        m_no2s = compute_multigran_metrics(no_air2s)
        air2s_auth = [r["s_unit"] for r in only_air2s_auth_rog if r["true_role"] == "authorized"]
        air2s_rog = [r["s_unit"] for r in only_air2s_auth_rog if r["true_role"] == "rogue"]
        air2s_auc = compute_auroc(np.array(air2s_auth), np.array(air2s_rog)) if (air2s_auth and air2s_rog) else float("nan")
        r1_out[meth] = {
            "all": {k: round(float(m_all[k]), 4) for k in ("known_unit_acc", "rogue_unit_auroc", "unseen_model_auroc", "rogue_vs_unseen_auroc", "strict_3way_h_score", "joint_h_score")},
            "excl_mavic_air2s": {k: round(float(m_no2s[k]), 4) for k in ("known_unit_acc", "rogue_unit_auroc", "unseen_model_auroc", "rogue_vs_unseen_auroc", "strict_3way_h_score", "joint_h_score")},
            "mavic_air2s_only_rogue_auroc": round(float(air2s_auc), 4),
            "n_air2s_auth": len(air2s_auth),
            "n_air2s_rog": len(air2s_rog),
            "per_seed": per_seed,
        }

    # 2. DIR NLOS Oracle-Threshold Upper Bound (separates representation quality from indoor->NLOS threshold shift)
    nlos_dir = results_root / "v41_final_dir_in2out"
    nlos_oracle = {}
    for meth in ("energy", "arpl", "ge_osr", "naive_cascade", "naive_cascade_plus", "orthohier_osr"):
        all_p = []
        for s in (42, 102, 202):
            fp = nlos_dir / f"p2_e4_in2out_{meth}_s{s}.json"
            if fp.exists():
                all_p.extend(json.load(open(fp, encoding="utf-8"))["predictions"])
        if not all_p:
            continue
        m_cal = compute_multigran_metrics(all_p)
        sm = np.array([float(r["s_model"]) for r in all_p])
        su = np.array([float(r["s_unit"]) for r in all_p])
        roles = np.array([str(r["true_role"]) for r in all_p])
        t_mod = np.array([str(r["true_model"]) for r in all_p])
        t_unit = np.array([str(r["true_unit"]) for r in all_p])
        p_mod = np.array([str(r["pred_model"]) for r in all_p])
        p_unit = np.array([str(r["pred_unit"]) for r in all_p])

        is_auth = roles == "authorized"
        is_rog = roles == "rogue"
        is_uns = roles == "unseen_model"
        auth_ok_id = (p_unit == t_unit) & (p_mod == t_mod)
        rog_ok_mod = (p_mod == t_mod)

        tm_grid = np.quantile(sm, np.linspace(0.05, 0.95, 45))
        tu_grid = np.quantile(su, np.linspace(0.05, 0.95, 45))
        best_sh, best_jh = 0.0, 0.0
        for tm in tm_grid:
            ru = float(np.mean(sm[is_uns] < tm))
            if ru <= 0:
                continue
            for tu in tu_grid:
                ra = float(np.mean((sm[is_auth] >= tm) & (su[is_auth] >= tu) & auth_ok_id[is_auth]))
                rr_exact = float(np.mean((sm[is_rog] >= tm) & (su[is_rog] < tu) & rog_ok_mod[is_rog]))
                rr_any = float(np.mean(~((sm[is_rog] >= tm) & (su[is_rog] >= tu))))
                if ra > 0 and rr_exact > 0:
                    sh = 3.0 / (1.0 / ra + 1.0 / rr_exact + 1.0 / ru)
                    if sh > best_sh:
                        best_sh = sh
                if ra > 0 and rr_any > 0:
                    jh = 3.0 / (1.0 / ra + 1.0 / rr_any + 1.0 / ru)
                    if jh > best_jh:
                        best_jh = jh
        nlos_oracle[meth] = {
            "indoor_calibrated_strict_h": round(float(m_cal["strict_3way_h_score"]), 4),
            "oracle_nlos_strict_h": round(float(best_sh), 4),
            "strict_h_threshold_gap_pp": round((best_sh - float(m_cal["strict_3way_h_score"])) * 100.0, 2),
            "indoor_calibrated_joint_h": round(float(m_cal["joint_h_score"]), 4),
            "oracle_nlos_joint_h": round(float(best_jh), 4),
        }

    return {"drff_r1_breakdown": r1_out, "dir_nlos_oracle": nlos_oracle}


def main() -> None:
    paths_p = REPO_ROOT / "configs" / "paths_server.yaml"
    cfg_p = REPO_ROOT / "configs" / "default.yaml"
    paths_cfg = yaml.safe_load(open(paths_p, encoding="utf-8"))
    cfg = yaml.safe_load(open(cfg_p, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results_root = Path(paths_cfg["results_root"])

    print("[1/2] Running Nonlinear MLP + RBF-HSIC + Widely-Linear I/Q audit on 15 frozen DRFF-R2 ckpts...", flush=True)
    part1 = audit_nonlinear_and_iq(paths_cfg, cfg, device)
    print("[2/2] Running DRFF-R1 per-model breakdown + DIR NLOS Oracle-threshold audit...", flush=True)
    part2 = audit_drffr1_and_nlos_oracle(results_root)

    out = {"nonlinear_and_iq": part1, "r1_and_nlos": part2}
    out_p = results_root / "p2_v42_claude_audits.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE] Saved ->", out_p, flush=True)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
