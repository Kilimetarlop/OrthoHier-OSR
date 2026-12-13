# -*- coding: utf-8 -*-
"""Round-3 Mechanistic Frozen-Checkpoint Audits (ZERO Retraining, SEALED == 0).

Addresses every mechanistic & statistical verification item raised by IEEE TIFS Round-2 Review:
  Audit A — Paired within-network statistical tests on Linear & RBF HSIC across all 15 DRFF-R2
            frozen checkpoints (raw z_h -> z_h^perp inside OrthoHier-OSR, and OrthoHier vs MC):
            paired Wilcoxon signed-rank, paired t-test, exact 2^15=32768 sign-flip permutation,
            and fold-level (N=5) directional agreement.
  Audit B — Unsaturated brother-unit discriminability metrics on z_p, raw z_h, and z_h^perp
            across all 15 frozen DRFF-R2 checkpoints:
            (i)  Intra-model Fisher ratio (between-unit centroid var / within-unit test var),
            (ii) Minimum inter-unit centroid angular margin (degrees, worst-case brother pair),
            (iii) Within-model rogue 1-NN cosine AUROC (held-out authorized vs same-model rogue).
  Audit C — Empirical verification of the unseen-rogue geometric bridge assumption across all 15
            frozen DRFF-R2 checkpoints:
            Compares ||U^T z_h||_2, ||U^T (z_h - mu_m)||_2, and bridge cosine S_bridge(x) across
            Authorized Units, Unseen Same-Model Rogues, and Unseen Models, plus S_bridge-alone
            AUROCs (KnownModel-vs-Unseen, Rogue-vs-Unseen, Auth-vs-Rogue) and paired Wilcoxon tests.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.engine import RecordingBank
from src.metrics import compute_auroc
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


def _paired_stats(a: Sequence[float], b: Sequence[float], fold_ids: Sequence[int]) -> Dict[str, object]:
    """Paired statistical summary for diff = a - b across N=15 checkpoints & N=5 fold means."""
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    diff = arr_a - arr_b
    n = len(diff)
    t_stat, t_p = stats.ttest_rel(arr_a, arr_b)
    try:
        w_stat, w_p = stats.wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    except Exception:
        w_stat, w_p = float("nan"), float("nan")

    # Exact 2^n sign-flip permutation test (n <= 16 -> exact <= 65536)
    obs = abs(float(np.mean(diff)))
    if n <= 16:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        perm_means = np.abs((signs @ diff) / float(n))
        p_perm = float(np.mean(perm_means >= obs - 1e-15))
    else:
        p_perm = float("nan")

    # Fold-level aggregation (strictly independent folds N=5)
    f_arr = np.asarray(fold_ids, dtype=np.int64)
    f_diffs = [float(np.mean(diff[f_arr == fid])) for fid in sorted(set(f_arr.tolist()))]
    f_signs = np.array(list(itertools.product((-1.0, 1.0), repeat=len(f_diffs))), dtype=np.float64)
    f_obs = abs(float(np.mean(f_diffs)))
    p_fold_perm = float(np.mean(np.abs((f_signs @ np.asarray(f_diffs)) / float(len(f_diffs))) >= f_obs - 1e-15))

    return {
        "n_ckpts": int(n),
        "mean_a": float(np.mean(arr_a)),
        "std_a": float(np.std(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "std_b": float(np.std(arr_b)),
        "mean_diff": float(np.mean(diff)),
        "std_diff": float(np.std(diff)),
        "n_pos": int(np.sum(diff > 0)),
        "n_neg": int(np.sum(diff < 0)),
        "t_stat": float(t_stat),
        "p_ttest": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "p_wilcoxon": float(w_p),
        "p_exact_signflip_15": float(p_perm),
        "fold_diffs": [round(x, 6) for x in f_diffs],
        "fold_n_pos": int(sum(1 for x in f_diffs if x > 0)),
        "fold_n_neg": int(sum(1 for x in f_diffs if x < 0)),
        "p_exact_fold_signflip_5": float(p_fold_perm),
    }


@torch.no_grad()
def _extract_oh_embs(
    model: torch.nn.Module,
    bank: RecordingBank,
    rec_ids: Sequence[str],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    zps, zhs, zhps, brs = [], [], [], []
    for rid in rec_ids:
        w = torch.from_numpy(bank.get_windows(rid, max_windows=24)).to(device)
        ft = model.extract_recording_features(w)
        zps.append(F.normalize(ft["z_p"], dim=1)[0].cpu().numpy())
        zhs.append(F.normalize(ft["z_h"], dim=1)[0].cpu().numpy())
        zhps.append(F.normalize(ft["z_h_perp_all"][:, 0, :], dim=1)[0].cpu().numpy())
        br = ft["bridge_cos"]
        brs.append(float(br.item()) if br is not None else 0.0)
    return {
        "zp": np.stack(zps, axis=0).astype(np.float64),
        "zh": np.stack(zhs, axis=0).astype(np.float64),
        "zhp": np.stack(zhps, axis=0).astype(np.float64),
        "bridge_cos": np.asarray(brs, dtype=np.float64),
    }


@torch.no_grad()
def _extract_mc_embs(
    model: torch.nn.Module,
    bank: RecordingBank,
    rec_ids: Sequence[str],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    zps, zhs = [], []
    for rid in rec_ids:
        w = torch.from_numpy(bank.get_windows(rid, max_windows=24)).to(device)
        zp_r, zh_r, _ = model.extract_recording_features(w)
        zps.append(F.normalize(zp_r, dim=1)[0].cpu().numpy())
        zhs.append(F.normalize(zh_r, dim=1)[0].cpu().numpy())
    return {
        "zp": np.stack(zps, axis=0).astype(np.float64),
        "zh": np.stack(zhs, axis=0).astype(np.float64),
    }


def _compute_brother_geometry(
    X_tr: np.ndarray,
    ym_tr: np.ndarray,
    yu_tr: np.ndarray,
    X_auth: np.ndarray,
    ym_auth: np.ndarray,
    yu_auth: np.ndarray,
    X_rog: np.ndarray,
    ym_rog: np.ndarray,
    multi_model_indices: Sequence[int],
) -> Dict[str, float]:
    """Unsaturated within-model brother-unit geometric & open-set discriminability metrics.

    1. Intra-model Fisher ratio (on held-out test authorized recordings of multi-unit models):
       J_F = mean_m [ mean_{u in U_m} ||mu_u - mu_m||^2 / (mean_{i in m} ||x_i - mu_{u_i}||^2 + eps) ]
    2. Minimum inter-unit centroid angular margin (degrees, worst-case closest brother pair per model):
       theta_min = mean_m [ min_{u != v in U_m} arccos(clip(mu_u^T mu_v, -1, 1)) ]
    3. Within-model Rogue 1-NN Cosine AUROC (using train-enrolled unit centroids strictly within
       each sample's true model m; compares held-out authorized vs held-out same-model rogues!).
    """
    # Build train-enrolled L2-normalized unit centroids per unit
    unit_centroids: Dict[int, np.ndarray] = {}
    model_units: Dict[int, List[int]] = {}
    for u in sorted(set(yu_tr.tolist())):
        mu = X_tr[yu_tr == u].mean(axis=0)
        mu = mu / (np.linalg.norm(mu) + 1e-12)
        unit_centroids[int(u)] = mu
        m = int(ym_tr[yu_tr == u][0])
        model_units.setdefault(m, []).append(int(u))

    fisher_vals: List[float] = []
    min_ang_vals: List[float] = []
    for m in multi_model_indices:
        us_m = model_units.get(m, [])
        if len(us_m) < 2:
            continue
        # Enrolled brother-unit centroids C_tr [U_m, D] and held-out cross-day test recordings of model m
        C_tr = np.stack([unit_centroids[u] for u in us_m], axis=0)
        grand_mu = C_tr.mean(axis=0, keepdims=True)
        between_var = float(np.mean(np.sum((C_tr - grand_mu) ** 2, axis=1)))

        mask_m = ym_auth == m
        Xm = X_auth[mask_m]
        yum = yu_auth[mask_m]
        if len(Xm) > 0:
            within_sq = np.array(
                [float(np.sum((Xm[i] - unit_centroids[int(yum[i])]) ** 2)) for i in range(len(Xm))],
                dtype=np.float64,
            )
            within_var = float(np.mean(within_sq))
            fisher_vals.append(between_var / (within_var + 1e-8))

        # Minimum pairwise brother centroid angular margin (degrees, worst-case closest brother pair)
        sim_mat = np.clip(C_tr @ C_tr.T, -1.0, 1.0)
        tri_cos = sim_mat[np.triu_indices(len(us_m), k=1)]
        min_ang_deg = float(np.rad2deg(np.arccos(float(np.max(tri_cos)))))
        min_ang_vals.append(min_ang_deg)

    # Within-model Rogue 1-NN Cosine AUROC (strictly using true model's train-enrolled unit centroids)
    auth_scores, rog_scores = [], []
    for i in range(len(X_auth)):
        m = int(ym_auth[i])
        us = model_units.get(m, [])
        if not us:
            continue
        C_tr = np.stack([unit_centroids[u] for u in us], axis=0)
        auth_scores.append(float(np.max(C_tr @ X_auth[i])))
    for i in range(len(X_rog)):
        m = int(ym_rog[i])
        us = model_units.get(m, [])
        if not us:
            continue
        C_tr = np.stack([unit_centroids[u] for u in us], axis=0)
        rog_scores.append(float(np.max(C_tr @ X_rog[i])))

    rogue_knn_auc = (
        float(compute_auroc(np.asarray(auth_scores), np.asarray(rog_scores)))
        if (len(auth_scores) > 0 and len(rog_scores) > 0)
        else float("nan")
    )

    return {
        "fisher_ratio": float(np.mean(fisher_vals)) if fisher_vals else float("nan"),
        "min_angular_margin_deg": float(np.mean(min_ang_vals)) if min_ang_vals else float("nan"),
        "rogue_knn_auroc": rogue_knn_auc,
    }


def run_r3_frozen_audits(paths_cfg: dict, cfg: dict, device: torch.device) -> Dict[str, object]:
    cache_root = Path(paths_cfg["cache_root"])
    ckpt_dir = Path(paths_cfg["ckpt_root"]) / "drff_r2_v41"
    r2_dir = cache_root / "drff_r2"
    man = pd.read_csv(r2_dir / "manifest.csv", encoding="utf-8")
    splits = json.loads((cache_root / "splits" / "drff_r2_5fold.json").read_text(encoding="utf-8"))

    guard = SealedGuard(task_name="e10_r3_frozen_audits")
    validate_split_invariants(splits, man, guard=guard)
    guard.assert_clean()
    bank = RecordingBank(r2_dir, man)

    fold_ids: List[int] = []
    # Audit A containers
    hsic_rows: Dict[str, List[float]] = {
        "lin_oh_raw": [], "lin_oh_orth": [], "lin_mc": [],
        "rbf_oh_raw": [], "rbf_oh_orth": [], "rbf_mc": [],
    }
    # Audit B containers
    bro_rows: Dict[str, Dict[str, List[float]]] = {
        emb: {"fisher_ratio": [], "min_angular_margin_deg": [], "rogue_knn_auroc": []}
        for emb in ("zp", "zh", "zhp")
    }
    # Audit C containers (empirical unseen-rogue bridge verification)
    bridge_rows: Dict[str, List[float]] = {
        "proj_norm_auth": [], "proj_norm_rogue": [], "proj_norm_unseen": [],
        "delta_proj_auth": [], "delta_proj_rogue": [], "delta_proj_unseen": [],
        "sbridge_auth": [], "sbridge_rogue": [], "sbridge_unseen": [],
        "auc_sbridge_km_vs_unseen": [],
        "auc_sbridge_rogue_vs_unseen": [],
        "auc_sbridge_auth_vs_rogue": [],
        "auc_deltaproj_rogue_vs_unseen": [],
    }

    for fid in range(5):
        fspec = splits["folds"][f"fold_{fid}"]
        tr_recs = list(fspec["train_recs"])
        auth_recs = list(fspec["test_known_recs"])
        rog_recs = list(fspec["test_rogue_recs"])
        uns_recs = list(fspec["test_unseen_model_recs"])
        te_all = auth_recs + rog_recs + uns_recs

        known_models = list(fspec["known_models"])
        known_units = list(fspec["known_units"])
        m2i = {m: i for i, m in enumerate(known_models)}
        u2i = {u: i for i, u in enumerate(known_units)}
        u2m = [
            m2i[str(bank.meta(next(r for r in tr_recs if str(bank.meta(r)["unit"]) == u))["model"])]
            for u in known_units
        ]
        tr_ym = np.array([m2i[str(bank.meta(r)["model"])] for r in tr_recs], dtype=np.int64)
        tr_yu = np.array([u2i[str(bank.meta(r)["unit"])] for r in tr_recs], dtype=np.int64)
        auth_ym = np.array([m2i[str(bank.meta(r)["model"])] for r in auth_recs], dtype=np.int64)
        auth_yu = np.array([u2i[str(bank.meta(r)["unit"])] for r in auth_recs], dtype=np.int64)
        rog_ym = np.array([m2i[str(bank.meta(r)["model"])] for r in rog_recs], dtype=np.int64)
        multi_model_indices = [m_i for m_i in range(len(known_models)) if sum(1 for x in u2m if x == m_i) >= 2]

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
                    unit_subcenters={
                        int(k): v.to(device) for k, v in blob_oh.get("enrolled_subcenters", {}).items()
                    } or None,
                )
            m_oh.eval()

            e_tr = _extract_oh_embs(m_oh, bank, tr_recs, device)
            e_auth = _extract_oh_embs(m_oh, bank, auth_recs, device)
            e_rog = _extract_oh_embs(m_oh, bank, rog_recs, device)
            e_uns = _extract_oh_embs(m_oh, bank, uns_recs, device)
            e_te = {
                k: np.concatenate([e_auth[k], e_rog[k], e_uns[k]], axis=0)
                for k in ("zp", "zh", "zhp")
            }

            fold_ids.append(fid)
            # --- Audit A: HSIC ---
            hsic_rows["lin_oh_raw"].append(_linear_hsic(e_te["zp"], e_te["zh"]))
            hsic_rows["lin_oh_orth"].append(_linear_hsic(e_te["zp"], e_te["zhp"]))
            hsic_rows["rbf_oh_raw"].append(_rbf_hsic(e_te["zp"], e_te["zh"]))
            hsic_rows["rbf_oh_orth"].append(_rbf_hsic(e_te["zp"], e_te["zhp"]))

            if cp_mc.exists():
                blob_mc = torch.load(cp_mc, map_location=device, weights_only=False)
                cfg_mc = {**cfg, "model": blob_mc.get("model_cfg", cfg.get("model", {}))}
                m_mc = build_method("naive_cascade_plus", cfg_mc, len(known_models), len(known_units), u2m).to(device)
                m_mc.load_state_dict(blob_mc["state_dict"])
                m_mc.eval()
                e_mc = _extract_mc_embs(m_mc, bank, te_all, device)
                hsic_rows["lin_mc"].append(_linear_hsic(e_mc["zp"], e_mc["zh"]))
                hsic_rows["rbf_mc"].append(_rbf_hsic(e_mc["zp"], e_mc["zh"]))

            # --- Audit B: Unsaturated brother-unit geometry ---
            for emb_k in ("zp", "zh", "zhp"):
                g = _compute_brother_geometry(
                    e_tr[emb_k], tr_ym, tr_yu,
                    e_auth[emb_k], auth_ym, auth_yu,
                    e_rog[emb_k], rog_ym,
                    multi_model_indices,
                )
                for mk, mv in g.items():
                    bro_rows[emb_k][mk].append(mv)

            # --- Audit C: Empirical Unseen-Rogue Bridge Subspace Test ---
            with torch.no_grad():
                U = m_oh.mosd.get_orthonormal_basis().detach().cpu().numpy().astype(np.float64)  # [D, r]

            # Known-model training centroids mu_m in raw z_h space (strictly from train_recs)
            model_mu_zh = np.zeros((len(known_models), e_tr["zh"].shape[1]), dtype=np.float64)
            for m_i in range(len(known_models)):
                mu_m = e_tr["zh"][tr_ym == m_i].mean(axis=0)
                model_mu_zh[m_i] = mu_m

            def _proj_norms(Z: np.ndarray) -> np.ndarray:
                return np.linalg.norm(Z @ U, axis=1)

            def _delta_proj_nearest_m(Z: np.ndarray) -> np.ndarray:
                # Apples-to-apples nearest known model centroid inside protocol subspace U
                ZU = Z @ U                              # [N, r]
                MU = model_mu_zh @ U                    # [M, r]
                dmat = np.linalg.norm(ZU[:, None, :] - MU[None, :, :], axis=2)  # [N, M]
                return np.min(dmat, axis=1)

            pn_auth = _proj_norms(e_auth["zh"])
            pn_rog = _proj_norms(e_rog["zh"])
            pn_uns = _proj_norms(e_uns["zh"])

            dp_auth = _delta_proj_nearest_m(e_auth["zh"])
            dp_rog = _delta_proj_nearest_m(e_rog["zh"])
            dp_uns = _delta_proj_nearest_m(e_uns["zh"])

            sb_auth = e_auth["bridge_cos"]
            sb_rog = e_rog["bridge_cos"]
            sb_uns = e_uns["bridge_cos"]

            bridge_rows["proj_norm_auth"].append(float(np.mean(pn_auth)))
            bridge_rows["proj_norm_rogue"].append(float(np.mean(pn_rog)))
            bridge_rows["proj_norm_unseen"].append(float(np.mean(pn_uns)))
            bridge_rows["delta_proj_auth"].append(float(np.mean(dp_auth)))
            bridge_rows["delta_proj_rogue"].append(float(np.mean(dp_rog)))
            bridge_rows["delta_proj_unseen"].append(float(np.mean(dp_uns)))
            bridge_rows["sbridge_auth"].append(float(np.mean(sb_auth)))
            bridge_rows["sbridge_rogue"].append(float(np.mean(sb_rog)))
            bridge_rows["sbridge_unseen"].append(float(np.mean(sb_uns)))

            sb_km = np.concatenate([sb_auth, sb_rog])
            bridge_rows["auc_sbridge_km_vs_unseen"].append(float(compute_auroc(sb_km, sb_uns)))
            bridge_rows["auc_sbridge_rogue_vs_unseen"].append(float(compute_auroc(sb_rog, sb_uns)))
            bridge_rows["auc_sbridge_auth_vs_rogue"].append(float(compute_auroc(sb_auth, sb_rog)))
            # Smaller delta_proj = closer to known model protocol subspace -> negate for AUROC
            bridge_rows["auc_deltaproj_rogue_vs_unseen"].append(float(compute_auroc(-dp_rog, -dp_uns)))

    # Assemble structured statistical report
    report = {
        "n_checkpoints": len(fold_ids),
        "audit_a_paired_hsic": {
            "linear_oh_orth_vs_raw": _paired_stats(hsic_rows["lin_oh_orth"], hsic_rows["lin_oh_raw"], fold_ids),
            "rbf_oh_orth_vs_raw": _paired_stats(hsic_rows["rbf_oh_orth"], hsic_rows["rbf_oh_raw"], fold_ids),
            "linear_oh_orth_vs_mc": _paired_stats(hsic_rows["lin_oh_orth"], hsic_rows["lin_mc"], fold_ids),
            "rbf_oh_orth_vs_mc": _paired_stats(hsic_rows["rbf_oh_orth"], hsic_rows["rbf_mc"], fold_ids),
            "raw_per_ckpt": hsic_rows,
        },
        "audit_b_unsaturated_brother_geometry": {
            "summary": {
                emb: {
                    mk: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
                    for mk, vals in md.items()
                }
                for emb, md in bro_rows.items()
            },
            "paired_tests": {
                mk: {
                    "zhp_vs_zh": _paired_stats(bro_rows["zhp"][mk], bro_rows["zh"][mk], fold_ids),
                    "zhp_vs_zp": _paired_stats(bro_rows["zhp"][mk], bro_rows["zp"][mk], fold_ids),
                    "zh_vs_zp": _paired_stats(bro_rows["zh"][mk], bro_rows["zp"][mk], fold_ids),
                }
                for mk in ("fisher_ratio", "min_angular_margin_deg", "rogue_knn_auroc")
            },
            "raw_per_ckpt": bro_rows,
        },
        "audit_c_unseen_rogue_bridge_assumption": {
            "summary": {
                k: {"mean": float(np.mean(v)), "std": float(np.std(v))}
                for k, v in bridge_rows.items()
            },
            "paired_tests": {
                "sbridge_rogue_vs_unseen": _paired_stats(bridge_rows["sbridge_rogue"], bridge_rows["sbridge_unseen"], fold_ids),
                "sbridge_auth_vs_rogue": _paired_stats(bridge_rows["sbridge_auth"], bridge_rows["sbridge_rogue"], fold_ids),
                "delta_proj_unseen_vs_rogue": _paired_stats(bridge_rows["delta_proj_unseen"], bridge_rows["delta_proj_rogue"], fold_ids),
                "delta_proj_rogue_vs_auth": _paired_stats(bridge_rows["delta_proj_rogue"], bridge_rows["delta_proj_auth"], fold_ids),
                "proj_norm_rogue_vs_unseen": _paired_stats(bridge_rows["proj_norm_rogue"], bridge_rows["proj_norm_unseen"], fold_ids),
            },
            "raw_per_ckpt": bridge_rows,
        },
    }
    return report


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Round-3 mechanistic frozen-checkpoint audits (SEALED == 0)")
    ap.add_argument("--paths", default=str(REPO_ROOT / "configs" / "paths_server.yaml"))
    ap.add_argument("--cfg", default=str(REPO_ROOT / "configs" / "default.yaml"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    paths_cfg = yaml.safe_load(open(args.paths, encoding="utf-8"))
    cfg = yaml.safe_load(open(args.cfg, encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rep = run_r3_frozen_audits(paths_cfg, cfg, device)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(out_p.suffix + ".tmp")
    tmp_p.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_p.replace(out_p)

    # Concise stdout summary
    a = rep["audit_a_paired_hsic"]
    print("=== AUDIT A: PAIRED HSIC (N=15 ckpts) ===")
    for k in ("linear_oh_orth_vs_raw", "rbf_oh_orth_vs_raw", "linear_oh_orth_vs_mc", "rbf_oh_orth_vs_mc"):
        s = a[k]
        print(f"  {k:24s}: {s['mean_b']:.4f} -> {s['mean_a']:.4f} (diff={s['mean_diff']:+.4f}, neg={s['n_neg']}/15, p_wilcox={s['p_wilcoxon']:.3e}, p_perm15={s['p_exact_signflip_15']:.4e}, fold_neg={s['fold_n_neg']}/5)")

    b = rep["audit_b_unsaturated_brother_geometry"]["summary"]
    print("=== AUDIT B: UNSATURATED BROTHER GEOMETRY (N=15 ckpts) ===")
    for emb in ("zp", "zh", "zhp"):
        print(f"  {emb:4s}: Fisher={b[emb]['fisher_ratio']['mean']:.3f}+-{b[emb]['fisher_ratio']['std']:.3f} | MinAng={b[emb]['min_angular_margin_deg']['mean']:.2f}deg+-{b[emb]['min_angular_margin_deg']['std']:.2f} | Rogue1NN_AUC={b[emb]['rogue_knn_auroc']['mean']:.4f}+-{b[emb]['rogue_knn_auroc']['std']:.4f}")

    c = rep["audit_c_unseen_rogue_bridge_assumption"]["summary"]
    cp = rep["audit_c_unseen_rogue_bridge_assumption"]["paired_tests"]
    print("=== AUDIT C: UNSEEN-ROGUE BRIDGE ASSUMPTION (N=15 ckpts) ===")
    print(f"  ||U^T z_h||_2          : Auth={c['proj_norm_auth']['mean']:.4f}, Rogue={c['proj_norm_rogue']['mean']:.4f}, Unseen={c['proj_norm_unseen']['mean']:.4f}")
    print(f"  ||U^T(z_h - mu_m)||_2  : Auth={c['delta_proj_auth']['mean']:.4f}, Rogue={c['delta_proj_rogue']['mean']:.4f}, Unseen={c['delta_proj_unseen']['mean']:.4f} (Unseen-Rogue p_wilcox={cp['delta_proj_unseen_vs_rogue']['p_wilcoxon']:.3e})")
    print(f"  S_bridge cosine        : Auth={c['sbridge_auth']['mean']:.4f}, Rogue={c['sbridge_rogue']['mean']:.4f}, Unseen={c['sbridge_unseen']['mean']:.4f} (Rogue-Unseen p_wilcox={cp['sbridge_rogue_vs_unseen']['p_wilcoxon']:.3e})")
    print(f"  S_bridge-only AUROC    : KM-vs-Unseen={c['auc_sbridge_km_vs_unseen']['mean']:.4f}, Rogue-vs-Unseen={c['auc_sbridge_rogue_vs_unseen']['mean']:.4f}, Auth-vs-Rogue={c['auc_sbridge_auth_vs_rogue']['mean']:.4f}")
    print(f"[DONE] Saved Round-3 frozen audits -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
