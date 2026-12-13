"""Multi-Granularity Open-Set Evaluation Metrics & Physical-Unit Cluster Bootstrap CI.

Strictly adheres to Focuslab statistical & open-set discipline:
  - Always reports Same-Model Rogue AUROC / OSCR / TUR@95%TKR separately (Cross-project B2)
  - Always reports Cross-Model Confusion Rate on known-unit errors (L-P17-08)
  - Always reports per-owner whitelist acceptance & imposter penetration (L-P17-32)
  - Statistical unit for 95% CI and paired tests is the PHYSICAL UNIT CLUSTER (L-P08-06, A5)
  - Pre-registered 4-quadrant Go/No-Go outcome classification (L-P17-31)
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .models.sn_hro import (
    DECISION_AUTHORIZED_UNIT,
    DECISION_SAME_MODEL_ROGUE,
    DECISION_UNKNOWN_MODEL,
)


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC (higher score = positive/known)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Vectorized tie-aware U-statistic
    diff = pos[:, None] - neg[None, :]
    u = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return u / float(len(pos) * len(neg))


def compute_oscr(
    known_scores: np.ndarray,
    known_correct: np.ndarray,
    unknown_scores: np.ndarray,
) -> float:
    """Open-Set Classification Rate (OSCR): AUC of CCR(tau) vs FPR(tau)."""
    ks = np.asarray(known_scores, dtype=np.float64)
    kc = np.asarray(known_correct, dtype=np.bool_)
    us = np.asarray(unknown_scores, dtype=np.float64)
    if len(ks) == 0 or len(us) == 0:
        return float("nan")

    thresholds = np.unique(np.concatenate([ks, us]))
    thresholds = np.sort(thresholds)[::-1]  # high -> low: FPR increases from 0 -> 1
    fprs = [0.0]
    ccrs = [0.0]
    for tau in thresholds:
        fpr = float(np.mean(us >= tau))
        ccr = float(np.mean((ks >= tau) & kc))
        fprs.append(fpr)
        ccrs.append(ccr)
    fprs.append(1.0)
    ccrs.append(float(np.mean(kc)))
    fpr_arr = np.asarray(fprs, dtype=np.float64)
    ccr_arr = np.asarray(ccrs, dtype=np.float64)
    order = np.argsort(fpr_arr, kind="mergesort")
    return float(np.trapezoid(ccr_arr[order], fpr_arr[order]))


def compute_tur_at_tkr(
    known_scores: np.ndarray,
    unknown_scores: np.ndarray,
    target_tkr: float = 0.95,
) -> float:
    """True Unknown Rejection Rate (TUR = 1 - FPR) at fixed True Known Recall (e.g. 95%)."""
    ks = np.asarray(known_scores, dtype=np.float64)
    us = np.asarray(unknown_scores, dtype=np.float64)
    if len(ks) == 0 or len(us) == 0:
        return float("nan")
    tau = float(np.quantile(ks, 1.0 - target_tkr))
    return float(np.mean(us < tau))


def compute_multigran_metrics(records: Sequence[Dict[str, object]]) -> Dict[str, float]:
    """Compute full suite of multi-granularity metrics from per-recording prediction dicts."""
    auth = [r for r in records if r["true_role"] == "authorized"]
    rogue = [r for r in records if r["true_role"] == "rogue"]
    unseen = [r for r in records if r["true_role"] == "unseen_model"]

    # 1. Closed-set Authorized Known Unit & Model metrics
    auth_u_correct = np.array([r["pred_unit"] == r["true_unit"] for r in auth], dtype=np.bool_)
    auth_m_correct = np.array([r["pred_model"] == r["true_model"] for r in auth], dtype=np.bool_)
    known_unit_acc = float(np.mean(auth_u_correct)) if len(auth) else float("nan")
    known_model_acc = float(np.mean(auth_m_correct)) if len(auth) else float("nan")

    # Cross-model confusion metrics (L-P17-08)
    n_unit_err = int(np.sum(~auth_u_correct))
    n_cross_mod_err = int(np.sum((~auth_u_correct) & (~auth_m_correct)))
    cross_model_err_rate = float(np.mean(~auth_m_correct)) if len(auth) else float("nan")
    cross_model_err_share = float(n_cross_mod_err / n_unit_err) if n_unit_err > 0 else 0.0

    # 2. Unseen-Model Open-Set metrics (Known-Model [auth+rogue] vs Unseen-Model, using s_model)
    known_mod_recs = auth + rogue
    km_s = np.array([float(r["s_model"]) for r in known_mod_recs], dtype=np.float64)
    km_c = np.array([r["pred_model"] == r["true_model"] for r in known_mod_recs], dtype=np.bool_)
    um_s = np.array([float(r["s_model"]) for r in unseen], dtype=np.float64)

    unseen_model_auroc = compute_auroc(km_s, um_s)
    unseen_model_oscr = compute_oscr(km_s, km_c, um_s)
    unseen_model_tur95 = compute_tur_at_tkr(km_s, um_s, target_tkr=0.95)

    # Also auth-only vs unseen-model AND rogue-only vs unseen-model AUROC
    auth_sm = np.array([float(r["s_model"]) for r in auth], dtype=np.float64)
    rogue_sm = np.array([float(r["s_model"]) for r in rogue], dtype=np.float64)
    auth_vs_unseen_auroc = compute_auroc(auth_sm, um_s)
    rogue_vs_unseen_auroc = compute_auroc(rogue_sm, um_s)

    # 3. Same-Model Rogue Unit Open-Set metrics (STRICTLY Subset A vs Subset B, using s_unit!)
    auth_su = np.array([float(r["s_unit"]) for r in auth], dtype=np.float64)
    rogue_su = np.array([float(r["s_unit"]) for r in rogue], dtype=np.float64)
    rogue_auroc = compute_auroc(auth_su, rogue_su)
    rogue_oscr = compute_oscr(auth_su, auth_u_correct, rogue_su)
    rogue_tur95 = compute_tur_at_tkr(auth_su, rogue_su, target_tkr=0.95)

    # Per-model macro-averaged Same-Model Rogue AUROC (prevents recording-count skew)
    per_model_rogue_aucs: List[float] = []
    rogue_models = sorted({str(r["true_model"]) for r in rogue})
    for mod in rogue_models:
        a_m = np.array([float(r["s_unit"]) for r in auth if str(r["true_model"]) == mod], dtype=np.float64)
        rg_m = np.array([float(r["s_unit"]) for r in rogue if str(r["true_model"]) == mod], dtype=np.float64)
        if len(a_m) > 0 and len(rg_m) > 0:
            per_model_rogue_aucs.append(compute_auroc(a_m, rg_m))
    rogue_auroc_macro_model = float(np.mean(per_model_rogue_aucs)) if per_model_rogue_aucs else float("nan")

    # 4. Calibrated 3-Way Operating-Point metrics & Whitelist Security Rates (L-P17-32)
    auth_correct_accept = (
        float(
            np.mean(
                [
                    (int(r["decision_3way"]) == DECISION_AUTHORIZED_UNIT)
                    and (r["final_unit"] == r["true_unit"])
                    for r in auth
                ]
            )
        )
        if len(auth)
        else float("nan")
    )
    rogue_reject_rate = (
        float(np.mean([int(r["decision_3way"]) != DECISION_AUTHORIZED_UNIT for r in rogue]))
        if len(rogue)
        else float("nan")
    )
    rogue_exact_3way_rate = (
        float(
            np.mean(
                [
                    (int(r["decision_3way"]) == DECISION_SAME_MODEL_ROGUE)
                    and (r["final_model"] == r["true_model"])
                    for r in rogue
                ]
            )
        )
        if len(rogue)
        else float("nan")
    )
    rogue_false_accept_rate = (
        float(np.mean([int(r["decision_3way"]) == DECISION_AUTHORIZED_UNIT for r in rogue]))
        if len(rogue)
        else float("nan")
    )
    unseen_reject_rate = (
        float(np.mean([int(r["decision_3way"]) == DECISION_UNKNOWN_MODEL for r in unseen]))
        if len(unseen)
        else float("nan")
    )
    unseen_penetration_rate = (
        float(np.mean([int(r["decision_3way"]) == DECISION_AUTHORIZED_UNIT for r in unseen]))
        if len(unseen)
        else float("nan")
    )

    # Joint Multi-Granularity H-score (harmonic mean of the 3 core security pillars)
    pillars = [auth_correct_accept, rogue_reject_rate, unseen_reject_rate]
    if all(np.isfinite(p) and p > 0 for p in pillars):
        joint_h_score = float(3.0 / sum(1.0 / p for p in pillars))
    elif all(np.isfinite(p) for p in pillars):
        joint_h_score = 0.0
    else:
        joint_h_score = float("nan")

    # Strict 3-Way H-score: requires authorized->2&correct, rogue->1&correct_model, unseen->0!
    strict_pillars = [auth_correct_accept, rogue_exact_3way_rate, unseen_reject_rate]
    if all(np.isfinite(p) and p > 0 for p in strict_pillars):
        strict_3way_h_score = float(3.0 / sum(1.0 / p for p in strict_pillars))
    elif all(np.isfinite(p) for p in strict_pillars):
        strict_3way_h_score = 0.0
    else:
        strict_3way_h_score = float("nan")

    # 3-Way Macro-F1 across {0: UNKNOWN_MODEL, 1: SAME_MODEL_ROGUE, 2: AUTHORIZED_UNIT}
    role_to_cls = {
        "unseen_model": DECISION_UNKNOWN_MODEL,
        "rogue": DECISION_SAME_MODEL_ROGUE,
        "authorized": DECISION_AUTHORIZED_UNIT,
    }
    y_true_3 = np.array([role_to_cls[str(r["true_role"])] for r in records], dtype=np.int64)
    y_pred_3 = np.array([int(r["decision_3way"]) for r in records], dtype=np.int64)
    f1s = []
    for c in (DECISION_UNKNOWN_MODEL, DECISION_SAME_MODEL_ROGUE, DECISION_AUTHORIZED_UNIT):
        tp = int(np.sum((y_true_3 == c) & (y_pred_3 == c)))
        fp = int(np.sum((y_true_3 != c) & (y_pred_3 == c)))
        fn = int(np.sum((y_true_3 == c) & (y_pred_3 != c)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1s.append((2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    three_way_macro_f1 = float(np.mean(f1s))

    return {
        "n_auth": float(len(auth)),
        "n_rogue": float(len(rogue)),
        "n_unseen": float(len(unseen)),
        "known_unit_acc": known_unit_acc,
        "known_model_acc": known_model_acc,
        "cross_model_err_rate": cross_model_err_rate,
        "cross_model_err_share": cross_model_err_share,
        "unseen_model_auroc": unseen_model_auroc,
        "unseen_model_oscr": unseen_model_oscr,
        "unseen_model_tur95": unseen_model_tur95,
        "auth_vs_unseen_auroc": auth_vs_unseen_auroc,
        "rogue_vs_unseen_auroc": rogue_vs_unseen_auroc,
        "rogue_unit_auroc": rogue_auroc,
        "rogue_unit_auroc_macro_model": rogue_auroc_macro_model,
        "rogue_unit_oscr": rogue_oscr,
        "rogue_unit_tur95": rogue_tur95,
        "auth_correct_accept_rate": auth_correct_accept,
        "rogue_reject_rate": rogue_reject_rate,
        "rogue_exact_3way_rate": rogue_exact_3way_rate,
        "rogue_false_accept_rate": rogue_false_accept_rate,
        "unseen_reject_rate": unseen_reject_rate,
        "unseen_penetration_rate": unseen_penetration_rate,
        "joint_h_score": joint_h_score,
        "strict_3way_h_score": strict_3way_h_score,
        "three_way_macro_f1": three_way_macro_f1,
    }


def hierarchical_unit_cluster_bootstrap(
    records: Sequence[Dict[str, object]],
    metric_keys: Sequence[str],
    n_resamples: int = 2000,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """Physical-unit cluster bootstrap 95% CI (L-P08-06, Cross-project A5).

    Resamples physical unit clusters within each true_role stratum (authorized / rogue / unseen_model)
    so every resample preserves all 3 open-set roles and never treats windows/recordings of the
    same drone as independent observations.
    """
    rng = np.random.default_rng(seed)
    point = compute_multigran_metrics(records)

    # Group recordings by (true_role, true_unit)
    clusters_by_role: Dict[str, Dict[str, List[Dict[str, object]]]] = {
        "authorized": {},
        "rogue": {},
        "unseen_model": {},
    }
    for r in records:
        role = str(r["true_role"])
        uid = str(r["true_unit"])
        clusters_by_role.setdefault(role, {}).setdefault(uid, []).append(r)

    role_unit_lists = {role: sorted(u_map.keys()) for role, u_map in clusters_by_role.items()}
    samples: Dict[str, List[float]] = {k: [] for k in metric_keys}

    for _ in range(n_resamples):
        boot_recs: List[Dict[str, object]] = []
        for role, u_list in role_unit_lists.items():
            if not u_list:
                continue
            drawn = rng.choice(len(u_list), size=len(u_list), replace=True)
            for idx in drawn:
                boot_recs.extend(clusters_by_role[role][u_list[int(idx)]])
        m_boot = compute_multigran_metrics(boot_recs)
        for k in metric_keys:
            val = m_boot.get(k, float("nan"))
            if np.isfinite(val):
                samples[k].append(float(val))

    out: Dict[str, Dict[str, float]] = {}
    for k in metric_keys:
        arr = np.asarray(samples[k], dtype=np.float64)
        out[k] = {
            "point": float(point.get(k, float("nan"))),
            "ci95_lo": float(np.quantile(arr, 0.025)) if len(arr) else float("nan"),
            "ci95_hi": float(np.quantile(arr, 0.975)) if len(arr) else float("nan"),
            "std": float(np.std(arr)) if len(arr) else float("nan"),
        }
    return out


def paired_unit_cluster_bootstrap(
    records_a: Sequence[Dict[str, object]],
    records_b: Sequence[Dict[str, object]],
    metric_keys: Sequence[str],
    n_resamples: int = 2000,
    seed: int = 2026,
) -> Dict[str, Dict[str, float]]:
    """Paired physical-unit cluster bootstrap for Delta = Metric(A) - Metric(B)."""
    rng = np.random.default_rng(seed)
    pt_a = compute_multigran_metrics(records_a)
    pt_b = compute_multigran_metrics(records_b)

    def _group(recs: Sequence[Dict[str, object]]) -> Dict[str, Dict[str, List[Dict[str, object]]]]:
        g: Dict[str, Dict[str, List[Dict[str, object]]]] = {"authorized": {}, "rogue": {}, "unseen_model": {}}
        for r in recs:
            g.setdefault(str(r["true_role"]), {}).setdefault(str(r["true_unit"]), []).append(r)
        return g

    ga, gb = _group(records_a), _group(records_b)
    role_units = {
        role: sorted(set(ga.get(role, {}).keys()) & set(gb.get(role, {}).keys()))
        for role in ("authorized", "rogue", "unseen_model")
    }
    deltas: Dict[str, List[float]] = {k: [] for k in metric_keys}

    for _ in range(n_resamples):
        ba: List[Dict[str, object]] = []
        bb: List[Dict[str, object]] = []
        for role, u_list in role_units.items():
            if not u_list:
                continue
            drawn = rng.choice(len(u_list), size=len(u_list), replace=True)
            for idx in drawn:
                u = u_list[int(idx)]
                ba.extend(ga[role][u])
                bb.extend(gb[role][u])
        ma = compute_multigran_metrics(ba)
        mb = compute_multigran_metrics(bb)
        for k in metric_keys:
            va, vb = ma.get(k, float("nan")), mb.get(k, float("nan"))
            if np.isfinite(va) and np.isfinite(vb):
                deltas[k].append(float(va - vb))

    out: Dict[str, Dict[str, float]] = {}
    for k in metric_keys:
        arr = np.asarray(deltas[k], dtype=np.float64)
        delta_pt = float(pt_a.get(k, float("nan")) - pt_b.get(k, float("nan")))
        p_one = float(np.mean(arr <= 0.0)) if len(arr) else float("nan")
        out[k] = {
            "delta": delta_pt,
            "ci95_lo": float(np.quantile(arr, 0.025)) if len(arr) else float("nan"),
            "ci95_hi": float(np.quantile(arr, 0.975)) if len(arr) else float("nan"),
            "p_boot_one_sided": p_one,
        }
    return out


def classify_four_quadrant_gate(
    delta: float,
    ci_lo: float,
    ci_hi: float,
    threshold: float,
) -> str:
    """Pre-registered 4-quadrant Go/No-Go outcome naming (L-P17-31)."""
    if not (np.isfinite(delta) and np.isfinite(ci_lo) and np.isfinite(ci_hi)):
        return "INCONCLUSIVE"
    if ci_lo > 0.0 and delta >= threshold:
        return "GO_LARGE_EFFECT"
    if ci_lo > 0.0 and delta < threshold:
        return "CONDITIONAL_SMALL_SIGNIFICANT"
    if ci_lo <= 0.0 and ci_hi >= threshold:
        return "INCONCLUSIVE_UNDERPOWERED"
    return "NO_GO_NULL_OR_NEGATIVE"
