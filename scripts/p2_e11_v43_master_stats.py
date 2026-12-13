# -*- coding: utf-8 -*-
"""v4.3 Master Aggregator + Paired Bootstrap + Exact Permutation + Cross-Corpus Minimax Rank Regret.

Combines frozen v4.1, v4.2, and v4.3 Round-3 control runs strictly from archived JSONs:
  - DRFF-R2 Round-3 controls: raw_bridge (no Stiefel U), mc_joint_routing (MC + Soft Top-2 Joint Routing),
    and r16_unmasked (unmasked DRFF-R2 control).
  - DroneRFb-DIR Round-3 controls: mosd_rank_32 (Indoor + NLOS, 3 seeds each) enabling exact
    cross-corpus minimax rank regret analysis across {DRFF-R2, DIR Indoor, DIR NLOS} for
    {Adaptive Rank, Fixed r=16, Fixed r=32}.
  - Frozen audits: p2_v43_r3_audits.json (paired HSIC Wilcoxon/perm, unsaturated brother geometry,
    empirical unseen-rogue bridge audit) and p2_v43_mclf_cross_eval.json (Table IV MC-LateFusion).
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.p2_e8_v42_stats_and_aggregate import (
    HEADLINE_METRICS,
    V41_ROOT,
    V42_ROOT,
    _find_v41,
    load_preds,
    paired_unit_cluster_bootstrap_two_sided,
    summarize_3seed,
)
from src.metrics import compute_multigran_metrics

V43_ROOT = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\results_v43_rev")
TABLES_DIR = Path(r"Z:\Focuslab\No_43.杨子江论文支持\结果\paper2_orthohier\tables")


def _fast_auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    n_p, n_n = len(pos), len(neg)
    if n_p == 0 or n_n == 0:
        return 0.5
    both = np.concatenate([pos, neg])
    order = np.argsort(both, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    s = both[order]
    n = len(s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s[j] == s[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_r
        i = j
    return float((ranks[:n_p].sum() - n_p * (n_p + 1) / 2.0) / (n_p * n_n))


def _fast_all8_metrics(
    sm: np.ndarray, su: np.ndarray, dec: np.ndarray,
    ok_auth: np.ndarray, ok_rog: np.ndarray, ok_kunit: np.ndarray, err_xmod: np.ndarray,
    is_a: np.ndarray, is_r: np.ndarray, is_u: np.ndarray
) -> Dict[str, float]:
    na = max(1, int(is_a.sum()))
    nr = max(1, int(is_r.sum()))
    nu = max(1, int(is_u.sum()))
    known_acc = float(np.sum(ok_kunit)) / na
    xmod_err = float(np.sum(err_xmod)) / na
    ra = float(np.sum(ok_auth & (dec == 2))) / na
    rr_exact = float(np.sum(ok_rog & (dec == 1))) / nr
    rr_any = float(np.sum(is_r & (dec != 2))) / nr
    ru = float(np.sum(is_u & (dec == 0))) / nu
    strict_h = (3.0 / (1.0 / ra + 1.0 / rr_exact + 1.0 / ru)) if (ra > 0 and rr_exact > 0 and ru > 0) else 0.0
    joint_h = (3.0 / (1.0 / ra + 1.0 / rr_any + 1.0 / ru)) if (ra > 0 and rr_any > 0 and ru > 0) else 0.0
    y_true = np.where(is_u, 0, np.where(is_r, 1, 2))
    f1s = []
    for c in (0, 1, 2):
        tp = int(np.sum((y_true == c) & (dec == c)))
        fp = int(np.sum((y_true != c) & (dec == c)))
        fn = int(np.sum((y_true == c) & (dec != c)))
        f1s.append((2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)
    return {
        "known_unit_acc": known_acc,
        "cross_model_err_rate": xmod_err,
        "rogue_unit_auroc": _fast_auroc(su[is_a], su[is_r]),
        "unseen_model_auroc": _fast_auroc(sm[is_a | is_r], sm[is_u]),
        "rogue_vs_unseen_auroc": _fast_auroc(sm[is_r], sm[is_u]),
        "joint_h_score": joint_h,
        "strict_3way_h_score": strict_h,
        "three_way_macro_f1": float(np.mean(f1s)),
    }


def fast_paired_unit_cluster_bootstrap_two_sided(
    preds_a: Sequence[dict],
    preds_b: Sequence[dict],
    metrics: Sequence[str],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, object]:
    from scripts.p2_e8_v42_stats_and_aggregate import holm_bonferroni
    assert len(preds_a) == len(preds_b)
    by_unit: Dict[str, List[int]] = {}
    for idx, (ra, rb) in enumerate(zip(preds_a, preds_b)):
        assert ra["rec_id"] == rb["rec_id"] and ra["fold_id"] == rb["fold_id"]
        by_unit.setdefault(str(ra["true_unit"]), []).append(idx)
    units = sorted(by_unit.keys())
    n_u = len(units)
    unit_idx = [np.array(by_unit[u], dtype=np.int64) for u in units]

    def _pack(ps):
        sm = np.array([r["s_model"] for r in ps], dtype=np.float64)
        su = np.array([r["s_unit"] for r in ps], dtype=np.float64)
        dec = np.array([int(r["decision_3way"]) for r in ps], dtype=np.int64)
        roles = np.array([r["true_role"] for r in ps])
        is_a = roles == "authorized"
        is_r = roles == "rogue"
        is_u = roles == "unseen_model"
        ok_auth = is_a & np.array([r["final_unit"] == r["true_unit"] for r in ps])
        ok_rog = is_r & np.array([r["final_model"] == r["true_model"] for r in ps])
        ok_kunit = is_a & np.array([r["pred_unit"] == r["true_unit"] for r in ps])
        err_xmod = is_a & np.array([r["pred_model"] != r["true_model"] for r in ps])
        return sm, su, dec, ok_auth, ok_rog, ok_kunit, err_xmod, is_a, is_r, is_u

    pa = _pack(preds_a)
    pb = _pack(preds_b)
    ma = compute_multigran_metrics(preds_a)
    mb = compute_multigran_metrics(preds_b)
    chk = _fast_all8_metrics(*pa)
    for mk in metrics:
        assert abs(chk[mk] - float(ma[mk])) < 1e-4, f"Fast mismatch {mk}: {chk[mk]} vs {ma[mk]}"

    rng = np.random.default_rng(seed)
    deltas = {mk: np.zeros(n_boot, dtype=np.float64) for mk in metrics}
    for b in range(n_boot):
        drawn = rng.integers(0, n_u, size=n_u)
        idxs = np.concatenate([unit_idx[int(ui)] for ui in drawn])
        fa = _fast_all8_metrics(*(arr[idxs] for arr in pa))
        fb = _fast_all8_metrics(*(arr[idxs] for arr in pb))
        for mk in metrics:
            deltas[mk][b] = fa[mk] - fb[mk]

    raw_p, out = {}, {}
    for mk in metrics:
        arr = deltas[mk]
        pt = float(ma[mk]) - float(mb[mk])
        p_le = (float(np.sum(arr <= 0.0)) + 1.0) / (n_boot + 1.0)
        p_ge = (float(np.sum(arr >= 0.0)) + 1.0) / (n_boot + 1.0)
        p_2s = min(1.0, 2.0 * min(p_le, p_ge))
        raw_p[mk] = p_2s
        out[mk] = {
            "a_point": round(float(ma[mk]), 4),
            "b_point": round(float(mb[mk]), 4),
            "delta_pp": round(pt * 100.0, 2),
            "ci95_lo_pp": round(float(np.quantile(arr, 0.025)) * 100.0, 2),
            "ci95_hi_pp": round(float(np.quantile(arr, 0.975)) * 100.0, 2),
            "p_two_sided": round(p_2s, 4),
        }
    adj_p = holm_bonferroni(raw_p)
    for mk in metrics:
        out[mk]["p_holm"] = round(adj_p[mk], 4)
    return {"n_paired_evals": len(preds_a), "n_unit_clusters": n_u, "n_boot": n_boot, "metrics": out}


def _fast_dir_metrics(sm: np.ndarray, su: np.ndarray, dec: np.ndarray, ok_auth: np.ndarray, ok_rog: np.ndarray,
                      is_a: np.ndarray, is_r: np.ndarray, is_u: np.ndarray) -> Dict[str, float]:
    # decision codes: 0=UNSEEN, 1=ROGUE, 2=AUTH
    ra = float(np.sum(ok_auth & (dec == 2))) / max(1, int(is_a.sum()))
    rr = float(np.sum(ok_rog & (dec == 1))) / max(1, int(is_r.sum()))
    ru = float(np.sum(is_u & (dec == 0))) / max(1, int(is_u.sum()))
    strict_h = (3.0 / (1.0 / ra + 1.0 / rr + 1.0 / ru)) if (ra > 0 and rr > 0 and ru > 0) else 0.0

    # 3-Way Macro-F1 (0=Unseen, 1=Rogue, 2=Auth)
    y_true = np.where(is_u, 0, np.where(is_r, 1, 2))
    f1s = []
    for c in (0, 1, 2):
        tp = int(np.sum((y_true == c) & (dec == c)))
        fp = int(np.sum((y_true != c) & (dec == c)))
        fn = int(np.sum((y_true == c) & (dec != c)))
        f1s.append((2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0)

    return {
        "rogue_unit_auroc": _fast_auroc(su[is_a], su[is_r]),
        "unseen_model_auroc": _fast_auroc(sm[is_a | is_r], sm[is_u]),
        "rogue_vs_unseen_auroc": _fast_auroc(sm[is_r], sm[is_u]),
        "strict_3way_h_score": strict_h,
        "three_way_macro_f1": float(np.mean(f1s)),
    }


def exact_dir_unit_permutation(
    preds_a: Sequence[dict],
    preds_b: Sequence[dict],
    metrics: Sequence[str],
) -> Dict[str, dict]:
    """Exact 2^12 = 4,096 unit-cluster sign-flip permutation test on DroneRFb-DIR (fast exact NumPy)."""
    assert len(preds_a) == len(preds_b)
    by_unit: Dict[str, List[int]] = {}
    for idx, (ra, rb) in enumerate(zip(preds_a, preds_b)):
        assert ra["rec_id"] == rb["rec_id"] and ra["fold_id"] == rb["fold_id"]
        by_unit.setdefault(str(ra["true_unit"]), []).append(idx)
    units = sorted(by_unit.keys())
    n_u = len(units)
    assert n_u == 12, f"Expected 12 DIR units, got {n_u}"
    unit_idx = [np.array(by_unit[u], dtype=np.int64) for u in units]

    def _pack(ps):
        sm = np.array([r["s_model"] for r in ps], dtype=np.float64)
        su = np.array([r["s_unit"] for r in ps], dtype=np.float64)
        dec = np.array([int(r["decision_3way"]) for r in ps], dtype=np.int64)
        roles = np.array([r["true_role"] for r in ps])
        is_a = roles == "authorized"
        is_r = roles == "rogue"
        is_u = roles == "unseen_model"
        ok_auth = is_a & np.array([r["final_unit"] == r["true_unit"] for r in ps])
        ok_rog = is_r & np.array([r["final_model"] == r["true_model"] for r in ps])
        return sm, su, dec, ok_auth, ok_rog, is_a, is_r, is_u

    sm_a, su_a, dec_a, oka_a, okr_a, is_a, is_r, is_u = _pack(preds_a)
    sm_b, su_b, dec_b, oka_b, okr_b, _, _, _ = _pack(preds_b)

    ma = compute_multigran_metrics(preds_a)
    mb = compute_multigran_metrics(preds_b)
    obs = {mk: float(ma[mk]) - float(mb[mk]) for mk in metrics}
    # Verify fast evaluator matches exact compute_multigran_metrics to <1e-6
    chk_a = _fast_dir_metrics(sm_a, su_a, dec_a, oka_a, okr_a, is_a, is_r, is_u)
    for mk in metrics:
        assert abs(chk_a[mk] - float(ma[mk])) < 1e-4, f"Mismatch on {mk}: {chk_a[mk]} vs {ma[mk]}"

    ge_cnt = {mk: 0 for mk in metrics}
    total_perms = 1 << n_u
    for mask in range(total_perms):
        flip = np.zeros(len(preds_a), dtype=bool)
        for ui in range(n_u):
            if (mask >> ui) & 1:
                flip[unit_idx[ui]] = True
        p_ma = _fast_dir_metrics(
            np.where(flip, sm_b, sm_a), np.where(flip, su_b, su_a), np.where(flip, dec_b, dec_a),
            np.where(flip, oka_b, oka_a), np.where(flip, okr_b, okr_a), is_a, is_r, is_u
        )
        p_mb = _fast_dir_metrics(
            np.where(flip, sm_a, sm_b), np.where(flip, su_a, su_b), np.where(flip, dec_a, dec_b),
            np.where(flip, oka_a, oka_b), np.where(flip, okr_a, okr_b), is_a, is_r, is_u
        )
        for mk in metrics:
            if abs(p_ma[mk] - p_mb[mk]) >= abs(obs[mk]) - 1e-12:
                ge_cnt[mk] += 1

    return {
        mk: {
            "a_point": round(float(ma[mk]), 4),
            "b_point": round(float(mb[mk]), 4),
            "delta_pp": round(obs[mk] * 100.0, 2),
            "p_exact_perm": round(ge_cnt[mk] / float(total_perms), 6),
        }
        for mk in metrics
    }


def oracle_strict_h_pooled(preds: Sequence[dict]) -> float:
    """Exact pooled-grid oracle Strict 3-Way H-score matching p2_e9_r2_local_audits.py."""
    sm = np.array([r["s_model"] for r in preds], dtype=np.float64)
    su = np.array([r["s_unit"] for r in preds], dtype=np.float64)
    roles = np.array([r["true_role"] for r in preds])
    tmod = np.array([r["true_model"] for r in preds])
    tunit = np.array([r["true_unit"] for r in preds])
    pmod = np.array([r["pred_model"] for r in preds])
    punit = np.array([r["pred_unit"] for r in preds])

    is_a = roles == "authorized"
    is_r = roles == "rogue"
    is_u = roles == "unseen_model"
    ok_a = is_a & (punit == tunit)
    ok_r = is_r & (pmod == tmod)
    na, nr, nu = max(1, int(is_a.sum())), max(1, int(is_r.sum())), max(1, int(is_u.sum()))

    tm_grid = np.unique(np.quantile(sm, np.linspace(0.02, 0.98, 65)))
    tu_grid = np.unique(np.quantile(su, np.linspace(0.02, 0.98, 65)))
    best_h = 0.0
    for tm in tm_grid:
        pass_m = sm >= tm
        ru = float((is_u & (~pass_m)).sum()) / nu
        if ru <= 0:
            continue
        for tu in tu_grid:
            pass_u = su >= tu
            ra = float((ok_a & pass_m & pass_u).sum()) / na
            rr = float((ok_r & pass_m & (~pass_u)).sum()) / nr
            if ra > 0 and rr > 0:
                h = 3.0 / (1.0 / ra + 1.0 / rr + 1.0 / ru)
                if h > best_h:
                    best_h = h
    return round(float(best_h), 4)


def main() -> None:
    v42 = json.loads((TABLES_DIR / "p2_v42_master_summary.json").read_text(encoding="utf-8"))

    # Load all v4.3 3-seed groups
    r2_oh = [_find_v41("p2_v41_pilot", f"v41_r2_orthohier_osr_s{s}.json") for s in (42, 102, 202)]
    r2_mc = [_find_v41("p2_v41_pilot", f"v41_r2_naive_cascade_plus_s{s}.json") for s in (42, 102, 202)]
    r2_mclf = [V42_ROOT / f"v42_r2_mc_late_fusion_s{s}.json" for s in (42, 102, 202)]
    r2_raw_br = [V43_ROOT / f"v43_r2_raw_bridge_s{s}.json" for s in (42, 102, 202)]
    r2_mc_jr = [V43_ROOT / f"v43_r2_mc_joint_routing_s{s}.json" for s in (42, 102, 202)]
    r2_r16_unm = [V43_ROOT / f"v43_r2_r16_unmasked_s{s}.json" for s in (42, 102, 202)]
    r2_r16_msk = [V42_ROOT / f"v42_r2_abl_mosd_rank_16_s{s}.json" for s in (42, 102, 202)]
    r2_r32_msk = [
        _find_v41("p2_v41_abl", "v41_abl_mosd_rank_32_s42.json"),
        V42_ROOT / "v42_r2_abl_mosd_rank_32_s102.json",
        V42_ROOT / "v42_r2_abl_mosd_rank_32_s202.json",
    ]

    dir_in_oh = [_find_v41("p2_v41_pilot", f"v41_dir_in2in_orthohier_osr_s{s}.json") for s in (42, 102, 202)]
    dir_in_r16 = [V42_ROOT / f"v42_dir_in2in_r16_masked_s{s}.json" for s in (42, 102, 202)]
    dir_in_r32 = [V43_ROOT / f"v43_dir_in2in_mosd_rank_32_s{s}.json" for s in (42, 102, 202)]

    dir_out_oh = [_find_v41("p2_v41_pilot", f"v41_dir_in2out_orthohier_osr_s{s}.json") for s in (42, 102, 202)]
    dir_out_r16 = [V42_ROOT / f"v42_dir_in2out_r16_masked_s{s}.json" for s in (42, 102, 202)]
    dir_out_r32 = [V43_ROOT / f"v43_dir_in2out_mosd_rank_32_s{s}.json" for s in (42, 102, 202)]

    r3_controls = {
        "drff_r2_raw_bridge": summarize_3seed(r2_raw_br),
        "drff_r2_mc_joint_routing": summarize_3seed(r2_mc_jr),
        "drff_r2_r16_unmasked": summarize_3seed(r2_r16_unm),
        "dir_in2in_mosd_rank_32": summarize_3seed(dir_in_r32),
        "dir_in2out_mosd_rank_32": summarize_3seed(dir_out_r32),
    }

    # Oracle pooled Strict H across key DRFF-R2 comparisons
    oracle_r2 = {
        "orthohier_osr": oracle_strict_h_pooled(load_preds(r2_oh)),
        "raw_bridge": oracle_strict_h_pooled(load_preds(r2_raw_br)),
        "mc_joint_routing": oracle_strict_h_pooled(load_preds(r2_mc_jr)),
        "r16_unmasked": oracle_strict_h_pooled(load_preds(r2_r16_unm)),
        "matched_cascade": oracle_strict_h_pooled(load_preds(r2_mc)),
        "mc_late_fusion": oracle_strict_h_pooled(load_preds(r2_mclf)),
    }

    # Paired two-sided unit-cluster bootstrap + Holm-Bonferroni
    boot_metrics = [
        "known_unit_acc", "cross_model_err_rate", "rogue_unit_auroc",
        "unseen_model_auroc", "rogue_vs_unseen_auroc", "joint_h_score",
        "strict_3way_h_score", "three_way_macro_f1",
    ]
    pairwise = {
        "drff_r2_oh_vs_raw_bridge": fast_paired_unit_cluster_bootstrap_two_sided(load_preds(r2_oh), load_preds(r2_raw_br), boot_metrics),
        "drff_r2_oh_vs_mc_joint_routing": fast_paired_unit_cluster_bootstrap_two_sided(load_preds(r2_oh), load_preds(r2_mc_jr), boot_metrics),
        "drff_r2_oh_vs_r16_unmasked": fast_paired_unit_cluster_bootstrap_two_sided(load_preds(r2_oh), load_preds(r2_r16_unm), boot_metrics),
        "drff_r2_r16_masked_vs_r16_unmasked": fast_paired_unit_cluster_bootstrap_two_sided(load_preds(r2_r16_msk), load_preds(r2_r16_unm), boot_metrics),
        "dir_in2in_oh_vs_r32": fast_paired_unit_cluster_bootstrap_two_sided(load_preds(dir_in_oh), load_preds(dir_in_r32), boot_metrics),
        "dir_in2out_oh_vs_r32": fast_paired_unit_cluster_bootstrap_two_sided(load_preds(dir_out_oh), load_preds(dir_out_r32), boot_metrics),
    }

    # Exact 2^12 permutation on DIR for Adaptive vs Fixed r=32
    perm_dir = {
        "dir_in2in_adapt_vs_r32": exact_dir_unit_permutation(load_preds(dir_in_oh), load_preds(dir_in_r32), ["rogue_unit_auroc", "unseen_model_auroc", "rogue_vs_unseen_auroc", "strict_3way_h_score", "three_way_macro_f1"]),
        "dir_in2out_adapt_vs_r32": exact_dir_unit_permutation(load_preds(dir_out_oh), load_preds(dir_out_r32), ["rogue_unit_auroc", "unseen_model_auroc", "rogue_vs_unseen_auroc", "strict_3way_h_score", "three_way_macro_f1"]),
    }

    # Cross-corpus Minimax Rank Regret Table across {DRFF-R2, DIR Indoor, DIR NLOS} for {Adaptive, r=16, r=32}
    rank_matrix = {
        "DRFF-R2": {
            "adaptive": v42["r2_3seed_ablations"]["full_adapt"],
            "r16": v42["r2_3seed_ablations"]["mosd_rank_16"],
            "r32": v42["r2_3seed_ablations"]["mosd_rank_32"],
        },
        "DIR-Indoor": {
            "adaptive": v42["dir_2x2_factorial"]["dir_in2in"]["adapt_masked"],
            "r16": v42["dir_2x2_factorial"]["dir_in2in"]["r16_masked"],
            "r32": r3_controls["dir_in2in_mosd_rank_32"],
        },
        "DIR-NLOS": {
            "adaptive": v42["dir_2x2_factorial"]["dir_in2out"]["adapt_masked"],
            "r16": v42["dir_2x2_factorial"]["dir_in2out"]["r16_masked"],
            "r32": r3_controls["dir_in2out_mosd_rank_32"],
        },
    }
    regret = {}
    for mk in ("strict_3way_h_score", "three_way_macro_f1", "rogue_unit_auroc", "rogue_vs_unseen_auroc"):
        regret[mk] = {}
        bests_ds = {ds: max(rank_matrix[ds][rk][mk]["point"] for rk in ("adaptive", "r16", "r32")) for ds in rank_matrix}
        for rk in ("adaptive", "r16", "r32"):
            regs = {ds: round((bests_ds[ds] - rank_matrix[ds][rk][mk]["point"]) * 100.0, 2) for ds in rank_matrix}
            vals = {ds: rank_matrix[ds][rk][mk]["point"] for ds in rank_matrix}
            regret[mk][rk] = {
                "values": vals,
                "mean_value": round(float(np.mean(list(vals.values()))), 4),
                "regret_pp_by_corpus": regs,
                "max_regret_pp": round(max(regs.values()), 2),
                "mean_regret_pp": round(float(np.mean(list(regs.values()))), 2),
            }

    out = {
        "r3_controls": r3_controls,
        "oracle_strict_h_drff_r2": oracle_r2,
        "pairwise_two_sided_holm": pairwise,
        "exact_dir_perm_vs_r32": perm_dir,
        "cross_corpus_minimax_rank_regret": regret,
    }
    out_p = TABLES_DIR / "p2_v43_master_summary.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== V4.3 ROUND-3 CONTROLS (3-SEED POOLED) ===")
    for k, d in r3_controls.items():
        print(
            f"  {k:26s} | Known={d['known_unit_acc']['point']:.4f} XMod={d['cross_model_err_rate']['point']:.4f} "
            f"RogAUC={d['rogue_unit_auroc']['point']:.4f} UnsAUC={d['unseen_model_auroc']['point']:.4f} "
            f"RvU={d['rogue_vs_unseen_auroc']['point']:.4f} JointH={d['joint_h_score']['point']:.4f} "
            f"StrictH={d['strict_3way_h_score']['point']:.4f} F1={d['three_way_macro_f1']['point']:.4f}"
        )

    print("\n=== ORACLE POOLED STRICT H (DRFF-R2) ===")
    for k, v in oracle_r2.items():
        print(f"  {k:20s}: {v:.4f}")

    print("\n=== PAIRED TWO-SIDED UNIT-CLUSTER BOOTSTRAP ===")
    for cname, res in pairwise.items():
        print(f"  [{cname}]")
        for mk in ("rogue_unit_auroc", "unseen_model_auroc", "rogue_vs_unseen_auroc", "strict_3way_h_score", "three_way_macro_f1"):
            m = res["metrics"][mk]
            print(f"    {mk:22s}: {m['a_point']:.4f} vs {m['b_point']:.4f} (delta={m['delta_pp']:+.2f}pp, 95%CI=[{m['ci95_lo_pp']:+.2f},{m['ci95_hi_pp']:+.2f}], p={m['p_two_sided']:.4f}, p_H={m['p_holm']:.4f})")

    print("\n=== EXACT 2^12 DIR PERMUTATION (ADAPTIVE VS R=32) ===")
    for cname, res in perm_dir.items():
        print(f"  [{cname}]")
        for mk, m in res.items():
            print(f"    {mk:22s}: {m['a_point']:.4f} vs {m['b_point']:.4f} (delta={m['delta_pp']:+.2f}pp, p_perm={m['p_exact_perm']:.4f})")

    print("\n=== CROSS-CORPUS MINIMAX RANK REGRET (STRICT H & 3-WAY F1) ===")
    for mk in ("strict_3way_h_score", "three_way_macro_f1"):
        print(f"  [{mk}]")
        for rk in ("adaptive", "r16", "r32"):
            rr = regret[mk][rk]
            print(f"    {rk:10s}: mean={rr['mean_value']:.4f} | vals={rr['values']} | max_regret={rr['max_regret_pp']:.2f}pp | mean_regret={rr['mean_regret_pp']:.2f}pp")


if __name__ == "__main__":
    main()
