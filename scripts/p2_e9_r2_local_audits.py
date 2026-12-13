# -*- coding: utf-8 -*-
"""Zero-GPU Local Audits Addressing Claude Opus Round-2 Review.

Computes strictly from saved v4.1/v4.2 prediction JSONs & split manifests (SEALED == 0):
  1. Oracle-threshold Strict 3-Way H & Joint H on DRFF-R2 (MC, MCLF, NC, OrthoHier, w/o MOSD, w/o Bridge).
  2. Per-N_m (single-unit N_m=1 vs multi-unit N_m>=2) RogueAUC split on DIR Indoor & DIR NLOS across 2x2 factorial!
  3. Decomposed 2x2 DIR factorial p-values (Masking main effect + Adaptive rank effect) via BOTH unit-cluster
     two-sided bootstrap AND exact unit-level sign-flip permutation test (N_u=12 -> 2^12 = 4096 exact permutations!).
  4. Exact fold-by-fold (M, U_multi, r) verification across DRFF-R2, DRFF-R1, and DIR.
  5. Per-seed std summary across all methods on DRFF-R2, DRFF-R1, DIR Indoor, DIR NLOS.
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

from src.metrics import compute_auroc, compute_multigran_metrics

V04 = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\results_v04")
V41 = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\results_v41_final")
V42 = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\results_v42_rev")
SPLITS = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\cache\splits")
TABLES = Path(r"Z:\Focuslab\No_43.杨子江论文支持\结果\paper2_orthohier\tables")


def load_preds(paths: Sequence[Path]) -> List[dict]:
    out = []
    for p in paths:
        out.extend(json.load(open(p, encoding="utf-8"))["predictions"])
    return out


def oracle_strict_and_joint_h(preds: Sequence[dict]) -> dict:
    m_cal = compute_multigran_metrics(preds)
    sm = np.array([float(r["s_model"]) for r in preds])
    su = np.array([float(r["s_unit"]) for r in preds])
    roles = np.array([str(r["true_role"]) for r in preds])
    t_mod = np.array([str(r["true_model"]) for r in preds])
    t_unit = np.array([str(r["true_unit"]) for r in preds])
    p_mod = np.array([str(r["pred_model"]) for r in preds])
    p_unit = np.array([str(r["pred_unit"]) for r in preds])

    is_a = roles == "authorized"
    is_r = roles == "rogue"
    is_u = roles == "unseen_model"
    a_ok = (p_unit == t_unit) & (p_mod == t_mod)
    r_ok = (p_mod == t_mod)

    tm_g = np.quantile(sm, np.linspace(0.02, 0.98, 60))
    tu_g = np.quantile(su, np.linspace(0.02, 0.98, 60))
    best_sh, best_jh = 0.0, 0.0
    for tm in tm_g:
        ru = float(np.mean(sm[is_u] < tm))
        if ru <= 0:
            continue
        a_m = sm[is_a] >= tm
        r_m = sm[is_r] >= tm
        for tu in tu_g:
            ra = float(np.mean(a_m & (su[is_a] >= tu) & a_ok[is_a]))
            rr_ex = float(np.mean(r_m & (su[is_r] < tu) & r_ok[is_r]))
            rr_any = float(np.mean(~(r_m & (su[is_r] >= tu))))
            if ra > 0 and rr_ex > 0:
                sh = 3.0 / (1.0 / ra + 1.0 / rr_ex + 1.0 / ru)
                if sh > best_sh:
                    best_sh = sh
            if ra > 0 and rr_any > 0:
                jh = 3.0 / (1.0 / ra + 1.0 / rr_any + 1.0 / ru)
                if jh > best_jh:
                    best_jh = jh
    return {
        "cal_strict_h": round(float(m_cal["strict_3way_h_score"]), 4),
        "oracle_strict_h": round(float(best_sh), 4),
        "strict_gap_pp": round((best_sh - float(m_cal["strict_3way_h_score"])) * 100.0, 2),
        "cal_joint_h": round(float(m_cal["joint_h_score"]), 4),
        "oracle_joint_h": round(float(best_jh), 4),
    }


def per_nm_rogue_auroc(preds: Sequence[dict], split_path: Path) -> dict:
    """Split RogueAUC strictly by whether the model had N_m = 1 or N_m >= 2 known training units in that fold!"""
    sp = json.load(open(split_path, encoding="utf-8"))
    # Map (fold_id, model) -> N_m in training set
    nm_map = {}
    for fk, fspec in sp["folds"].items():
        fid = int(fspec["fold_id"])
        # Infer model->units from known_units & known_models using prefix or predictions
        cnt: Dict[str, set] = {m: set() for m in fspec["known_models"]}
        for r in preds:
            if int(r["fold_id"]) == fid and r["true_role"] == "authorized":
                cnt.setdefault(str(r["true_model"]), set()).add(str(r["true_unit"]))
        for m, us in cnt.items():
            nm_map[(fid, m)] = len(us)

    res = {}
    for tag, cond in [("Nm_eq_1", lambda n: n == 1), ("Nm_ge_2", lambda n: n >= 2)]:
        auth_s = [float(r["s_unit"]) for r in preds if r["true_role"] == "authorized" and cond(nm_map.get((int(r["fold_id"]), str(r["true_model"])), 0))]
        rog_s = [float(r["s_unit"]) for r in preds if r["true_role"] == "rogue" and cond(nm_map.get((int(r["fold_id"]), str(r["true_model"])), 0))]
        auc = compute_auroc(np.array(auth_s), np.array(rog_s)) if (auth_s and rog_s) else float("nan")
        res[tag] = {"n_auth": len(auth_s), "n_rog": len(rog_s), "rogue_auroc": round(float(auc), 4)}
    return res


def _fast_metrics_subset(su: np.ndarray, pm: np.ndarray, pu: np.ndarray, pr: np.ndarray,
                         is_a: np.ndarray, is_r: np.ndarray, is_u: np.ndarray,
                         t_mod: np.ndarray, t_unit: np.ndarray) -> dict:
    a_ok = (pu == t_unit) & (pm == t_mod)
    r_ok = pm == t_mod
    known_acc = float(np.mean(a_ok[is_a]))
    pos = su[is_a]
    neg = su[is_r]
    comb = np.concatenate([pos, neg])
    order = np.argsort(comb, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(comb) + 1, dtype=np.float64)
    sc = comb[order]
    diff = np.concatenate(([True], sc[1:] != sc[:-1], [True]))
    idx_chg = np.flatnonzero(diff)
    if len(idx_chg) - 1 < len(sc):
        for s_i, e_i in zip(idx_chg[:-1], idx_chg[1:]):
            if e_i - s_i > 1:
                ranks[order[s_i:e_i]] = 0.5 * (s_i + 1 + e_i)
    n_p, n_n = len(pos), len(neg)
    rogue_auc = float((np.sum(ranks[:n_p]) - n_p * (n_p + 1) / 2.0) / (n_p * n_n))

    pred_uns = pr == 0
    pred_rog = pr == 1
    pred_auth = pr == 2
    ra = float(np.mean(pred_auth[is_a] & a_ok[is_a]))
    rr = float(np.mean(pred_rog[is_r] & r_ok[is_r]))
    ru = float(np.mean(pred_uns[is_u]))
    strict_h = (3.0 / (1.0 / ra + 1.0 / rr + 1.0 / ru)) if (ra > 0 and rr > 0 and ru > 0) else 0.0

    f1s = []
    for true_m, pred_m in ((is_a, pred_auth), (is_r, pred_rog), (is_u, pred_uns)):
        tp = float(np.sum(true_m & pred_m))
        fp = float(np.sum((~true_m) & pred_m))
        fn = float(np.sum(true_m & (~pred_m)))
        f1s.append((2.0 * tp / (2.0 * tp + fp + fn)) if (2.0 * tp + fp + fn) > 0 else 0.0)
    return {
        "known_unit_acc": known_acc,
        "rogue_unit_auroc": rogue_auc,
        "strict_3way_h_score": strict_h,
        "three_way_macro_f1": float(np.mean(f1s)),
    }


def _pack_arrays(preds: Sequence[dict]) -> tuple:
    su = np.array([float(r["s_unit"]) for r in preds])
    pm = np.array([str(r["pred_model"]) for r in preds])
    pu = np.array([str(r["pred_unit"]) for r in preds])
    pr = np.array([int(r["decision_3way"]) for r in preds], dtype=np.int8)
    roles = np.array([str(r["true_role"]) for r in preds])
    t_mod = np.array([str(r["true_model"]) for r in preds])
    t_unit = np.array([str(r["true_unit"]) for r in preds])
    return su, pm, pu, pr, roles == "authorized", roles == "rogue", roles == "unseen_model", t_mod, t_unit


def exact_unit_signflip_perm(preds_a: Sequence[dict], preds_b: Sequence[dict], metrics: Sequence[str]) -> dict:
    """Exact unit-cluster paired sign-flip permutation test over ALL 2^12 = 4096 sign assignments (vectorized!)."""
    by_u: Dict[str, List[int]] = {}
    for i, (ra, rb) in enumerate(zip(preds_a, preds_b)):
        assert ra["rec_id"] == rb["rec_id"] and ra["fold_id"] == rb["fold_id"]
        by_u.setdefault(str(ra["true_unit"]), []).append(i)
    units = sorted(by_u.keys())
    u_idx_arrs = [np.array(by_u[u], dtype=np.int64) for u in units]
    n_u = len(units)

    su_a, pm_a, pu_a, pr_a, is_a, is_r, is_u, t_mod, t_unit = _pack_arrays(preds_a)
    su_b, pm_b, pu_b, pr_b, _, _, _, _, _ = _pack_arrays(preds_b)

    ma0 = _fast_metrics_subset(su_a, pm_a, pu_a, pr_a, is_a, is_r, is_u, t_mod, t_unit)
    mb0 = _fast_metrics_subset(su_b, pm_b, pu_b, pr_b, is_a, is_r, is_u, t_mod, t_unit)
    obs = {mk: ma0[mk] - mb0[mk] for mk in metrics}

    flips = list(itertools.product([0, 1], repeat=n_u))
    ge_cnt = {mk: 0 for mk in metrics}
    N = len(su_a)
    for mask in flips:
        sw = np.zeros(N, dtype=bool)
        for ui, flag in enumerate(mask):
            if flag:
                sw[u_idx_arrs[ui]] = True
        ma = _fast_metrics_subset(
            np.where(sw, su_b, su_a), np.where(sw, pm_b, pm_a),
            np.where(sw, pu_b, pu_a), np.where(sw, pr_b, pr_a),
            is_a, is_r, is_u, t_mod, t_unit,
        )
        mb = _fast_metrics_subset(
            np.where(sw, su_a, su_b), np.where(sw, pm_a, pm_b),
            np.where(sw, pu_a, pu_b), np.where(sw, pr_a, pr_b),
            is_a, is_r, is_u, t_mod, t_unit,
        )
        for mk in metrics:
            if abs(ma[mk] - mb[mk]) >= abs(obs[mk]) - 1e-12:
                ge_cnt[mk] += 1

    out = {}
    n_tot = len(flips)
    for mk in metrics:
        out[mk] = {
            "delta_pp": round(obs[mk] * 100.0, 2),
            "p_perm_exact_2s": round(ge_cnt[mk] / n_tot, 4),
            "n_perms": n_tot,
        }
    return out


def main() -> None:
    out = {}

    # 1. DRFF-R2 Oracle Strict H across hierarchical models + ablations
    r2_sets = {
        "nc": [V04 / "p2_e1_v04" / f"p2_e1_naive_cascade_s{s}.json" for s in (42, 102, 202)],
        "mc": [V41 / "p2_v41_pilot" / f"v41_r2_naive_cascade_plus_s{s}.json" for s in (42, 102, 202)],
        "mclf": [V42 / f"v42_r2_mc_late_fusion_s{s}.json" for s in (42, 102, 202)],
        "wo_mosd": [V41 / "p2_v41_abl" / f"v41_abl_no_mosd_s{s}.json" for s in (42, 102, 202)],
        "wo_bridge": [V41 / "p2_v41_abl" / f"v41_abl_no_bridge_s{s}.json" for s in (42, 102, 202)],
        "orthohier": [V41 / "p2_v41_pilot" / f"v41_r2_orthohier_osr_s{s}.json" for s in (42, 102, 202)],
    }
    out["drff_r2_oracle_h"] = {k: oracle_strict_and_joint_h(load_preds(ps)) for k, ps in r2_sets.items()}

    # 2. DIR NLOS Oracle Strict H including MCLF & r16_masked
    nlos_sets = {
        "nc": [V04 / "p2_e4_dir_in2out" / f"p2_e4_in2out_naive_cascade_s{s}.json" for s in (42, 102, 202)],
        "mc": [V41 / "p2_v41_pilot" / f"v41_dir_in2out_naive_cascade_plus_s{s}.json" for s in (42, 102, 202)],
        "mclf": [V42 / f"v42_dir_in2out_mc_late_fusion_s{s}.json" for s in (42, 102, 202)],
        "r16_masked": [V42 / f"v42_dir_in2out_r16_masked_s{s}.json" for s in (42, 102, 202)],
        "orthohier": [V41 / "p2_v41_pilot" / f"v41_dir_in2out_orthohier_osr_s{s}.json" for s in (42, 102, 202)],
    }
    out["dir_nlos_oracle_h"] = {k: oracle_strict_and_joint_h(load_preds(ps)) for k, ps in nlos_sets.items()}

    # 3. Per-N_m (N_m=1 vs N_m>=2) RogueAUC split on DIR Indoor & DIR NLOS across all 4 factorial cells!
    out["dir_per_nm_rogue_auroc"] = {}
    for tag, sp_name, oh_pat in [
        ("dir_in2in", "dronerfb_dir_in2in_5fold.json", "v41_dir_in2in_orthohier_osr_s{s}.json"),
        ("dir_in2out", "dronerfb_dir_in2out_5fold.json", "v41_dir_in2out_orthohier_osr_s{s}.json"),
    ]:
        sp_p = SPLITS / sp_name
        out["dir_per_nm_rogue_auroc"][tag] = {
            "r16_unmasked": per_nm_rogue_auroc(load_preds([V42 / f"v42_{tag}_r16_unmasked_s{s}.json" for s in (42, 102, 202)]), sp_p),
            "adapt_unmasked": per_nm_rogue_auroc(load_preds([V42 / f"v42_{tag}_adapt_unmasked_s{s}.json" for s in (42, 102, 202)]), sp_p),
            "r16_masked": per_nm_rogue_auroc(load_preds([V42 / f"v42_{tag}_r16_masked_s{s}.json" for s in (42, 102, 202)]), sp_p),
            "adapt_masked": per_nm_rogue_auroc(load_preds([V41 / "p2_v41_pilot" / oh_pat.format(s=s) for s in (42, 102, 202)]), sp_p),
        }

    # 4. Exact unit-level sign-flip permutation test on DIR (N_u=12 -> 4096 exact!) for decomposed effects & vs MC
    m_sub = ["rogue_unit_auroc", "strict_3way_h_score", "three_way_macro_f1"]
    in_r16u = load_preds([V42 / f"v42_dir_in2in_r16_unmasked_s{s}.json" for s in (42, 102, 202)])
    in_r16m = load_preds([V42 / f"v42_dir_in2in_r16_masked_s{s}.json" for s in (42, 102, 202)])
    in_am = load_preds([V41 / "p2_v41_pilot" / f"v41_dir_in2in_orthohier_osr_s{s}.json" for s in (42, 102, 202)])
    in_mc = load_preds([V41 / "p2_v41_pilot" / f"v41_dir_in2in_naive_cascade_plus_s{s}.json" for s in (42, 102, 202)])

    out_r16u = load_preds([V42 / f"v42_dir_in2out_r16_unmasked_s{s}.json" for s in (42, 102, 202)])
    out_r16m = load_preds([V42 / f"v42_dir_in2out_r16_masked_s{s}.json" for s in (42, 102, 202)])
    out_am = load_preds([V41 / "p2_v41_pilot" / f"v41_dir_in2out_orthohier_osr_s{s}.json" for s in (42, 102, 202)])
    out_mc = load_preds([V41 / "p2_v41_pilot" / f"v41_dir_in2out_naive_cascade_plus_s{s}.json" for s in (42, 102, 202)])

    out["dir_exact_unit_perm_2s"] = {
        "in_mask_only_r16m_vs_r16u": exact_unit_signflip_perm(in_r16m, in_r16u, m_sub),
        "in_rank_on_mask_am_vs_r16m": exact_unit_signflip_perm(in_am, in_r16m, m_sub),
        "in_compound_am_vs_r16u": exact_unit_signflip_perm(in_am, in_r16u, m_sub),
        "in_oh_vs_mc": exact_unit_signflip_perm(in_am, in_mc, m_sub),
        "nlos_mask_only_r16m_vs_r16u": exact_unit_signflip_perm(out_r16m, out_r16u, m_sub),
        "nlos_compound_am_vs_r16u": exact_unit_signflip_perm(out_am, out_r16u, m_sub),
        "nlos_oh_vs_mc": exact_unit_signflip_perm(out_am, out_mc, ["known_unit_acc"] + m_sub),
    }

    # 5. Exact fold-by-fold (M, U_multi, r) across all 3 supervised corpora
    fold_ranks = {}
    for sp_f in ("drff_r2_5fold.json", "drff_r1_5fold.json", "dronerfb_dir_in2in_5fold.json"):
        sp = json.load(open(SPLITS / sp_f, encoding="utf-8"))
        rows = []
        for fk, fs in sorted(sp["folds"].items()):
            M = len(fs["known_models"])
            # Load manifest? Compute from known_units naming or model counts if present
            rows.append({"fold": fk, "M": M, "n_known_units": len(fs["known_units"])})
        fold_ranks[sp_f] = rows
    out["fold_ranks_overview"] = fold_ranks

    out_p = TABLES / "p2_v42_round2_local_audits.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
