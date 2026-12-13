# -*- coding: utf-8 -*-
"""v4.2 Master Aggregator + Two-Sided Paired Unit-Cluster Bootstrap with Holm-Bonferroni Correction.

Combines frozen v4.1 SSOT predictions with v4.2 revision runs (B1 DIR 2x2 cosine-energy factorial,
B2 DRFF-R2 3-seed ablations & rank sweep + hard routing, B3 MC-LateFusion across all 4 benchmarks).
Strictly zero hand-typed numbers; deterministic seed=2026, B=2000 unit-cluster bootstrap resamples.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import compute_multigran_metrics

V41_ROOT = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\results_v41_final")
V42_ROOT = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\results_v42_rev")
TABLES_DIR = Path(r"Z:\Focuslab\No_43.杨子江论文支持\结果\paper2_orthohier\tables")

HEADLINE_METRICS = [
    "known_unit_acc",
    "cross_model_err_rate",
    "rogue_unit_auroc",
    "rogue_unit_oscr",
    "unseen_model_auroc",
    "rogue_vs_unseen_auroc",
    "joint_h_score",
    "strict_3way_h_score",
    "three_way_macro_f1",
]


def load_preds(paths: Sequence[Path]) -> List[dict]:
    out = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing prediction JSON: {p}")
        out.extend(json.load(open(p, encoding="utf-8"))["predictions"])
    return out


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Step-down Holm-Bonferroni FWER adjustment."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * float(p))
        running_max = max(running_max, val)
        adj[k] = round(running_max, 6)
    return adj


def paired_unit_cluster_bootstrap_two_sided(
    preds_a: Sequence[dict],
    preds_b: Sequence[dict],
    metrics: Sequence[str],
    n_boot: int = 2000,
    seed: int = 2026,
) -> Dict[str, dict]:
    """Two-sided paired physical-unit-cluster bootstrap comparing method A vs method B.

    Resamples physical unit clusters (true_unit) with replacement across all (seed, fold) evaluations
    keeping A and B strictly paired on identical recording instances.
    Two-sided p-value: p_2s = 2 * min(P(delta <= 0), P(delta >= 0)), bounded in [1/(B+1), 1.0].
    """
    assert len(preds_a) == len(preds_b), f"Length mismatch: {len(preds_a)} vs {len(preds_b)}"
    # Group indices by physical unit cluster
    by_unit: Dict[str, List[int]] = {}
    for idx, (ra, rb) in enumerate(zip(preds_a, preds_b)):
        assert ra["rec_id"] == rb["rec_id"] and ra["fold_id"] == rb["fold_id"], "Unaligned pairs!"
        by_unit.setdefault(str(ra["true_unit"]), []).append(idx)

    units = sorted(by_unit.keys())
    n_u = len(units)
    m_a = compute_multigran_metrics(preds_a)
    m_b = compute_multigran_metrics(preds_b)

    rng = np.random.default_rng(seed)
    deltas = {mk: np.zeros(n_boot, dtype=np.float64) for mk in metrics}
    for b in range(n_boot):
        drawn = rng.integers(0, n_u, size=n_u)
        idxs = []
        for ui in drawn:
            idxs.extend(by_unit[units[int(ui)]])
        sa = [preds_a[i] for i in idxs]
        sb = [preds_b[i] for i in idxs]
        ma = compute_multigran_metrics(sa)
        mb = compute_multigran_metrics(sb)
        for mk in metrics:
            deltas[mk][b] = float(ma[mk]) - float(mb[mk])

    raw_p = {}
    out = {}
    for mk in metrics:
        arr = deltas[mk]
        pt = float(m_a[mk]) - float(m_b[mk])
        ci_lo = float(np.quantile(arr, 0.025))
        ci_hi = float(np.quantile(arr, 0.975))
        # Exact two-sided paired bootstrap p-value with +1 continuity correction
        p_le = (float(np.sum(arr <= 0.0)) + 1.0) / (n_boot + 1.0)
        p_ge = (float(np.sum(arr >= 0.0)) + 1.0) / (n_boot + 1.0)
        p_2s = min(1.0, 2.0 * min(p_le, p_ge))
        raw_p[mk] = p_2s
        out[mk] = {
            "a_point": round(float(m_a[mk]), 4),
            "b_point": round(float(m_b[mk]), 4),
            "delta_pp": round(pt * 100.0, 2),
            "ci95_lo_pp": round(ci_lo * 100.0, 2),
            "ci95_hi_pp": round(ci_hi * 100.0, 2),
            "p_two_sided": round(p_2s, 4),
        }

    adj_p = holm_bonferroni(raw_p)
    for mk in metrics:
        out[mk]["p_holm"] = round(adj_p[mk], 4)
    return {
        "n_paired_evals": len(preds_a),
        "n_unit_clusters": n_u,
        "n_boot": n_boot,
        "metrics": out,
    }


def summarize_3seed(paths: Sequence[Path]) -> dict:
    preds = load_preds(paths)
    pooled = compute_multigran_metrics(preds)
    per_seed = []
    for p in paths:
        pm = compute_multigran_metrics(json.load(open(p, encoding="utf-8"))["predictions"])
        per_seed.append(pm)
    out = {"n_seeds": len(paths), "n_evals": len(preds)}
    for mk in HEADLINE_METRICS:
        svals = [float(x[mk]) for x in per_seed]
        out[mk] = {
            "point": round(float(pooled[mk]), 4),
            "seed_mean": round(float(np.mean(svals)), 4),
            "seed_std": round(float(np.std(svals)), 4),
        }
    return out


def _find_v41(subdir: str, fname: str) -> Path:
    for base in (V41_ROOT, V41_ROOT / subdir):
        cand = base / fname
        if cand.exists():
            return cand
    # Fallback search in extracted v41 tree
    hits = list(V41_ROOT.rglob(fname))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Cannot locate {fname} under {V41_ROOT}")


def main() -> None:
    report = {"mc_late_fusion": {}, "dir_2x2_factorial": {}, "r2_3seed_ablations": {}, "pairwise_two_sided_holm": {}}

    # 1. MC-LateFusion across all 4 benchmarks (if available)
    mclf_specs = [
        ("drff_r2", "v42_r2_mc_late_fusion_s{s}.json"),
        ("drff_r1", "v42_r1_mc_late_fusion_s{s}.json"),
        ("dir_in2in", "v42_dir_in2in_mc_late_fusion_s{s}.json"),
        ("dir_in2out", "v42_dir_in2out_mc_late_fusion_s{s}.json"),
    ]
    for tag, pat in mclf_specs:
        ps = [V42_ROOT / pat.format(s=s) for s in (42, 102, 202)]
        if all(p.exists() for p in ps):
            report["mc_late_fusion"][tag] = summarize_3seed(ps)

    # 2. DIR pure cosine_energy 2x2 factorial (3 seeds each!)
    for tag, v41_pat in [
        ("dir_in2in", "v41_dir_in2in_orthohier_osr_s{s}.json"),
        ("dir_in2out", "v41_dir_in2out_orthohier_osr_s{s}.json"),
    ]:
        report["dir_2x2_factorial"][tag] = {}
        for abl in ("r16_unmasked", "r16_masked", "adapt_unmasked"):
            ps = [V42_ROOT / f"v42_{tag}_{abl}_s{s}.json" for s in (42, 102, 202)]
            if all(p.exists() for p in ps):
                report["dir_2x2_factorial"][tag][abl] = summarize_3seed(ps)
        ps_full = [_find_v41("p2_v41_pilot", v41_pat.format(s=s)) for s in (42, 102, 202)]
        report["dir_2x2_factorial"][tag]["adapt_masked"] = summarize_3seed(ps_full)

    # 3. DRFF-R2 full 3-seed ablations & rank curve
    r2_abl_map = {
        "full_adapt": [_find_v41("p2_v41_pilot", f"v41_r2_orthohier_osr_s{s}.json") for s in (42, 102, 202)],
        "no_bridge": [_find_v41("p2_v41_abl", f"v41_abl_no_bridge_s{s}.json") for s in (42, 102, 202)],
        "no_mosd": [_find_v41("p2_v41_abl", f"v41_abl_no_mosd_s{s}.json") for s in (42, 102, 202)],
        "hard_routing": [V42_ROOT / f"v42_r2_abl_hard_routing_s{s}.json" for s in (42, 102, 202)],
        "no_detach_hsic": [_find_v41("p2_v41_abl", "v41_abl_no_detach_hsic_s42.json"), V42_ROOT / "v42_r2_abl_no_detach_hsic_s102.json", V42_ROOT / "v42_r2_abl_no_detach_hsic_s202.json"],
        "no_asym_aug": [_find_v41("p2_v41_abl", "v41_abl_no_asym_aug_s42.json"), V42_ROOT / "v42_r2_abl_no_asym_aug_s102.json", V42_ROOT / "v42_r2_abl_no_asym_aug_s202.json"],
        "mosd_rank_2": [_find_v41("p2_v41_abl", "v41_abl_mosd_rank_2_s42.json"), V42_ROOT / "v42_r2_abl_mosd_rank_2_s102.json", V42_ROOT / "v42_r2_abl_mosd_rank_2_s202.json"],
        "mosd_rank_4": [_find_v41("p2_v41_abl", "v41_abl_mosd_rank_4_s42.json"), V42_ROOT / "v42_r2_abl_mosd_rank_4_s102.json", V42_ROOT / "v42_r2_abl_mosd_rank_4_s202.json"],
        "mosd_rank_16": [V42_ROOT / f"v42_r2_abl_mosd_rank_16_s{s}.json" for s in (42, 102, 202)],
        "mosd_rank_32": [_find_v41("p2_v41_abl", "v41_abl_mosd_rank_32_s42.json"), V42_ROOT / "v42_r2_abl_mosd_rank_32_s102.json", V42_ROOT / "v42_r2_abl_mosd_rank_32_s202.json"],
    }
    for k, ps in r2_abl_map.items():
        if all(p.exists() for p in ps):
            report["r2_3seed_ablations"][k] = summarize_3seed(ps)

    # 4. Two-sided paired unit-cluster bootstrap + Holm-Bonferroni across DRFF-R2, DRFF-R1, DIR Indoor, DIR NLOS
    boot_metrics = ["known_unit_acc", "cross_model_err_rate", "rogue_unit_auroc", "unseen_model_auroc", "rogue_vs_unseen_auroc", "joint_h_score", "strict_3way_h_score", "three_way_macro_f1"]
    pair_specs = [
        ("drff_r2", "orthohier_vs_mc", [_find_v41("p2_v41_pilot", f"v41_r2_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [_find_v41("p2_v41_pilot", f"v41_r2_naive_cascade_plus_s{s}.json") for s in (42, 102, 202)]),
        ("drff_r2", "orthohier_vs_mclf", [_find_v41("p2_v41_pilot", f"v41_r2_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [V42_ROOT / f"v42_r2_mc_late_fusion_s{s}.json" for s in (42, 102, 202)]),
        ("drff_r1", "orthohier_vs_mc", [_find_v41("p2_v41_pilot", f"v41_r1_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [_find_v41("p2_v41_pilot", f"v41_r1_naive_cascade_plus_s{s}.json") for s in (42, 102, 202)]),
        ("drff_r1", "orthohier_vs_mclf", [_find_v41("p2_v41_pilot", f"v41_r1_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [V42_ROOT / f"v42_r1_mc_late_fusion_s{s}.json" for s in (42, 102, 202)]),
        ("dir_in2in", "orthohier_vs_mc", [_find_v41("p2_v41_pilot", f"v41_dir_in2in_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [_find_v41("p2_v41_pilot", f"v41_dir_in2in_naive_cascade_plus_s{s}.json") for s in (42, 102, 202)]),
        ("dir_in2in", "orthohier_vs_mclf", [_find_v41("p2_v41_pilot", f"v41_dir_in2in_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [V42_ROOT / f"v42_dir_in2in_mc_late_fusion_s{s}.json" for s in (42, 102, 202)]),
        ("dir_in2in", "adapt_masked_vs_r16_unmasked", [_find_v41("p2_v41_pilot", f"v41_dir_in2in_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [V42_ROOT / f"v42_dir_in2in_r16_unmasked_s{s}.json" for s in (42, 102, 202)]),
        ("dir_in2out", "orthohier_vs_mc", [_find_v41("p2_v41_pilot", f"v41_dir_in2out_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [_find_v41("p2_v41_pilot", f"v41_dir_in2out_naive_cascade_plus_s{s}.json") for s in (42, 102, 202)]),
        ("dir_in2out", "orthohier_vs_mclf", [_find_v41("p2_v41_pilot", f"v41_dir_in2out_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [V42_ROOT / f"v42_dir_in2out_mc_late_fusion_s{s}.json" for s in (42, 102, 202)]),
        ("dir_in2out", "adapt_masked_vs_r16_unmasked", [_find_v41("p2_v41_pilot", f"v41_dir_in2out_orthohier_osr_s{s}.json") for s in (42, 102, 202)], [V42_ROOT / f"v42_dir_in2out_r16_unmasked_s{s}.json" for s in (42, 102, 202)]),
    ]
    # Also include OrthoHier vs NC where local NC files exist under results_v04
    V04_ROOT = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\results_v04")
    nc_map = [
        ("drff_r2", [V04_ROOT / "p2_e1_v04" / f"p2_e1_naive_cascade_s{s}.json" for s in (42, 102, 202)], [_find_v41("p2_v41_pilot", f"v41_r2_orthohier_osr_s{s}.json") for s in (42, 102, 202)]),
        ("drff_r1", [V04_ROOT / "p2_e3_r1" / f"p2_e3_naive_cascade_s{s}.json" for s in (42, 102, 202)], [_find_v41("p2_v41_pilot", f"v41_r1_orthohier_osr_s{s}.json") for s in (42, 102, 202)]),
        ("dir_in2in", [V04_ROOT / "p2_e4_dir_in2in" / f"p2_e4_in2in_naive_cascade_s{s}.json" for s in (42, 102, 202)], [_find_v41("p2_v41_pilot", f"v41_dir_in2in_orthohier_osr_s{s}.json") for s in (42, 102, 202)]),
        ("dir_in2out", [V04_ROOT / "p2_e4_dir_in2out" / f"p2_e4_in2out_naive_cascade_s{s}.json" for s in (42, 102, 202)], [_find_v41("p2_v41_pilot", f"v41_dir_in2out_orthohier_osr_s{s}.json") for s in (42, 102, 202)]),
    ]
    for ds, ps_nc, ps_oh in nc_map:
        pair_specs.append((ds, "orthohier_vs_nc", ps_oh, ps_nc))

    for ds, cname, pa_paths, pb_paths in pair_specs:
        if all(p.exists() for p in pa_paths) and all(p.exists() for p in pb_paths):
            report["pairwise_two_sided_holm"].setdefault(ds, {})[cname] = paired_unit_cluster_bootstrap_two_sided(
                load_preds(pa_paths), load_preds(pb_paths), boot_metrics
            )

    out_p = TABLES_DIR / "p2_v42_master_summary.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE] Saved v4.2 master summary ->", out_p)
    for k, v in report.items():
        print(f"  {k}: {list(v.keys())}")


if __name__ == "__main__":
    main()
