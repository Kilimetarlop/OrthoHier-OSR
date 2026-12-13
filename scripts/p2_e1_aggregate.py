"""Aggregate P2-E1 Atomic Worker JSONs -> Physical-Unit Cluster Bootstrap 95% CI & Go/No-Go Verdict."""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
from pathlib import Path
from typing import Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.metrics import (
    classify_four_quadrant_gate,
    hierarchical_unit_cluster_bootstrap,
    paired_unit_cluster_bootstrap,
)

REPORT_KEYS = (
    "known_unit_acc",
    "known_model_acc",
    "cross_model_err_rate",
    "cross_model_err_share",
    "unseen_model_auroc",
    "rogue_vs_unseen_auroc",
    "unseen_model_oscr",
    "unseen_model_tur95",
    "rogue_unit_auroc",
    "rogue_unit_auroc_macro_model",
    "rogue_unit_oscr",
    "rogue_unit_tur95",
    "auth_correct_accept_rate",
    "rogue_reject_rate",
    "rogue_exact_3way_rate",
    "rogue_false_accept_rate",
    "unseen_reject_rate",
    "joint_h_score",
    "strict_3way_h_score",
    "three_way_macro_f1",
)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Aggregate P2-E1 worker results and run Go/No-Go Gate")
    ap.add_argument("--in_dir", nargs="+", required=True, help="One or more directories containing p2_e1_<method>_s<seed>.json (later overrides earlier for same method+seed)")
    ap.add_argument("--out_dir", required=True, help="Output directory for summary JSON & CSV")
    ap.add_argument("--gate_cfg", default=str(REPO_ROOT / "configs" / "p2_e1_gate.yaml"))
    ap.add_argument("--prefix", default="p2_e1", help="Input JSON filename prefix (e.g. p2_e1, p2_e3, p2_e4_in2in)")
    ap.add_argument("--tag", default="p2_e1_gate_drffr2", help="Output summary filename stem")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--boot_seed", type=int, default=2026)
    args = ap.parse_args()

    with open(args.gate_cfg, "r", encoding="utf-8") as f:
        gate_cfg = yaml.safe_load(f)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate by (method, seed) with later directories overriding earlier ones
    latest_by_ms: Dict[tuple, dict] = {}
    for dir_str in args.in_dir:
        in_dir = Path(dir_str)
        for fp in sorted(glob.glob(str(in_dir / f"{args.prefix}_*.json"))):
            d = json.load(open(fp, encoding="utf-8"))
            if d.get("smoke"):
                continue
            latest_by_ms[(str(d["method"]), int(d["seed"]))] = d

    preds_by_method: Dict[str, List[dict]] = {}
    meta_by_method: Dict[str, List[dict]] = {}
    for (m, _), d in sorted(latest_by_ms.items()):
        preds_by_method.setdefault(m, []).extend(d["predictions"])
        meta_by_method.setdefault(m, []).append(
            {
                "seed": d["seed"],
                "folds": d["folds"],
                "peak_vram_gb": d["peak_vram_gb"],
                "max_mosd_ortho_err": d.get("max_mosd_ortho_err", 0.0),
                "elapsed_total_sec": d["elapsed_total_sec"],
            }
        )

    methods = [m for m in gate_cfg["methods"] if m in preds_by_method]
    for m in sorted(preds_by_method):
        if m not in methods:
            methods.append(m)

    summary_by_method = {}
    for m in methods:
        summary_by_method[m] = hierarchical_unit_cluster_bootstrap(
            preds_by_method[m],
            metric_keys=REPORT_KEYS,
            n_resamples=args.n_boot,
            seed=args.boot_seed,
        )

    gate_report = {}
    if "orthohier_osr" in preds_by_method:
        flat_cands = [m for m in ("energy", "openmax", "arpl", "ge_osr") if m in summary_by_method]
        if flat_cands:
            best_flat = max(flat_cands, key=lambda m: summary_by_method[m]["rogue_unit_auroc"]["point"])
            paired_flat = paired_unit_cluster_bootstrap(
                preds_by_method["orthohier_osr"],
                preds_by_method[best_flat],
                metric_keys=("rogue_unit_auroc", "rogue_unit_oscr", "cross_model_err_rate", "joint_h_score", "known_unit_acc"),
                n_resamples=args.n_boot,
                seed=args.boot_seed,
            )
            g_auc = float(gate_cfg["gates"]["vs_best_flat_rogue_auroc_pp"]) / 100.0
            g_oscr = float(gate_cfg["gates"]["vs_best_flat_rogue_oscr_pp"]) / 100.0
            r_auc = paired_flat["rogue_unit_auroc"]
            r_oscr = paired_flat["rogue_unit_oscr"]
            xm_o = summary_by_method["orthohier_osr"]["cross_model_err_rate"]["point"]
            xm_f = summary_by_method[best_flat]["cross_model_err_rate"]["point"]
            xm_rel_drop = (xm_f - xm_o) / max(xm_f, 1e-8)
            gate_report["vs_best_flat"] = {
                "best_flat_baseline": best_flat,
                "paired_deltas": paired_flat,
                "rogue_auroc_verdict": classify_four_quadrant_gate(r_auc["delta"], r_auc["ci95_lo"], r_auc["ci95_hi"], g_auc),
                "rogue_oscr_verdict": classify_four_quadrant_gate(r_oscr["delta"], r_oscr["ci95_lo"], r_oscr["ci95_hi"], g_oscr),
                "cross_model_err_ortho": xm_o,
                "cross_model_err_flat": xm_f,
                "cross_model_err_rel_drop": float(xm_rel_drop),
            }

        if "naive_cascade" in preds_by_method:
            paired_cas = paired_unit_cluster_bootstrap(
                preds_by_method["orthohier_osr"],
                preds_by_method["naive_cascade"],
                metric_keys=("joint_h_score", "strict_3way_h_score", "rogue_unit_auroc", "rogue_unit_oscr", "unseen_model_auroc", "rogue_vs_unseen_auroc", "known_unit_acc"),
                n_resamples=args.n_boot,
                seed=args.boot_seed,
            )
            g_h = float(gate_cfg["gates"]["vs_naive_cascade_joint_hscore_pp"]) / 100.0
            rh = paired_cas["joint_h_score"]
            gate_report["vs_naive_cascade"] = {
                "paired_deltas": paired_cas,
                "joint_h_score_verdict": classify_four_quadrant_gate(rh["delta"], rh["ci95_lo"], rh["ci95_hi"], g_h),
            }

        if "naive_cascade_plus" in preds_by_method:
            paired_casp = paired_unit_cluster_bootstrap(
                preds_by_method["orthohier_osr"],
                preds_by_method["naive_cascade_plus"],
                metric_keys=("joint_h_score", "strict_3way_h_score", "rogue_unit_auroc", "rogue_unit_oscr", "unseen_model_auroc", "rogue_vs_unseen_auroc", "known_unit_acc"),
                n_resamples=args.n_boot,
                seed=args.boot_seed,
            )
            g_h = float(gate_cfg["gates"]["vs_naive_cascade_joint_hscore_pp"]) / 100.0
            rhp = paired_casp["joint_h_score"]
            gate_report["vs_naive_cascade_plus"] = {
                "paired_deltas": paired_casp,
                "joint_h_score_verdict": classify_four_quadrant_gate(rhp["delta"], rhp["ci95_lo"], rhp["ci95_hi"], g_h),
            }

    payload = {
        "experiment": "P2-E1",
        "methods": methods,
        "meta_by_method": meta_by_method,
        "summary_by_method": summary_by_method,
        "gate_report": gate_report,
    }
    json_path = out_dir / f"{args.tag}.json"
    with open(json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    csv_path = out_dir / f"{args.tag}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        cols = ["method"] + [f"{k}_{s}" for k in REPORT_KEYS for s in ("point", "ci95_lo", "ci95_hi")]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for m in methods:
            row = {"method": m}
            for k in REPORT_KEYS:
                row[f"{k}_point"] = round(summary_by_method[m][k]["point"], 4)
                row[f"{k}_ci95_lo"] = round(summary_by_method[m][k]["ci95_lo"], 4)
                row[f"{k}_ci95_hi"] = round(summary_by_method[m][k]["ci95_hi"], 4)
            w.writerow(row)

    print("=== P2-E1 AGGREGATED SUMMARY ===")
    for m in methods:
        s = summary_by_method[m]
        print(
            f"{m:14s} | KnownAcc={s['known_unit_acc']['point']:.4f} | "
            f"RogueAUC={s['rogue_unit_auroc']['point']:.4f} [{s['rogue_unit_auroc']['ci95_lo']:.4f},{s['rogue_unit_auroc']['ci95_hi']:.4f}] | "
            f"RogueOSCR={s['rogue_unit_oscr']['point']:.4f} | "
            f"UnseenAUC={s['unseen_model_auroc']['point']:.4f} (RvU={s['rogue_vs_unseen_auroc']['point']:.4f}) | "
            f"XModErr={s['cross_model_err_rate']['point']:.4f} | "
            f"H={s['joint_h_score']['point']:.4f} [{s['joint_h_score']['ci95_lo']:.4f},{s['joint_h_score']['ci95_hi']:.4f}] | "
            f"StrictH={s['strict_3way_h_score']['point']:.4f}"
        )
    print("\n=== GO/NO-GO GATE VERDICT ===")
    print(json.dumps(gate_report, indent=2, ensure_ascii=False))
    print(f"Saved: {json_path} & {csv_path}")


if __name__ == "__main__":
    main()
