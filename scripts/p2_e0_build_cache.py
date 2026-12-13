"""P2-E0: Sealed-Safe Compact Window Cache Builder & 5-Fold Split Freezer.

Builds burst-RMS-normalized float16 window caches for selected datasets, writes
ReadReceipt JSON asserting SEALED == 0, verifies DRFF-R1 Air 2S >= 24 windows,
and freezes SHA-256 validated 5-fold multi-granularity split JSONs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

# Allow running directly as `python scripts/p2_e0_build_cache.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.readers import (
    AirIDReader,
    DRFFR1Reader,
    DRFFR2Reader,
    DroneRFbDIRReader,
    TampereReader,
)
from src.sealed_guard import SealedGuard
from src.splits import (
    build_drff_r1_5fold_splits,
    build_drff_r2_5fold_splits,
    build_dronerfb_dir_5fold_splits,
    freeze_splits_json,
    validate_split_invariants,
)


def _resolve_existing(primary: str, fallback: str = "") -> Path:
    p1 = Path(primary)
    if p1.exists():
        return p1
    if fallback:
        p2 = Path(fallback)
        if p2.exists():
            return p2
    raise FileNotFoundError(f"Neither primary ({primary}) nor fallback ({fallback}) exists.")


def main() -> None:
    ap = argparse.ArgumentParser(description="P2-E0: Build compact caches & freeze 5-fold splits")
    ap.add_argument("--paths", default=str(REPO_ROOT / "configs" / "paths_local.yaml"))
    ap.add_argument("--cfg", default=str(REPO_ROOT / "configs" / "default.yaml"))
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["drff_r2", "drff_r1", "dronerfb_dir", "tampere", "airid"],
        choices=["drff_r2", "drff_r1", "dronerfb_dir", "tampere", "airid"],
    )
    ap.add_argument("--limit", type=int, default=0, help="Debug limit per dataset (0 = full)")
    ap.add_argument("--workers", type=int, default=6, help="Parallel CPU workers for HDF5 decompression")
    args = ap.parse_args()

    with open(args.paths, "r", encoding="utf-8") as f:
        paths_cfg = yaml.safe_load(f)
    with open(args.cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw = paths_cfg["raw_datasets"]
    cache_root = Path(paths_cfg["cache_root"])
    log_root = Path(paths_cfg["log_root"])
    splits_dir = cache_root / "splits"
    cache_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    n_win = int(cfg["data"]["n_win_cache"])
    win_len = int(cfg["data"]["window_len"])
    onset_offset = int(cfg["data"]["onset_offset"])

    guard = SealedGuard(task_name="P2-E0_build_cache")
    summary = {"datasets": {}, "splits": {}}
    t_start = time.time()

    if "drff_r2" in args.datasets:
        t0 = time.time()
        root = _resolve_existing(raw["drff_r2"], raw.get("drff_r2_fallback", ""))
        reader = DRFFR2Reader(root=root, guard=guard)
        df = reader.build_cache(
            out_dir=cache_root / "drff_r2",
            include_ds4=True,
            n_win=n_win,
            win_len=win_len,
            onset_offset=onset_offset,
            limit=args.limit,
            workers=args.workers,
        )
        summary["datasets"]["drff_r2"] = {
            "n_recs": int(len(df)),
            "n_units": int(df["unit"].nunique()),
            "n_models": int(df["model"].nunique()),
            "n_fallback": int(df["fallback_flag"].sum()),
            "min_win": int(df["n_win"].min()),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        if args.limit == 0:
            sp = build_drff_r2_5fold_splits(df)
            validate_split_invariants(sp, df, guard=guard)
            sp_path, sha = freeze_splits_json(sp, splits_dir / "drff_r2_5fold.json")
            summary["splits"]["drff_r2"] = {"path": str(sp_path), "sha256": sha}
        print("[P2-E0] DRFF-R2 done:", summary["datasets"]["drff_r2"], flush=True)

    if "drff_r1" in args.datasets:
        t0 = time.time()
        root = _resolve_existing(raw["drff_r1"], raw.get("drff_r1_fallback", ""))
        reader = DRFFR1Reader(root=root, guard=guard)
        df = reader.build_cache(
            out_dir=cache_root / "drff_r1",
            n_win=n_win,
            win_len=win_len,
            onset_offset=onset_offset,
            limit=args.limit,
            workers=args.workers,
        )
        assert int(df["n_win"].min()) >= 24, "DRFF-R1 Air 2S fallback invariant violated!"
        summary["datasets"]["drff_r1"] = {
            "n_recs": int(len(df)),
            "n_units": int(df["unit"].nunique()),
            "n_models": int(df["model"].nunique()),
            "n_fallback": int(df["fallback_flag"].sum()),
            "min_win": int(df["n_win"].min()),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        if args.limit == 0:
            sp = build_drff_r1_5fold_splits(df)
            validate_split_invariants(sp, df, guard=guard)
            sp_path, sha = freeze_splits_json(sp, splits_dir / "drff_r1_5fold.json")
            summary["splits"]["drff_r1"] = {"path": str(sp_path), "sha256": sha}
        print("[P2-E0] DRFF-R1 done:", summary["datasets"]["drff_r1"], flush=True)

    if "dronerfb_dir" in args.datasets:
        t0 = time.time()
        root = _resolve_existing(raw["dronerfb_dir"], raw.get("dronerfb_dir_fallback", ""))
        local_meta = REPO_ROOT / "meta" / "dronerfb_dir_sample_lineage.parquet"
        lin_path = local_meta if local_meta.exists() else Path(raw["dronerfb_lineage_parquet"])
        reader = DroneRFbDIRReader(root=root, lineage_parquet=lin_path, guard=guard)
        df = reader.build_cache(
            out_dir=cache_root / "dronerfb_dir",
            n_win_per_rec=n_win,
            win_len=win_len,
            onset_offset=onset_offset,
            include_out=True,
            limit_groups=args.limit,
        )
        summary["datasets"]["dronerfb_dir"] = {
            "n_recs": int(len(df)),
            "n_units": int(df["unit"].nunique()),
            "n_models": int(df["model"].nunique()),
            "n_fallback": int(df["fallback_flag"].sum()),
            "min_win": int(df["n_win"].min()),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        if args.limit == 0:
            for mode in ("in2in", "in2out"):
                sp = build_dronerfb_dir_5fold_splits(df, mode=mode)
                validate_split_invariants(sp, df, guard=guard)
                sp_path, sha = freeze_splits_json(sp, splits_dir / f"dronerfb_dir_{mode}_5fold.json")
                summary["splits"][f"dronerfb_dir_{mode}"] = {"path": str(sp_path), "sha256": sha}
        print("[P2-E0] DroneRFb-DIR done:", summary["datasets"]["dronerfb_dir"], flush=True)

    if "tampere" in args.datasets:
        t0 = time.time()
        root = _resolve_existing(raw["tampere"], raw.get("tampere_fallback", ""))
        reader = TampereReader(root=root, guard=guard)
        df = reader.build_cache(
            out_dir=cache_root / "tampere",
            n_win=n_win,
            win_len=win_len,
            onset_offset=onset_offset,
            limit=args.limit,
        )
        summary["datasets"]["tampere"] = {
            "n_recs": int(len(df)),
            "n_models": int(df["model"].nunique()),
            "min_win": int(df["n_win"].min()),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print("[P2-E0] Tampere done:", summary["datasets"]["tampere"], flush=True)

    if "airid" in args.datasets:
        t0 = time.time()
        zpath = _resolve_existing(raw["airid_zip"], raw.get("airid_zip_fallback", ""))
        reader = AirIDReader(zip_path=zpath, guard=guard)
        df = reader.build_cache(
            out_dir=cache_root / "airid",
            n_win=32,
            win_len=win_len,
            onset_offset=onset_offset,
            limit=args.limit,
        )
        summary["datasets"]["airid"] = {
            "n_recs": int(len(df)),
            "min_win": int(df["n_win"].min()),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        print("[P2-E0] AirID done:", summary["datasets"]["airid"], flush=True)

    # Hard assertion: SEALED == 0 before writing receipt!
    guard.assert_clean()
    receipt_path = guard.write_receipt(log_root / "p2_e0_read_receipt.json")
    summary["sealed_hits"] = guard.sealed_hits
    summary["read_receipt"] = str(receipt_path)
    summary["total_elapsed_sec"] = round(time.time() - t_start, 1)

    with open(log_root / "p2_e0_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[P2-E0] COMPLETE (SEALED == 0 verified, receipt: {receipt_path})", flush=True)


if __name__ == "__main__":
    main()
