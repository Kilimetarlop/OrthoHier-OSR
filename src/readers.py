"""Unified Sealed-Safe Multi-Dataset Readers for OrthoHier-OSR (Paper 2).

Covers all 5 real-world RF datasets:
  1. DRFF-R2 (21 non-sealed physical units / 8 DJI models, dataset3 + dataset4, 100 MS/s)
  2. DRFF-R1 (20 physical units / 7 DJI models, 6 heights, B210 40 MS/s -> 100 MS/s,
              with MANDATORY continuous-emission fallback for Air 2S guaranteeing >= 24 windows)
  3. DroneRFb-DIR (12 non-sealed physical units / 5 DJI models, 80 MS/s -> 100 MS/s,
                   strictly parent-acquisition grouped from lineage parquet; NEVER official V1 split!)
  4. Tampere_Drone_RF (10 consumer drone models incl. Parrot/Yuneec, 120/200 MS/s -> 100 MS/s)
  5. AirID_GENESYS (in-memory ZipFile.open() streaming ONLY; NEVER extractall() due to Windows colon path!)

All compact window caches store burst-RMS normalized IQ as float16 [N_win, 16384, 2]
plus float32 rms_scale and int64 onset_indices in .npz files.
"""
from __future__ import annotations

import concurrent.futures
import csv
import io
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import resample_poly

from .sealed_guard import (
    SEALED_DRFF_R2_UNITS,
    SEALED_DRONERFB_DIR_UNITS,
    SealedGuard,
    is_sealed_violation,
)

TARGET_FS_HZ = 100_000_000.0
DEFAULT_WIN_LEN = 16384
DEFAULT_ONSET_OFFSET = 512
DEFAULT_N_WIN = 64
MIN_ONSETS_BEFORE_FALLBACK = 8
MIN_REQUIRED_WINDOWS = 24


@dataclass
class WindowExtractionResult:
    windows_f16: np.ndarray     # shape [N, win_len, 2], float16 (I, Q)
    rms_scales: np.ndarray      # shape [N], float32
    onset_indices: np.ndarray   # shape [N], int64
    n_detected_onsets: int
    fallback_flag: bool


def extract_windows_with_fallback(
    iq: np.ndarray,
    fs_hz: float = TARGET_FS_HZ,
    n_win: int = DEFAULT_N_WIN,
    win_len: int = DEFAULT_WIN_LEN,
    onset_offset: int = DEFAULT_ONSET_OFFSET,
    min_onsets_before_fallback: int = MIN_ONSETS_BEFORE_FALLBACK,
    min_required_windows: int = MIN_REQUIRED_WINDOWS,
) -> WindowExtractionResult:
    """Extract onset-aligned complex IQ windows with continuous-emission fallback.

    Normal mode:
      - 10 us power envelope; active threshold = 10 * 1st-percentile noise floor;
      - Rising edge preceded by >= 20 us idle -> burst onset aligned to `onset_offset` (512);
      - If >= `min_onsets_before_fallback` valid onsets found, evenly sample up to `n_win`.
    Fallback mode (mandatory for DRFF-R1 Air 2S continuous emission, L-P17-25):
      - Triggered whenever standard rising-edge onsets < `min_onsets_before_fallback`;
      - Splits recording into non-overlapping `win_len` blocks, ranks by block energy,
        retains high-energy steady blocks (top 60%, at least `max(n_win, min_required_windows)`),
        and evenly subsamples `n_win` blocks chronologically.
    Normalization:
      - Each window is centered & RMS-normalized using ONLY the active post-onset segment
        `[onset_offset:]` (zero label usage; prevents float16 subnormal underflow while
        preserving pre-onset vs burst ratio and transient envelope).
    """
    iq = np.asarray(iq, dtype=np.complex64).ravel()
    n = len(iq)
    if n < win_len:
        raise ValueError(f"Recording too short ({n} samples) for win_len={win_len}")

    # 10 us envelope bin size
    bin_len = max(16, int(round(fs_hz * 1e-5)))
    n_bins = n // bin_len
    if n_bins >= 8:
        power_bins = (np.abs(iq[: n_bins * bin_len]) ** 2).reshape(n_bins, bin_len).mean(axis=1)
        noise_floor = float(np.percentile(power_bins, 1))
        thresh = max(noise_floor * 10.0, 1e-18)
        on = power_bins > thresh
        # Require >= 20 us (2 bins) idle immediately before rising edge
        prev_off = np.convolve((~on).astype(np.int32), np.ones(2, dtype=np.int32), mode="full")[: len(on)] >= 2
        rising_bins = np.flatnonzero(on & np.roll(prev_off, 1))
        rising_bins = rising_bins[rising_bins >= 2]
        raw_starts = rising_bins.astype(np.int64) * bin_len - onset_offset
        valid_starts = raw_starts[(raw_starts >= 0) & (raw_starts + win_len <= n)]
        # Deduplicate overlapping windows greedily so bursts are distinct
        dedup_starts: List[int] = []
        last_end = -1
        for s in valid_starts:
            if int(s) >= last_end:
                dedup_starts.append(int(s))
                last_end = int(s) + win_len
        starts = np.asarray(dedup_starts, dtype=np.int64)
    else:
        starts = np.zeros((0,), dtype=np.int64)

    n_detected = int(len(starts))
    fallback_flag = False

    if n_detected < min_onsets_before_fallback or n_detected < min_required_windows:
        # Trigger continuous-emission high-energy steady-segment sliding fallback
        fallback_flag = True
        n_blocks = n // win_len
        if n_blocks == 0:
            raise ValueError(f"Cannot form even 1 block of length {win_len} from {n} samples.")
        cand_starts = np.arange(n_blocks, dtype=np.int64) * win_len
        blocks = iq[: n_blocks * win_len].reshape(n_blocks, win_len)
        energies = np.mean(np.abs(blocks) ** 2, axis=1)

        target_n = min(n_win, n_blocks)
        if n_blocks <= target_n:
            pick = cand_starts
        else:
            # Keep top-energy steady pool (at least target_n, up to 60% of blocks)
            pool_k = max(target_n, int(np.ceil(0.60 * n_blocks)))
            top_idx = np.argpartition(energies, -pool_k)[-pool_k:]
            top_idx = np.sort(top_idx)  # chronological order
            sel = np.linspace(0, len(top_idx) - 1, target_n).astype(int)
            pick = cand_starts[top_idx[sel]]
    else:
        if n_detected <= n_win:
            pick = starts
        else:
            sel = np.linspace(0, n_detected - 1, n_win).astype(int)
            pick = starts[sel]

    # Slice and burst-RMS normalize into compact float16 (I, Q)
    n_out = len(pick)
    windows_f16 = np.empty((n_out, win_len, 2), dtype=np.float16)
    rms_scales = np.empty((n_out,), dtype=np.float32)

    for i, s in enumerate(pick):
        seg = iq[s : s + win_len]
        active = seg[onset_offset:] if onset_offset < win_len else seg
        dc = np.mean(active)
        seg_c = seg - dc
        active_c = seg_c[onset_offset:] if onset_offset < win_len else seg_c
        rms = float(np.sqrt(np.mean(np.abs(active_c) ** 2)) + 1e-8)
        seg_norm = seg_c / rms
        re_part = np.clip(seg_norm.real, -60000.0, 60000.0)
        im_part = np.clip(seg_norm.imag, -60000.0, 60000.0)
        windows_f16[i, :, 0] = re_part.astype(np.float16)
        windows_f16[i, :, 1] = im_part.astype(np.float16)
        rms_scales[i] = rms

    return WindowExtractionResult(
        windows_f16=windows_f16,
        rms_scales=rms_scales,
        onset_indices=pick.astype(np.int64),
        n_detected_onsets=n_detected,
        fallback_flag=fallback_flag,
    )


def save_window_npz(
    dst: str | Path,
    res: WindowExtractionResult,
    orig_fs_hz: float,
    target_fs_hz: float,
) -> None:
    dst_p = Path(dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_p.with_name(dst_p.stem + ".tmp.npz")
    np.savez(
        tmp_p,
        iq_f16=res.windows_f16,
        rms_scales=res.rms_scales,
        onset_indices=res.onset_indices,
        n_detected_onsets=np.int32(res.n_detected_onsets),
        fallback_flag=np.bool_(res.fallback_flag),
        orig_fs_hz=np.float64(orig_fs_hz),
        target_fs_hz=np.float64(target_fs_hz),
    )
    os.replace(tmp_p, dst_p)


def _process_r2_single_file(args_tuple: Tuple[Dict[str, str], str, int, int, int]) -> Dict[str, object]:
    r, out_dir_str, n_win, win_len, onset_offset = args_tuple
    dst = Path(out_dir_str) / f"{r['rec_id']}.npz"
    n_w, n_on, fb = -1, -1, False
    if dst.exists():
        try:
            with np.load(dst) as z:
                n_w = int(z["iq_f16"].shape[0])
                n_on = int(z["n_detected_onsets"])
                fb = bool(z["fallback_flag"])
        except Exception:
            dst.unlink(missing_ok=True)
            n_w = -1
    if n_w < 0:
        iq = _load_hdf5_or_mat_rf0(r["src_path"])
        res = extract_windows_with_fallback(
            iq, fs_hz=TARGET_FS_HZ, n_win=n_win, win_len=win_len, onset_offset=onset_offset
        )
        save_window_npz(dst, res, orig_fs_hz=TARGET_FS_HZ, target_fs_hz=TARGET_FS_HZ)
        n_w, n_on, fb = len(res.rms_scales), res.n_detected_onsets, res.fallback_flag
        del iq
    assert n_w >= MIN_REQUIRED_WINDOWS, f"DRFF-R2 {r['rec_id']} yielded {n_w} < {MIN_REQUIRED_WINDOWS}"
    row = dict(r)
    row.update({"cache_file": dst.name, "n_win": n_w, "n_detected_onsets": n_on, "fallback_flag": fb})
    return row


def _process_r1_single_file(args_tuple: Tuple[Dict[str, str], str, int, int, int]) -> Dict[str, object]:
    r, out_dir_str, n_win, win_len, onset_offset = args_tuple
    dst = Path(out_dir_str) / f"{r['rec_id']}.npz"
    n_w, n_on, fb = -1, -1, False
    if dst.exists():
        try:
            with np.load(dst) as z:
                n_w = int(z["iq_f16"].shape[0])
                n_on = int(z["n_detected_onsets"])
                fb = bool(z["fallback_flag"])
        except Exception:
            dst.unlink(missing_ok=True)
            n_w = -1
    if n_w < 0:
        iq40 = _load_hdf5_or_mat_rf0(r["src_path"])
        iq100 = _resample_iq(iq40, 5, 2)
        del iq40
        res = extract_windows_with_fallback(
            iq100, fs_hz=TARGET_FS_HZ, n_win=n_win, win_len=win_len, onset_offset=onset_offset
        )
        save_window_npz(dst, res, orig_fs_hz=40_000_000.0, target_fs_hz=TARGET_FS_HZ)
        n_w, n_on, fb = len(res.rms_scales), res.n_detected_onsets, res.fallback_flag
        del iq100
    assert n_w >= MIN_REQUIRED_WINDOWS, (
        f"DRFF-R1 {r['rec_id']} failed Air 2S fallback invariant: {n_w} < {MIN_REQUIRED_WINDOWS}"
    )
    row = dict(r)
    row.update({"cache_file": dst.name, "n_win": n_w, "n_detected_onsets": n_on, "fallback_flag": fb})
    return row


def load_window_npz(path: str | Path, max_windows: Optional[int] = None) -> np.ndarray:
    """Load cached float16 [N, L, 2] windows as complex64 [N, L]."""
    with np.load(path) as data:
        arr = data["iq_f16"]
        if max_windows is not None and len(arr) > max_windows:
            idx = np.linspace(0, len(arr) - 1, max_windows).astype(int)
            arr = arr[idx]
        arr_f32 = arr.astype(np.float32)
        return (arr_f32[..., 0] + 1j * arr_f32[..., 1]).astype(np.complex64)


def _load_hdf5_or_mat_rf0(path: str | Path) -> np.ndarray:
    try:
        with h5py.File(path, "r") as h:
            i_arr = np.asarray(h["RF0_I"]).ravel().astype(np.float32)
            q_arr = np.asarray(h["RF0_Q"]).ravel().astype(np.float32)
            return (i_arr + 1j * q_arr).astype(np.complex64)
    except OSError:
        md = scipy.io.loadmat(str(path), variable_names=["RF0_I", "RF0_Q"])
        i_arr = np.asarray(md["RF0_I"]).ravel().astype(np.float32)
        q_arr = np.asarray(md["RF0_Q"]).ravel().astype(np.float32)
        return (i_arr + 1j * q_arr).astype(np.complex64)


def _resample_iq(iq: np.ndarray, up: int, down: int) -> np.ndarray:
    if up == down:
        return iq.astype(np.complex64, copy=False)
    re_r = resample_poly(iq.real.astype(np.float32, copy=False), up, down).astype(np.float32)
    im_r = resample_poly(iq.imag.astype(np.float32, copy=False), up, down).astype(np.float32)
    return (re_r + 1j * im_r).astype(np.complex64)


# ---------------------------------------------------------------------------
# 1. DRFF-R2 Reader (21 non-sealed physical units / 8 DJI models, 100 MS/s)
# ---------------------------------------------------------------------------
class DRFFR2Reader:
    FILE_PAT = re.compile(
        r"^(?P<unit>(?P<model>[A-Za-z0-9]+?)_(?P<idx>\d+))_hover_(?P<c>c\d)_(?P<u>u\d)_(?P<d>d\d)\.mat$"
    )

    def __init__(self, root: str | Path, guard: SealedGuard) -> None:
        self.root = Path(root)
        self.guard = guard

    def list_non_sealed_records(self, include_ds4: bool = True) -> List[Dict[str, str]]:
        subsets = [("dataset3-single_drone_hover", "ds3", "")]
        if include_ds4:
            subsets.append(("dataset4-single_drone_dual_frequency", "ds4", "x4_"))
        records: List[Dict[str, str]] = []
        for sub, subset_tag, prefix in subsets:
            sub_dir = self.root / sub
            if not sub_dir.exists():
                continue
            for fn in sorted(os.listdir(sub_dir)):
                if not fn.endswith(".mat"):
                    continue
                m = self.FILE_PAT.match(fn)
                if not m:
                    continue
                unit = m.group("unit")
                model = m.group("model")
                # Explicitly skip sealed 5 units BEFORE touching file contents
                if unit.lower() in SEALED_DRFF_R2_UNITS:
                    continue
                if is_sealed_violation(path=str(sub_dir / fn), dataset="DRFF-R2", unit=unit, model=model):
                    continue
                day_code = m.group("d") if subset_tag == "ds3" else "d2x4"
                rec_id = f"{prefix}{fn[:-4]}"
                records.append(
                    {
                        "dataset": "drff_r2",
                        "subset": subset_tag,
                        "rec_id": rec_id,
                        "unit": unit,
                        "model": model,
                        "condition": m.group("c"),
                        "receiver": m.group("u"),
                        "acquisition_group": day_code,
                        "orig_fs_hz": "100000000.0",
                        "src_path": str(sub_dir / fn),
                    }
                )
        return records

    def build_cache(
        self,
        out_dir: str | Path,
        include_ds4: bool = True,
        n_win: int = DEFAULT_N_WIN,
        win_len: int = DEFAULT_WIN_LEN,
        onset_offset: int = DEFAULT_ONSET_OFFSET,
        limit: int = 0,
        workers: int = 1,
    ) -> pd.DataFrame:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        recs = self.list_non_sealed_records(include_ds4=include_ds4)
        if limit > 0:
            recs = recs[:limit]

        # Guard-check ALL paths up front BEFORE spawning workers!
        for r in recs:
            self.guard.check_and_log(
                path=r["src_path"], dataset="DRFF-R2", unit=r["unit"], model=r["model"]
            )

        jobs = [(r, str(out_p), n_win, win_len, onset_offset) for r in recs]
        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                rows = list(ex.map(_process_r2_single_file, jobs))
        else:
            rows = [_process_r2_single_file(j) for j in jobs]

        df = pd.DataFrame(rows)
        df.to_csv(out_p / "manifest.csv", index=False, encoding="utf-8")
        return df


# ---------------------------------------------------------------------------
# 2. DRFF-R1 Reader (20 units / 7 models / 6 heights, 40 MS/s -> 100 MS/s)
#    MANDATORY continuous-emission fallback for Air 2S (L-P17-25)
# ---------------------------------------------------------------------------
class DRFFR1Reader:
    FILE_PAT = re.compile(r"^(?P<unit>(?P<model>[a-z0-9_]+?)_(?P<idx>\d+))_(?P<h>\d+)\.mat$")
    R1_UNIQUE_MODELS = frozenset({"mavic_air", "mavic_mini", "mini_se"})
    # R-P17-063: R1 mavic_air2_4 == R2 mavicAir2_2 (physical unit overlap!)
    R2_OVERLAP_UNITS = frozenset({"mavic_air2_4"})

    def __init__(self, root: str | Path, guard: SealedGuard) -> None:
        self.root = Path(root)
        self.guard = guard

    def list_records(self) -> List[Dict[str, str]]:
        ds_dir = self.root / "dataset" if (self.root / "dataset").exists() else self.root
        records: List[Dict[str, str]] = []
        for fn in sorted(os.listdir(ds_dir)):
            if not fn.endswith(".mat") or fn.lower() == "environment.mat":
                continue
            m = self.FILE_PAT.match(fn)
            if not m:
                continue
            unit = m.group("unit")
            model = m.group("model")
            h = m.group("h")
            records.append(
                {
                    "dataset": "drff_r1",
                    "subset": "r1_heights",
                    "rec_id": f"r1_{fn[:-4]}",
                    "unit": f"r1_{unit}",
                    "raw_unit": unit,
                    "model": model,
                    "condition": f"h{h}",
                    "receiver": "b210",
                    "acquisition_group": f"h{h}",
                    "height_m": h,
                    "is_r1_unique_model": str(model in self.R1_UNIQUE_MODELS),
                    "is_r2_known_overlap": str(unit in self.R2_OVERLAP_UNITS),
                    "orig_fs_hz": "40000000.0",
                    "src_path": str(ds_dir / fn),
                }
            )
        return records

    def build_cache(
        self,
        out_dir: str | Path,
        n_win: int = DEFAULT_N_WIN,
        win_len: int = DEFAULT_WIN_LEN,
        onset_offset: int = DEFAULT_ONSET_OFFSET,
        limit: int = 0,
        workers: int = 1,
    ) -> pd.DataFrame:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        recs = self.list_records()
        if limit > 0:
            recs = recs[:limit]

        for r in recs:
            self.guard.check_and_log(
                path=r["src_path"], dataset="DRFF-R1", unit=r["unit"], model=r["model"]
            )

        jobs = [(r, str(out_p), n_win, win_len, onset_offset) for r in recs]
        if workers > 1:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
                rows = list(ex.map(_process_r1_single_file, jobs))
        else:
            rows = [_process_r1_single_file(j) for j in jobs]

        df = pd.DataFrame(rows)
        df.to_csv(out_p / "manifest.csv", index=False, encoding="utf-8")
        return df


# ---------------------------------------------------------------------------
# 3. DroneRFb-DIR Reader (12 non-sealed units / 5 models, 80 MS/s -> 100 MS/s)
#    STRICTLY parent-acquisition grouped via lineage parquet (NEVER V1 split!)
# ---------------------------------------------------------------------------
class DroneRFbDIRReader:
    KEEP_UNITS = frozenset({"A1", "A3", "C1", "C3", "D2", "D3", "F1", "F2", "F3", "G1", "G2", "G3"})

    def __init__(self, root: str | Path, lineage_parquet: str | Path, guard: SealedGuard) -> None:
        self.root = Path(root)
        self.lineage_parquet = Path(lineage_parquet)
        self.guard = guard

    def load_clean_lineage(self) -> pd.DataFrame:
        lin = pd.read_parquet(self.lineage_parquet)
        lin = lin[lin["true_identity"].isin(self.KEEP_UNITS)].copy()
        # Hard check: ZERO sealed units in lineage subset
        overlap = set(lin["true_identity"].str.lower()) & SEALED_DRONERFB_DIR_UNITS
        assert not overlap, f"SEALED DroneRFb-DIR units leaked into lineage: {overlap}"
        return lin

    def build_cache(
        self,
        out_dir: str | Path,
        n_win_per_rec: int = DEFAULT_N_WIN,
        files_per_group: int = 8,
        win_len: int = DEFAULT_WIN_LEN,
        onset_offset: int = DEFAULT_ONSET_OFFSET,
        include_out: bool = True,
        limit_groups: int = 0,
    ) -> pd.DataFrame:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        lin = self.load_clean_lineage()
        win_per_file = max(4, n_win_per_rec // files_per_group)

        group_jobs: List[Tuple[str, str, str, str, str, pd.DataFrame]] = []
        # IN: 3 independent indoor parent acquisitions (S0, S1, S2) per unit
        for pid, g in lin[lin["environment"] == "IN"].groupby("parent_acquisition_id"):
            g_sorted = g.sort_values("slice_index")
            unit = str(g_sorted["true_identity"].iloc[0])
            model = str(g_sorted["model_code"].iloc[0])
            sess = str(g_sorted["session_id"].iloc[0])
            rec_id = f"DIR_{unit}_IN_{sess}"
            group_jobs.append((rec_id, unit, model, "IN", sess, g_sorted))

        # OUT (NLOS): single unresolved parent acquisition per unit -> kept strictly as OUT group!
        if include_out:
            for unit, g in lin[lin["environment"] == "OUT"].groupby("true_identity"):
                g_sorted = g.sort_values("slice_index")
                model = str(g_sorted["model_code"].iloc[0])
                # Split chronologically into 3 non-overlapping NLOS query recordings (all tagged acquisition_group='OUT')
                parts = np.array_split(np.arange(len(g_sorted)), 3)
                for k, p_idx in enumerate(parts):
                    sub_g = g_sorted.iloc[p_idx]
                    rec_id = f"DIR_{unit}_OUT_{k}"
                    group_jobs.append((rec_id, str(unit), model, "OUT", "OUT", sub_g))

        if limit_groups > 0:
            group_jobs = group_jobs[:limit_groups]

        rows: List[Dict[str, object]] = []
        for rec_id, unit, model, env, acq_group, g_df in group_jobs:
            sel_idx = np.linspace(0, len(g_df) - 1, min(files_per_group, len(g_df))).astype(int)
            pick_df = g_df.iloc[sel_idx]
            dst = out_p / f"{rec_id}.npz"

            # Guard check EVERY underlying source file before reading
            for _, row_f in pick_df.iterrows():
                fpath = self.root / str(row_f["official_partition"]) / str(row_f["official_stored_name"])
                self.guard.check_and_log(
                    path=fpath,
                    dataset="DroneRFb-DIR",
                    unit=f"DIR_{unit}",
                    model=f"DIR_{model}",
                )

            if dst.exists():
                with np.load(dst) as z:
                    n_w = int(z["iq_f16"].shape[0])
                    n_on = int(z["n_detected_onsets"])
                    fb = bool(z["fallback_flag"])
            else:
                all_w, all_rms, all_idx = [], [], []
                total_onsets, any_fb = 0, False
                for _, row_f in pick_df.iterrows():
                    fpath = self.root / str(row_f["official_partition"]) / str(row_f["official_stored_name"])
                    with h5py.File(fpath, "r") as h:
                        iq80 = (
                            np.asarray(h["I"]).ravel().astype(np.float32)
                            + 1j * np.asarray(h["Q"]).ravel().astype(np.float32)
                        ).astype(np.complex64)
                    iq100 = _resample_iq(iq80, 5, 4)  # 80 MS/s -> 100 MS/s
                    del iq80
                    res = extract_windows_with_fallback(
                        iq100,
                        fs_hz=TARGET_FS_HZ,
                        n_win=win_per_file,
                        win_len=win_len,
                        onset_offset=onset_offset,
                        min_required_windows=min(4, win_per_file),
                    )
                    all_w.append(res.windows_f16)
                    all_rms.append(res.rms_scales)
                    all_idx.append(res.onset_indices)
                    total_onsets += res.n_detected_onsets
                    any_fb = any_fb or res.fallback_flag
                    del iq100
                merged = WindowExtractionResult(
                    windows_f16=np.concatenate(all_w, axis=0),
                    rms_scales=np.concatenate(all_rms, axis=0),
                    onset_indices=np.concatenate(all_idx, axis=0),
                    n_detected_onsets=total_onsets,
                    fallback_flag=any_fb,
                )
                save_window_npz(dst, merged, orig_fs_hz=80_000_000.0, target_fs_hz=TARGET_FS_HZ)
                n_w, n_on, fb = len(merged.rms_scales), total_onsets, any_fb

            assert n_w >= MIN_REQUIRED_WINDOWS, f"DroneRFb-DIR {rec_id} yielded {n_w} < {MIN_REQUIRED_WINDOWS}"
            rows.append(
                {
                    "dataset": "dronerfb_dir",
                    "subset": env,
                    "rec_id": rec_id,
                    "unit": f"DIR_{unit}",
                    "model": f"DIR_{model}",
                    "condition": env,
                    "receiver": "usrp2955",
                    "acquisition_group": acq_group,
                    "parent_acquisition_id": str(g_df["parent_acquisition_id"].iloc[0]),
                    "orig_fs_hz": "80000000.0",
                    "cache_file": dst.name,
                    "n_win": n_w,
                    "n_detected_onsets": n_on,
                    "fallback_flag": fb,
                }
            )

        df = pd.DataFrame(rows)
        df.to_csv(out_p / "manifest.csv", index=False, encoding="utf-8")
        return df


# ---------------------------------------------------------------------------
# 4. Tampere_Drone_RF Reader (10 consumer drone models incl. Parrot/Yuneec)
#    2.44 GHz @ 120 MS/s -> 5/6; 5.8 GHz @ 200 MS/s -> 1/2 (aligned to 100 MS/s)
# ---------------------------------------------------------------------------
class TampereReader:
    MODEL_PAT = re.compile(r"^(?P<model>.+?)_(?P<band>2G|5G)(?:_(?P<part>\dof\d))?\.bin$", re.IGNORECASE)

    def __init__(self, root: str | Path, guard: SealedGuard) -> None:
        self.root = Path(root)
        self.guard = guard

    def list_records(self) -> List[Dict[str, str]]:
        records: List[Dict[str, str]] = []
        for fn in sorted(os.listdir(self.root)):
            if not fn.endswith(".bin"):
                continue
            m = self.MODEL_PAT.match(fn)
            if not m:
                continue
            raw_model = m.group("model")
            # Normalize Parrot_mambo_control / Parrot_mambo_video to model Parrot_mambo
            model = "Parrot_mambo" if raw_model.lower().startswith("parrot_mambo") else raw_model
            brand = model.split("_")[0]
            band = m.group("band").upper()
            fs = 120_000_000.0 if band == "2G" else 200_000_000.0
            records.append(
                {
                    "dataset": "tampere",
                    "subset": band,
                    "rec_id": f"tamp_{fn[:-4]}",
                    "unit": f"tamp_{model}",
                    "model": model,
                    "brand": brand,
                    "is_non_dji": str(brand.upper() != "DJI"),
                    "condition": band,
                    "receiver": "tampere_sdr",
                    "acquisition_group": band,
                    "orig_fs_hz": str(fs),
                    "src_path": str(self.root / fn),
                }
            )
        return records

    @staticmethod
    def _load_interleaved_int16(path: str | Path, max_complex_samples: int = 40_000_000) -> np.ndarray:
        """Load interleaved <i2 IQ safely (bounded read keeps RAM low on 120M-sample files)."""
        raw = np.fromfile(path, dtype="<i2", count=max_complex_samples * 2)
        n_c = len(raw) // 2
        raw = raw[: n_c * 2].reshape(n_c, 2).astype(np.float32)
        return (raw[:, 0] + 1j * raw[:, 1]).astype(np.complex64)

    def build_cache(
        self,
        out_dir: str | Path,
        n_win: int = DEFAULT_N_WIN,
        win_len: int = DEFAULT_WIN_LEN,
        onset_offset: int = DEFAULT_ONSET_OFFSET,
        limit: int = 0,
    ) -> pd.DataFrame:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        recs = self.list_records()
        if limit > 0:
            recs = recs[:limit]

        rows: List[Dict[str, object]] = []
        for r in recs:
            self.guard.check_and_log(
                path=r["src_path"], dataset="Tampere_Drone_RF", unit=r["unit"], model=r["model"]
            )
            dst = out_p / f"{r['rec_id']}.npz"
            orig_fs = float(r["orig_fs_hz"])
            if dst.exists():
                with np.load(dst) as z:
                    n_w = int(z["iq_f16"].shape[0])
                    n_on = int(z["n_detected_onsets"])
                    fb = bool(z["fallback_flag"])
            else:
                iq_raw = self._load_interleaved_int16(r["src_path"])
                if abs(orig_fs - 120_000_000.0) < 1.0:
                    iq100 = _resample_iq(iq_raw, 5, 6)
                else:
                    iq100 = _resample_iq(iq_raw, 1, 2)
                del iq_raw
                res = extract_windows_with_fallback(
                    iq100, fs_hz=TARGET_FS_HZ, n_win=n_win, win_len=win_len, onset_offset=onset_offset
                )
                save_window_npz(dst, res, orig_fs_hz=orig_fs, target_fs_hz=TARGET_FS_HZ)
                n_w, n_on, fb = len(res.rms_scales), res.n_detected_onsets, res.fallback_flag
                del iq100
            assert n_w >= MIN_REQUIRED_WINDOWS, f"Tampere {r['rec_id']} yielded {n_w} < {MIN_REQUIRED_WINDOWS}"
            row = dict(r)
            row.update(
                {
                    "cache_file": dst.name,
                    "n_win": n_w,
                    "n_detected_onsets": n_on,
                    "fallback_flag": fb,
                }
            )
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(out_p / "manifest.csv", index=False, encoding="utf-8")
        return df


# ---------------------------------------------------------------------------
# 5. AirID_GENESYS Reader (In-Memory ZipFile.open() ONLY! Never extractall()!)
# ---------------------------------------------------------------------------
class AirIDReader:
    AMP_PH_PAT = re.compile(r"amp_(?P<amp>\d+(?:\.\d+)?)_(?:ph|phase)_(?P<ph>\d+(?:\.\d+)?)", re.IGNORECASE)
    RADIO_PAT = re.compile(r"radio_?(?P<radio>\d+)", re.IGNORECASE)

    def __init__(self, zip_path: str | Path, guard: SealedGuard) -> None:
        self.zip_path = Path(zip_path)
        self.guard = guard

    @classmethod
    def parse_impairment_labels(cls, member_name: str) -> Optional[Dict[str, object]]:
        """Parse ground-truth injected amplitude (dB) and phase (deg) I/Q imbalance."""
        low = member_name.lower()
        if not low.endswith(".mat"):
            return None
        # Skip demodulated symbol files and mixed multi-radio captures
        if "demodulated" in low or "1and2" in low:
            return None

        base = os.path.basename(member_name)
        parts = member_name.replace("\\", "/").split("/")
        scenario = "/".join(parts[1:-1]) if len(parts) > 2 else "root"

        m_ap = cls.AMP_PH_PAT.search(base)
        if m_ap:
            amp_db = float(m_ap.group("amp"))
            ph_deg = float(m_ap.group("ph"))
        else:
            m_r = cls.RADIO_PAT.search(base)
            if not m_r:
                return None
            # Per AirID readme.txt: radioK -> amp=K dB, phase=0 deg
            amp_db = float(m_r.group("radio"))
            ph_deg = 0.0

        m_r = cls.RADIO_PAT.search(base)
        radio_id = f"radio{m_r.group('radio')}" if m_r else f"amp{int(amp_db)}_ph{int(ph_deg)}"
        return {
            "member": member_name,
            "scenario": scenario,
            "radio_id": radio_id,
            "amp_db": amp_db,
            "phase_deg": ph_deg,
            "rec_id": "airid_" + re.sub(r"[^A-Za-z0-9_]+", "_", f"{scenario}_{base[:-4]}").strip("_"),
        }

    def list_members(self) -> List[Dict[str, object]]:
        entries: List[Dict[str, object]] = []
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            for name in sorted(zf.namelist()):
                parsed = self.parse_impairment_labels(name)
                if parsed is not None:
                    entries.append(parsed)
        return entries

    def read_member_iq(self, member_name: str) -> np.ndarray:
        """Read complex IQ directly from zip into memory via ZipFile.open() (avoids Windows ':' paths)."""
        self.guard.check_and_log(
            path=self.zip_path, dataset="AirID_GENESYS", unit="M100_B200mini", member=member_name
        )
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            with zf.open(member_name, "r") as fp:
                raw_bytes = fp.read()
        try:
            md = scipy.io.loadmat(io.BytesIO(raw_bytes))
            for key in ("wifi_rx_data", "previous_matrix"):
                if key in md:
                    arr = np.asarray(md[key])
                    # If 2D [n_captures, L], take first capture or flatten contiguous IQ
                    return arr.ravel().astype(np.complex64)
            # Fallback to first non-meta ndarray
            for k, v in md.items():
                if not k.startswith("__") and isinstance(v, np.ndarray):
                    return v.ravel().astype(np.complex64)
        except Exception:
            with h5py.File(io.BytesIO(raw_bytes), "r") as h:
                for key in ("wifi_rx_data", "previous_matrix"):
                    if key in h:
                        return np.asarray(h[key]).ravel().astype(np.complex64)
        raise KeyError(f"No recognized IQ array found inside AirID member: {member_name}")

    def build_cache(
        self,
        out_dir: str | Path,
        n_win: int = 32,
        win_len: int = DEFAULT_WIN_LEN,
        onset_offset: int = DEFAULT_ONSET_OFFSET,
        limit: int = 0,
    ) -> pd.DataFrame:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        members = self.list_members()
        if limit > 0:
            members = members[:limit]

        rows: List[Dict[str, object]] = []
        for m in members:
            dst = out_p / f"{m['rec_id']}.npz"
            if dst.exists():
                self.guard.check_and_log(
                    path=self.zip_path, dataset="AirID_GENESYS", unit="M100_B200mini", member=str(m["member"])
                )
                with np.load(dst) as z:
                    n_w = int(z["iq_f16"].shape[0])
                    n_on = int(z["n_detected_onsets"])
                    fb = bool(z["fallback_flag"])
            else:
                iq = self.read_member_iq(str(m["member"]))
                res = extract_windows_with_fallback(
                    iq,
                    fs_hz=5_000_000.0,
                    n_win=n_win,
                    win_len=win_len,
                    onset_offset=onset_offset,
                    min_required_windows=min(16, n_win),
                )
                save_window_npz(dst, res, orig_fs_hz=5_000_000.0, target_fs_hz=5_000_000.0)
                n_w, n_on, fb = len(res.rms_scales), res.n_detected_onsets, res.fallback_flag
                del iq
            row = dict(m)
            row.update(
                {
                    "dataset": "airid_genesys",
                    "cache_file": dst.name,
                    "n_win": n_w,
                    "n_detected_onsets": n_on,
                    "fallback_flag": fb,
                }
            )
            rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(out_p / "manifest.csv", index=False, encoding="utf-8")
        return df
