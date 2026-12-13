"""Leak-Free Multi-Granularity 5-Fold Split Generators & Hard Invariant Validator.

Every fold partitions recordings strictly at the physical-unit, whole-model, and
independent-acquisition (day / height / parent_acquisition_id) levels into four
mutually exclusive roles:
  - train            : Known models x Known enrolled units x Training acquisitions
  - test_known       : Known models x Known enrolled units x Held-out acquisitions (Subset A)
  - test_rogue       : Known models x Unseen physical brother units (Subset B: Same-Model Rogue)
  - test_unseen_model: Whole unseen models with 0 samples in train/enroll (Subset C: Unseen Model)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from .sealed_guard import SealedGuard, is_sealed_violation


class SplitLeakageError(AssertionError):
    """Raised when any physical-unit, model, acquisition, or sealed leakage is detected."""


# ---------------------------------------------------------------------------
# DRFF-R2 (21 non-sealed physical units / 8 models, receiver u2 cross-day)
# ---------------------------------------------------------------------------
DRFF_R2_5FOLD_SPEC: Dict[int, Dict[str, object]] = {
    0: {
        "unseen_models": ["mavic3", "mini3pro"],
        "rogue_units": [
            "mavicAir2_4", "mavicAir2_5",
            "mavicAir2s_5", "mavicAir2s_6",
            "mini4PRO_3", "mini4PRO_4",
        ],
    },
    1: {
        "unseen_models": ["mavic3C", "mini4PRO"],
        "rogue_units": [
            "mavicAir2_3", "mavicAir2_6",
            "mavicAir2s_3", "mavicAir2s_7",
            "mini3pro_2",
        ],
    },
    2: {
        "unseen_models": ["mavic3S", "mavicAir2s"],
        "rogue_units": [
            "mavicAir2_2", "mavicAir2_7",
            "mini4PRO_4", "mini4PRO_5",
        ],
    },
    3: {
        "unseen_models": ["mini5PRO", "mavicAir2"],
        "rogue_units": [
            "mavicAir2s_2", "mavicAir2s_5",
            "mini4PRO_3", "mini4PRO_5",
            "mini3pro_2",
        ],
    },
    4: {
        "unseen_models": ["mavic3", "mavic3C"],
        "rogue_units": [
            "mavicAir2_5", "mavicAir2_7",
            "mavicAir2s_6", "mavicAir2s_7",
            "mini4PRO_3", "mini4PRO_4",
        ],
    },
}

# ---------------------------------------------------------------------------
# DRFF-R1 (20 physical units / 7 models / 6 heights: train 0-50m -> test 70/90m)
# ---------------------------------------------------------------------------
DRFF_R1_5FOLD_SPEC: Dict[int, Dict[str, object]] = {
    0: {
        "unseen_models": ["mavic_3", "mini_se"],
        "rogue_units": ["r1_mavic_air2_1", "r1_mavic_air2_2", "r1_mavic_air2s_1", "r1_mavic_air2s_2", "r1_mini_3pro_1"],
    },
    1: {
        "unseen_models": ["mavic_air", "mini_3pro"],
        "rogue_units": ["r1_mavic_air2_3", "r1_mavic_air2_4", "r1_mavic_air2s_3", "r1_mavic_air2s_4", "r1_mini_se_1"],
    },
    2: {
        "unseen_models": ["mavic_mini", "mavic_air2"],
        "rogue_units": ["r1_mavic_air2s_5", "r1_mavic_air2s_6", "r1_mini_3pro_2", "r1_mini_se_3"],
    },
    3: {
        "unseen_models": ["mavic_3", "mavic_air2s"],
        "rogue_units": ["r1_mavic_air2_2", "r1_mavic_air2_5", "r1_mini_3pro_3", "r1_mini_se_4"],
    },
    4: {
        "unseen_models": ["mavic_air", "mavic_mini"],
        "rogue_units": ["r1_mavic_air2_1", "r1_mavic_air2_5", "r1_mavic_air2s_2", "r1_mavic_air2s_6", "r1_mini_3pro_2", "r1_mini_se_1"],
    },
}

# ---------------------------------------------------------------------------
# DroneRFb-DIR (12 non-sealed physical units / 5 models A, C, D, F, G)
# ---------------------------------------------------------------------------
DRONERFB_DIR_5FOLD_SPEC: Dict[int, Dict[str, object]] = {
    0: {"unseen_models": ["DIR_A"], "rogue_units": ["DIR_C3", "DIR_F3", "DIR_G3"]},
    1: {"unseen_models": ["DIR_C"], "rogue_units": ["DIR_D3", "DIR_F1", "DIR_G1"]},
    2: {"unseen_models": ["DIR_D"], "rogue_units": ["DIR_A3", "DIR_F2", "DIR_G2"]},
    3: {"unseen_models": ["DIR_F"], "rogue_units": ["DIR_A1", "DIR_C1", "DIR_G3"]},
    4: {"unseen_models": ["DIR_G"], "rogue_units": ["DIR_A3", "DIR_D2", "DIR_F1"]},
}


def build_drff_r2_5fold_splits(manifest_df: pd.DataFrame) -> Dict[str, object]:
    """Build 5-fold cross-day multi-granularity splits on DRFF-R2 (receiver u2 ONLY)."""
    df_ds3 = manifest_df[(manifest_df["subset"] == "ds3") & (manifest_df["receiver"] == "u2")].copy()
    df_ds4 = manifest_df[(manifest_df["subset"] == "ds4") & (manifest_df["receiver"] == "u2")].copy()

    folds: Dict[str, Dict[str, object]] = {}
    for fid, spec in DRFF_R2_5FOLD_SPEC.items():
        unseen_models = set(spec["unseen_models"])
        rogue_units = set(spec["rogue_units"])

        df_unseen = df_ds3[df_ds3["model"].isin(unseen_models)]
        df_known_mod = df_ds3[~df_ds3["model"].isin(unseen_models)]

        df_rogue = df_known_mod[df_known_mod["unit"].isin(rogue_units)]
        df_auth = df_known_mod[~df_known_mod["unit"].isin(rogue_units)]

        df_train = df_auth[df_auth["acquisition_group"].isin(["d1", "d2"])]
        df_test_known = df_auth[df_auth["acquisition_group"] == "d3"]

        # Optional dual-frequency stress test recordings for authorized known units (P2-E2)
        auth_units = set(df_train["unit"].unique())
        df_ds4_known = df_ds4[df_ds4["unit"].isin(auth_units)]
        df_ds4_rogue = df_ds4[df_ds4["unit"].isin(rogue_units)]
        df_ds4_unseen = df_ds4[df_ds4["model"].isin(unseen_models)]

        folds[f"fold_{fid}"] = {
            "fold_id": fid,
            "known_models": sorted(df_train["model"].unique().tolist()),
            "unseen_models": sorted(unseen_models),
            "known_units": sorted(auth_units),
            "rogue_units": sorted(rogue_units),
            "unseen_model_units": sorted(df_unseen["unit"].unique().tolist()),
            "train_recs": sorted(df_train["rec_id"].tolist()),
            "test_known_recs": sorted(df_test_known["rec_id"].tolist()),
            "test_rogue_recs": sorted(df_rogue["rec_id"].tolist()),
            "test_unseen_model_recs": sorted(df_unseen["rec_id"].tolist()),
            "stress_ds4_known_recs": sorted(df_ds4_known["rec_id"].tolist()),
            "stress_ds4_rogue_recs": sorted(df_ds4_rogue["rec_id"].tolist()),
            "stress_ds4_unseen_recs": sorted(df_ds4_unseen["rec_id"].tolist()),
        }

    return {"dataset": "drff_r2", "protocol": "u2_cross_day_d1d2_to_d3_5fold", "folds": folds}


def build_drff_r1_5fold_splits(manifest_df: pd.DataFrame) -> Dict[str, object]:
    """Build 5-fold cross-height (0/10/30/50m -> 70/90m) multi-granularity splits on DRFF-R1."""
    df = manifest_df.copy()
    train_heights = {"h0", "h10", "h30", "h50"}
    test_heights = {"h70", "h90"}

    folds: Dict[str, Dict[str, object]] = {}
    for fid, spec in DRFF_R1_5FOLD_SPEC.items():
        unseen_models = set(spec["unseen_models"])
        rogue_units = set(spec["rogue_units"])

        df_unseen = df[df["model"].isin(unseen_models)]
        df_known_mod = df[~df["model"].isin(unseen_models)]

        df_rogue = df_known_mod[df_known_mod["unit"].isin(rogue_units)]
        df_auth = df_known_mod[~df_known_mod["unit"].isin(rogue_units)]

        df_train = df_auth[df_auth["acquisition_group"].isin(train_heights)]
        df_test_known = df_auth[df_auth["acquisition_group"].isin(test_heights)]

        folds[f"fold_{fid}"] = {
            "fold_id": fid,
            "known_models": sorted(df_train["model"].unique().tolist()),
            "unseen_models": sorted(unseen_models),
            "known_units": sorted(df_train["unit"].unique().tolist()),
            "rogue_units": sorted(rogue_units),
            "unseen_model_units": sorted(df_unseen["unit"].unique().tolist()),
            "train_recs": sorted(df_train["rec_id"].tolist()),
            "test_known_recs": sorted(df_test_known["rec_id"].tolist()),
            "test_rogue_recs": sorted(df_rogue["rec_id"].tolist()),
            "test_unseen_model_recs": sorted(df_unseen["rec_id"].tolist()),
        }

    return {"dataset": "drff_r1", "protocol": "cross_height_0_50m_to_70_90m_5fold", "folds": folds}


def build_dronerfb_dir_5fold_splits(
    manifest_df: pd.DataFrame,
    mode: str = "in2in",
) -> Dict[str, object]:
    """Build strict parent-acquisition-disjoint 5-fold splits on DroneRFb-DIR (12 non-sealed units).

    Modes:
      - 'in2in' : Train/Enroll on {S0, S1}, Test Subset A on {S2} (indoor cross-session)
      - 'in2out': Train/Enroll on {S0, S1, S2}, Test Subset A on {OUT} (LOS -> NLOS)
    """
    assert mode in ("in2in", "in2out"), f"Unsupported DIR mode: {mode}"
    df = manifest_df.copy()
    if mode == "in2in":
        train_acqs = {"S0", "S1"}
        test_known_acqs = {"S2"}
        eval_pool = df[df["subset"] == "IN"]
    else:
        train_acqs = {"S0", "S1", "S2"}
        test_known_acqs = {"OUT"}
        eval_pool = df

    folds: Dict[str, Dict[str, object]] = {}
    for fid, spec in DRONERFB_DIR_5FOLD_SPEC.items():
        unseen_models = set(spec["unseen_models"])
        rogue_units = set(spec["rogue_units"])

        df_unseen = eval_pool[eval_pool["model"].isin(unseen_models)]
        if mode == "in2out":
            df_unseen = df_unseen[df_unseen["acquisition_group"] == "OUT"]

        df_known_mod = df[~df["model"].isin(unseen_models)]
        df_rogue = df_known_mod[df_known_mod["unit"].isin(rogue_units)]
        if mode == "in2in":
            df_rogue = df_rogue[df_rogue["subset"] == "IN"]
        else:
            df_rogue = df_rogue[df_rogue["acquisition_group"] == "OUT"]

        df_auth = df_known_mod[~df_known_mod["unit"].isin(rogue_units)]
        df_train = df_auth[df_auth["acquisition_group"].isin(train_acqs)]
        df_test_known = df_auth[df_auth["acquisition_group"].isin(test_known_acqs)]

        folds[f"fold_{fid}"] = {
            "fold_id": fid,
            "known_models": sorted(df_train["model"].unique().tolist()),
            "unseen_models": sorted(unseen_models),
            "known_units": sorted(df_train["unit"].unique().tolist()),
            "rogue_units": sorted(rogue_units),
            "unseen_model_units": sorted(df_unseen["unit"].unique().tolist()),
            "train_recs": sorted(df_train["rec_id"].tolist()),
            "test_known_recs": sorted(df_test_known["rec_id"].tolist()),
            "test_rogue_recs": sorted(df_rogue["rec_id"].tolist()),
            "test_unseen_model_recs": sorted(df_unseen["rec_id"].tolist()),
        }

    return {"dataset": "dronerfb_dir", "protocol": f"parent_disjoint_{mode}_5fold", "folds": folds}


def validate_split_invariants(
    split_bundle: Dict[str, object],
    manifest_df: pd.DataFrame,
    guard: Optional[SealedGuard] = None,
) -> Dict[str, object]:
    """Fail-closed verifier checking ALL zero-leakage and sealed invariants across every fold."""
    dataset = str(split_bundle["dataset"])
    rec_map = manifest_df.set_index("rec_id").to_dict(orient="index")
    summary: Dict[str, object] = {"dataset": dataset, "folds_checked": 0, "status": "PASS"}

    for fname, fold in split_bundle["folds"].items():
        train_recs = list(fold["train_recs"])
        tk_recs = list(fold["test_known_recs"])
        tr_recs = list(fold["test_rogue_recs"])
        tu_recs = list(fold["test_unseen_model_recs"])

        # 0. Non-empty core partitions
        if not (train_recs and tk_recs and tr_recs and tu_recs):
            raise SplitLeakageError(
                f"{dataset}/{fname}: empty partition detected "
                f"(train={len(train_recs)}, known={len(tk_recs)}, rogue={len(tr_recs)}, unseen={len(tu_recs)})"
            )

        # 1. Recording-ID mutual exclusivity
        sets = [("train", set(train_recs)), ("test_known", set(tk_recs)),
                ("test_rogue", set(tr_recs)), ("test_unseen_model", set(tu_recs))]
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                inter = sets[i][1] & sets[j][1]
                if inter:
                    raise SplitLeakageError(
                        f"{dataset}/{fname}: recording overlap between {sets[i][0]} and {sets[j][0]}: {sorted(inter)[:5]}"
                    )

        # Resolve metadata from manifest
        def _extract(recs: Sequence[str]) -> Tuple[Set[str], Set[str], Set[Tuple[str, str]], Set[str]]:
            units, models, unit_acqs, parent_ids = set(), set(), set(), set()
            for rid in recs:
                if rid not in rec_map:
                    raise SplitLeakageError(f"{dataset}/{fname}: rec_id {rid} missing from manifest")
                row = rec_map[rid]
                u, m = str(row["unit"]), str(row["model"])
                # Sealed check on every record
                reason = is_sealed_violation(
                    path=str(row.get("src_path", "")), dataset=dataset, unit=u, model=m
                )
                if reason is not None:
                    raise SplitLeakageError(f"{dataset}/{fname}: SEALED VIOLATION {reason} on {rid}")
                if guard is not None:
                    guard.check_units_clean(dataset, [u])
                units.add(u)
                models.add(m)
                unit_acqs.add((u, str(row["acquisition_group"])))
                if "parent_acquisition_id" in row and pd.notna(row["parent_acquisition_id"]):
                    parent_ids.add(str(row["parent_acquisition_id"]))
            return units, models, unit_acqs, parent_ids

        tr_u, tr_m, tr_ua, tr_pid = _extract(train_recs)
        tk_u, tk_m, tk_ua, tk_pid = _extract(tk_recs)
        rg_u, rg_m, _, rg_pid = _extract(tr_recs)
        um_u, um_m, _, um_pid = _extract(tu_recs)

        # 2. Authorized test units MUST be a subset of trained units, with ZERO acquisition overlap!
        if not tk_u.issubset(tr_u):
            raise SplitLeakageError(f"{dataset}/{fname}: test_known contains untrained units {tk_u - tr_u}")
        if tr_ua & tk_ua:
            raise SplitLeakageError(
                f"{dataset}/{fname}: acquisition leakage between train and test_known: {tr_ua & tk_ua}"
            )
        if tr_pid and tk_pid and (tr_pid & tk_pid):
            raise SplitLeakageError(
                f"{dataset}/{fname}: parent_acquisition_id leakage between train and test_known: {tr_pid & tk_pid}"
            )

        # 3. Same-Model Rogue units MUST have 0 unit overlap with train, and ALL models MUST be known!
        if tr_u & rg_u:
            raise SplitLeakageError(f"{dataset}/{fname}: physical unit leakage train ∩ rogue: {tr_u & rg_u}")
        if not rg_m.issubset(tr_m):
            raise SplitLeakageError(f"{dataset}/{fname}: rogue contains unseen models {rg_m - tr_m}")
        if tr_pid and rg_pid and (tr_pid & rg_pid):
            raise SplitLeakageError(f"{dataset}/{fname}: parent leakage train ∩ rogue: {tr_pid & rg_pid}")

        # 4. Unseen-Model unknowns MUST have 0 model overlap and 0 unit overlap with train!
        if tr_m & um_m:
            raise SplitLeakageError(f"{dataset}/{fname}: model leakage train ∩ unseen_model: {tr_m & um_m}")
        if tr_u & um_u:
            raise SplitLeakageError(f"{dataset}/{fname}: unit leakage train ∩ unseen_model: {tr_u & um_u}")
        if tr_pid and um_pid and (tr_pid & um_pid):
            raise SplitLeakageError(f"{dataset}/{fname}: parent leakage train ∩ unseen_model: {tr_pid & um_pid}")

        summary["folds_checked"] = int(summary["folds_checked"]) + 1

    return summary


def freeze_splits_json(split_bundle: Dict[str, object], out_path: str | Path) -> Tuple[Path, str]:
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(split_bundle, indent=2, sort_keys=True, ensure_ascii=False)
    sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    bundle_with_hash = dict(split_bundle)
    bundle_with_hash["split_sha256"] = sha
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(bundle_with_hash, f, indent=2, sort_keys=True, ensure_ascii=False)
    return out_p, sha
