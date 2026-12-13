"""CPU-Only Unit & Fail-Closed Mutation Test Suite for OrthoHier-OSR (Paper 2).

Verifies (zero GPU usage!):
  1. Sealed-set redline (SEALED == 0) & ReadReceipt hard assertion
  2. Real-metadata 5-fold splits + fail-closed leakage mutation tests (L-P08-13)
  3. MOSD U_m orthogonality (U_m^T U_m = I_r) before & after gradient updates (QR & Cayley)
  4. DRFF-R1 Air 2S continuous-emission fallback window count >= 24
  5. AirID_GENESYS in-memory ZipFile.open() streaming (zero disk extraction)
  6. Zero BatchNorm invariant (L-P17-17), LORO-Trimming (L-P17-26), library-size correction (L-P17-10)
  7. End-to-end forward/backward dry-run for OrthoHier-OSR + ALL 11 baselines + metrics & cluster bootstrap
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.losses import OrthoHierLoss
from src.metrics import (
    classify_four_quadrant_gate,
    compute_multigran_metrics,
    hierarchical_unit_cluster_bootstrap,
    paired_unit_cluster_bootstrap,
)
from src.models.baselines import ALL_METHODS, build_method
from src.models.mosd import MOSDLayer
from src.models.orthohier_osr import OrthoHierOSR
from src.models.sn_hro import _best_h_threshold, calibrate_thresholds_zero_leakage, route_3way
from src.readers import (
    AirIDReader,
    DRFFR1Reader,
    DRFFR2Reader,
    DroneRFbDIRReader,
    extract_windows_with_fallback,
)
from src.sealed_guard import SealedAccessError, SealedGuard
from src.splits import (
    SplitLeakageError,
    build_drff_r1_5fold_splits,
    build_drff_r2_5fold_splits,
    build_dronerfb_dir_5fold_splits,
    validate_split_invariants,
)


# ---------------------------------------------------------------------------
# 1. Sealed-Set Guard & ReadReceipt Tests
# ---------------------------------------------------------------------------
def test_sealed_guard_blocks_all_forbidden_entities(tmp_path: Path) -> None:
    forbidden_cases = [
        dict(dataset="UAVSig", path="Z:/UAV_Datasets/01_UAV_RF/UAVSig/tx1.mat"),
        dict(dataset="RFUAV", path="H:/数据缓存/RFUAV_extracted/DAUTEL EVO NANO/a.iq"),
        dict(dataset="RFUAV", path="Z:/UAV_Datasets/RFUAV/ValidationSet_5Drones/DJMINI3.rar"),
        dict(dataset="RFUAV", model="DJI_MINI_3"),
        dict(dataset="DRFF-R2", unit="mavicAir2_1", path="Z:/DRFF-R2/mavicAir2_1_hover_c1_u2_d1.mat"),
        dict(dataset="DRFF-R2", unit="mavicAir2_8"),
        dict(dataset="DRFF-R2", unit="mavicAir2s_1"),
        dict(dataset="DRFF-R2", unit="mavicAir2s_4"),
        dict(dataset="DRFF-R2", unit="mini4PRO_2"),
        dict(dataset="DroneRFb-DIR", unit="A2"),
        dict(dataset="DroneRFb-DIR", unit="DIR_C2"),
        dict(dataset="DroneRFb-DIR", path="H:/DroneRFb-DIR/train/D1_IN_S0_slice_1.mat"),
        dict(dataset="DroneRFb-DIR", unit="E1"),
        dict(dataset="DroneRFb-DIR", unit="E2"),
        dict(dataset="DroneRFb-DIR", unit="E3"),
        dict(dataset="Hovering-UAV", unit="uav4"),
        dict(dataset="DroneMMset", unit="T0010"),
        dict(dataset="WiSig", path="D:/RF_Datasets/WiSig/ManyTx/ManyTx.pkl"),
    ]
    g_bad = SealedGuard(task_name="test_blocked")
    for case in forbidden_cases:
        with pytest.raises(SealedAccessError):
            g_bad.check_and_log(**case)
    assert g_bad.sealed_hits == len(forbidden_cases)
    with pytest.raises(AssertionError):
        g_bad.write_receipt(tmp_path / "should_fail.json")

    # Clean non-sealed entities MUST pass with sealed_hits == 0
    g_ok = SealedGuard(task_name="test_clean")
    clean_cases = [
        dict(dataset="DRFF-R2", unit="mavicAir2_2", model="mavicAir2", path="H:/DRFF-R2/mavicAir2_2_hover_c1_u2_d1.mat"),
        dict(dataset="DRFF-R2", unit="mini4PRO_1", model="mini4PRO", path="H:/DRFF-R2/mini4PRO_1_hover_c1_u2_d1.mat"),
        # DRFF-R1 uses mavic_air2_1 (distinct dataset from DRFF-R2!)
        dict(dataset="DRFF-R1", unit="r1_mavic_air2_1", model="mavic_air2", path="Z:/DRFF-R1/dataset/mavic_air2_1_0.mat"),
        dict(dataset="DroneRFb-DIR", unit="DIR_A1", model="DIR_A", path="H:/DroneRFb-DIR/train/A1_IN_S0_slice_1.mat"),
        dict(dataset="DroneRFb-DIR", unit="DIR_F2", model="DIR_F", path="H:/DroneRFb-DIR/test/2009.mat"),
        dict(dataset="Tampere_Drone_RF", unit="tamp_Parrot_disco", model="Parrot_disco", path="E:/Tampere/Parrot_disco_2G.bin"),
        dict(dataset="AirID_GENESYS", unit="M100_B200mini", member="AirID:Globecom2020_dataset/27Sept_KRI_data/radio0.mat"),
    ]
    for case in clean_cases:
        g_ok.check_and_log(**case)
    assert g_ok.sealed_hits == 0
    rpath = g_ok.write_receipt(tmp_path / "clean_receipt.json")
    data = json.loads(rpath.read_text(encoding="utf-8"))
    assert data["sealed_hits"] == 0
    assert data["allowed_count"] == len(clean_cases)
    assert len(data["receipt_sha256"]) == 64


# ---------------------------------------------------------------------------
# 2. Split Generation & Fail-Closed Mutation Tests (L-P08-13)
# ---------------------------------------------------------------------------
def _make_synthetic_r2_manifest() -> pd.DataFrame:
    rows = []
    multi_day = [
        ("mavic3", "mavic3_1"), ("mavic3C", "mavic3C_1"), ("mavic3S", "mavic3S_1"), ("mini5PRO", "mini5PRO_1"),
        ("mavicAir2", "mavicAir2_2"), ("mavicAir2", "mavicAir2_3"),
        ("mavicAir2s", "mavicAir2s_2"), ("mavicAir2s", "mavicAir2s_3"),
        ("mini3pro", "mini3pro_1"), ("mini4PRO", "mini4PRO_1"),
    ]
    single_day = [
        ("mavicAir2", "mavicAir2_4"), ("mavicAir2", "mavicAir2_5"), ("mavicAir2", "mavicAir2_6"), ("mavicAir2", "mavicAir2_7"),
        ("mavicAir2s", "mavicAir2s_5"), ("mavicAir2s", "mavicAir2s_6"), ("mavicAir2s", "mavicAir2s_7"),
        ("mini3pro", "mini3pro_2"),
        ("mini4PRO", "mini4PRO_3"), ("mini4PRO", "mini4PRO_4"), ("mini4PRO", "mini4PRO_5"),
    ]
    for mod, u in multi_day:
        for d in ("d1", "d2", "d3"):
            for c in ("c1", "c2", "c3"):
                rows.append(dict(subset="ds3", rec_id=f"{u}_hover_{c}_u2_{d}", unit=u, model=mod, receiver="u2", acquisition_group=d))
    for mod, u in single_day:
        for c in ("c1", "c2", "c3"):
            rows.append(dict(subset="ds3", rec_id=f"{u}_hover_{c}_u2_d1", unit=u, model=mod, receiver="u2", acquisition_group="d1"))
    return pd.DataFrame(rows)


def test_5fold_splits_and_leakage_mutations() -> None:
    df_r2 = _make_synthetic_r2_manifest()
    guard = SealedGuard("test_splits")
    sp_r2 = build_drff_r2_5fold_splits(df_r2)
    res = validate_split_invariants(sp_r2, df_r2, guard=guard)
    assert res["folds_checked"] == 5 and guard.sealed_hits == 0

    # Mutation 1: leak 1 test_known (d3) recording into train -> MUST fail!
    bad_acq = copy.deepcopy(sp_r2)
    leaked_rec = bad_acq["folds"]["fold_0"]["test_known_recs"][0]
    bad_acq["folds"]["fold_0"]["train_recs"].append(leaked_rec)
    with pytest.raises(SplitLeakageError):
        validate_split_invariants(bad_acq, df_r2)

    # Mutation 2: leak a rogue unit recording into train -> MUST fail!
    bad_rogue = copy.deepcopy(sp_r2)
    rogue_rec = bad_rogue["folds"]["fold_0"]["test_rogue_recs"].pop(0)
    bad_rogue["folds"]["fold_0"]["train_recs"].append(rogue_rec)
    with pytest.raises(SplitLeakageError):
        validate_split_invariants(bad_rogue, df_r2)

    # Mutation 3: leak an unseen-model recording into train -> MUST fail!
    bad_model = copy.deepcopy(sp_r2)
    um_rec = bad_model["folds"]["fold_0"]["test_unseen_model_recs"].pop(0)
    bad_model["folds"]["fold_0"]["train_recs"].append(um_rec)
    with pytest.raises(SplitLeakageError):
        validate_split_invariants(bad_model, df_r2)

    # Mutation 4: inject a sealed DRFF-R2 unit -> MUST fail!
    df_sealed = pd.concat(
        [df_r2, pd.DataFrame([dict(subset="ds3", rec_id="mavicAir2_1_hover_c1_u2_d1", unit="mavicAir2_1", model="mavicAir2", receiver="u2", acquisition_group="d1")])],
        ignore_index=True,
    )
    bad_sealed = copy.deepcopy(sp_r2)
    bad_sealed["folds"]["fold_0"]["train_recs"].append("mavicAir2_1_hover_c1_u2_d1")
    with pytest.raises(SplitLeakageError):
        validate_split_invariants(bad_sealed, df_sealed)

    # Also verify real local DroneRFb-DIR lineage & DRFF-R1 filenames if accessible
    lin_p = REPO_ROOT / "meta" / "dronerfb_dir_sample_lineage.parquet"
    if lin_p.exists():
        g_dir = SealedGuard("test_dir_meta")
        dr = DroneRFbDIRReader(root=".", lineage_parquet=lin_p, guard=g_dir)
        lin = dr.load_clean_lineage()
        assert len(lin["true_identity"].unique()) == 12
        # Build synthetic manifest rows matching clean lineage groups
        dir_rows = []
        for pid, g in lin[lin["environment"] == "IN"].groupby("parent_acquisition_id"):
            u, m, s = str(g["true_identity"].iloc[0]), str(g["model_code"].iloc[0]), str(g["session_id"].iloc[0])
            dir_rows.append(dict(subset="IN", rec_id=f"DIR_{u}_IN_{s}", unit=f"DIR_{u}", model=f"DIR_{m}", acquisition_group=s, parent_acquisition_id=str(pid)))
        for u, g in lin[lin["environment"] == "OUT"].groupby("true_identity"):
            m = str(g["model_code"].iloc[0])
            pid = str(g["parent_acquisition_id"].iloc[0])
            for k in range(3):
                dir_rows.append(dict(subset="OUT", rec_id=f"DIR_{u}_OUT_{k}", unit=f"DIR_{u}", model=f"DIR_{m}", acquisition_group="OUT", parent_acquisition_id=pid))
        df_dir = pd.DataFrame(dir_rows)
        for mode in ("in2in", "in2out"):
            sp_dir = build_dronerfb_dir_5fold_splits(df_dir, mode=mode)
            assert validate_split_invariants(sp_dir, df_dir, guard=g_dir)["folds_checked"] == 5
        assert g_dir.sealed_hits == 0


# ---------------------------------------------------------------------------
# 3. MOSD Orthogonality & Projection Exactness (QR & Cayley)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("param", ["qr", "cayley"])
def test_mosd_orthogonality_before_and_after_grad_steps(param: str) -> None:
    torch.manual_seed(0)
    mosd = MOSDLayer(num_models=6, d_hw=64, rank=8, param=param)
    assert mosd.max_orthogonality_error() < 1e-5

    opt = torch.optim.Adam(mosd.parameters(), lr=5e-2)
    z = torch.nn.functional.normalize(torch.randn(24, 64), dim=1)
    y_m = torch.arange(24) % 6
    y_u = torch.arange(24) % 12

    for _ in range(5):
        opt.zero_grad()
        z_perp = mosd.project_single_model(z, y_m)
        l_sub = mosd.subspace_capture_loss(z, y_m, y_u)
        loss = l_sub + z_perp.pow(2).mean()
        loss.backward()
        opt.step()
        assert mosd.max_orthogonality_error() < 1e-5

    # Exact orthogonality of projected vector: U_m^T z_h^perp(m) == 0
    with torch.no_grad():
        U = mosd.get_orthonormal_bases()  # [M, d, r]
        z_all = mosd.project_all_models(z)  # [B, M, d]
        dots = torch.einsum("bmd,mdr->bmr", z_all, U)
        assert float(dots.abs().max().item()) < 1e-5


# ---------------------------------------------------------------------------
# 4. Continuous-Emission Fallback Window Extractor (DRFF-R1 Air 2S Safeguard)
# ---------------------------------------------------------------------------
def test_continuous_emission_fallback_and_burst_detection() -> None:
    rng = np.random.default_rng(7)
    # Case A: continuous constant-envelope emission (0 rising edges -> MUST trigger fallback & >= 24 windows)
    n_cont = 16384 * 80
    iq_cont = (rng.standard_normal(n_cont) + 1j * rng.standard_normal(n_cont)).astype(np.complex64) * 1e-3
    res_cont = extract_windows_with_fallback(iq_cont, fs_hz=100e6, n_win=64, win_len=16384, onset_offset=512)
    assert res_cont.fallback_flag is True
    assert res_cont.n_detected_onsets == 0
    assert res_cont.windows_f16.shape == (64, 16384, 2)
    assert np.isfinite(res_cont.windows_f16).all()
    # Burst-RMS normalization check (~1.0)
    c_arr = res_cont.windows_f16[:, 512:, 0].astype(np.float32) + 1j * res_cont.windows_f16[:, 512:, 1].astype(np.float32)
    rms_vals = np.sqrt(np.mean(np.abs(c_arr) ** 2, axis=1))
    assert np.allclose(rms_vals, 1.0, atol=0.05)

    # Case B: pulsed bursts with idle gaps -> normal onset detection (fallback_flag=False)
    n_pulsed = 16384 * 70
    iq_pulsed = (rng.standard_normal(n_pulsed) + 1j * rng.standard_normal(n_pulsed)).astype(np.complex64) * 1e-4
    for k in range(32):
        s = k * 32000 + 4000
        if s + 20000 < n_pulsed:
            iq_pulsed[s : s + 20000] += (rng.standard_normal(20000) + 1j * rng.standard_normal(20000)).astype(np.complex64) * 1e-2
    res_pulsed = extract_windows_with_fallback(iq_pulsed, fs_hz=100e6, n_win=32, win_len=16384, onset_offset=512)
    assert res_pulsed.fallback_flag is False
    assert res_pulsed.n_detected_onsets >= 24
    assert len(res_pulsed.windows_f16) >= 24


# ---------------------------------------------------------------------------
# 5. AirID In-Memory ZipFile.open() Streaming Test (Zero Disk Extraction)
# ---------------------------------------------------------------------------
def test_airid_in_memory_zip_streaming() -> None:
    azip = Path(r"E:\UAV_Datasets\01_UAV_RF\AirID_GENESYS\AirID_neu_bz60qz51s.zip")
    if not azip.exists():
        pytest.skip("AirID zip not present on this host")
    guard = SealedGuard("test_airid")
    reader = AirIDReader(zip_path=azip, guard=guard)
    members = reader.list_members()
    assert len(members) >= 80
    # Ensure demodulated and mixed 1and2 files were excluded
    assert all("demodulated" not in str(m["member"]).lower() for m in members)
    # Read smallest raw IQ member directly in memory via ZipFile.open()
    target = [m for m in members if "20feetdistance" in str(m["member"])][0]
    iq = reader.read_member_iq(str(target["member"]))
    assert iq.ndim == 1 and len(iq) > 16384 * 24 and np.isfinite(iq).all()
    assert guard.sealed_hits == 0


# ---------------------------------------------------------------------------
# 6. Zero BatchNorm, LORO-Trimming, Library-Size Correction, & Full Model Dry-Run
# ---------------------------------------------------------------------------
def test_zero_batchnorm_and_calibration_invariants() -> None:
    with open(REPO_ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    u2m = [0, 0, 0, 1, 1, 2]
    model = build_method("orthohier_osr", cfg, num_models=3, num_units=6, unit_to_model=u2m)
    # Hard invariant (L-P17-17): ZERO BatchNorm layers anywhere!
    bn_layers = [n for n, m in model.named_modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
    assert not bn_layers, f"BatchNorm forbidden per L-P17-17: {bn_layers}"

    # Verify LORO-Trimming trims an unstable outlier reference unit (L-P17-26)
    cal = calibrate_thresholds_zero_leakage(
        known_model_scores=np.array([8.0, 9.0, 10.0, 11.0, 12.0]),
        proxy_unseen_model_scores=np.array([1.0, 2.0, 3.0]),
        imposter_unit_scores_by_model={
            0: [("u_good1", 0.30), ("u_good2", 0.32), ("u_good3", 0.35), ("u_bad_hijack", 0.96)],
            1: [("u_good1", 0.30), ("u_good2", 0.34), ("u_good3", 0.36)],
        },
        ref_self_consistency={"u_good1": 0.91, "u_good2": 0.89, "u_good3": 0.92, "u_bad_hijack": 0.42},
        units_per_model={0: 6, 1: 2},
        alpha_model=0.05,
        alpha_unit=0.05,
        loro_mad_k=2.0,
    )
    assert "u_bad_hijack" in cal.loro_trimmed_units
    assert cal.tau_unit_by_model[0] < 0.50  # Hijacker 0.96 was trimmed!

    # Verify max-margin midpoint grid fixes exact-grid zero-margin bug!
    tau_mid = _best_h_threshold(np.array([1.08, 1.11]), np.array([0.60, 0.72, 0.78]))
    assert abs(tau_mid - 0.93) < 1e-3, f"Expected max-margin midpoint 0.93, got {tau_mid}"

    # Verify Empirical-Bayes shrinkage prevents n_m=1 model collapse!
    cal_eb = calibrate_thresholds_zero_leakage(
        known_model_scores=np.array([2.0, 2.5, 3.0, 2.2]),
        proxy_unseen_model_scores=np.array([-2.0, -1.5, -1.0]),
        imposter_unit_scores_by_model={
            0: [("u1", 0.40), ("u2", 0.45), ("u3", 0.50)],
            1: [("u4", -0.50)],  # single-sample extreme outlier
        },
        genuine_unit_scores_by_model={
            0: [0.90, 0.92, 0.94],
            1: [-0.45],          # single-sample extreme outlier
        },
        genuine_pairs=[(2.5, 0.92), (2.2, 0.90), (3.0, 0.94)],
        rogue_pairs=[("u1", 2.1, 0.40), ("u2", 2.0, 0.45), ("u3", 2.3, 0.50)],
        ref_self_consistency={"u1": 0.90, "u2": 0.91, "u3": 0.89},
        units_per_model={0: 4, 1: 1},
        eb_kappa=6.0,
    )
    # Model 1 has n_eff=1 < 2 -> MUST shrink to global tau (~0.70), NEVER collapse to -0.475!
    assert 0.60 < cal_eb.tau_unit_by_model[1] < 0.80, f"EB shrinkage failed: {cal_eb.tau_unit_by_model[1]}"

    # Hard gradient invariant: L_HSIC + L_sub MUST NOT send gradients into z_p (strict sg(z_p)!)
    zp = torch.nn.functional.normalize(torch.randn(12, 128), dim=1).requires_grad_(True)
    zh = torch.nn.functional.normalize(torch.randn(12, 128), dim=1).requires_grad_(True)
    y_m = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.long)
    y_u = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], dtype=torch.long)
    z_hp = model.mosd.project(zh)
    from src.losses import normalized_hsic_loss
    l_iso = normalized_hsic_loss(zp.detach(), z_hp, kernel="linear") + model.mosd.subspace_capture_loss(
        zh, y_m, y_u, z_p=zp, num_units=6, units_per_model=model.head.units_per_model
    )
    l_iso.backward()
    assert zp.grad is None or float(zp.grad.abs().max().item()) == 0.0, "sg(z_p) violated!"
    assert zh.grad is not None and float(zh.grad.abs().max().item()) > 0.0


def test_all_12_methods_cpu_forward_backward_dryrun() -> None:
    with open(REPO_ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(42)
    u2m = [0, 0, 1, 1, 2]
    B = 10
    # Synthetic IQ batch [B, 16384] complex64
    x_iq = torch.complex(torch.randn(B, 16384), torch.randn(B, 16384))
    y_u = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 4, 4], dtype=torch.long)
    y_m = torch.tensor([u2m[int(u)] for u in y_u], dtype=torch.long)

    criterion = OrthoHierLoss()
    for method in ALL_METHODS:
        m = build_method(method, cfg, num_models=3, num_units=5, unit_to_model=u2m)
        m.train()
        if isinstance(m, OrthoHierOSR):
            out = m(x_iq, y_model=y_m, apply_aug=True)
            loss, logs = criterion(out, y_model=y_m, y_unit=y_u, model_ref=m)
        else:
            loss, logs = m.train_step(x_iq, y_m, y_u)
        assert torch.isfinite(loss), f"{method} produced non-finite loss: {loss}"
        loss.backward()
        # Inference score_recording dry-run on 4 windows
        sc = m.score_recording(x_iq[:4], batch_size=4)
        assert np.isfinite(sc["s_model"]) and np.isfinite(sc["s_unit"])
        assert 0 <= sc["pred_model"] < 3 and 0 <= sc["pred_unit"] < 5


def test_metrics_cluster_bootstrap_and_four_quadrant_gate() -> None:
    recs_a = [
        dict(rec_id="a1", true_role="authorized", true_model="M0", true_unit="U0", pred_model="M0", pred_unit="U0", final_model="M0", final_unit="U0", s_model=10.0, s_unit=0.90, decision_3way=2),
        dict(rec_id="a2", true_role="authorized", true_model="M0", true_unit="U1", pred_model="M0", pred_unit="U1", final_model="M0", final_unit="U1", s_model=9.5, s_unit=0.85, decision_3way=2),
        dict(rec_id="a3", true_role="authorized", true_model="M1", true_unit="U2", pred_model="M1", pred_unit="U2", final_model="M1", final_unit="U2", s_model=9.8, s_unit=0.88, decision_3way=2),
        dict(rec_id="r1", true_role="rogue", true_model="M0", true_unit="R0", pred_model="M0", pred_unit="U0", final_model="M0", final_unit="__REJECTED__", s_model=9.2, s_unit=0.35, decision_3way=1),
        dict(rec_id="r2", true_role="rogue", true_model="M1", true_unit="R1", pred_model="M1", pred_unit="U2", final_model="M1", final_unit="__REJECTED__", s_model=9.1, s_unit=0.40, decision_3way=1),
        dict(rec_id="u1", true_role="unseen_model", true_model="M9", true_unit="UM0", pred_model="M0", pred_unit="U0", final_model="__UNKNOWN_MODEL__", final_unit="__REJECTED__", s_model=1.5, s_unit=0.20, decision_3way=0),
        dict(rec_id="u2", true_role="unseen_model", true_model="M8", true_unit="UM1", pred_model="M1", pred_unit="U2", final_model="__UNKNOWN_MODEL__", final_unit="__REJECTED__", s_model=1.8, s_unit=0.25, decision_3way=0),
    ]
    m = compute_multigran_metrics(recs_a)
    assert m["known_unit_acc"] == 1.0
    assert m["rogue_unit_auroc"] == 1.0
    assert m["unseen_model_auroc"] == 1.0
    assert m["joint_h_score"] == 1.0

    ci = hierarchical_unit_cluster_bootstrap(recs_a, ("rogue_unit_auroc", "joint_h_score"), n_resamples=50, seed=0)
    assert ci["rogue_unit_auroc"]["ci95_lo"] <= ci["rogue_unit_auroc"]["point"] <= ci["rogue_unit_auroc"]["ci95_hi"]

    assert classify_four_quadrant_gate(0.08, 0.03, 0.12, 0.05) == "GO_LARGE_EFFECT"
    assert classify_four_quadrant_gate(0.03, 0.01, 0.04, 0.05) == "CONDITIONAL_SMALL_SIGNIFICANT"
    assert classify_four_quadrant_gate(0.03, -0.01, 0.07, 0.05) == "INCONCLUSIVE_UNDERPOWERED"
    assert classify_four_quadrant_gate(-0.01, -0.04, 0.02, 0.05) == "NO_GO_NULL_OR_NEGATIVE"


def test_engine_run_single_fold_end_to_end_cpu(tmp_path: Path) -> None:
    """Full end-to-end CPU dry-run of engine.run_single_fold (inner-CV cal + train + eval + ckpt)."""
    from src.engine import RecordingBank, run_single_fold
    from src.readers import save_window_npz

    with open(REPO_ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["train"]["steps"] = 4
    cfg["train"]["batch_size"] = 8
    cfg["calibration"]["inner_cal_steps"] = 2
    cfg["data"]["n_win_eval"] = 4

    rng = np.random.default_rng(123)
    cache_dir = tmp_path / "syn_cache"
    cache_dir.mkdir()
    # 4 models: M0 (U0, U1 known + U2 rogue), M1 (U3, U4 known + U5 rogue), M2 (U6 known), M3 (U7 unseen)
    spec_rows = [
        ("M0", "U0", "d1"), ("M0", "U0", "d2"), ("M0", "U0", "d3"),
        ("M0", "U1", "d1"), ("M0", "U1", "d2"), ("M0", "U1", "d3"),
        ("M0", "U2", "d1"),
        ("M1", "U3", "d1"), ("M1", "U3", "d2"), ("M1", "U3", "d3"),
        ("M1", "U4", "d1"), ("M1", "U4", "d2"), ("M1", "U4", "d3"),
        ("M1", "U5", "d1"),
        ("M2", "U6", "d1"), ("M2", "U6", "d2"), ("M2", "U6", "d3"),
        ("M3", "U7", "d1"),
    ]
    man_rows = []
    for mod, u, d in spec_rows:
        rid = f"{u}_{d}"
        iq = (rng.standard_normal(16384 * 6) + 1j * rng.standard_normal(16384 * 6)).astype(np.complex64)
        res = extract_windows_with_fallback(iq, fs_hz=100e6, n_win=4, win_len=16384, onset_offset=512, min_required_windows=4)
        save_window_npz(cache_dir / f"{rid}.npz", res, 100e6, 100e6)
        man_rows.append(dict(rec_id=rid, model=mod, unit=u, acquisition_group=d, cache_file=f"{rid}.npz"))
    man_df = pd.DataFrame(man_rows)
    bank = RecordingBank(cache_dir, man_df)

    fold_spec = {
        "fold_id": 0,
        "known_models": ["M0", "M1", "M2"],
        "known_units": ["U0", "U1", "U3", "U4", "U6"],
        "train_recs": ["U0_d1", "U0_d2", "U1_d1", "U1_d2", "U3_d1", "U3_d2", "U4_d1", "U4_d2", "U6_d1", "U6_d2"],
        "test_known_recs": ["U0_d3", "U1_d3", "U3_d3", "U4_d3", "U6_d3"],
        "test_rogue_recs": ["U2_d1", "U5_d1"],
        "test_unseen_model_recs": ["U7_d1"],
    }
    ckpt_p = tmp_path / "oh.pt"
    out = run_single_fold("orthohier_osr", cfg, bank, fold_spec, seed=42, device=torch.device("cpu"), save_ckpt_path=ckpt_p)
    assert ckpt_p.exists()
    assert out["mosd_ortho_err"] < 1e-5
    assert len(out["predictions"]) == 8
    assert np.isfinite(out["metrics"]["rogue_unit_auroc"])
    assert np.isfinite(out["metrics"]["unseen_model_auroc"])

    # Also dry-run Naive-Cascade+, Naive-Cascade, OpenMax, and Open-RFNet through run_single_fold
    for m_name in ("naive_cascade_plus", "naive_cascade", "openmax", "open_rfnet"):
        out_b = run_single_fold(m_name, cfg, bank, fold_spec, seed=42, device=torch.device("cpu"))
        assert len(out_b["predictions"]) == 8
        assert np.isfinite(out_b["metrics"]["rogue_unit_auroc"])


def test_v41_identifiability_rank_cosine_energy_and_openrfnet_non_inversion() -> None:
    """Verify all 4 v4.1 / P0 mathematical invariants."""
    with open(REPO_ROOT / "configs" / "default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 1. Identifiability-bounded adaptive MOSD rank: r = min(r_max, max(M_known, U_multi))
    #    Case A (DIR-like: M=4, 3 single-unit + 1 two-unit -> U_multi=2, max(4,2)=4)
    m_dir = build_method("orthohier_osr", cfg, num_models=4, num_units=5, unit_to_model=[0, 1, 2, 3, 3])
    assert m_dir.effective_mosd_rank == 4 and m_dir.mosd.rank == 4
    #    Case B (DRFF-R2-like: M=6, U_multi=14 -> min(16, max(6,14))=14)
    u2m_r2 = [0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5]
    m_r2 = build_method("orthohier_osr", cfg, num_models=6, num_units=14, unit_to_model=u2m_r2)
    assert m_r2.effective_mosd_rank == 14 and m_r2.mosd.rank == 14
    #    Case C (DRFF-R2 with 17 multi-unit devices -> capped at mosd_rank=16)
    u2m_cap = [0] * 3 + [1] * 3 + [2] * 3 + [3] * 3 + [4] * 3 + [5] * 3
    m_cap = build_method("orthohier_osr", cfg, num_models=6, num_units=18, unit_to_model=u2m_cap)
    assert m_cap.effective_mosd_rank == 16 and m_cap.mosd.rank == 16

    # 2. Strict N_m=1 single-unit identifiability gradient guard in MOSD + L_HSIC:
    #    Single-unit samples MUST send ZERO gradient into U_proto and z_h, while proto_bridge still trains!
    torch.manual_seed(7)
    m_mix = build_method("orthohier_osr", cfg, num_models=3, num_units=4, unit_to_model=[0, 1, 2, 2])
    zp = torch.nn.functional.normalize(torch.randn(12, 128), dim=1)
    zh = torch.nn.functional.normalize(torch.randn(12, 128), dim=1).requires_grad_(True)
    # Only single-unit models (models 0 and 1, N_m == 1) in this batch!
    y_m_single = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    y_u_single = torch.tensor([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.long)
    m_mix.zero_grad()
    l_sub = m_mix.mosd.subspace_capture_loss(
        zh, y_m_single, y_u_single, z_p=zp, num_units=4,
        units_per_model=m_mix.head.units_per_model, mask_single_unit=True,
    )
    l_sub.backward()
    assert zh.grad is None or float(zh.grad.abs().max().item()) == 0.0, "Single-unit sample leaked grad to z_h!"
    assert m_mix.mosd.raw_basis.grad is None or float(m_mix.mosd.raw_basis.grad.abs().max().item()) == 0.0, "Single-unit sample leaked grad to U!"
    assert m_mix.mosd.proto_bridge.weight.grad is not None and float(m_mix.mosd.proto_bridge.weight.grad.abs().max().item()) > 0.0

    # 3. Row-normalized Cosine-Energy equivalence between OrthoHierOSR & NaiveCascadePlus + non-saturated probs
    ncp = build_method("naive_cascade_plus", cfg, num_models=3, num_units=4, unit_to_model=[0, 1, 2, 2])
    with torch.no_grad():
        # Deliberately scale rows of model_head unevenly (x10 on row 0) -> cosine_energy MUST be invariant!
        m_mix.head.model_head.weight.data[0] *= 10.0
        ncp.model_head.weight.data.copy_(m_mix.head.model_head.weight.data)
        cos_oh, probs_oh, ep_oh = m_mix.head.model_logits_and_score(zp)
        cos_ncp, ep_ncp = ncp.proto_logits_and_energy(zp)
        assert float((cos_oh - cos_ncp).abs().max().item()) < 1e-6
        assert float((ep_oh - ep_ncp).abs().max().item()) < 1e-5
        # Verify proto_temp=0.15 keeps probs soft (not saturated to 0/1 one-hot by s=16.0)
        assert float(probs_oh.min().item()) > 1e-4

    # 4. Open-RFNet unscaled activation + window-level Weibull non-inversion sanity check
    orf = build_method("open_rfnet", cfg, num_models=3, num_units=4, unit_to_model=[0, 1, 2, 2])
    rng = np.random.default_rng(11)
    # Synthetic normalized window embeddings clustered around 3 orthogonal axes
    centers = np.eye(3, 128, dtype=np.float32)
    zw_list, ym_list = [], []
    for c in range(3):
        pts = centers[c][None, :] + 0.15 * rng.standard_normal((120, 128)).astype(np.float32)
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        zw_list.append(pts)
        ym_list.append(np.full(120, c, dtype=np.int64))
    orf.post_train_fit(np.concatenate(zw_list, axis=0), np.concatenate(ym_list, axis=0))
    # Align classifier rows with centers -> ID point near center[0] must score HIGHER than OOD point in nullspace!
    with torch.no_grad():
        orf.classifier.weight.data.copy_(torch.from_numpy(centers))
        orf.classifier.bias.data.zero_()
    # Score ID vs OOD using OpenMax revision math directly via centroids/weibull
    id_z = centers[0] + 0.05 * rng.standard_normal(128).astype(np.float32)
    id_z /= np.linalg.norm(id_z)
    ood_z = np.zeros(128, dtype=np.float32)
    ood_z[10] = 1.0  # orthogonal to all 3 known model centers!
    from src.models.baselines import _weibull_cdf
    def _om_score(z_vec: np.ndarray) -> float:
        av = (orf.classifier.weight.detach().numpy() @ z_vec).astype(np.float64)
        av_pos = av - float(np.min(av))
        rev = av_pos.copy()
        unk = 0.0
        for rank, mm in enumerate(np.argsort(av_pos)[::-1][:3]):
            w_r = (3 - rank) / 3.0
            dist = float(np.linalg.norm(z_vec - orf._model_centroids[mm]))
            sc, sh = orf._weibull_params[mm]
            w_m = w_r * _weibull_cdf(dist, sc, sh)
            unk += av_pos[mm] * w_m
            rev[mm] = av_pos[mm] * (1.0 - w_m)
        all_v = np.append(rev, unk)
        all_v -= np.max(all_v)
        ex = np.exp(all_v)
        return float(1.0 - ex[-1] / (np.sum(ex) + 1e-12))
    s_id = _om_score(id_z)
    s_ood_null = _om_score(ood_z)
    ood_near = 0.4 * centers[0] + 0.9165 * ood_z
    s_ood_near = _om_score(ood_near)
    assert s_id > s_ood_null + 0.05 and s_id > s_ood_near + 0.10, (
        f"Open-RFNet inverted/saturated: s_id={s_id:.4f}, s_ood_null={s_ood_null:.4f}, s_ood_near={s_ood_near:.4f}"
    )


