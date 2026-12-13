"""Unified Training, Zero-Leakage Inner-CV Calibration, and Evaluation Engine.

Guarantees:
  - Deterministic seeding & bf16 mixed precision (peak VRAM <= 6.5 GB on 16 GB GPU)
  - Strict train-only enrollment and strict train-only inner-CV LOMO + SMUU calibration
    (NEVER touches test_known, test_rogue, or test_unseen_model during training/calibration!)
  - Saves per-recording predictions JSON for every fold x seed x method (L-P17-21, F)
"""
from __future__ import annotations

import copy
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import OrthoHierLoss
from .metrics import compute_multigran_metrics
from .models.baselines import (
    FlatUnitOSRBaseline,
    MCLateFusionBaseline,
    ModelLevelOSRBaseline,
    NaiveCascadeBaseline,
    NaiveCascadePlusBaseline,
    build_method,
)
from .models.orthohier_osr import OrthoHierOSR
from .models.sn_hro import (
    CalibrationState,
    calibrate_thresholds_zero_leakage,
    route_3way,
)
from .readers import load_window_npz


def set_deterministic(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class RecordingBank:
    """In-memory window bank for fast, zero-NAS-I/O training and evaluation."""

    def __init__(self, cache_dir: str | Path, manifest_df: pd.DataFrame) -> None:
        self.cache_dir = Path(cache_dir)
        self.manifest_map = manifest_df.set_index("rec_id").to_dict(orient="index")
        self._cache: Dict[str, np.ndarray] = {}

    def get_windows(self, rec_id: str, max_windows: Optional[int] = None) -> np.ndarray:
        if rec_id not in self._cache:
            row = self.manifest_map[rec_id]
            fpath = self.cache_dir / str(row["cache_file"])
            self._cache[rec_id] = load_window_npz(fpath)
        arr = self._cache[rec_id]
        if max_windows is not None and len(arr) > max_windows:
            idx = np.linspace(0, len(arr) - 1, max_windows).astype(int)
            return arr[idx]
        return arr

    def meta(self, rec_id: str) -> Dict[str, object]:
        return self.manifest_map[rec_id]


def _prepare_train_arrays(
    bank: RecordingBank,
    rec_ids: Sequence[str],
    model_to_idx: Dict[str, int],
    unit_to_idx: Dict[str, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, yms, yus = [], [], []
    for rid in rec_ids:
        w = bank.get_windows(rid)
        m_row = bank.meta(rid)
        m_i = model_to_idx[str(m_row["model"])]
        u_i = unit_to_idx[str(m_row["unit"])]
        xs.append(w)
        yms.append(np.full(len(w), m_i, dtype=np.int64))
        yus.append(np.full(len(w), u_i, dtype=np.int64))
    return np.concatenate(xs, axis=0), np.concatenate(yms, axis=0), np.concatenate(yus, axis=0)


def _train_model_loop(
    model: nn.Module,
    method_name: str,
    cfg: Dict[str, object],
    X_train: np.ndarray,
    ym_train: np.ndarray,
    yu_train: np.ndarray,
    steps: int,
    seed: int,
    device: torch.device,
) -> List[Dict[str, float]]:
    t_cfg = dict(cfg.get("train", {}))
    l_cfg = dict(cfg.get("loss", {}))
    m_cfg = dict(cfg.get("model", {}))
    bs = min(int(t_cfg.get("batch_size", 128)), max(8, len(X_train)))
    lr = float(t_cfg.get("lr", 1e-3))
    wd = float(t_cfg.get("weight_decay", 1e-4))
    grad_clip = float(t_cfg.get("grad_clip", 2.0))
    use_bf16 = (device.type == "cuda") and (str(t_cfg.get("amp_dtype", "bfloat16")) == "bfloat16")

    model.to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    warmup_steps = max(1, int(0.05 * steps))

    def _lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        prog = float(step_idx - warmup_steps) / float(max(1, steps - warmup_steps))
        return 0.01 + 0.99 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    criterion: Optional[OrthoHierLoss] = None
    if isinstance(model, OrthoHierOSR):
        criterion = OrthoHierLoss(
            lambda_sup=float(l_cfg.get("lambda_sup", 0.2)),
            lambda_hsic=float(l_cfg.get("lambda_hsic", 0.25)),
            lambda_sub=float(l_cfg.get("lambda_sub", 0.3)),
            lambda_open=float(l_cfg.get("lambda_open", 0.1)),
            alpha_var=float(l_cfg.get("alpha_var", 1.0)),
            supcon_temp=float(l_cfg.get("supcon_temp", 0.1)),
            hsic_kernel=str(l_cfg.get("hsic_kernel", "linear")),
            open_margin=float(l_cfg.get("open_margin", 0.3)),
            use_hsic=bool(m_cfg.get("use_hsic", True)),
            detach_zp_hsic=bool(m_cfg.get("detach_zp_hsic", True)),
            mask_single_unit_mosd=bool(m_cfg.get("mask_single_unit_mosd", True)),
            use_sub_reg=bool(m_cfg.get("use_sub_reg", True)),
            use_intra_denom=bool(m_cfg.get("use_intra_denom", True)),
        )

    rng = np.random.default_rng(seed)
    n_samples = len(X_train)
    # Keep compact window bank resident on GPU when <= 1.5 GB (eliminates CPU->GPU bottleneck)
    pin_gpu = (device.type == "cuda") and (X_train.nbytes <= int(1.5 * (1024 ** 3)))
    Xg = torch.from_numpy(X_train).to(device) if pin_gpu else None
    Ymg = torch.from_numpy(ym_train).long().to(device) if pin_gpu else None
    Yug = torch.from_numpy(yu_train).long().to(device) if pin_gpu else None

    # Build class-balanced sampling indices by unit so multi-day units don't starve single-day brother units
    unique_units = np.unique(yu_train)
    unit_indices = {int(u): np.flatnonzero(yu_train == u) for u in unique_units}
    per_u_quota = max(2, bs // max(1, len(unique_units)))

    history: List[Dict[str, float]] = []
    for st in range(steps):
        # Balanced batch draw ensuring >= 2 windows per unit for intra-model SupCon & subspace stats
        picked = []
        for u in unique_units:
            pool = unit_indices[int(u)]
            picked.append(rng.choice(pool, size=per_u_quota, replace=True))
        idx = np.concatenate(picked)
        if len(idx) > bs:
            idx = rng.choice(idx, size=bs, replace=False)
        elif len(idx) < bs:
            extra = rng.integers(0, n_samples, size=bs - len(idx))
            idx = np.concatenate([idx, extra])

        if pin_gpu and Xg is not None and Ymg is not None and Yug is not None:
            idx_t = torch.from_numpy(idx).long().to(device)
            bx = Xg[idx_t]
            bym = Ymg[idx_t]
            byu = Yug[idx_t]
        else:
            bx = torch.from_numpy(X_train[idx]).to(device, non_blocking=True)
            bym = torch.from_numpy(ym_train[idx]).long().to(device, non_blocking=True)
            byu = torch.from_numpy(yu_train[idx]).long().to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            if isinstance(model, OrthoHierOSR):
                assert criterion is not None
                out = model(bx, y_model=bym, apply_aug=True)
                loss, logs = criterion(out, y_model=bym, y_unit=byu, model_ref=model)
            else:
                loss, logs = model.train_step(bx, bym, byu)

        loss.backward()
        if grad_clip > 0:
            # Independent dual-branch gradient clipping prevents hardware losses from throttling ProtocolEncoder!
            if isinstance(model, OrthoHierOSR):
                proto_params = list(model.proto_encoder.parameters()) + list(model.head.model_head.parameters())
                proto_ids = {id(p) for p in proto_params}
                hw_params = [p for p in model.parameters() if id(p) not in proto_ids]
                torch.nn.utils.clip_grad_norm_(proto_params, grad_clip)
                torch.nn.utils.clip_grad_norm_(hw_params, grad_clip)
            elif isinstance(model, (NaiveCascadeBaseline, NaiveCascadePlusBaseline)):
                proto_params = list(model.proto_encoder.parameters()) + list(model.model_head.parameters())
                proto_ids = {id(p) for p in proto_params}
                hw_params = [p for p in model.parameters() if id(p) not in proto_ids]
                torch.nn.utils.clip_grad_norm_(proto_params, grad_clip)
                torch.nn.utils.clip_grad_norm_(hw_params, grad_clip)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        sched.step()

        if st == 0 or (st + 1) % max(1, steps // 4) == 0 or st == steps - 1:
            rec_log = {"step": float(st)}
            rec_log.update(logs)
            history.append(rec_log)

    if pin_gpu:
        del Xg, Ymg, Yug
    return history


@torch.no_grad()
def _build_model_native_subcenters(
    per_unit_wins: Dict[int, List[torch.Tensor]],
    per_unit_recs: Dict[int, List[torch.Tensor]],
    W_unit: torch.Tensor,
    num_units: int,
    d_hw: int,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], float]:
    """Route each training window to its winning learned sub-center W_unit[u, k] (ZERO K-means!)."""
    W_norm = F.normalize(W_unit.detach().float().cpu(), dim=-1)  # [U, K, d_hw]
    K = W_norm.shape[1]
    unit_means = torch.zeros((num_units, d_hw), dtype=torch.float32)
    unit_subcenters: Dict[int, torch.Tensor] = {}
    cos_w_list: List[float] = []

    for u_i in range(num_units):
        recs_u = per_unit_recs.get(u_i, [])
        wins_u = per_unit_wins.get(u_i, [])
        if not recs_u:
            continue
        mu_u = F.normalize(torch.stack(recs_u, dim=0).mean(dim=0, keepdim=True), dim=1)[0]
        unit_means[u_i] = mu_u

        if wins_u:
            all_w = F.normalize(torch.cat(wins_u, dim=0), dim=1)  # [N_w, d_hw]
            sims_k = all_w @ W_norm[u_i].t()                      # [N_w, K]
            max_sim, assign = sims_k.max(dim=1)
            cos_w_list.append(float(max_sim.mean().item()))
            sub_vecs = []
            for k in range(K):
                mask_k = assign == k
                if int(mask_k.sum().item()) >= 2:
                    sub_vecs.append(F.normalize(all_w[mask_k].mean(dim=0, keepdim=True), dim=1)[0])
            if not sub_vecs:
                sub_vecs = [mu_u]
            unit_subcenters[u_i] = torch.stack(sub_vecs, dim=0)
        else:
            unit_subcenters[u_i] = mu_u.unsqueeze(0)

    mean_cos_w = float(np.mean(cos_w_list)) if cos_w_list else 0.0
    return unit_means, unit_subcenters, mean_cos_w


@torch.no_grad()
def _enroll_from_train_recs(
    model: nn.Module,
    bank: RecordingBank,
    train_recs: Sequence[str],
    model_to_idx: Dict[str, int],
    unit_to_idx: Dict[str, int],
    n_win_eval: int,
    device: torch.device,
) -> float:
    """Fit recording-level & model-native sub-center templates + outer z-stats STRICTLY from train_recs."""
    model.eval()
    mean_cos_w = 0.0
    if isinstance(model, OrthoHierOSR):
        per_unit_recs: Dict[int, List[torch.Tensor]] = {}
        per_unit_wins: Dict[int, List[torch.Tensor]] = {}
        tr_ep: List[float] = []
        tr_br: List[float] = []

        for rid in train_recs:
            w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            feats = model.extract_recording_features(w)
            u_i = unit_to_idx[str(bank.meta(rid)["unit"])]
            per_unit_recs.setdefault(u_i, []).append(feats["z_h_perp_all"][0, 0].cpu())
            per_unit_wins.setdefault(u_i, []).append(feats["z_h_perp_win"].cpu())
            _, _, ep = model.head.model_logits_and_score(feats["z_p"])
            tr_ep.append(float(ep.item()))
            if feats["bridge_cos"] is not None:
                tr_br.append(float(feats["bridge_cos"].item()))

        unit_means, unit_subcenters, mean_cos_w = _build_model_native_subcenters(
            per_unit_wins, per_unit_recs, model.head.W_unit, model.num_units, model.hw_encoder.d_hw
        )
        model.head.enroll_gallery(unit_means=unit_means, unit_subcenters=unit_subcenters)
        ep_mu = float(np.mean(tr_ep)) if tr_ep else 0.0
        ep_sd = float(np.std(tr_ep)) if len(tr_ep) >= 2 else 1.0
        br_mu = float(np.mean(tr_br)) if tr_br else 0.0
        br_sd = float(np.std(tr_br)) if len(tr_br) >= 2 else 1.0
        model.head.set_outer_zstats(ep_mu, ep_sd, br_mu, br_sd)
    elif isinstance(model, MCLateFusionBaseline):
        per_unit_recs = {}
        per_unit_wins = {}
        tr_ep = []
        tr_eh = []
        for rid in train_recs:
            w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            zp_rec, zh_rec, zh_win = model.extract_recording_features(w)
            u_i = unit_to_idx[str(bank.meta(rid)["unit"])]
            per_unit_recs.setdefault(u_i, []).append(zh_rec[0].cpu())
            per_unit_wins.setdefault(u_i, []).append(zh_win.cpu())
            _, ep_b = model.proto_logits_and_energy(zp_rec)
            _, eh_b = model.hw_model_logits_and_energy(zh_rec)
            tr_ep.append(float(ep_b[0].item()))
            tr_eh.append(float(eh_b[0].item()))
        unit_means, unit_subcenters, mean_cos_w = _build_model_native_subcenters(
            per_unit_wins, per_unit_recs, model.W_unit, model.num_units, model.d_hw
        )
        model.enroll_gallery(unit_means=unit_means, unit_subcenters=unit_subcenters)
        if len(tr_ep) >= 2:
            model.set_late_fusion_zstats(
                float(np.mean(tr_ep)), float(np.std(tr_ep)),
                float(np.mean(tr_eh)), float(np.std(tr_eh)),
            )
    elif isinstance(model, NaiveCascadePlusBaseline):
        per_unit_recs = {}
        per_unit_wins = {}
        tr_ep = []
        for rid in train_recs:
            w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            zp_rec, zh_rec, zh_win = model.extract_recording_features(w)
            u_i = unit_to_idx[str(bank.meta(rid)["unit"])]
            per_unit_recs.setdefault(u_i, []).append(zh_rec[0].cpu())
            per_unit_wins.setdefault(u_i, []).append(zh_win.cpu())
            _, ep_b = model.proto_logits_and_energy(zp_rec)
            tr_ep.append(float(ep_b[0].item()))
        unit_means, unit_subcenters, mean_cos_w = _build_model_native_subcenters(
            per_unit_wins, per_unit_recs, model.W_unit, model.num_units, model.d_hw
        )
        model.enroll_gallery(unit_means=unit_means, unit_subcenters=unit_subcenters)
        if len(tr_ep) >= 2:
            model.set_outer_zstats(float(np.mean(tr_ep)), float(np.std(tr_ep)))
    elif isinstance(model, FlatUnitOSRBaseline):
        zs, ys = [], []
        for rid in train_recs:
            w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            z = model.extract_recording_embedding(w)[0].cpu().numpy()
            zs.append(z)
            ys.append(unit_to_idx[str(bank.meta(rid)["unit"])])
        model.post_train_fit(np.stack(zs), np.asarray(ys, dtype=np.int64))
    elif isinstance(model, ModelLevelOSRBaseline):
        zs, ym = [], []
        for rid in train_recs:
            w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            m_i = model_to_idx[str(bank.meta(rid)["model"])]
            if model.variant == "open_rfnet":
                # Fit Weibull tail on window-level embeddings (preserves real intra-class spread vs SupCon recording collapse)
                zw = model.extract_window_embeddings(w).cpu().numpy()
                zs.append(zw)
                ym.append(np.full(len(zw), m_i, dtype=np.int64))
            else:
                z = model.extract_recording_embedding(w)[0].cpu().numpy()
                zs.append(z[None, :])
                ym.append(np.asarray([m_i], dtype=np.int64))
        model.post_train_fit(np.concatenate(zs, axis=0), np.concatenate(ym, axis=0))
    elif isinstance(model, NaiveCascadeBaseline):
        zhs, ys, tr_ep = [], [], []
        for rid in train_recs:
            w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            zp, zh = model.extract_recording_embeddings(w)
            zhs.append(zh[0].cpu().numpy())
            ys.append(unit_to_idx[str(bank.meta(rid)["unit"])])
            lm = model.model_head(F.normalize(zp, dim=1))[0] * model.model_logit_scale.float().clamp(1.0, 64.0)
            tr_ep.append(float(torch.logsumexp(lm, dim=0).item()))
        model.post_train_fit(np.stack(zhs), np.asarray(ys, dtype=np.int64), train_ep=tr_ep)
    return mean_cos_w


def _compute_self_consistency(
    model: nn.Module,
    bank: RecordingBank,
    rec_ids: Sequence[str],
    n_win_eval: int,
    device: torch.device,
) -> Dict[str, float]:
    """Compute per-unit cross-recording embedding cosine consistency for LORO-Trimming (L-P17-26)."""
    by_unit: Dict[str, List[np.ndarray]] = {}
    for rid in rec_ids:
        w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
        sc = model.score_recording(w)
        vec = np.asarray(sc.get("z_h_perp_pred", sc["z_h"]), dtype=np.float64)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        by_unit.setdefault(str(bank.meta(rid)["unit"]), []).append(vec)

    cons: Dict[str, float] = {}
    for u, vecs in by_unit.items():
        if len(vecs) < 2:
            cons[u] = 1.0
            continue
        mat = np.stack(vecs, axis=0)
        sim = mat @ mat.T
        triu = sim[np.triu_indices(len(vecs), k=1)]
        cons[u] = float(np.mean(triu))
    return cons


def run_inner_cv_calibration(
    method_name: str,
    cfg: Dict[str, object],
    bank: RecordingBank,
    train_recs: Sequence[str],
    known_models: Sequence[str],
    known_units: Sequence[str],
    model_to_idx: Dict[str, int],
    unit_to_model: Sequence[int],
    seed: int,
    device: torch.device,
) -> CalibrationState:
    """Zero-leakage inner-CV proxy calibration STRICTLY inside train_recs.

    Constructs 2 inner proxy splits within train_recs:
      - Holds out 1 known model as LOMO proxy unseen model -> calibrates tau_model
      - Holds out 1 known unit from each multi-unit model (having >= 3 units, or >= 2 units)
        as SMUU proxy same-model rogue -> calibrates tau_unit_m without trained-unit bias!
    """
    cal_cfg = dict(cfg.get("calibration", {}))
    n_win_eval = int(cfg.get("data", {}).get("n_win_eval", 24))
    inner_steps = int(cal_cfg.get("inner_cal_steps", 250))

    # Map model -> sorted known units in this fold's training pool
    mod_units: Dict[str, List[str]] = {}
    for u in known_units:
        # Find model of u from train_recs
        for rid in train_recs:
            if str(bank.meta(rid)["unit"]) == u:
                mod_units.setdefault(str(bank.meta(rid)["model"]), []).append(u)
                break
    for m in mod_units:
        mod_units[m] = sorted(set(mod_units[m]))

    multi_models = sorted([m for m, us in mod_units.items() if len(us) >= 2])
    single_models = sorted([m for m, us in mod_units.items() if len(us) == 1])

    # Choose up to 2 proxy LOMO models (preferring single-unit models first so multi-unit capacity stays intact)
    lomo_candidates = (single_models + multi_models)[:2] if len(known_models) >= 3 else []

    known_model_scores: List[float] = []
    proxy_unseen_model_scores: List[float] = []
    imposter_unit_scores_by_model: Dict[int, List[Tuple[str, float]]] = {}
    genuine_unit_scores_by_model: Dict[int, List[float]] = {}
    genuine_pairs: List[Tuple[float, float]] = []
    rogue_pairs: List[Tuple[str, float, float]] = []
    ref_self_cons_accum: Dict[str, List[float]] = {}

    # Detect multi-acquisition units inside train_recs so we can hold out the LAST training acquisition
    # (e.g. d2 on DRFF-R2, h50 on DRFF-R1, S1 on DIR) as out-of-day inner genuine validation!
    unit_acqs: Dict[str, List[str]] = {}
    for rid in train_recs:
        u_str = str(bank.meta(rid)["unit"])
        acq_str = str(bank.meta(rid)["acquisition_group"])
        unit_acqs.setdefault(u_str, []).append(acq_str)
    holdout_acq_by_unit: Dict[str, str] = {}
    for u_str, acqs in unit_acqs.items():
        uniq_a = sorted(set(acqs))
        if len(uniq_a) >= 2:
            holdout_acq_by_unit[u_str] = uniq_a[-1]

    n_inner = max(1, len(lomo_candidates))
    for split_idx in range(n_inner):
        hold_model = lomo_candidates[split_idx] if lomo_candidates else None
        # Hold out 1 unit per remaining multi-unit model as unseen same-model SMUU proxy
        hold_units = set()
        for m in multi_models:
            if m == hold_model:
                continue
            us = mod_units[m]
            if len(us) >= 2:
                hold_units.add(us[split_idx % len(us)])

        inner_train_recs: List[str] = []
        inner_val_genuine_recs: List[str] = []
        for rid in train_recs:
            m_str = str(bank.meta(rid)["model"])
            u_str = str(bank.meta(rid)["unit"])
            acq_str = str(bank.meta(rid)["acquisition_group"])
            if m_str == hold_model or u_str in hold_units:
                continue
            if holdout_acq_by_unit.get(u_str) == acq_str:
                inner_val_genuine_recs.append(rid)
            else:
                inner_train_recs.append(rid)

        proxy_um_recs = [rid for rid in train_recs if str(bank.meta(rid)["model"]) == hold_model]
        proxy_rogue_recs = [
            rid
            for rid in train_recs
            if (str(bank.meta(rid)["model"]) != hold_model)
            and (str(bank.meta(rid)["unit"]) in hold_units)
        ]

        if not inner_train_recs:
            continue

        in_models = sorted({str(bank.meta(r)["model"]) for r in inner_train_recs})
        in_units = sorted({str(bank.meta(r)["unit"]) for r in inner_train_recs})
        in_m2i = {m: i for i, m in enumerate(in_models)}
        in_u2i = {u: i for i, u in enumerate(in_units)}
        in_u2m = [
            in_m2i[str(next(bank.meta(r)["model"] for r in inner_train_recs if str(bank.meta(r)["unit"]) == u))]
            for u in in_units
        ]

        proxy_model = build_method(
            method_name=method_name,
            cfg=cfg,
            num_models=len(in_models),
            num_units=len(in_units),
            unit_to_model=in_u2m,
        )
        X_in, ym_in, yu_in = _prepare_train_arrays(bank, inner_train_recs, in_m2i, in_u2i)
        _train_model_loop(
            proxy_model, method_name, cfg, X_in, ym_in, yu_in, steps=inner_steps, seed=seed + 100 + split_idx, device=device
        )
        _enroll_from_train_recs(proxy_model, bank, inner_train_recs, in_m2i, in_u2i, n_win_eval, device)

        # 1. Out-of-day cross-acquisition genuine validation (e.g., d2 scored against d1-trained proxy!)
        for rid in inner_val_genuine_recs:
            w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            sc = proxy_model.score_recording(w)
            orig_m_idx = model_to_idx[str(bank.meta(rid)["model"])]
            known_model_scores.append(float(sc["s_model"]))
            genuine_unit_scores_by_model.setdefault(orig_m_idx, []).append(float(sc["s_unit"]))
            genuine_pairs.append((float(sc["s_model"]), float(sc["s_unit"])))

        # 2. LOMO proxy unseen-model recordings (strictly unseen models)
        for rid in proxy_um_recs:
            w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
            sc = proxy_model.score_recording(w)
            proxy_unseen_model_scores.append(float(sc["s_model"]))

        # 3. SMUU proxy same-model rogue units (strictly unseen physical units of known models)
        if proxy_rogue_recs:
            sc_map = _compute_self_consistency(proxy_model, bank, proxy_rogue_recs, n_win_eval, device)
            for u, val in sc_map.items():
                ref_self_cons_accum.setdefault(u, []).append(val)
            for rid in proxy_rogue_recs:
                w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
                sc = proxy_model.score_recording(w)
                known_model_scores.append(float(sc["s_model"]))
                orig_m_idx = model_to_idx[str(bank.meta(rid)["model"])]
                ref_u = str(bank.meta(rid)["unit"])
                imposter_unit_scores_by_model.setdefault(orig_m_idx, []).append((ref_u, float(sc["s_unit"])))
                rogue_pairs.append((ref_u, float(sc["s_model"]), float(sc["s_unit"])))
        elif not inner_val_genuine_recs:
            for rid in inner_train_recs:
                w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
                sc = proxy_model.score_recording(w)
                known_model_scores.append(float(sc["s_model"]))

        del proxy_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ref_self_cons = {u: float(np.mean(vs)) for u, vs in ref_self_cons_accum.items()}
    units_per_model = {
        m_i: int(sum(1 for mm in unit_to_model if mm == m_i)) for m_i in range(len(known_models))
    }

    return calibrate_thresholds_zero_leakage(
        known_model_scores=np.asarray(known_model_scores, dtype=np.float64),
        proxy_unseen_model_scores=np.asarray(proxy_unseen_model_scores, dtype=np.float64),
        imposter_unit_scores_by_model=imposter_unit_scores_by_model,
        ref_self_consistency=ref_self_cons,
        units_per_model=units_per_model,
        genuine_unit_scores_by_model=genuine_unit_scores_by_model,
        genuine_pairs=genuine_pairs,
        rogue_pairs=rogue_pairs,
        alpha_model=float(cal_cfg.get("alpha_model", 0.05)),
        alpha_unit=float(cal_cfg.get("alpha_unit", 0.10)),
        loro_mad_k=float(cal_cfg.get("loro_mad_k", 2.0)),
        eb_kappa=float(cal_cfg.get("eb_kappa", 6.0)),
    )


def run_single_fold(
    method_name: str,
    cfg: Dict[str, object],
    bank: RecordingBank,
    fold_spec: Dict[str, object],
    seed: int,
    device: torch.device,
    save_ckpt_path: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Train, calibrate (zero-leakage), and evaluate one fold x seed x method."""
    t0 = time.time()
    set_deterministic(seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    known_models: List[str] = list(fold_spec["known_models"])
    known_units: List[str] = list(fold_spec["known_units"])
    train_recs: List[str] = list(fold_spec["train_recs"])
    test_known_recs: List[str] = list(fold_spec["test_known_recs"])
    test_rogue_recs: List[str] = list(fold_spec["test_rogue_recs"])
    test_unseen_recs: List[str] = list(fold_spec["test_unseen_model_recs"])

    model_to_idx = {m: i for i, m in enumerate(known_models)}
    idx_to_model = {i: m for m, i in model_to_idx.items()}
    unit_to_idx = {u: i for i, u in enumerate(known_units)}
    idx_to_unit = {i: u for u, i in unit_to_idx.items()}
    unit_to_model = [
        model_to_idx[str(next(bank.meta(r)["model"] for r in train_recs if str(bank.meta(r)["unit"]) == u))]
        for u in known_units
    ]

    n_win_eval = int(cfg.get("data", {}).get("n_win_eval", 24))
    steps = int(cfg.get("train", {}).get("steps", 800))

    # 1. Zero-leakage inner-CV threshold calibration (strictly on train_recs)
    cal_state = run_inner_cv_calibration(
        method_name=method_name,
        cfg=cfg,
        bank=bank,
        train_recs=train_recs,
        known_models=known_models,
        known_units=known_units,
        model_to_idx=model_to_idx,
        unit_to_model=unit_to_model,
        seed=seed,
        device=device,
    )

    # 2. Train full fold model strictly on train_recs
    model = build_method(
        method_name=method_name,
        cfg=cfg,
        num_models=len(known_models),
        num_units=len(known_units),
        unit_to_model=unit_to_model,
    )
    X_tr, ym_tr, yu_tr = _prepare_train_arrays(bank, train_recs, model_to_idx, unit_to_idx)
    train_hist = _train_model_loop(
        model, method_name, cfg, X_tr, ym_tr, yu_tr, steps=steps, seed=seed, device=device
    )
    mean_train_cos_w = _enroll_from_train_recs(
        model, bank, train_recs, model_to_idx, unit_to_idx, n_win_eval, device
    )

    mosd_ortho_err = float(model.mosd.max_orthogonality_error()) if isinstance(model, OrthoHierOSR) else 0.0

    # 3. Evaluate on strictly disjoint Test Subset A / B / C
    eval_jobs = (
        [(rid, "authorized") for rid in test_known_recs]
        + [(rid, "rogue") for rid in test_rogue_recs]
        + [(rid, "unseen_model") for rid in test_unseen_recs]
    )
    raw_scores = []
    for rid, role in eval_jobs:
        w = torch.from_numpy(bank.get_windows(rid, max_windows=n_win_eval)).to(device)
        sc = model.score_recording(w)
        meta = bank.meta(rid)
        row_pred = {
            "rec_id": rid,
            "fold_id": int(fold_spec["fold_id"]),
            "seed": int(seed),
            "method": method_name,
            "true_role": role,
            "true_model": str(meta["model"]),
            "true_unit": str(meta["unit"]),
            "acquisition_group": str(meta["acquisition_group"]),
            "s_model": float(sc["s_model"]),
            "s_unit": float(sc["s_unit"]),
            "pred_model_idx": int(sc["pred_model"]),
            "pred_unit_idx": int(sc["pred_unit"]),
            "pred_model": idx_to_model[int(sc["pred_model"])],
            "pred_unit": idx_to_unit[int(sc["pred_unit"])],
        }
        if "e_proto" in sc:
            row_pred["e_proto"] = float(sc["e_proto"])
        if "bridge_cos" in sc:
            row_pred["bridge_cos"] = float(sc["bridge_cos"])
        raw_scores.append(row_pred)

    routed = route_3way(
        s_model=np.array([r["s_model"] for r in raw_scores]),
        s_unit=np.array([r["s_unit"] for r in raw_scores]),
        pred_model=np.array([r["pred_model_idx"] for r in raw_scores]),
        pred_unit=np.array([r["pred_unit_idx"] for r in raw_scores]),
        cal=cal_state,
    )
    for i, r in enumerate(raw_scores):
        r["decision_3way"] = int(routed["decision"][i])
        fm_i = int(routed["final_model"][i])
        fu_i = int(routed["final_unit"][i])
        r["final_model"] = idx_to_model[fm_i] if fm_i >= 0 else "__UNKNOWN_MODEL__"
        r["final_unit"] = idx_to_unit[fu_i] if fu_i >= 0 else "__REJECTED__"

    metrics = compute_multigran_metrics(raw_scores)
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 3))
        if device.type == "cuda"
        else 0.0
    )

    if save_ckpt_path is not None:
        cp = Path(save_ckpt_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        ckpt_payload = {
            "method": method_name,
            "fold_id": int(fold_spec["fold_id"]),
            "seed": int(seed),
            "known_models": known_models,
            "known_units": known_units,
            "unit_to_model": unit_to_model,
            "model_cfg": copy.deepcopy(cfg.get("model", {})),
            "state_dict": model.state_dict(),
            "calibration": {
                "tau_model": cal_state.tau_model,
                "tau_model_tkr95": cal_state.tau_model_tkr95,
                "tau_unit_by_model": cal_state.tau_unit_by_model,
                "loro_trimmed_units": cal_state.loro_trimmed_units,
            },
        }
        if isinstance(model, OrthoHierOSR):
            if model.head._enrolled_unit_mean is not None:
                ckpt_payload["enrolled_unit_mean"] = model.head._enrolled_unit_mean.detach().cpu()
            if model.head._enrolled_subcenters is not None:
                ckpt_payload["enrolled_subcenters"] = {
                    int(k): v.detach().cpu() for k, v in model.head._enrolled_subcenters.items()
                }
        elif isinstance(model, NaiveCascadePlusBaseline):
            if model._enrolled_unit_mean is not None:
                ckpt_payload["enrolled_unit_mean"] = model._enrolled_unit_mean.detach().cpu()
            if model._enrolled_subcenters is not None:
                ckpt_payload["enrolled_subcenters"] = {
                    int(k): v.detach().cpu() for k, v in model._enrolled_subcenters.items()
                }
        elif isinstance(model, FlatUnitOSRBaseline):
            if model._unit_centroids is not None:
                ckpt_payload["unit_centroids"] = model._unit_centroids
            ckpt_payload["weibull_params"] = model._weibull_params
            ckpt_payload["score_mu"] = float(model._score_mu)
            ckpt_payload["score_sd"] = float(model._score_sd)
        elif isinstance(model, NaiveCascadeBaseline):
            if model._unit_centroids is not None:
                ckpt_payload["unit_centroids"] = model._unit_centroids
        torch.save(ckpt_payload, cp)

    return {
        "method": method_name,
        "fold_id": int(fold_spec["fold_id"]),
        "seed": int(seed),
        "elapsed_sec": round(time.time() - t0, 2),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "mosd_ortho_err": mosd_ortho_err,
        "mean_train_cos_w": round(float(mean_train_cos_w), 4),
        "calibration": {
            "tau_model": cal_state.tau_model,
            "tau_model_tkr95": cal_state.tau_model_tkr95,
            "tau_unit_by_model": {idx_to_model[k]: v for k, v in cal_state.tau_unit_by_model.items()},
            "loro_trimmed_units": cal_state.loro_trimmed_units,
            "loro_diag": cal_state.loro_diag,
        },
        "train_history": train_hist,
        "metrics": metrics,
        "predictions": raw_scores,
    }
