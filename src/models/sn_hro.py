"""Module 3 (v4): LogitNorm Dual-Branch Outer Head + Sub-Center Nested Inner Head + Fair 2D EB Calibrator.

Clean 4-component TIFS-grade upgrades from v3 checkpoint dissection & AE review:
  1. Protocol-LogitNorm Outer Model Head (Wei et al. ICML'22): eliminates few-class overconfidence
     without any ad-hoc pre-norm hacks; strictly ZERO e_hw leakage into S_model!
  2. Architecture-Intrinsic Dual-Branch Outer Score:
       S_model(x) = 0.5 * z(E_proto(z_p)) + 0.5 * z(s_bridge(U_proto^T z_h, z_p))
     where (mu, sd) are fitted STRICTLY on train_recs (zero test leakage).
  3. End-to-End Differentiable Sub-Center ArcFace (K=3 sub-prototypes per unit inside P_proto^perp):
     physically models DJI FHSS multi-subband RF operating points; removes competing hw_energy_head
     and harmful coh015; strengthens intra-model hard-negative weight (hw_intra_weight=1.0).
  4. Shared Fair 2D Empirical-Bayes Calibrator (applied 100% identically to ALL methods!):
     - Fixes exact-grid zero-margin bug via max-margin midpoint grid
     - Jointly optimizes (tau_model, tau_unit_global) on inner-CV (d1->d2 + LOMO + SMUU)
     - Empirical-Bayes shrinkage of per-model tau_m toward tau_unit_global (kappa=6.0)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DECISION_UNKNOWN_MODEL = 0
DECISION_SAME_MODEL_ROGUE = 1
DECISION_AUTHORIZED_UNIT = 2


@dataclass
class CalibrationState:
    tau_model: float
    tau_model_tkr95: float
    tau_unit_by_model: Dict[int, float]
    loro_trimmed_units: List[str] = field(default_factory=list)
    loro_diag: Dict[str, object] = field(default_factory=dict)


class SNHROHead(nn.Module):
    """Protocol-LogitNorm outer head + Sub-Center ArcFace nested inner head inside P_proto^perp."""

    def __init__(
        self,
        num_models: int,
        num_units: int,
        unit_to_model: Sequence[int],
        d_proto: int = 128,
        d_hw: int = 128,
        num_subcenters: int = 3,
        logitnorm_tau: float = 0.05,
        proto_head_mode: str = "cosine_energy",
        proto_energy_scale: float = 16.0,
        proto_temp: float = 0.15,
        hw_scale: float = 30.0,
        hw_margin: float = 0.30,
        hw_bg_margin: float = 0.20,
        hw_bg_weight: float = 1.0,
        hw_intra_weight: float = 1.0,
        top_k_soft: int = 2,
        use_soft_routing: bool = True,
        use_bridge_score: bool = True,
    ) -> None:
        super().__init__()
        assert len(unit_to_model) == num_units
        self.num_models = int(num_models)
        self.num_units = int(num_units)
        self.d_proto = int(d_proto)
        self.d_hw = int(d_hw)
        self.num_subcenters = max(1, int(num_subcenters))
        self.logitnorm_tau = float(logitnorm_tau)
        self.proto_head_mode = str(proto_head_mode)
        self.proto_energy_scale = float(proto_energy_scale)
        self.proto_temp = float(proto_temp)
        self.hw_scale = float(hw_scale)
        self.hw_margin = float(hw_margin)
        self.hw_bg_margin = float(hw_bg_margin)
        self.hw_bg_weight = float(hw_bg_weight)
        self.hw_intra_weight = float(hw_intra_weight)
        self.top_k_soft = min(int(top_k_soft), int(num_models))
        self.use_soft_routing = bool(use_soft_routing)
        self.use_bridge_score = bool(use_bridge_score)

        # 1. Clean Protocol-LogitNorm Outer Model Head (bias=False so nullspace(W) strictly vanishes!)
        self.model_head = nn.Linear(d_proto, num_models, bias=False)

        # 2. End-to-End Sub-Center ArcFace Prototypes inside P_proto^perp: [U, K, d_hw]
        #    ZERO competing hw_energy_head!
        self.W_unit = nn.Parameter(
            F.normalize(torch.randn(num_units, self.num_subcenters, d_hw), dim=-1)
        )

        u2m = torch.tensor(list(unit_to_model), dtype=torch.long)
        self.register_buffer("unit_to_model", u2m)

        m_u_mask = torch.zeros(num_models, num_units, dtype=torch.bool)
        for u_idx, m_idx in enumerate(unit_to_model):
            m_u_mask[int(m_idx), u_idx] = True
        self.register_buffer("model_unit_mask", m_u_mask)
        self.register_buffer("units_per_model", m_u_mask.sum(dim=1))

        # Train-only Z-standardization stats for (e_proto, s_bridge) — persisted in state_dict!
        self.register_buffer("ep_mu", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ep_sd", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("br_mu", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("br_sd", torch.tensor(1.0, dtype=torch.float32))

        # Enrolled recording-level & model-native sub-center templates (STRICTLY from train_recs!)
        self._enrolled_unit_mean: Optional[torch.Tensor] = None          # [U, d_hw]
        self._enrolled_subcenters: Optional[Dict[int, torch.Tensor]] = None  # u -> [K_u, d_hw]

    def model_logits_and_score(self, z_p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Row-normalized Cosine-Energy (v4.1) or legacy LogitNorm (v4) outer logits, posterior p(m|x), and E_proto."""
        with torch.amp.autocast(device_type=z_p.device.type, enabled=False):
            zp = F.normalize(z_p.float(), dim=1)
            if self.proto_head_mode == "cosine_energy":
                w_norm = F.normalize(self.model_head.weight.float(), dim=1)
                cos_logits = zp @ w_norm.t()
                # Preserve calibrated proto_temp=0.15 for soft fusion (avoid saturating probs with s=16.0!)
                probs = F.softmax(cos_logits / self.proto_temp, dim=1)
                e_proto = torch.logsumexp(self.proto_energy_scale * cos_logits, dim=1)
                return cos_logits, probs, e_proto
            raw_logits = self.model_head(zp)
            norm_logits = raw_logits / (raw_logits.norm(p=2, dim=1, keepdim=True) + 1e-6)
            probs = F.softmax(norm_logits / self.proto_temp, dim=1)
            e_proto = torch.logsumexp(raw_logits * 10.0, dim=1)
            return raw_logits, probs, e_proto

    def model_loss(
        self,
        z_p: torch.Tensor,
        y_model: torch.Tensor,
        open_margin: float = 0.3,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Hyperspherical Row-Normalized Cosine-Energy CE (v4.1) or legacy LogitNorm CE (v4)."""
        with torch.amp.autocast(device_type=z_p.device.type, enabled=False):
            logits, _, _ = self.model_logits_and_score(z_p)
            if self.proto_head_mode == "cosine_energy":
                l_cls = F.cross_entropy(self.proto_energy_scale * logits, y_model)
                return l_cls, logits.new_tensor(0.0)
            ln_logits = logits / (logits.norm(p=2, dim=1, keepdim=True) + 1e-6) / self.logitnorm_tau
            l_cls = F.cross_entropy(ln_logits, y_model)
            return l_cls, logits.new_tensor(0.0)

    def unit_loss(
        self,
        z_h_perp: torch.Tensor,
        y_model: torch.Tensor,
        y_unit: torch.Tensor,
        use_intra_denom: bool = True,
        open_margin: float = 0.3,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """End-to-End Sub-Center ArcFace + Intra-Model Hard-Negative Isolation inside P_proto^perp."""
        with torch.amp.autocast(device_type=z_h_perp.device.type, enabled=False):
            zh = F.normalize(z_h_perp.float(), dim=1)                     # [B, d_hw]
            W = F.normalize(self.W_unit.float(), dim=-1)                  # [U, K, d_hw]
            cos_sub = torch.einsum("bd,ukd->buk", zh, W)                  # [B, U, K]
            cos_w = cos_sub.max(dim=-1).values.clamp(-1.0 + 1e-6, 1.0 - 1e-6)  # [B, U]
            theta = torch.acos(cos_w)
            one_hot = F.one_hot(y_unit, self.num_units).bool()

            # 1. Global Sub-Center ArcFace (protects single-unit models cleanly)
            eff_global = torch.where(one_hot, torch.cos(theta + self.hw_bg_margin), cos_w)
            l_global = F.cross_entropy(self.hw_scale * eff_global, y_unit)

            if use_intra_denom:
                # 2. Strong intra-model hard-negative ArcFace strictly over brother units U_{m_i}
                eff_intra = torch.where(one_hot, torch.cos(theta + self.hw_margin), cos_w)
                logits_intra = self.hw_scale * eff_intra
                same_model_mask = self.model_unit_mask[y_model]
                multi_unit_sample = self.units_per_model[y_model] >= 2
                if multi_unit_sample.any():
                    masked_logits = logits_intra[multi_unit_sample].masked_fill(
                        ~same_model_mask[multi_unit_sample], -1e9
                    )
                    l_intra = F.cross_entropy(masked_logits, y_unit[multi_unit_sample])
                else:
                    l_intra = zh.new_tensor(0.0)
                l_cls = self.hw_bg_weight * l_global + self.hw_intra_weight * l_intra
            else:
                l_cls = l_global

            return l_cls, zh.new_tensor(0.0)

    @torch.no_grad()
    def clear_gallery(self) -> None:
        self._enrolled_unit_mean = None
        self._enrolled_subcenters = None

    @torch.no_grad()
    def set_outer_zstats(self, ep_mu: float, ep_sd: float, br_mu: float, br_sd: float) -> None:
        """Store train-only Z-standardization stats for (e_proto, s_bridge)."""
        self.ep_mu.fill_(float(ep_mu))
        self.ep_sd.fill_(float(max(ep_sd, 0.05)))
        self.br_mu.fill_(float(br_mu))
        self.br_sd.fill_(float(max(br_sd, 0.02)))

    @torch.no_grad()
    def enroll_gallery(
        self,
        unit_means: torch.Tensor,
        unit_subcenters: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
        """Register model-native mean and sub-center templates STRICTLY from train_recs."""
        dev = self.W_unit.device
        self._enrolled_unit_mean = F.normalize(unit_means.float().to(dev), dim=1)
        if unit_subcenters is not None:
            self._enrolled_subcenters = {
                int(u): F.normalize(mat.float().to(dev), dim=1)
                for u, mat in unit_subcenters.items()
                if mat.numel() > 0
            }
        else:
            self._enrolled_subcenters = None

    def _unit_scores_given_model(
        self,
        z_h_perp_m: torch.Tensor,
        model_idx: int,
        z_h_perp_win: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute pure sub-center matched unit similarity S_unit(x | m) and best u_hat (ZERO coh015!)."""
        u_indices = torch.nonzero(self.model_unit_mask[model_idx], as_tuple=False).squeeze(1)
        zh = F.normalize(z_h_perp_m.float(), dim=1)  # [B, d_hw]

        if self._enrolled_unit_mean is not None:
            mean_mat = self._enrolled_unit_mean[u_indices]  # [U_m, d_hw]
            c_mean = zh @ mean_mat.t()                      # [B, U_m]
        else:
            W_m = F.normalize(self.W_unit.float()[u_indices], dim=-1)  # [U_m, K, d_hw]
            c_mean = torch.einsum("bd,ukd->buk", zh, W_m).max(dim=-1).values

        if self._enrolled_subcenters is not None:
            per_u_sub = []
            if z_h_perp_win is not None and zh.shape[0] == 1:
                zw = F.normalize(z_h_perp_win.float(), dim=1)  # [W, d_hw]
                for local_i, u_idx in enumerate(u_indices.tolist()):
                    if u_idx in self._enrolled_subcenters:
                        sub_u = self._enrolled_subcenters[u_idx]  # [K_u, d_hw]
                        # Each FHSS burst window matches its corresponding sub-band sub-center!
                        sc = (zw @ sub_u.t()).max(dim=1).values.mean().unsqueeze(0)
                    else:
                        sc = c_mean[:, local_i]
                    per_u_sub.append(sc)
                c_sub = torch.stack(per_u_sub, dim=1)  # [1, U_m]
            else:
                for local_i, u_idx in enumerate(u_indices.tolist()):
                    if u_idx in self._enrolled_subcenters:
                        sub_u = self._enrolled_subcenters[u_idx]
                        sc = (zh @ sub_u.t()).max(dim=1).values
                    else:
                        sc = c_mean[:, local_i]
                    per_u_sub.append(sc)
                c_sub = torch.stack(per_u_sub, dim=1)  # [B, U_m]
            cos_m = 0.5 * c_mean + 0.5 * c_sub
        else:
            cos_m = c_mean

        c1_val, best_local = cos_m.max(dim=1)
        best_global_u = u_indices[best_local]
        return c1_val, best_global_u

    def forward_inference(
        self,
        z_p: torch.Tensor,
        z_h_perp_all: torch.Tensor,
        bridge_cos: Optional[torch.Tensor] = None,
        z_h_perp_win: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Single-forward nested open-set inference with pure protocol + MOSD-bridge outer scoring."""
        with torch.amp.autocast(device_type=z_p.device.type, enabled=False):
            logits_m, probs_m, e_proto = self.model_logits_and_score(z_p)
            B = z_p.shape[0]
            s_unit_per_model = z_p.new_zeros((B, self.num_models), dtype=torch.float32)
            best_u_per_model = torch.zeros((B, self.num_models), dtype=torch.long, device=z_p.device)

            for m in range(self.num_models):
                su_m, bu_m = self._unit_scores_given_model(
                    z_h_perp_all[:, m, :], m, z_h_perp_win=z_h_perp_win
                )
                s_unit_per_model[:, m] = su_m
                best_u_per_model[:, m] = bu_m

            # Pure protocol + architecture-intrinsic MOSD cross-branch bridge score (ZERO e_hw!)
            z_ep = (e_proto - self.ep_mu) / self.ep_sd
            if self.use_bridge_score and bridge_cos is not None:
                z_br = (bridge_cos.float() - self.br_mu) / self.br_sd
                s_model = 0.5 * z_ep + 0.5 * z_br
            else:
                s_model = z_ep

            # Soft-combined model posterior (uncorrupted LogitNorm proto + crisp sub-center hardware)
            hw_mod_probs = F.softmax(15.0 * s_unit_per_model, dim=1)
            joint_mod_probs = F.normalize(probs_m * (hw_mod_probs ** 0.5) + 1e-12, p=1, dim=1)
            pred_model = joint_mod_probs.argmax(dim=1)
            pred_unit = best_u_per_model.gather(1, pred_model.unsqueeze(1)).squeeze(1)

            if self.use_soft_routing and self.top_k_soft >= 2:
                topk_p, topk_idx = torch.topk(joint_mod_probs, k=self.top_k_soft, dim=1)
                p_tilde = topk_p / (topk_p.sum(dim=1, keepdim=True) + 1e-8)
                s_topk = s_unit_per_model.gather(1, topk_idx)
                s_unit_soft = (p_tilde * s_topk).sum(dim=1)
            else:
                s_unit_soft = s_unit_per_model.gather(1, pred_model.unsqueeze(1)).squeeze(1)

            return {
                "model_logits": logits_m,
                "model_probs": joint_mod_probs,
                "proto_probs": probs_m,
                "e_proto": e_proto,
                "bridge_cos": bridge_cos if bridge_cos is not None else torch.zeros_like(e_proto),
                "s_model": s_model,
                "s_unit_per_model": s_unit_per_model,
                "s_unit_soft": s_unit_soft,
                "pred_model": pred_model,
                "pred_unit": pred_unit,
            }


def _midpoint_candidates(arr: np.ndarray, max_pts: int = 64) -> np.ndarray:
    """Build max-margin midpoint threshold candidates strictly between sorted data values."""
    vals = np.unique(np.asarray(arr, dtype=np.float64))
    if len(vals) == 0:
        return np.array([0.0], dtype=np.float64)
    if len(vals) == 1:
        return vals
    mids = 0.5 * (vals[:-1] + vals[1:])
    span = max(float(vals[-1] - vals[0]), 1e-3)
    pad = 0.02 * span
    cands = np.concatenate([[vals[0] - pad], mids, [vals[-1] + pad]])
    if len(cands) > max_pts:
        idx = np.linspace(0, len(cands) - 1, max_pts).astype(int)
        cands = np.unique(cands[idx])
    return cands


def _best_h_threshold(pos_scores: np.ndarray, neg_scores: np.ndarray, fallback: float = 0.5) -> float:
    """Max-margin midpoint threshold maximizing harmonic mean H(TPR, TNR).

    Fixes the v3 exact-grid bug where optimal H landed directly on min(pos) with zero margin!
    """
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 and len(neg) == 0:
        return float(fallback)
    if len(neg) == 0:
        return float(np.quantile(pos, 0.05))
    if len(pos) == 0:
        return float(np.quantile(neg, 0.90))

    cands = _midpoint_candidates(np.concatenate([pos, neg]), max_pts=256)
    tpr = (pos[None, :] >= cands[:, None]).mean(axis=1)
    tnr = (neg[None, :] < cands[:, None]).mean(axis=1)
    h = 2.0 * tpr * tnr / (tpr + tnr + 1e-12)
    best_h = float(np.max(h))
    best_cands = cands[h >= best_h - 1e-9]
    # Center of optimal plateau maximizes geometric margin on both sides!
    return float(0.5 * (best_cands[0] + best_cands[-1]))


def _joint_2d_h_thresholds(
    gen_sm: np.ndarray,
    gen_su: np.ndarray,
    rog_sm: np.ndarray,
    rog_su: np.ndarray,
    uns_sm: np.ndarray,
    fallback_m: float,
    fallback_u: float,
) -> Tuple[float, float]:
    """Jointly calibrate (tau_model, tau_unit_global) on inner-CV paired scores (100% scale-invariant)."""
    if len(gen_sm) == 0 or len(uns_sm) == 0 or len(rog_su) == 0:
        return fallback_m, fallback_u

    tm_cands = _midpoint_candidates(np.concatenate([gen_sm, rog_sm, uns_sm]), max_pts=60)
    tu_cands = _midpoint_candidates(np.concatenate([gen_su, rog_su]), max_pts=60)

    # Vectorized evaluation over [Nm, Nu] grid
    pass_m_g = gen_sm[None, :] >= tm_cands[:, None]       # [Nm, Ng]
    pass_u_g = gen_su[None, :] >= tu_cands[:, None]       # [Nu, Ng]
    # Auth accepted iff BOTH s_model >= tm AND s_unit >= tu
    auth_acc = (pass_m_g[:, None, :] & pass_u_g[None, :, :]).mean(axis=2)  # [Nm, Nu]

    pass_m_r = rog_sm[None, :] >= tm_cands[:, None]       # [Nm, Nr]
    fail_u_r = rog_su[None, :] < tu_cands[:, None]        # [Nu, Nr]
    rog_rej = ((~pass_m_r)[:, None, :] | fail_u_r[None, :, :]).mean(axis=2)
    rog_exact = (pass_m_r[:, None, :] & fail_u_r[None, :, :]).mean(axis=2)

    uns_rej = (uns_sm[None, :] < tm_cands[:, None]).mean(axis=1)[:, None]  # [Nm, 1]
    uns_rej_mat = np.broadcast_to(uns_rej, auth_acc.shape)

    def _h3(a: np.ndarray, r: np.ndarray, u: np.ndarray) -> np.ndarray:
        valid = (a > 1e-9) & (r > 1e-9) & (u > 1e-9)
        out = np.zeros_like(a)
        out[valid] = 3.0 / (1.0 / a[valid] + 1.0 / r[valid] + 1.0 / u[valid])
        return out

    h_loose = _h3(auth_acc, rog_rej, uns_rej_mat)
    h_strict = _h3(auth_acc, rog_exact, uns_rej_mat)
    # Balanced 3-way objective: optimizes pre-registered Joint H while discouraging rogue->unseen spill!
    obj = 0.80 * h_loose + 0.20 * h_strict
    best_val = float(np.max(obj))
    if best_val <= 1e-9:
        return fallback_m, fallback_u

    ii, jj = np.where(obj >= best_val - 1e-6)
    # Pick actual optimal plateau point closest to plateau index centroid (safe for non-convex L-shaped plateaus!)
    ci, cj = float(ii.mean()), float(jj.mean())
    k_best = int(np.argmin((ii - ci) ** 2 + (jj - cj) ** 2))
    best_tm = float(tm_cands[ii[k_best]])
    best_tu = float(tu_cands[jj[k_best]])
    return best_tm, best_tu


def calibrate_thresholds_zero_leakage(
    known_model_scores: np.ndarray,
    proxy_unseen_model_scores: np.ndarray,
    imposter_unit_scores_by_model: Dict[int, List[Tuple[str, float]]],
    ref_self_consistency: Dict[str, float],
    units_per_model: Dict[int, int],
    genuine_unit_scores_by_model: Optional[Dict[int, List[float]]] = None,
    genuine_pairs: Optional[List[Tuple[float, float]]] = None,
    rogue_pairs: Optional[List[Tuple[str, float, float]]] = None,
    alpha_model: float = 0.05,
    alpha_unit: float = 0.10,
    loro_mad_k: float = 2.0,
    eb_kappa: float = 6.0,
) -> CalibrationState:
    """Shared Fair Zero-Leakage 2D Empirical-Bayes Calibrator (applied identically to ALL methods!)."""
    km = np.asarray(known_model_scores, dtype=np.float64)
    um = np.asarray(proxy_unseen_model_scores, dtype=np.float64)

    tau_model_tkr95 = float(np.quantile(km, alpha_model)) if len(km) else 0.0
    fallback_tm = _best_h_threshold(km, um, fallback=tau_model_tkr95)

    # 1. LORO-Trimming on SMUU proxy units (L-P17-26)
    trimmed_units: List[str] = []
    loro_diag: Dict[str, object] = {}
    if len(ref_self_consistency) >= 3:
        vals = np.array(list(ref_self_consistency.values()), dtype=np.float64)
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        cutoff = med - loro_mad_k * max(mad, 0.05)
        for uid, sc in sorted(ref_self_consistency.items()):
            if sc < cutoff:
                trimmed_units.append(uid)
        loro_diag = {"median_self_cons": med, "mad_self_cons": mad, "cutoff": cutoff}
    trimmed_set = set(trimmed_units)

    global_clean_imposters: List[float] = []
    for _, pairs in imposter_unit_scores_by_model.items():
        for ref_u, sc in pairs:
            if ref_u not in trimmed_set:
                global_clean_imposters.append(float(sc))

    global_genuine: List[float] = []
    if genuine_unit_scores_by_model:
        for _, gs in genuine_unit_scores_by_model.items():
            global_genuine.extend(float(v) for v in gs)

    fallback_tu = _best_h_threshold(
        np.asarray(global_genuine, dtype=np.float64),
        np.asarray(global_clean_imposters, dtype=np.float64),
        fallback=0.5,
    )

    # 2. Joint 2D (tau_model, tau_unit_global) optimization on inner-CV proxy pairs
    if genuine_pairs and rogue_pairs and len(um) > 0:
        clean_rp = [(sm, su) for (ru, sm, su) in rogue_pairs if ru not in trimmed_set]
        if not clean_rp:
            clean_rp = [(sm, su) for (_, sm, su) in rogue_pairs]
        g_sm = np.array([p[0] for p in genuine_pairs], dtype=np.float64)
        g_su = np.array([p[1] for p in genuine_pairs], dtype=np.float64)
        r_sm = np.array([p[0] for p in clean_rp], dtype=np.float64)
        r_su = np.array([p[1] for p in clean_rp], dtype=np.float64)
        tau_model, tau_unit_global = _joint_2d_h_thresholds(
            g_sm, g_su, r_sm, r_su, um, fallback_tm, fallback_tu
        )
    else:
        tau_model, tau_unit_global = fallback_tm, fallback_tu

    # 3. Empirical-Bayes shrinkage of per-model tau_m toward tau_unit_global (eliminates n_m=1 collapse!)
    kappa = max(float(eb_kappa), 1e-6)
    tau_unit_by_model: Dict[int, float] = {}
    for m_id in units_per_model:
        pairs_m = imposter_unit_scores_by_model.get(m_id, [])
        clean_m = [float(sc) for ref_u, sc in pairs_m if ref_u not in trimmed_set]
        gen_m = (genuine_unit_scores_by_model or {}).get(m_id, [])
        n_eff = min(len(gen_m), len(clean_m))
        if n_eff >= 2:
            tau_emp = _best_h_threshold(
                np.asarray(gen_m, dtype=np.float64),
                np.asarray(clean_m, dtype=np.float64),
                fallback=tau_unit_global,
            )
            w_loc = float(n_eff) / (float(n_eff) + kappa)
            tau_unit_by_model[int(m_id)] = float(w_loc * tau_emp + (1.0 - w_loc) * tau_unit_global)
        else:
            tau_unit_by_model[int(m_id)] = float(tau_unit_global)

    loro_diag["tau_unit_global"] = float(tau_unit_global)
    return CalibrationState(
        tau_model=float(tau_model),
        tau_model_tkr95=float(tau_model_tkr95),
        tau_unit_by_model=tau_unit_by_model,
        loro_trimmed_units=trimmed_units,
        loro_diag=loro_diag,
    )


def route_3way(
    s_model: np.ndarray,
    s_unit: np.ndarray,
    pred_model: np.ndarray,
    pred_unit: np.ndarray,
    cal: CalibrationState,
    use_tkr95_model_tau: bool = False,
) -> Dict[str, np.ndarray]:
    """Single-forward 3-way routing: UNKNOWN_MODEL (0), SAME_MODEL_ROGUE (1), AUTHORIZED_UNIT (2)."""
    tau_m = cal.tau_model_tkr95 if use_tkr95_model_tau else cal.tau_model
    n = len(s_model)
    decisions = np.empty(n, dtype=np.int64)
    final_model = np.full(n, -1, dtype=np.int64)
    final_unit = np.full(n, -1, dtype=np.int64)

    default_tu = float(np.median(list(cal.tau_unit_by_model.values()))) if cal.tau_unit_by_model else 0.5
    for i in range(n):
        if float(s_model[i]) < tau_m:
            decisions[i] = DECISION_UNKNOWN_MODEL
        else:
            pm = int(pred_model[i])
            tau_u = cal.tau_unit_by_model.get(pm, default_tu)
            if float(s_unit[i]) < tau_u:
                decisions[i] = DECISION_SAME_MODEL_ROGUE
                final_model[i] = pm
            else:
                decisions[i] = DECISION_AUTHORIZED_UNIT
                final_model[i] = pm
                final_unit[i] = int(pred_unit[i])

    return {
        "decision": decisions,
        "final_model": final_model,
        "final_unit": final_unit,
    }
