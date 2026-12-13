"""Fair Implementations of All 11 SOTA & Architectural Comparison Baselines.

All baselines share the exact same physical frontend (APHFrontend), GroupNorm backbones
(zero BatchNorm per L-P17-17), W=24 recording-level aggregation, and zero-leakage
inner-CV threshold calibration.

Groups:
  1. Flat Unit-Level OSR (7): msp, energy, openmax, arpl, cssr, ge_osr, mbos_flat
  2. Model-Level OSR (3)    : s3r, losdr, open_rfnet
  3. Hard Two-Stage Rival(1): naive_cascade (independent E_proto -> hard route -> flat E_hw)
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..frontend import APHFrontend
from .aph_encoder import HardwareEncoder, ProtocolEncoder
from .orthohier_osr import OrthoHierOSR


ALL_METHODS = (
    "orthohier_osr",
    "msp",
    "energy",
    "openmax",
    "arpl",
    "cssr",
    "ge_osr",
    "mbos_flat",
    "s3r",
    "losdr",
    "open_rfnet",
    "naive_cascade",
    "naive_cascade_plus",
    "mc_late_fusion",
    "mc_joint_routing",
)


def _fit_weibull_tail(dists: np.ndarray, tail_size: int = 10) -> Tuple[float, float]:
    """Fit a simple 2-parameter Weibull tail (scale, shape) to largest distances on train data."""
    d = np.sort(np.asarray(dists, dtype=np.float64))
    d = d[d > 1e-8]
    if len(d) < 3:
        scale = float(np.mean(d) + 1e-3) if len(d) else 1.0
        return scale, 2.0
    tail = d[-min(tail_size, len(d)) :]
    # Fast moment-matched / log-linear Weibull fit (robust for small n without SciPy divergence)
    try:
        from scipy.stats import weibull_min

        c, _, scale = weibull_min.fit(tail, floc=0.0)
        c = float(np.clip(c, 0.5, 10.0))
        scale = float(max(scale, 1e-4))
        return scale, c
    except Exception:
        mean_d = float(np.mean(tail))
        std_d = float(np.std(tail) + 1e-6)
        c = float(np.clip((mean_d / std_d) ** 1.086, 0.5, 10.0))
        scale = float(max(mean_d / math.gamma(1.0 + 1.0 / c), 1e-4))
        return scale, c


def _weibull_cdf(dist: float, scale: float, shape: float) -> float:
    x = max(float(dist), 0.0) / max(float(scale), 1e-6)
    return float(1.0 - math.exp(-(x ** shape)))


class FlatUnitOSRBaseline(nn.Module):
    """Unified flat unit-level OSR wrapper supporting: msp, energy, openmax, arpl, cssr, ge_osr, mbos_flat."""

    def __init__(
        self,
        variant: str,
        num_models: int,
        num_units: int,
        unit_to_model: Sequence[int],
        frontend_cfg: Optional[Dict[str, object]] = None,
        d_hw: int = 128,
        gn_groups: int = 8,
    ) -> None:
        super().__init__()
        assert variant in ("msp", "energy", "openmax", "arpl", "cssr", "ge_osr", "mbos_flat")
        self.variant = variant
        self.num_models = int(num_models)
        self.num_units = int(num_units)
        self.d_hw = int(d_hw)

        self.frontend = APHFrontend(**dict(frontend_cfg or {}))
        self.encoder = HardwareEncoder(d_hw=d_hw, gn_groups=gn_groups)
        self.register_buffer("unit_to_model", torch.tensor(list(unit_to_model), dtype=torch.long))

        if variant in ("msp", "energy", "openmax", "cssr"):
            self.classifier = nn.Linear(d_hw, num_units)
            self.logit_scale = nn.Parameter(torch.tensor(16.0))
        if variant == "arpl":
            # Reciprocal points P_u in R^{d_hw} + learnable radius R
            self.recip_points = nn.Parameter(torch.randn(num_units, d_hw) * 0.2)
            self.radius = nn.Parameter(torch.tensor(1.0))
        if variant == "cssr":
            # Class-specific lightweight bottleneck autoencoders on z_h
            b_dim = max(16, d_hw // 4)
            self.ae_enc = nn.Parameter(torch.randn(num_units, d_hw, b_dim) * 0.1)
            self.ae_dec = nn.Parameter(torch.randn(num_units, b_dim, d_hw) * 0.1)
        if variant in ("ge_osr", "mbos_flat"):
            self.W_proto = nn.Parameter(F.normalize(torch.randn(num_units, d_hw), dim=1))
            self.scale = 30.0
            self.margin = 0.25

        # Post-train calibration state fitted STRICTLY on train_recs
        self._unit_centroids: Optional[np.ndarray] = None  # [U, d_hw]
        self._weibull_params: Dict[int, Tuple[float, float]] = {}
        # Train-only affine Z-standardization for unbounded scores (eliminates 700 vs 1200 step scale drift!)
        self._score_mu: float = 0.0
        self._score_sd: float = 1.0
        self._use_score_zstd: bool = variant in ("energy", "arpl", "cssr", "ge_osr")

    def _flat_logits(self, z: torch.Tensor, y_unit: Optional[torch.Tensor] = None) -> torch.Tensor:
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            zf = z.float()
            if self.variant in ("msp", "energy", "openmax", "cssr"):
                return self.classifier(F.normalize(zf, dim=1)) * self.logit_scale.float().clamp(1.0, 64.0)
            if self.variant == "arpl":
                # ARPL distance-dot logit: ||z - P_u||^2 - <z, P_u>
                P = self.recip_points.float()
                dist2 = torch.cdist(zf, P, p=2).pow(2)
                dot = zf @ P.t()
                return dist2 - dot
            # ge_osr / mbos_flat: flat global ArcFace across ALL units
            W = F.normalize(self.W_proto.float(), dim=1)
            cos = (F.normalize(zf, dim=1) @ W.t()).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            if y_unit is not None:
                th = torch.acos(cos)
                oh = F.one_hot(y_unit, self.num_units).bool()
                cos = torch.where(oh, torch.cos(th + self.margin), cos)
            return self.scale * cos

    def train_step(
        self,
        x_iq: torch.Tensor,
        y_model: torch.Tensor,
        y_unit: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        views = self.frontend(x_iq, apply_aug=True)
        z = self.encoder(views)
        logits = self._flat_logits(z, y_unit=y_unit)
        loss = F.cross_entropy(logits, y_unit)

        if self.variant == "arpl":
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                P_y = self.recip_points.float()[y_unit]
                dist_y = (z.float() - P_y).norm(p=2, dim=1)
                l_pl = F.relu(dist_y - self.radius.float().abs()).pow(2).mean()
                loss = loss + 0.1 * l_pl
        elif self.variant == "cssr":
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                zf = z.float()
                E_y = self.ae_enc.float()[y_unit]   # [B, d, b]
                D_y = self.ae_dec.float()[y_unit]   # [B, b, d]
                hid = F.silu(torch.bmm(zf.unsqueeze(1), E_y))
                rec = torch.bmm(hid, D_y).squeeze(1)
                l_rec = F.mse_loss(rec, zf)
                loss = loss + 0.5 * l_rec
        elif self.variant == "mbos_flat":
            # Add flat SupCon (P07 style)
            with torch.amp.autocast(device_type=z.device.type, enabled=False):
                zf = F.normalize(z.float(), dim=1)
                B = zf.shape[0]
                if B >= 2:
                    sim = (zf @ zf.t()) / 0.1
                    eye = torch.eye(B, device=zf.device, dtype=torch.bool)
                    pos = (y_unit[:, None] == y_unit[None, :]) & (~eye)
                    if pos.any(dim=1).any():
                        logits_sc = sim.masked_fill(eye, -1e9)
                        logits_sc = logits_sc - logits_sc.max(dim=1, keepdim=True).values.detach()
                        log_p = logits_sc - torch.log(torch.exp(logits_sc).masked_fill(eye, 0.0).sum(dim=1, keepdim=True) + 1e-8)
                        valid = pos.any(dim=1)
                        l_sc = -((log_p * pos.float()).sum(dim=1) / pos.float().sum(dim=1).clamp(min=1.0))[valid].mean()
                        loss = loss + 0.2 * l_sc

        return loss, {"loss_total": float(loss.detach().item())}

    @torch.no_grad()
    def post_train_fit(self, train_z: np.ndarray, train_y_unit: np.ndarray) -> None:
        """Fit per-unit centroids, Weibull EVT tails, and train-only Z-stats strictly on train_recs."""
        centroids = np.zeros((self.num_units, self.d_hw), dtype=np.float32)
        self._weibull_params = {}
        for u in range(self.num_units):
            zu = train_z[train_y_unit == u]
            if len(zu) == 0:
                continue
            mu = zu.mean(axis=0)
            mu = mu / (np.linalg.norm(mu) + 1e-8)
            centroids[u] = mu
            if self.variant == "openmax":
                dists = np.linalg.norm(zu - mu[None, :], axis=1)
                self._weibull_params[u] = _fit_weibull_tail(dists, tail_size=min(10, len(dists)))
        self._unit_centroids = centroids

        # Fit train-only Z-stats for unbounded scores (strictly monotonic -> preserves AUC/OSCR/TUR identically)
        if self._use_score_zstd and len(train_z) >= 2:
            dev = self.unit_to_model.device
            raw_vals = []
            for z_np in train_z:
                z_t = torch.from_numpy(z_np).float().to(dev).unsqueeze(0)
                raw_vals.append(self._raw_score_from_embedding(z_t, z_np)[0])
            self._score_mu = float(np.mean(raw_vals))
            self._score_sd = float(max(np.std(raw_vals), 0.05))
        else:
            self._score_mu = 0.0
            self._score_sd = 1.0

    @torch.no_grad()
    def _raw_score_from_embedding(self, z_rec: torch.Tensor, z_np: np.ndarray) -> Tuple[float, int, int]:
        logits = self._flat_logits(z_rec, y_unit=None)[0]  # [U]
        probs = F.softmax(logits, dim=0)
        pred_u = int(logits.argmax().item())
        pred_m = int(self.unit_to_model[pred_u].item())

        if self.variant == "msp":
            score = float(probs.max().item())
        elif self.variant == "energy":
            score = float(torch.logsumexp(logits, dim=0).item())
        elif self.variant == "openmax":
            alpha = min(5, self.num_units)
            top_idx = torch.topk(logits, k=alpha).indices.cpu().numpy()
            av = logits.cpu().numpy().astype(np.float64)
            # Shift logits non-negative per Bendale & Boult CVPR'16 OpenMax (prevents negative-logit inversion!)
            av_pos = av - float(np.min(av))
            rev = av_pos.copy()
            unk_score = 0.0
            for rank, u in enumerate(top_idx):
                w_rank = (alpha - rank) / float(alpha)
                if self._unit_centroids is not None and u in self._weibull_params:
                    dist = float(np.linalg.norm(z_np - self._unit_centroids[u]))
                    scale, shape = self._weibull_params[u]
                    w_u = w_rank * _weibull_cdf(dist, scale, shape)
                else:
                    w_u = 0.0
                unk_score += av_pos[u] * w_u
                rev[u] = av_pos[u] * (1.0 - w_u)
            all_v = np.append(rev, unk_score)
            all_v = all_v - np.max(all_v)
            ex = np.exp(all_v)
            p_all = ex / (np.sum(ex) + 1e-12)
            score = float(1.0 - p_all[-1])
        elif self.variant == "arpl":
            score = float(logits.max().item())
        elif self.variant == "cssr":
            E_all = self.ae_enc.float()
            D_all = self.ae_dec.float()
            hid = F.silu(torch.einsum("d,udb->ub", z_rec[0], E_all))
            rec = torch.einsum("ub,ubd->ud", hid, D_all)
            mse_per_u = (rec - z_rec).pow(2).mean(dim=1)
            score = float(-mse_per_u.min().item() + 0.1 * logits.max().item())
        elif self.variant == "ge_osr":
            energy = float(torch.logsumexp(logits, dim=0).item())
            if self._unit_centroids is not None:
                min_d2 = float(np.min(np.sum((self._unit_centroids - z_np[None, :]) ** 2, axis=1)))
            else:
                W = F.normalize(self.W_proto.float(), dim=1).cpu().numpy()
                min_d2 = float(np.min(np.sum((W - z_np[None, :]) ** 2, axis=1)))
            score = energy - 5.0 * min_d2
        elif self.variant == "mbos_flat":
            if self._unit_centroids is not None:
                sims = self._unit_centroids @ z_np
            else:
                W = F.normalize(self.W_proto.float(), dim=1).cpu().numpy()
                sims = W @ z_np
            pred_u = int(np.argmax(sims))
            pred_m = int(self.unit_to_model[pred_u].item())
            top1 = float(sims[pred_u])
            others = np.delete(sims, pred_u)
            k_coh = min(3, len(others))
            coh_mean = float(np.mean(np.sort(others)[-k_coh:])) if k_coh > 0 else 0.0
            score = top1 + 0.5 * (top1 - coh_mean)
        else:
            score = float(probs.max().item())
        return score, pred_m, pred_u

    @torch.no_grad()
    def extract_recording_embedding(self, windows_iq: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        self.eval()
        zs = []
        for i in range(0, len(windows_iq), batch_size):
            v = self.frontend(windows_iq[i : i + batch_size], apply_aug=False)
            zs.append(self.encoder(v).float())
        return F.normalize(torch.cat(zs, dim=0).mean(dim=0, keepdim=True), dim=1)

    @torch.no_grad()
    def score_recording(self, windows_iq: torch.Tensor, batch_size: int = 64) -> Dict[str, object]:
        z_rec = self.extract_recording_embedding(windows_iq, batch_size=batch_size)  # [1, d_hw]
        z_np = z_rec[0].cpu().numpy()
        raw_score, pred_m, pred_u = self._raw_score_from_embedding(z_rec, z_np)
        score = (raw_score - self._score_mu) / self._score_sd if self._use_score_zstd else raw_score

        return {
            "s_model": float(score),
            "s_unit": float(score),
            "pred_model": pred_m,
            "pred_unit": pred_u,
            "z_p": z_np,
            "z_h": z_np,
        }


class ModelLevelOSRBaseline(nn.Module):
    """Model-level OSR baselines (s3r, losdr, open_rfnet): trained on model labels only.

    Exposes the fundamental blind spot of model-only OSR on Same-Model Rogue Units!
    """

    def __init__(
        self,
        variant: str,
        num_models: int,
        num_units: int,
        unit_to_model: Sequence[int],
        frontend_cfg: Optional[Dict[str, object]] = None,
        d_proto: int = 128,
        gn_groups: int = 8,
    ) -> None:
        super().__init__()
        assert variant in ("s3r", "losdr", "open_rfnet")
        self.variant = variant
        self.num_models = int(num_models)
        self.num_units = int(num_units)
        self.d_proto = int(d_proto)

        self.frontend = APHFrontend(**dict(frontend_cfg or {}))
        self.proto_encoder = ProtocolEncoder(d_proto=d_proto, gn_groups=gn_groups)
        self.use_hw_fusion = variant == "open_rfnet"
        if self.use_hw_fusion:
            self.hw_encoder = HardwareEncoder(d_hw=d_proto, gn_groups=gn_groups)
            self.fuse = nn.Linear(2 * d_proto, d_proto)

        self.W_model = nn.Parameter(F.normalize(torch.randn(num_models, d_proto), dim=1))
        self.classifier = nn.Linear(d_proto, num_models)
        self.logit_scale = nn.Parameter(torch.tensor(16.0))

        # Map each model to its first enrolled unit (model-only systems have no unit-level head)
        first_unit = []
        u2m_list = list(unit_to_model)
        for m in range(num_models):
            cand = [u for u, mm in enumerate(u2m_list) if mm == m]
            first_unit.append(cand[0] if cand else 0)
        self.register_buffer("model_default_unit", torch.tensor(first_unit, dtype=torch.long))
        self._model_centroids: Optional[np.ndarray] = None
        self._weibull_params: Dict[int, Tuple[float, float]] = {}

    def _encode(self, x_iq: torch.Tensor, apply_aug: bool) -> torch.Tensor:
        views = self.frontend(x_iq, apply_aug=apply_aug)
        zp = self.proto_encoder(views)
        if self.use_hw_fusion:
            zh = self.hw_encoder(views)
            return F.normalize(self.fuse(torch.cat([zp, zh], dim=1)), dim=1)
        return zp

    def train_step(
        self,
        x_iq: torch.Tensor,
        y_model: torch.Tensor,
        y_unit: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        z = self._encode(x_iq, apply_aug=True)
        with torch.amp.autocast(device_type=z.device.type, enabled=False):
            zf = F.normalize(z.float(), dim=1)
            if self.variant == "s3r":
                W = F.normalize(self.W_model.float(), dim=1)
                logits = 20.0 * (zf @ W.t())
                l_ce = F.cross_entropy(logits, y_model)
                # Semantic compactness to class prototype
                w_y = W[y_model]
                l_comp = (1.0 - (zf * w_y).sum(dim=1)).mean()
                loss = l_ce + 0.5 * l_comp
            elif self.variant == "losdr":
                logits = self.classifier(zf) * self.logit_scale.float().clamp(1.0, 64.0)
                l_ce = F.cross_entropy(logits, y_model)
                # Off-diagonal feature decorrelation penalty
                zc = zf - zf.mean(dim=0, keepdim=True)
                cov = (zc.t() @ zc) / max(1, zf.shape[0] - 1)
                off_diag = cov - torch.diag(torch.diag(cov))
                l_dec = off_diag.pow(2).mean()
                loss = l_ce + 0.5 * l_dec
            else:  # open_rfnet
                logits = self.classifier(zf) * self.logit_scale.float().clamp(1.0, 64.0)
                l_ce = F.cross_entropy(logits, y_model)
                # Multi-domain model-level supervised contrastive term
                B = zf.shape[0]
                sim = (zf @ zf.t()) / 0.1
                eye = torch.eye(B, device=zf.device, dtype=torch.bool)
                pos = (y_model[:, None] == y_model[None, :]) & (~eye)
                if pos.any(dim=1).any():
                    l_sc_m = sim.masked_fill(eye, -1e9)
                    l_sc_m = l_sc_m - l_sc_m.max(dim=1, keepdim=True).values.detach()
                    log_p = l_sc_m - torch.log(torch.exp(l_sc_m).masked_fill(eye, 0.0).sum(dim=1, keepdim=True) + 1e-8)
                    valid = pos.any(dim=1)
                    l_sc = -((log_p * pos.float()).sum(dim=1) / pos.float().sum(dim=1).clamp(min=1.0))[valid].mean()
                else:
                    l_sc = zf.new_tensor(0.0)
                loss = l_ce + 0.3 * l_sc
        return loss, {"loss_total": float(loss.detach().item())}

    @torch.no_grad()
    def post_train_fit(self, train_z: np.ndarray, train_y_model: np.ndarray) -> None:
        centroids = np.zeros((self.num_models, self.d_proto), dtype=np.float32)
        self._weibull_params = {}
        for m in range(self.num_models):
            zm = train_z[train_y_model == m]
            if len(zm) == 0:
                continue
            mu = zm.mean(axis=0)
            mu = mu / (np.linalg.norm(mu) + 1e-8)
            centroids[m] = mu
            if self.variant == "open_rfnet":
                dists = np.linalg.norm(zm - mu[None, :], axis=1)
                tail_sz = min(30, max(10, int(0.15 * len(dists))))
                self._weibull_params[m] = _fit_weibull_tail(dists, tail_size=min(tail_sz, len(dists)))
        self._model_centroids = centroids

    @torch.no_grad()
    def extract_window_embeddings(self, windows_iq: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        """Return L2-normalized per-window embeddings [W, d_proto] preserving intra-class dispersion."""
        self.eval()
        zs = [self._encode(windows_iq[i : i + batch_size], apply_aug=False).float() for i in range(0, len(windows_iq), batch_size)]
        return F.normalize(torch.cat(zs, dim=0), dim=1)

    @torch.no_grad()
    def extract_recording_embedding(self, windows_iq: torch.Tensor, batch_size: int = 64) -> torch.Tensor:
        self.eval()
        zs = [self._encode(windows_iq[i : i + batch_size], apply_aug=False).float() for i in range(0, len(windows_iq), batch_size)]
        return F.normalize(torch.cat(zs, dim=0).mean(dim=0, keepdim=True), dim=1)

    @torch.no_grad()
    def score_recording(self, windows_iq: torch.Tensor, batch_size: int = 64) -> Dict[str, object]:
        z_rec = self.extract_recording_embedding(windows_iq, batch_size=batch_size)
        z_np = z_rec[0].cpu().numpy()
        if self.variant == "s3r":
            W = F.normalize(self.W_model.float(), dim=1)
            cos = (z_rec @ W.t())[0]
            probs = F.softmax(20.0 * cos, dim=0)
            ent = float(-(probs * torch.log(probs + 1e-12)).sum().item())
            pred_m = int(cos.argmax().item())
            score = float(cos.max().item() - 0.5 * ent / math.log(max(2, self.num_models)))
        elif self.variant == "losdr":
            logits = self.classifier(z_rec)[0] * self.logit_scale.float().clamp(1.0, 64.0)
            probs = F.softmax(logits, dim=0)
            ent = float(-(probs * torch.log(probs + 1e-12)).sum().item())
            pred_m = int(logits.argmax().item())
            score = float(1.0 - ent / math.log(max(2, self.num_models)))
        else:  # open_rfnet (IG-OpenMax — Bendale & Boult CVPR'16 temperature=1 unscaled activation vector)
            av_raw = self.classifier(z_rec)[0]
            pred_m = int(av_raw.argmax().item())
            av = av_raw.cpu().numpy().astype(np.float64)
            # Shift unscaled activations non-negative (avoids both negative-logit & exp(-30) saturation inversion!)
            av_pos = av - float(np.min(av))
            rev = av_pos.copy()
            unk = 0.0
            alpha = min(3, self.num_models)
            for rank, m in enumerate(np.argsort(av_pos)[::-1][:alpha]):
                w_r = (alpha - rank) / float(alpha)
                if self._model_centroids is not None and m in self._weibull_params:
                    dist = float(np.linalg.norm(z_np - self._model_centroids[m]))
                    sc, sh = self._weibull_params[m]
                    w_m = w_r * _weibull_cdf(dist, sc, sh)
                else:
                    w_m = 0.0
                unk += av_pos[m] * w_m
                rev[m] = av_pos[m] * (1.0 - w_m)
            all_v = np.append(rev, unk)
            all_v -= np.max(all_v)
            ex = np.exp(all_v)
            score = float(1.0 - ex[-1] / (np.sum(ex) + 1e-12))

        pred_u = int(self.model_default_unit[pred_m].item())
        return {
            "s_model": score,
            "s_unit": score,  # Model-only baseline has no unit-level discriminator
            "pred_model": pred_m,
            "pred_unit": pred_u,
            "z_p": z_np,
            "z_h": z_np,
        }


class NaiveCascadeBaseline(nn.Module):
    """Core architectural rival: independent Stage-1 model OSR -> hard route -> independent flat unit OSR.

    Explicitly lacks MOSD orthogonal projection, L_HSIC, L_sub, intra-model training denominator
    isolation, and soft Top-2 conditional nesting.
    """

    def __init__(
        self,
        num_models: int,
        num_units: int,
        unit_to_model: Sequence[int],
        frontend_cfg: Optional[Dict[str, object]] = None,
        d_proto: int = 128,
        d_hw: int = 128,
        gn_groups: int = 8,
    ) -> None:
        super().__init__()
        self.num_models = int(num_models)
        self.num_units = int(num_units)
        self.d_proto = int(d_proto)
        self.d_hw = int(d_hw)

        self.frontend = APHFrontend(**dict(frontend_cfg or {}))
        self.proto_encoder = ProtocolEncoder(d_proto=d_proto, gn_groups=gn_groups)
        self.hw_encoder = HardwareEncoder(d_hw=d_hw, gn_groups=gn_groups)

        # Stage 1: independent model classifier (Energy)
        self.model_head = nn.Linear(d_proto, num_models)
        self.model_logit_scale = nn.Parameter(torch.tensor(16.0))
        # Stage 2: independent flat global ArcFace across ALL units (no MOSD, no intra-model isolation)
        self.W_unit = nn.Parameter(F.normalize(torch.randn(num_units, d_hw), dim=1))
        self.unit_scale = 30.0
        self.unit_margin = 0.25

        u2m = torch.tensor(list(unit_to_model), dtype=torch.long)
        self.register_buffer("unit_to_model", u2m)
        m_u_mask = torch.zeros(num_models, num_units, dtype=torch.bool)
        for u_idx, m_idx in enumerate(unit_to_model):
            m_u_mask[int(m_idx), u_idx] = True
        self.register_buffer("model_unit_mask", m_u_mask)
        self.register_buffer("ep_mu", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ep_sd", torch.tensor(1.0, dtype=torch.float32))
        self._unit_centroids: Optional[np.ndarray] = None

    def train_step(
        self,
        x_iq: torch.Tensor,
        y_model: torch.Tensor,
        y_unit: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        views = self.frontend(x_iq, apply_aug=True)
        z_p = self.proto_encoder(views)
        z_h = self.hw_encoder(views)
        with torch.amp.autocast(device_type=z_p.device.type, enabled=False):
            # Independent Stage-1 model loss
            l_mod = F.cross_entropy(
                self.model_head(F.normalize(z_p.float(), dim=1)) * self.model_logit_scale.float().clamp(1.0, 64.0),
                y_model,
            )
            # Independent Stage-2 flat global ArcFace unit loss (no MOSD, no intra-model mask)
            W = F.normalize(self.W_unit.float(), dim=1)
            cos = (F.normalize(z_h.float(), dim=1) @ W.t()).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            th = torch.acos(cos)
            oh = F.one_hot(y_unit, self.num_units).bool()
            eff = torch.where(oh, torch.cos(th + self.unit_margin), cos)
            l_unit = F.cross_entropy(self.unit_scale * eff, y_unit)
            loss = l_mod + l_unit
        return loss, {
            "loss_total": float(loss.detach().item()),
            "loss_model": float(l_mod.detach().item()),
            "loss_unit": float(l_unit.detach().item()),
        }

    @torch.no_grad()
    def post_train_fit(
        self,
        train_zh: np.ndarray,
        train_y_unit: np.ndarray,
        train_ep: Optional[Sequence[float]] = None,
    ) -> None:
        centroids = np.zeros((self.num_units, self.d_hw), dtype=np.float32)
        for u in range(self.num_units):
            zu = train_zh[train_y_unit == u]
            if len(zu):
                mu = zu.mean(axis=0)
                centroids[u] = mu / (np.linalg.norm(mu) + 1e-8)
        self._unit_centroids = centroids
        if train_ep is not None and len(train_ep) >= 2:
            self.ep_mu.fill_(float(np.mean(train_ep)))
            self.ep_sd.fill_(float(max(np.std(train_ep), 0.05)))

    @torch.no_grad()
    def extract_recording_embeddings(
        self,
        windows_iq: torch.Tensor,
        batch_size: int = 64,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        zps, zhs = [], []
        for i in range(0, len(windows_iq), batch_size):
            v = self.frontend(windows_iq[i : i + batch_size], apply_aug=False)
            zps.append(self.proto_encoder(v).float())
            zhs.append(self.hw_encoder(v).float())
        zp = F.normalize(torch.cat(zps, dim=0).mean(dim=0, keepdim=True), dim=1)
        zh = F.normalize(torch.cat(zhs, dim=0).mean(dim=0, keepdim=True), dim=1)
        return zp, zh

    @torch.no_grad()
    def score_recording(self, windows_iq: torch.Tensor, batch_size: int = 64) -> Dict[str, object]:
        zp, zh = self.extract_recording_embeddings(windows_iq, batch_size=batch_size)
        logits_m = self.model_head(F.normalize(zp, dim=1))[0] * self.model_logit_scale.float().clamp(1.0, 64.0)
        e_proto = torch.logsumexp(logits_m, dim=0)
        s_model = float(((e_proto - self.ep_mu) / self.ep_sd).item())
        pred_m = int(logits_m.argmax().item())

        # Hard routing to predicted model m_hat's units only
        u_indices = torch.nonzero(self.model_unit_mask[pred_m], as_tuple=False).squeeze(1).cpu().numpy()
        zh_np = zh[0].cpu().numpy()
        if self._unit_centroids is not None:
            sims = self._unit_centroids[u_indices] @ zh_np
        else:
            W = F.normalize(self.W_unit.float(), dim=1).cpu().numpy()
            sims = W[u_indices] @ zh_np
        best_local = int(np.argmax(sims))
        s_unit = float(sims[best_local])
        pred_u = int(u_indices[best_local])
        return {
            "s_model": s_model,
            "s_unit": s_unit,
            "pred_model": pred_m,
            "pred_unit": pred_u,
            "z_p": zp[0].cpu().numpy(),
            "z_h": zh_np,
        }


class NaiveCascadePlusBaseline(nn.Module):
    """Maximally steelmanned architectural rival (requested by TIFS AE fairness audit):

    Equips Naive-Cascade with EVERY general v4 improvement:
      - Same APHFrontend v2 + ProtocolEncoder trained with LogitNorm (tau=0.05)
      - Same HardwareEncoder trained with Sub-Center ArcFace (K=3, margin=0.20) + 1200 steps
      - Same model-native sub-center enrollment (0.5*mean + 0.5*win2sub)
      - Same shared 2D Empirical-Bayes calibrator
    ONLY removes OrthoHier-OSR's core architectural contributions:
      - NO Asymmetric Shared-MOSD (P_proto^perp, L_sub, L_HSIC)
      - NO Cross-Branch MOSD Bridge Consistency s_bridge
      - NO Intra-Model Hard-Negative Isolation (L_intra) or Soft Top-2 Nesting
    """

    def __init__(
        self,
        num_models: int,
        num_units: int,
        unit_to_model: Sequence[int],
        frontend_cfg: Optional[Dict[str, object]] = None,
        d_proto: int = 128,
        d_hw: int = 128,
        num_subcenters: int = 3,
        logitnorm_tau: float = 0.05,
        proto_head_mode: str = "cosine_energy",
        proto_energy_scale: float = 16.0,
        gn_groups: int = 8,
    ) -> None:
        super().__init__()
        self.num_models = int(num_models)
        self.num_units = int(num_units)
        self.d_proto = int(d_proto)
        self.d_hw = int(d_hw)
        self.num_subcenters = max(1, int(num_subcenters))
        self.logitnorm_tau = float(logitnorm_tau)
        self.proto_head_mode = str(proto_head_mode)
        self.proto_energy_scale = float(proto_energy_scale)

        self.frontend = APHFrontend(**dict(frontend_cfg or {}))
        self.proto_encoder = ProtocolEncoder(d_proto=d_proto, gn_groups=gn_groups)
        self.hw_encoder = HardwareEncoder(d_hw=d_hw, gn_groups=gn_groups)

        # Stage 1: Independent LogitNorm protocol model classifier (bias=False matching OrthoHierOSR!)
        self.model_head = nn.Linear(d_proto, num_models, bias=False)
        # Stage 2: Independent flat global Sub-Center ArcFace across ALL units (no MOSD, no L_intra)
        self.W_unit = nn.Parameter(
            F.normalize(torch.randn(num_units, self.num_subcenters, d_hw), dim=-1)
        )
        self.unit_scale = 30.0
        self.unit_margin = 0.20

        u2m = torch.tensor(list(unit_to_model), dtype=torch.long)
        self.register_buffer("unit_to_model", u2m)
        m_u_mask = torch.zeros(num_models, num_units, dtype=torch.bool)
        for u_idx, m_idx in enumerate(unit_to_model):
            m_u_mask[int(m_idx), u_idx] = True
        self.register_buffer("model_unit_mask", m_u_mask)
        # Train-only Z-standardization matching OrthoHierOSR (eliminates 700 vs 1200 step scale drift!)
        self.register_buffer("ep_mu", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("ep_sd", torch.tensor(1.0, dtype=torch.float32))
        self._enrolled_unit_mean: Optional[torch.Tensor] = None
        self._enrolled_subcenters: Optional[Dict[int, torch.Tensor]] = None

    def proto_logits_and_energy(self, z_p: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Unified Stage-1 protocol logits and energy (single source of truth for train, enroll, and eval)."""
        with torch.amp.autocast(device_type=z_p.device.type, enabled=False):
            zp = F.normalize(z_p.float(), dim=1)
            if self.proto_head_mode == "cosine_energy":
                w_norm = F.normalize(self.model_head.weight.float(), dim=1)
                cos_m = zp @ w_norm.t()
                e_proto = torch.logsumexp(self.proto_energy_scale * cos_m, dim=1)
                return cos_m, e_proto
            raw_m = self.model_head(zp)
            e_proto = torch.logsumexp(raw_m * 10.0, dim=1)
            return raw_m, e_proto

    def train_step(
        self,
        x_iq: torch.Tensor,
        y_model: torch.Tensor,
        y_unit: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        views = self.frontend(x_iq, apply_aug=True)
        z_p = self.proto_encoder(views)
        z_h = self.hw_encoder(views)
        with torch.amp.autocast(device_type=z_p.device.type, enabled=False):
            # Stage 1: Independent Row-Normalized Cosine-Energy (v4.1) or legacy LogitNorm (v4) model CE
            logits_m, _ = self.proto_logits_and_energy(z_p)
            if self.proto_head_mode == "cosine_energy":
                l_mod = F.cross_entropy(self.proto_energy_scale * logits_m, y_model)
            else:
                ln_m = logits_m / (logits_m.norm(p=2, dim=1, keepdim=True) + 1e-6) / self.logitnorm_tau
                l_mod = F.cross_entropy(ln_m, y_model)

            # Stage 2: Independent flat global Sub-Center ArcFace (no MOSD, no intra-model isolation)
            zh = F.normalize(z_h.float(), dim=1)
            W = F.normalize(self.W_unit.float(), dim=-1)
            cos_w = torch.einsum("bd,ukd->buk", zh, W).max(dim=-1).values.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            th = torch.acos(cos_w)
            oh = F.one_hot(y_unit, self.num_units).bool()
            eff = torch.where(oh, torch.cos(th + self.unit_margin), cos_w)
            l_unit = F.cross_entropy(self.unit_scale * eff, y_unit)
            loss = l_mod + l_unit
        return loss, {
            "loss_total": float(loss.detach().item()),
            "loss_model": float(l_mod.detach().item()),
            "loss_unit": float(l_unit.detach().item()),
        }

    @torch.no_grad()
    def set_outer_zstats(self, ep_mu: float, ep_sd: float) -> None:
        self.ep_mu.fill_(float(ep_mu))
        self.ep_sd.fill_(float(max(ep_sd, 0.05)))

    @torch.no_grad()
    def enroll_gallery(
        self,
        unit_means: torch.Tensor,
        unit_subcenters: Optional[Dict[int, torch.Tensor]] = None,
    ) -> None:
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

    @torch.no_grad()
    def extract_recording_features(
        self,
        windows_iq: torch.Tensor,
        batch_size: int = 64,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.eval()
        zps, zhs = [], []
        for i in range(0, len(windows_iq), batch_size):
            v = self.frontend(windows_iq[i : i + batch_size], apply_aug=False)
            zps.append(self.proto_encoder(v).float())
            zhs.append(self.hw_encoder(v).float())
        zp_rec = F.normalize(torch.cat(zps, dim=0).mean(dim=0, keepdim=True), dim=1)
        zh_win = torch.cat(zhs, dim=0)
        zh_rec = F.normalize(zh_win.mean(dim=0, keepdim=True), dim=1)
        return zp_rec, zh_rec, zh_win

    @torch.no_grad()
    def score_recording(self, windows_iq: torch.Tensor, batch_size: int = 64) -> Dict[str, object]:
        zp_rec, zh_rec, zh_win = self.extract_recording_features(windows_iq, batch_size=batch_size)
        logits_m, e_proto_b = self.proto_logits_and_energy(zp_rec)
        e_proto = e_proto_b[0]
        s_model = float(((e_proto - self.ep_mu) / self.ep_sd).item())
        pred_m = int(logits_m[0].argmax().item())

        # Hard routing strictly to Stage-1 predicted model m_hat
        u_indices = torch.nonzero(self.model_unit_mask[pred_m], as_tuple=False).squeeze(1)
        if self._enrolled_unit_mean is not None:
            c_mean = (zh_rec @ self._enrolled_unit_mean[u_indices].t())[0]
        else:
            W_m = F.normalize(self.W_unit.float()[u_indices], dim=-1)
            c_mean = torch.einsum("bd,ukd->buk", zh_rec, W_m).max(dim=-1).values[0]

        if self._enrolled_subcenters is not None:
            zw = F.normalize(zh_win.float(), dim=1)
            subs = []
            for li, u_idx in enumerate(u_indices.tolist()):
                if u_idx in self._enrolled_subcenters:
                    sc = (zw @ self._enrolled_subcenters[u_idx].t()).max(dim=1).values.mean()
                else:
                    sc = c_mean[li]
                subs.append(sc)
            c_sub = torch.stack(subs, dim=0)
            sims = 0.5 * c_mean + 0.5 * c_sub
        else:
            sims = c_mean

        best_local = int(sims.argmax().item())
        s_unit = float(sims[best_local].item())
        pred_u = int(u_indices[best_local].item())
        return {
            "s_model": s_model,
            "s_unit": s_unit,
            "pred_model": pred_m,
            "pred_unit": pred_u,
            "z_p": zp_rec[0].cpu().numpy(),
            "z_h": zh_rec[0].cpu().numpy(),
        }


class MCLateFusionBaseline(NaiveCascadePlusBaseline):
    """Late-Fusion Cascade Control: Matched-Cascade + linear model head on raw z_h + identical z-score Stage-1 fusion.

    Directly tests whether OrthoHier-OSR's Stiefel orthogonal projection + geometric bridge
    outperforms naive score-level ensembling of an auxiliary model classifier on the hardware branch
    (without orthogonal projection, HSIC, or single-unit masking).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.hw_model_head = nn.Linear(self.d_hw, self.num_models, bias=False)
        self.register_buffer("eh_mu", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("eh_sd", torch.tensor(1.0, dtype=torch.float32))

    def hw_model_logits_and_energy(self, z_h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=z_h.device.type, enabled=False):
            zh = F.normalize(z_h.float(), dim=1)
            w_norm = F.normalize(self.hw_model_head.weight.float(), dim=1)
            cos_m = zh @ w_norm.t()
            e_hw_m = torch.logsumexp(self.proto_energy_scale * cos_m, dim=1)
            return cos_m, e_hw_m

    def train_step(
        self,
        x_iq: torch.Tensor,
        y_model: torch.Tensor,
        y_unit: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        views = self.frontend(x_iq, apply_aug=True)
        z_p = self.proto_encoder(views)
        z_h = self.hw_encoder(views)
        with torch.amp.autocast(device_type=z_p.device.type, enabled=False):
            logits_m, _ = self.proto_logits_and_energy(z_p)
            if self.proto_head_mode == "cosine_energy":
                l_mod = F.cross_entropy(self.proto_energy_scale * logits_m, y_model)
            else:
                ln_m = logits_m / (logits_m.norm(p=2, dim=1, keepdim=True) + 1e-6) / self.logitnorm_tau
                l_mod = F.cross_entropy(ln_m, y_model)

            # Auxiliary linear model head directly on raw z_h (same 0.25 weight as Asym-MOSD aux head)
            hw_cos_m, _ = self.hw_model_logits_and_energy(z_h)
            l_hw_mod = F.cross_entropy(self.proto_energy_scale * hw_cos_m, y_model)

            # Stage 2: Flat global Sub-Center ArcFace on raw z_h (no MOSD)
            zh = F.normalize(z_h.float(), dim=1)
            W = F.normalize(self.W_unit.float(), dim=-1)
            cos_w = torch.einsum("bd,ukd->buk", zh, W).max(dim=-1).values.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            th = torch.acos(cos_w)
            oh = F.one_hot(y_unit, self.num_units).bool()
            eff = torch.where(oh, torch.cos(th + self.unit_margin), cos_w)
            l_unit = F.cross_entropy(self.unit_scale * eff, y_unit)
            loss = l_mod + l_unit + 0.25 * l_hw_mod
        return loss, {
            "loss_total": float(loss.detach().item()),
            "loss_model": float(l_mod.detach().item()),
            "loss_hw_model": float(l_hw_mod.detach().item()),
            "loss_unit": float(l_unit.detach().item()),
        }

    @torch.no_grad()
    def set_late_fusion_zstats(self, ep_mu: float, ep_sd: float, eh_mu: float, eh_sd: float) -> None:
        self.set_outer_zstats(ep_mu, ep_sd)
        self.eh_mu.fill_(float(eh_mu))
        self.eh_sd.fill_(float(max(eh_sd, 0.05)))

    @torch.no_grad()
    def score_recording(self, windows_iq: torch.Tensor, batch_size: int = 64) -> Dict[str, object]:
        zp_rec, zh_rec, zh_win = self.extract_recording_features(windows_iq, batch_size=batch_size)
        logits_m, e_proto_b = self.proto_logits_and_energy(zp_rec)
        _, e_hw_b = self.hw_model_logits_and_energy(zh_rec)
        z_ep = (e_proto_b[0] - self.ep_mu) / self.ep_sd
        z_eh = (e_hw_b[0] - self.eh_mu) / self.eh_sd
        s_model = float((0.5 * z_ep + 0.5 * z_eh).item())
        pred_m = int(logits_m[0].argmax().item())

        u_indices = torch.nonzero(self.model_unit_mask[pred_m], as_tuple=False).squeeze(1)
        if self._enrolled_unit_mean is not None:
            c_mean = (zh_rec @ self._enrolled_unit_mean[u_indices].t())[0]
        else:
            W_m = F.normalize(self.W_unit.float()[u_indices], dim=-1)
            c_mean = torch.einsum("bd,ukd->buk", zh_rec, W_m).max(dim=-1).values[0]

        if self._enrolled_subcenters is not None:
            zw = F.normalize(zh_win.float(), dim=1)
            subs = []
            for li, u_idx in enumerate(u_indices.tolist()):
                if u_idx in self._enrolled_subcenters:
                    sc = (zw @ self._enrolled_subcenters[u_idx].t()).max(dim=1).values.mean()
                else:
                    sc = c_mean[li]
                subs.append(sc)
            c_sub = torch.stack(subs, dim=0)
            sims = 0.5 * c_mean + 0.5 * c_sub
        else:
            sims = c_mean

        best_local = int(sims.argmax().item())
        s_unit = float(sims[best_local].item())
        pred_u = int(u_indices[best_local].item())
        return {
            "s_model": s_model,
            "s_unit": s_unit,
            "pred_model": pred_m,
            "pred_unit": pred_u,
            "z_p": zp_rec[0].cpu().numpy(),
            "z_h": zh_rec[0].cpu().numpy(),
        }


class MCJointRoutingBaseline(NaiveCascadePlusBaseline):
    """Matched-Cascade + Joint Soft Top-2 Routing Control (ZERO MOSD, ZERO HSIC, ZERO Bridge).

    Identical training and raw hardware encoder to Matched-Cascade, while replacing
    hard Stage-1-only routing with OrthoHier-OSR's exact joint protocol-hardware posterior
    and soft Top-2 routing at inference time.
    """

    def __init__(self, *args, proto_temp: float = 0.15, top_k_soft: int = 2, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.proto_temp = float(proto_temp)
        self.top_k_soft = int(top_k_soft)

    @torch.no_grad()
    def score_recording(self, windows_iq: torch.Tensor, batch_size: int = 64) -> Dict[str, object]:
        zp_rec, zh_rec, zh_win = self.extract_recording_features(windows_iq, batch_size=batch_size)
        logits_m, e_proto_b = self.proto_logits_and_energy(zp_rec)
        e_proto = e_proto_b[0]
        s_model = float(((e_proto - self.ep_mu) / self.ep_sd).item())

        if self.proto_head_mode == "cosine_energy":
            probs_m = F.softmax(logits_m / self.proto_temp, dim=1)
        else:
            norm_logits = logits_m / (logits_m.norm(p=2, dim=1, keepdim=True) + 1e-6)
            probs_m = F.softmax(norm_logits / self.proto_temp, dim=1)

        s_unit_per_model = zp_rec.new_zeros((1, self.num_models), dtype=torch.float32)
        best_u_per_model = torch.zeros((1, self.num_models), dtype=torch.long, device=zp_rec.device)
        zw = F.normalize(zh_win.float(), dim=1) if self._enrolled_subcenters is not None else None

        for m in range(self.num_models):
            u_indices = torch.nonzero(self.model_unit_mask[m], as_tuple=False).squeeze(1)
            if self._enrolled_unit_mean is not None:
                c_mean = (zh_rec @ self._enrolled_unit_mean[u_indices].t())[0]
            else:
                W_m = F.normalize(self.W_unit.float()[u_indices], dim=-1)
                c_mean = torch.einsum("bd,ukd->buk", zh_rec, W_m).max(dim=-1).values[0]
            if self._enrolled_subcenters is not None and zw is not None:
                subs = []
                for li, u_idx in enumerate(u_indices.tolist()):
                    if u_idx in self._enrolled_subcenters:
                        sc = (zw @ self._enrolled_subcenters[u_idx].t()).max(dim=1).values.mean()
                    else:
                        sc = c_mean[li]
                    subs.append(sc)
                sims = 0.5 * c_mean + 0.5 * torch.stack(subs, dim=0)
            else:
                sims = c_mean
            best_local = int(sims.argmax().item())
            s_unit_per_model[0, m] = sims[best_local]
            best_u_per_model[0, m] = u_indices[best_local]

        hw_mod_probs = F.softmax(15.0 * s_unit_per_model, dim=1)
        joint_mod_probs = F.normalize(probs_m * (hw_mod_probs ** 0.5) + 1e-12, p=1, dim=1)
        pred_m = int(joint_mod_probs[0].argmax().item())
        pred_u = int(best_u_per_model[0, pred_m].item())

        k = min(self.top_k_soft, self.num_models)
        if k >= 2:
            topk_p, topk_idx = torch.topk(joint_mod_probs, k=k, dim=1)
            p_tilde = topk_p / (topk_p.sum(dim=1, keepdim=True) + 1e-8)
            s_unit = float((p_tilde * s_unit_per_model.gather(1, topk_idx)).sum(dim=1).item())
        else:
            s_unit = float(s_unit_per_model[0, pred_m].item())

        return {
            "s_model": s_model,
            "s_unit": s_unit,
            "pred_model": pred_m,
            "pred_unit": pred_u,
            "z_p": zp_rec[0].cpu().numpy(),
            "z_h": zh_rec[0].cpu().numpy(),
        }


def build_method(
    method_name: str,
    cfg: Dict[str, object],
    num_models: int,
    num_units: int,
    unit_to_model: Sequence[int],
) -> nn.Module:
    """Factory creating OrthoHier-OSR or any of the 12 comparison baselines."""
    name = method_name.lower()
    fe_cfg = dict(cfg.get("frontend", {}))
    data_cfg = dict(cfg.get("data", {}))
    fe_cfg.setdefault("sample_rate_hz", data_cfg.get("sample_rate_hz", 100_000_000.0))
    fe_cfg.setdefault("onset_offset", data_cfg.get("onset_offset", 512))
    m_cfg = dict(cfg.get("model", {}))

    if name == "orthohier_osr":
        return OrthoHierOSR(
            num_models=num_models,
            num_units=num_units,
            unit_to_model=unit_to_model,
            frontend_cfg=fe_cfg,
            d_proto=int(m_cfg.get("d_proto", 128)),
            d_hw=int(m_cfg.get("d_hw", 128)),
            mosd_rank=int(m_cfg.get("mosd_rank", 16)),
            adaptive_mosd_rank=bool(m_cfg.get("adaptive_mosd_rank", True)),
            mosd_param=str(m_cfg.get("mosd_param", "qr")),
            num_subcenters=int(m_cfg.get("num_subcenters", 3)),
            logitnorm_tau=float(m_cfg.get("logitnorm_tau", 0.05)),
            proto_head_mode=str(m_cfg.get("proto_head_mode", "cosine_energy")),
            proto_energy_scale=float(m_cfg.get("proto_energy_scale", 16.0)),
            proto_temp=float(m_cfg.get("proto_temp", 0.15)),
            hw_scale=float(m_cfg.get("hw_scale", 30.0)),
            hw_margin=float(m_cfg.get("hw_margin", 0.30)),
            hw_bg_margin=float(m_cfg.get("hw_bg_margin", 0.20)),
            hw_bg_weight=float(m_cfg.get("hw_bg_weight", 1.0)),
            hw_intra_weight=float(m_cfg.get("hw_intra_weight", 1.0)),
            top_k_soft=int(m_cfg.get("top_k_soft", 2)),
            gn_groups=int(m_cfg.get("gn_groups", 8)),
            use_asym_aug=bool(m_cfg.get("use_asym_aug", True)),
            use_mosd=bool(m_cfg.get("use_mosd", True)),
            use_raw_bridge=bool(m_cfg.get("use_raw_bridge", False)),
            use_soft_routing=bool(m_cfg.get("use_soft_routing", True)),
            use_bridge_score=bool(m_cfg.get("use_bridge_score", True)),
        )
    if name in ("msp", "energy", "openmax", "arpl", "cssr", "ge_osr", "mbos_flat"):
        return FlatUnitOSRBaseline(
            variant=name,
            num_models=num_models,
            num_units=num_units,
            unit_to_model=unit_to_model,
            frontend_cfg=fe_cfg,
            d_hw=int(m_cfg.get("d_hw", 128)),
            gn_groups=int(m_cfg.get("gn_groups", 8)),
        )
    if name in ("s3r", "losdr", "open_rfnet"):
        return ModelLevelOSRBaseline(
            variant=name,
            num_models=num_models,
            num_units=num_units,
            unit_to_model=unit_to_model,
            frontend_cfg=fe_cfg,
            d_proto=int(m_cfg.get("d_proto", 128)),
            gn_groups=int(m_cfg.get("gn_groups", 8)),
        )
    if name == "naive_cascade":
        return NaiveCascadeBaseline(
            num_models=num_models,
            num_units=num_units,
            unit_to_model=unit_to_model,
            frontend_cfg=fe_cfg,
            d_proto=int(m_cfg.get("d_proto", 128)),
            d_hw=int(m_cfg.get("d_hw", 128)),
            gn_groups=int(m_cfg.get("gn_groups", 8)),
        )
    if name == "naive_cascade_plus":
        return NaiveCascadePlusBaseline(
            num_models=num_models,
            num_units=num_units,
            unit_to_model=unit_to_model,
            frontend_cfg=fe_cfg,
            d_proto=int(m_cfg.get("d_proto", 128)),
            d_hw=int(m_cfg.get("d_hw", 128)),
            num_subcenters=int(m_cfg.get("num_subcenters", 3)),
            logitnorm_tau=float(m_cfg.get("logitnorm_tau", 0.05)),
            proto_head_mode=str(m_cfg.get("proto_head_mode", "cosine_energy")),
            proto_energy_scale=float(m_cfg.get("proto_energy_scale", 16.0)),
            gn_groups=int(m_cfg.get("gn_groups", 8)),
        )
    if name == "mc_late_fusion":
        return MCLateFusionBaseline(
            num_models=num_models,
            num_units=num_units,
            unit_to_model=unit_to_model,
            frontend_cfg=fe_cfg,
            d_proto=int(m_cfg.get("d_proto", 128)),
            d_hw=int(m_cfg.get("d_hw", 128)),
            num_subcenters=int(m_cfg.get("num_subcenters", 3)),
            logitnorm_tau=float(m_cfg.get("logitnorm_tau", 0.05)),
            proto_head_mode=str(m_cfg.get("proto_head_mode", "cosine_energy")),
            proto_energy_scale=float(m_cfg.get("proto_energy_scale", 16.0)),
            gn_groups=int(m_cfg.get("gn_groups", 8)),
        )
    if name == "mc_joint_routing":
        return MCJointRoutingBaseline(
            num_models=num_models,
            num_units=num_units,
            unit_to_model=unit_to_model,
            frontend_cfg=fe_cfg,
            d_proto=int(m_cfg.get("d_proto", 128)),
            d_hw=int(m_cfg.get("d_hw", 128)),
            num_subcenters=int(m_cfg.get("num_subcenters", 3)),
            logitnorm_tau=float(m_cfg.get("logitnorm_tau", 0.05)),
            proto_head_mode=str(m_cfg.get("proto_head_mode", "cosine_energy")),
            proto_energy_scale=float(m_cfg.get("proto_energy_scale", 16.0)),
            proto_temp=float(m_cfg.get("proto_temp", 0.15)),
            top_k_soft=int(m_cfg.get("top_k_soft", 2)),
            gn_groups=int(m_cfg.get("gn_groups", 8)),
        )
    raise ValueError(f"Unknown method: {method_name}. Valid: {ALL_METHODS}")
