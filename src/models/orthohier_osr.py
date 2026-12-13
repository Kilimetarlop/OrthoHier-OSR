"""End-to-End OrthoHier-OSR Model Wrapper (v4).

Combines 4 tightly coupled components:
  1. APHFrontend  (Hopping-invariant macro-protocol / micro-hardware physical frontend)
  2. ProtocolEncoder (LogitNorm) + HardwareEncoder (zero BatchNorm)
  3. MOSDLayer    (Asymmetric Shared Protocol-Bridge Orthonormal Subspace Decoupling, r=16)
  4. SNHROHead    (Dual-Branch Bridge-Consistent Outer Head + Sub-Center Nested Inner Head)
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..frontend import APHFrontend
from .aph_encoder import HardwareEncoder, ProtocolEncoder
from .mosd import MOSDLayer
from .sn_hro import SNHROHead


class OrthoHierOSR(nn.Module):
    """Unified single-forward multi-granularity open-set UAV RF identification model (v4)."""

    def __init__(
        self,
        num_models: int,
        num_units: int,
        unit_to_model: Sequence[int],
        frontend_cfg: Optional[Dict[str, object]] = None,
        d_proto: int = 128,
        d_hw: int = 128,
        mosd_rank: int = 16,
        adaptive_mosd_rank: bool = True,
        mosd_param: str = "qr",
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
        gn_groups: int = 8,
        use_asym_aug: bool = True,
        use_mosd: bool = True,
        use_raw_bridge: bool = False,
        use_soft_routing: bool = True,
        use_bridge_score: bool = True,
    ) -> None:
        super().__init__()
        self.num_models = int(num_models)
        self.num_units = int(num_units)
        self.use_mosd = bool(use_mosd)
        self.use_raw_bridge = bool(use_raw_bridge)

        # Identifiability-bounded adaptive MOSD rank: r = min(r_max, max(M_known, U_multi))
        # Ensures full model-span capacity (>= M_known) without exceeding identifiable multi-unit DOFs!
        counts = [0] * self.num_models
        for m_idx in unit_to_model:
            counts[int(m_idx)] += 1
        u_multi = sum(c for c in counts if c >= 2)
        if adaptive_mosd_rank:
            eff_rank = min(int(mosd_rank), max(self.num_models, u_multi))
        else:
            eff_rank = int(mosd_rank)
        eff_rank = max(1, min(int(d_hw) - 1, eff_rank))
        self.effective_mosd_rank = eff_rank

        f_kwargs = dict(frontend_cfg or {})
        f_kwargs["use_asym_aug"] = bool(use_asym_aug)
        self.frontend = APHFrontend(**f_kwargs)
        self.proto_encoder = ProtocolEncoder(d_proto=d_proto, gn_groups=gn_groups)
        self.hw_encoder = HardwareEncoder(d_hw=d_hw, gn_groups=gn_groups)
        self.mosd = MOSDLayer(
            num_models=num_models, d_hw=d_hw, d_proto=d_proto, rank=eff_rank, param=mosd_param
        )
        self.raw_bridge = nn.Linear(d_hw, d_proto, bias=False) if self.use_raw_bridge else None
        self.head = SNHROHead(
            num_models=num_models,
            num_units=num_units,
            unit_to_model=unit_to_model,
            d_proto=d_proto,
            d_hw=d_hw,
            num_subcenters=num_subcenters,
            logitnorm_tau=logitnorm_tau,
            proto_head_mode=proto_head_mode,
            proto_energy_scale=proto_energy_scale,
            proto_temp=proto_temp,
            hw_scale=hw_scale,
            hw_margin=hw_margin,
            hw_bg_margin=hw_bg_margin,
            hw_bg_weight=hw_bg_weight,
            hw_intra_weight=hw_intra_weight,
            top_k_soft=top_k_soft,
            use_soft_routing=use_soft_routing,
            use_bridge_score=bool(use_bridge_score) and (bool(use_mosd) or bool(use_raw_bridge)),
        )

    def raw_bridge_consistency(self, z_h: torch.Tensor, z_p: torch.Tensor) -> torch.Tensor:
        """Direct linear cosine bridge on raw z_h -> z_p without Stiefel basis U."""
        assert self.raw_bridge is not None
        with torch.amp.autocast(device_type=z_h.device.type, enabled=False):
            pred_zp = F.normalize(self.raw_bridge(F.normalize(z_h.float(), dim=1)), dim=1)
            target_zp = F.normalize(z_p.float(), dim=1)
            return (pred_zp * target_zp).sum(dim=1)

    def encode_views(
        self,
        x_iq: torch.Tensor,
        apply_aug: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        views = self.frontend(x_iq, apply_aug=apply_aug)
        z_p = self.proto_encoder(views)
        z_h = self.hw_encoder(views)
        return {"z_p": z_p, "z_h": z_h}

    def forward(
        self,
        x_iq: torch.Tensor,
        y_model: Optional[torch.Tensor] = None,
        apply_aug: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        enc = self.encode_views(x_iq, apply_aug=apply_aug)
        z_p, z_h = enc["z_p"], enc["z_h"]

        if y_model is not None:
            z_h_perp = self.mosd.project_single_model(z_h, y_model) if self.use_mosd else z_h
            return {"z_p": z_p, "z_h": z_h, "z_h_perp": z_h_perp}

        if self.use_mosd:
            z_h_perp_all = self.mosd.project_all_models(z_h)
            bridge_cos = self.mosd.bridge_consistency(z_h, z_p)
        else:
            z_h_perp_all = z_h.unsqueeze(1).expand(-1, self.num_models, -1)
            bridge_cos = self.raw_bridge_consistency(z_h, z_p) if self.use_raw_bridge else None

        out = self.head.forward_inference(z_p, z_h_perp_all, bridge_cos=bridge_cos)
        out["z_p"] = z_p
        out["z_h"] = z_h
        out["z_h_perp_all"] = z_h_perp_all
        return out

    @torch.no_grad()
    def extract_recording_features(
        self,
        windows_iq: torch.Tensor,
        batch_size: int = 64,
    ) -> Dict[str, torch.Tensor]:
        """Aggregate W windows into recording-level z_p, z_h, z_h_perp_all, window z_h_perp_win, and bridge_cos."""
        self.eval()
        zp_list, zh_list, zhp_win_list = [], [], []
        for i in range(0, len(windows_iq), batch_size):
            batch = windows_iq[i : i + batch_size]
            enc = self.encode_views(batch, apply_aug=False)
            zp_list.append(enc["z_p"].float())
            zh_list.append(enc["z_h"].float())
            if self.use_mosd:
                zhp_win_list.append(self.mosd.project(enc["z_h"]).float())
            else:
                zhp_win_list.append(enc["z_h"].float())

        z_p_rec = F.normalize(torch.cat(zp_list, dim=0).mean(dim=0, keepdim=True), dim=1)
        z_h_rec = F.normalize(torch.cat(zh_list, dim=0).mean(dim=0, keepdim=True), dim=1)
        z_hp_win = torch.cat(zhp_win_list, dim=0)  # [W, d_hw]
        z_hp_rec = F.normalize(z_hp_win.mean(dim=0, keepdim=True), dim=1)  # [1, d_hw]
        z_hp_all = z_hp_rec.unsqueeze(1).expand(-1, self.num_models, -1)   # [1, M, d_hw]
        if self.use_mosd:
            bridge_cos = self.mosd.bridge_consistency(z_h_rec, z_p_rec)
        elif self.use_raw_bridge:
            bridge_cos = self.raw_bridge_consistency(z_h_rec, z_p_rec)
        else:
            bridge_cos = None
        return {
            "z_p": z_p_rec,
            "z_h": z_h_rec,
            "z_h_perp_all": z_hp_all,
            "z_h_perp_win": z_hp_win,
            "bridge_cos": bridge_cos,
        }

    @torch.no_grad()
    def score_recording(self, windows_iq: torch.Tensor, batch_size: int = 64) -> Dict[str, object]:
        """Score a single recording (W=24 windows aggregated) with one unified forward."""
        feats = self.extract_recording_features(windows_iq, batch_size=batch_size)
        out = self.head.forward_inference(
            feats["z_p"],
            feats["z_h_perp_all"],
            bridge_cos=feats["bridge_cos"],
            z_h_perp_win=feats["z_h_perp_win"],
        )
        return {
            "s_model": float(out["s_model"].item()),
            "s_unit": float(out["s_unit_soft"].item()),
            "e_proto": float(out["e_proto"].item()),
            "bridge_cos": float(out["bridge_cos"].item()),
            "pred_model": int(out["pred_model"].item()),
            "pred_unit": int(out["pred_unit"].item()),
            "model_probs": out["model_probs"][0].cpu().numpy(),
            "z_p": feats["z_p"][0].cpu().numpy(),
            "z_h": feats["z_h"][0].cpu().numpy(),
            "z_h_perp_pred": feats["z_h_perp_all"][0, int(out["pred_model"].item())].cpu().numpy(),
        }
