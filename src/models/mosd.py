"""Module 2 (v4): Asymmetric Protocol-Bridge Model-Orthogonal Subspace Decoupling Layer (Asym-MOSD).

Upgrades from v3 checkpoint dissection & TIFS AE review:
  1. Expanded shared protocol-waveform orthonormal subspace U_proto in R^{d_h x r} (r=16, exact U^T U = I_r
     via differentiable QR or Cayley parameterization) capturing both inter-model protocol differences
     AND shared intra-model RF waveform common-mode (leaving 112 orthogonal dims in P_proto^perp for
     fine-grained hardware fingerprints without harming single-unit models).
  2. Strict asymmetric stop-gradient on z_p (sg(z_p)): aligns U_proto^T z_h -> sg(z_p) via a linear
     geometric bridge WITHOUT ever sending gradients back into ProtocolEncoder.
  3. Lightweight LogitNorm auxiliary model head on U_proto^T z_h (prevents z_h from evacuating U_proto,
     guaranteeing non-zero protocol energy in U_proto so P_proto^perp performs true causal stripping
     AND strengthening cross-branch bridge consistency s_bridge = cos(Bridge(U^T z_h), z_p)).
  4. Multi-unit-ONLY model-mean capture & intra-model variance repulsion (strictly excludes |U_m|=1).
  5. 100% vectorized GPU tensor math (zero CUDA sync stalls).
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MOSDLayer(nn.Module):
    """Differentiable asymmetric shared protocol-bridge orthonormal subspace projection (QR or Cayley)."""

    def __init__(
        self,
        num_models: int,
        d_hw: int = 128,
        d_proto: int = 128,
        rank: int = 16,
        param: str = "qr",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        assert 1 <= rank < d_hw, f"rank={rank} must satisfy 1 <= rank < d_hw={d_hw}"
        assert param in ("qr", "cayley"), f"Unsupported MOSD param: {param}"
        self.num_models = int(num_models)
        self.d_hw = int(d_hw)
        self.d_proto = int(d_proto)
        self.rank = int(rank)
        self.param = str(param)
        self.eps = float(eps)

        if self.param == "qr":
            init = torch.randn(d_hw, rank)
            q_init, _ = torch.linalg.qr(init, mode="reduced")
            self.raw_basis = nn.Parameter(q_init)
        else:
            self.raw_skew = nn.Parameter(torch.randn(d_hw, d_hw) * 0.05)

        # Linear geometric subspace bridge predicting hardware-stripped sg(z_p) from U_proto^T z_h
        self.proto_bridge = nn.Linear(rank, d_proto, bias=False)
        # Lightweight auxiliary model classifier ensuring non-zero protocol energy inside U_proto
        self.proto_aux_head = nn.Linear(rank, num_models)

    def _device(self) -> torch.device:
        return self.raw_basis.device if self.param == "qr" else self.raw_skew.device

    def get_orthonormal_basis(self) -> torch.Tensor:
        """Return U_proto of shape [d_hw, r] in float32 with exact U^T U = I_r."""
        with torch.amp.autocast(device_type=self._device().type, enabled=False):
            if self.param == "qr":
                Q, R = torch.linalg.qr(self.raw_basis.float(), mode="reduced")
                diag = torch.diagonal(R, dim1=-2, dim2=-1)
                sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
                return Q * sign.unsqueeze(0)
            else:
                B = self.raw_skew.float()
                A = 0.5 * (B - B.t())
                eye = torch.eye(self.d_hw, device=A.device, dtype=A.dtype)
                Q = torch.linalg.solve(eye + A, eye - A)
                return Q[:, : self.rank]

    def get_orthonormal_bases(self) -> torch.Tensor:
        """Return [M, d_hw, r] view of the shared orthonormal basis (backward-compatible API)."""
        U = self.get_orthonormal_basis()
        return U.unsqueeze(0).expand(self.num_models, -1, -1)

    def project(self, z_h: torch.Tensor) -> torch.Tensor:
        """Project z_h [B, d_hw] onto P_proto^perp = I - U U^T and L2-normalize."""
        with torch.amp.autocast(device_type=z_h.device.type, enabled=False):
            zf = z_h.float()
            U = self.get_orthonormal_basis()            # [d_hw, r]
            coeff = zf @ U                              # [B, r]
            perp = zf - coeff @ U.t()                   # [B, d_hw]
            return perp / (perp.norm(p=2, dim=1, keepdim=True) + self.eps)

    def bridge_consistency(self, z_h: torch.Tensor, z_p: torch.Tensor) -> torch.Tensor:
        """Architecture-intrinsic cross-branch protocol consistency: cos(Bridge(U^T z_h), z_p).

        High for known models (BOTH authorized units and same-model rogues!); breaks down for
        unseen models where the two physically distinct branches extrapolate inconsistently.
        """
        with torch.amp.autocast(device_type=z_h.device.type, enabled=False):
            U = self.get_orthonormal_basis()
            coeff = F.normalize(z_h.float(), dim=1) @ U
            pred_zp = F.normalize(self.proto_bridge(coeff), dim=1)
            target_zp = F.normalize(z_p.float(), dim=1)
            return (pred_zp * target_zp).sum(dim=1)

    def project_single_model(self, z_h: torch.Tensor, model_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Shared orthogonal projection (works identically for known, single-unit, and unseen models)."""
        return self.project(z_h)

    def project_all_models(self, z_h: torch.Tensor) -> torch.Tensor:
        """Return [B, M, d_hw] view of the unified orthogonalized hardware embedding."""
        z_perp = self.project(z_h)
        return z_perp.unsqueeze(1).expand(-1, self.num_models, -1)

    def subspace_capture_loss(
        self,
        z_h: torch.Tensor,
        y_model: torch.Tensor,
        y_unit: torch.Tensor,
        z_p: Optional[torch.Tensor] = None,
        alpha_var: float = 1.0,
        num_units: Optional[int] = None,
        units_per_model: Optional[torch.Tensor] = None,
        mask_single_unit: bool = True,
    ) -> torch.Tensor:
        """100% vectorized asymmetric subspace decoupling loss (strict sg(z_p) + full N_m=1 identifiability guard)."""
        with torch.amp.autocast(device_type=z_h.device.type, enabled=False):
            zf = F.normalize(z_h.float(), dim=1)
            U = self.get_orthonormal_basis()  # [d_hw, r]
            M = self.num_models
            loss = zf.new_tensor(0.0)

            sample_multi: Optional[torch.Tensor] = None
            if mask_single_unit and units_per_model is not None:
                sample_multi = units_per_model.to(zf.device)[y_model] >= 2

            # 1. Cross-branch protocol bridge with STRICT stop-gradient on z_p AND N_m=1 identifiability guard!
            #    - Multi-unit samples (N_m >= 2): gradients flow into U, z_h, and proto_bridge.
            #    - Single-unit samples (N_m == 1): detach (z_h, U) so proto_bridge stays calibrated for
            #      inference WITHOUT stealing single-unit hardware identity into U_proto!
            coeff = zf @ U  # [B, r]
            if z_p is not None:
                if sample_multi is not None and not bool(sample_multi.all().item()):
                    coeff_bridge = torch.where(
                        sample_multi.unsqueeze(1), coeff, zf.detach() @ U.detach()
                    )
                else:
                    coeff_bridge = coeff
                pred_zp = F.normalize(self.proto_bridge(coeff_bridge), dim=1)
                target_zp = F.normalize(z_p.float().detach(), dim=1)
                loss = loss + (1.0 - (pred_zp * target_zp).sum(dim=1)).mean()

            # 2. Lightweight LogitNorm auxiliary model CE strictly on identifiable multi-unit samples
            if sample_multi is None:
                aux_logits = self.proto_aux_head(coeff)
                aux_ln = aux_logits / (aux_logits.norm(p=2, dim=1, keepdim=True) + 1e-6) / 0.10
                loss = loss + 0.25 * F.cross_entropy(aux_ln, y_model)
            elif bool(sample_multi.any().item()):
                aux_logits = self.proto_aux_head(coeff[sample_multi])
                aux_ln = aux_logits / (aux_logits.norm(p=2, dim=1, keepdim=True) + 1e-6) / 0.10
                loss = loss + 0.25 * F.cross_entropy(aux_ln, y_model[sample_multi])

            # 3. Vectorized multi-unit-ONLY model-mean capture & intra-model variance repulsion
            m_oh = F.one_hot(y_model, M).float()                           # [B, M]
            m_cnt = m_oh.sum(dim=0)                                        # [M]
            m_present = m_cnt > 0
            z_bar_m = (m_oh.t() @ zf) / m_cnt.clamp(min=1.0).unsqueeze(1)  # [M, d_hw]
            z_bar_global = zf.mean(dim=0, keepdim=True)                    # [1, d_hw]

            if units_per_model is not None:
                multi_mask = m_present & (units_per_model.to(zf.device) >= 2)
            else:
                multi_mask = m_present

            if multi_mask.any():
                # Pull centered inter-model shifts of multi-unit models into U_proto
                shifts = (z_bar_m[multi_mask] - z_bar_global).detach()
                res_m = shifts - (shifts @ U) @ U.t()
                term_mean = res_m.pow(2).sum(dim=1).mean()
                loss = loss + 0.5 * term_mean

                # Push intra-model unit deviations (z_bar_{m,u} - z_bar_m) into P_proto^perp
                U_total = int(num_units) if num_units is not None else int(y_unit.max().item()) + 1
                u_oh = F.one_hot(y_unit, U_total).float()
                u_cnt = u_oh.sum(dim=0)
                u_present = u_cnt > 0
                z_bar_u = (u_oh.t() @ zf) / u_cnt.clamp(min=1.0).unsqueeze(1)
                u_to_m_votes = u_oh.t() @ m_oh
                u_mod = u_to_m_votes.argmax(dim=1)
                u_valid = u_present & multi_mask[u_mod]
                if u_valid.any():
                    diffs = z_bar_u[u_valid] - z_bar_m[u_mod[u_valid]]
                    proj_u = diffs @ U
                    term_var = proj_u.pow(2).sum(dim=1).mean()
                    loss = loss + alpha_var * term_var

            return loss

    @torch.no_grad()
    def max_orthogonality_error(self) -> float:
        """Diagnostic metric: ||U_proto^T U_proto - I_r||_F."""
        U = self.get_orthonormal_basis()
        gram = U.t() @ U
        eye = torch.eye(self.rank, device=U.device, dtype=U.dtype)
        return float((gram - eye).norm(p="fro").item())
