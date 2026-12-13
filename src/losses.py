"""Collaborative Disentanglement & Multi-Granularity Open-Set Loss Suite for OrthoHier-OSR.

Implements:
  - L_model        : Outer model-level hyperspherical reciprocal ArcFace + open-space bound
  - L_intra_unit   : Model-conditioned intra-model unit ArcFace (denominator STRICTLY
                     restricted to same-model brother units U_{m_i}; single-unit models
                     masked out without degeneration)
  - L_supcon_intra : Intra-model cross-recording supervised contrastive loss
  - L_HSIC         : Normalized Hilbert-Schmidt Independence Criterion between z_p and z_h^perp
  - L_sub          : Subspace capture regularizer aligning U_m with model common-mode mean
                     while penalizing absorption of intra-model unit variance
  - L_open_unit    : Bounded intra-model open-space reciprocal regularization
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def normalized_hsic_loss(
    z_p: torch.Tensor,
    z_h_perp: torch.Tensor,
    kernel: str = "rbf",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Normalized HSIC(Z_p, Z_h^perp) in [0, 1] computed in float32 for numerical stability."""
    with torch.amp.autocast(device_type=z_p.device.type, enabled=False):
        X = z_p.float()
        Y = z_h_perp.float()
        B = X.shape[0]
        if B < 4:
            return X.new_tensor(0.0)

        if kernel == "linear":
            Kx = X @ X.t()
            Ky = Y @ Y.t()
        elif kernel == "rbf":
            dx = torch.cdist(X, X, p=2).pow(2)
            dy = torch.cdist(Y, Y, p=2).pow(2)
            with torch.no_grad():
                sx = torch.median(dx[dx > 0]).clamp(min=1e-4) if (dx > 0).any() else dx.new_tensor(1.0)
                sy = torch.median(dy[dy > 0]).clamp(min=1e-4) if (dy > 0).any() else dy.new_tensor(1.0)
            Kx = torch.exp(-dx / (2.0 * sx))
            Ky = torch.exp(-dy / (2.0 * sy))
        else:
            raise ValueError(f"Unsupported HSIC kernel: {kernel}")

        # Center Gram matrices: K_c = H K H
        Kx_c = Kx - Kx.mean(dim=1, keepdim=True) - Kx.mean(dim=0, keepdim=True) + Kx.mean()
        Ky_c = Ky - Ky.mean(dim=1, keepdim=True) - Ky.mean(dim=0, keepdim=True) + Ky.mean()

        hsic = (Kx_c * Ky_c).sum()
        denom = torch.sqrt((Kx_c * Kx_c).sum().clamp(min=eps) * (Ky_c * Ky_c).sum().clamp(min=eps))
        return (hsic / (denom + eps)).clamp(min=0.0)


def intra_model_supcon_loss(
    z_h_perp: torch.Tensor,
    y_model: torch.Tensor,
    y_unit: torch.Tensor,
    temperature: float = 0.1,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Supervised contrastive loss strictly restricted to same-model brother units."""
    with torch.amp.autocast(device_type=z_h_perp.device.type, enabled=False):
        z = F.normalize(z_h_perp.float(), dim=1)
        B = z.shape[0]
        if B < 2:
            return z.new_tensor(0.0)

        sim = (z @ z.t()) / temperature
        eye = torch.eye(B, device=z.device, dtype=torch.bool)
        same_model = (y_model[:, None] == y_model[None, :]) & (~eye)
        same_unit = (y_unit[:, None] == y_unit[None, :]) & (~eye)
        diff_unit_same_model = same_model & (~same_unit)

        # Anchor valid iff it has >= 1 positive (same unit) AND >= 1 intra-model negative (brother unit)
        valid_anchor = same_unit.any(dim=1) & diff_unit_same_model.any(dim=1)
        if not valid_anchor.any():
            return z.new_tensor(0.0)

        # Mask out cross-model and self pairs from denominator completely!
        logits = sim.masked_fill(~same_model, -1e9)
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        exp_logits = torch.exp(logits) * same_model.float()
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + eps)

        pos_count = same_unit.float().sum(dim=1).clamp(min=1.0)
        mean_log_pos = (log_prob * same_unit.float()).sum(dim=1) / pos_count
        return -mean_log_pos[valid_anchor].mean()


class OrthoHierLoss(nn.Module):
    """Joint multi-granularity disentanglement and open-set training loss."""

    def __init__(
        self,
        lambda_sup: float = 0.2,
        lambda_hsic: float = 0.5,
        lambda_sub: float = 0.3,
        lambda_open: float = 0.1,
        alpha_var: float = 1.0,
        supcon_temp: float = 0.1,
        hsic_kernel: str = "rbf",
        open_margin: float = 0.3,
        use_hsic: bool = True,
        detach_zp_hsic: bool = True,
        mask_single_unit_mosd: bool = True,
        use_sub_reg: bool = True,
        use_intra_denom: bool = True,
    ) -> None:
        super().__init__()
        self.lambda_sup = float(lambda_sup)
        self.lambda_hsic = float(lambda_hsic)
        self.lambda_sub = float(lambda_sub)
        self.lambda_open = float(lambda_open)
        self.alpha_var = float(alpha_var)
        self.supcon_temp = float(supcon_temp)
        self.hsic_kernel = str(hsic_kernel)
        self.open_margin = float(open_margin)
        self.use_hsic = bool(use_hsic)
        self.detach_zp_hsic = bool(detach_zp_hsic)
        self.mask_single_unit_mosd = bool(mask_single_unit_mosd)
        self.use_sub_reg = bool(use_sub_reg)
        self.use_intra_denom = bool(use_intra_denom)

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        y_model: torch.Tensor,
        y_unit: torch.Tensor,
        model_ref: nn.Module,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute total loss and scalar breakdown dict."""
        z_p = outputs["z_p"]
        z_h = outputs["z_h"]
        z_h_perp = outputs["z_h_perp"]

        # 1. Outer model-level hyperspherical reciprocal ArcFace + open-space bound
        l_model, l_model_open = model_ref.head.model_loss(z_p, y_model, open_margin=self.open_margin)

        # 2. Inner model-conditioned intra-model unit loss + unit open-space reciprocal bound
        l_intra, l_open_unit = model_ref.head.unit_loss(
            z_h_perp=z_h_perp,
            y_model=y_model,
            y_unit=y_unit,
            use_intra_denom=self.use_intra_denom,
            open_margin=self.open_margin,
        )

        # 3. Intra-model cross-recording SupCon
        l_sup = intra_model_supcon_loss(
            z_h_perp, y_model=y_model, y_unit=y_unit, temperature=self.supcon_temp
        )

        # 4. Asymmetric Protocol-Hardware statistical independence: HSIC(sg(z_p), z_h^perp)
        #    STRICT stop-gradient on z_p AND N_m >= 2 identifiability mask (never erase single-unit hardware!)
        if self.use_hsic and self.lambda_hsic > 0:
            zp_in = z_p.detach() if self.detach_zp_hsic else z_p
            if (
                self.mask_single_unit_mosd
                and hasattr(model_ref, "head")
                and hasattr(model_ref.head, "units_per_model")
            ):
                sample_multi = model_ref.head.units_per_model.to(z_p.device)[y_model] >= 2
                if int(sample_multi.sum().item()) >= 8:
                    l_hsic = normalized_hsic_loss(
                        zp_in[sample_multi], z_h_perp[sample_multi], kernel=self.hsic_kernel
                    )
                else:
                    l_hsic = z_p.new_tensor(0.0)
            else:
                l_hsic = normalized_hsic_loss(zp_in, z_h_perp, kernel=self.hsic_kernel)
        else:
            l_hsic = z_p.new_tensor(0.0)

        # 5. Subspace capture regularizer (Shared-MOSD bridge or Raw-Bridge control)
        if self.use_sub_reg and self.lambda_sub > 0 and model_ref.use_mosd:
            l_sub = model_ref.mosd.subspace_capture_loss(
                z_h=z_h,
                y_model=y_model,
                y_unit=y_unit,
                z_p=z_p,
                alpha_var=self.alpha_var,
                num_units=model_ref.num_units,
                units_per_model=model_ref.head.units_per_model,
                mask_single_unit=self.mask_single_unit_mosd,
            )
        elif self.use_sub_reg and self.lambda_sub > 0 and getattr(model_ref, "use_raw_bridge", False):
            with torch.amp.autocast(device_type=z_h.device.type, enabled=False):
                zf = F.normalize(z_h.float(), dim=1)
                if self.mask_single_unit_mosd and hasattr(model_ref.head, "units_per_model"):
                    sm = model_ref.head.units_per_model.to(zf.device)[y_model] >= 2
                    zf_in = torch.where(sm.unsqueeze(1), zf, zf.detach())
                else:
                    zf_in = zf
                pred_zp = F.normalize(model_ref.raw_bridge(zf_in), dim=1)
                target_zp = F.normalize(z_p.float().detach(), dim=1)
                l_sub = (1.0 - (pred_zp * target_zp).sum(dim=1)).mean()
        else:
            l_sub = z_p.new_tensor(0.0)

        total = (
            l_model
            + l_intra
            + self.lambda_sup * l_sup
            + self.lambda_hsic * l_hsic
            + self.lambda_sub * l_sub
            + self.lambda_open * (l_model_open + l_open_unit)
        )

        logs = {
            "loss_total": float(total.detach().item()),
            "loss_model": float(l_model.detach().item()),
            "loss_intra_unit": float(l_intra.detach().item()),
            "loss_supcon": float(l_sup.detach().item()),
            "loss_hsic": float(l_hsic.detach().item()),
            "loss_sub": float(l_sub.detach().item()),
            "loss_open": float((l_model_open + l_open_unit).detach().item()),
        }
        return total, logs
