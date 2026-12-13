"""Module 1: Asymmetric Protocol-Hardware Dual-View Encoder (APH-Encoder).

Strictly uses GroupNorm(8) + SiLU + GeM pooling across ALL layers (ZERO BatchNorm,
preventing small-cohort session stat corruption per L-P17-17).
  - ProtocolEncoder E_proto(V_proto) -> z_p in S^{d_p - 1} (~1.55M params)
  - HardwareEncoder E_hw(V_hw)       -> z_h in S^{d_h - 1} (~2.40M params)
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class GeM2d(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(1.0, 6.0)
        x_pos = x.clamp(min=self.eps)
        return x_pos.pow(p).mean(dim=(2, 3)).pow(1.0 / p)


class GeM1d(nn.Module):
    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(1.0, 6.0)
        x_pos = x.clamp(min=self.eps)
        return x_pos.pow(p).mean(dim=2).pow(1.0 / p)


class ResBlock2dGN(nn.Module):
    """Residual 2D Conv block with GroupNorm(8) + SiLU (zero BatchNorm)."""

    def __init__(
        self,
        c_in: int,
        c_out: int,
        stride: int = 1,
        dilation: int = 1,
        gn_groups: int = 8,
    ) -> None:
        super().__init__()
        g = min(gn_groups, c_out)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=dilation, dilation=dilation, bias=False)
        self.gn1 = nn.GroupNorm(g, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, c_out)
        self.act = nn.SiLU(inplace=True)
        self.skip = (
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False), nn.GroupNorm(g, c_out))
            if (c_in != c_out or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(h + self.skip(x))


class ConvBlock1dGN(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 7, stride: int = 2, gn_groups: int = 8) -> None:
        super().__init__()
        g = min(gn_groups, c_out)
        self.net = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=k, stride=stride, padding=k // 2, bias=False),
            nn.GroupNorm(g, c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ProtocolEncoder(nn.Module):
    """Macro protocol encoder E_proto: fuses STFT Log-Mag (2D) + Welch PSD (1D) + Env Acorr (1D)."""

    def __init__(self, d_proto: int = 128, gn_groups: int = 8) -> None:
        super().__init__()
        self.d_proto = int(d_proto)
        # 2D spectrogram branch (phase-free log-magnitude)
        self.spec_net = nn.Sequential(
            ResBlock2dGN(1, 32, stride=1, gn_groups=gn_groups),
            nn.MaxPool2d(2),
            ResBlock2dGN(32, 64, stride=1, gn_groups=gn_groups),
            nn.MaxPool2d(2),
            ResBlock2dGN(64, 128, stride=1, gn_groups=gn_groups),
            nn.MaxPool2d(2),
            ResBlock2dGN(128, 224, stride=1, gn_groups=gn_groups),
        )
        self.spec_pool = GeM2d()

        # 1D wideband Welch log-PSD branch
        self.psd_net = nn.Sequential(
            ConvBlock1dGN(1, 32, k=9, stride=2, gn_groups=gn_groups),
            ConvBlock1dGN(32, 64, k=7, stride=2, gn_groups=gn_groups),
            ConvBlock1dGN(64, 128, k=5, stride=2, gn_groups=gn_groups),
            ConvBlock1dGN(128, 128, k=5, stride=2, gn_groups=gn_groups),
        )
        self.psd_pool = GeM1d()

        # 1D burst envelope temporal autocorrelation branch
        self.acorr_net = nn.Sequential(
            ConvBlock1dGN(1, 32, k=7, stride=2, gn_groups=gn_groups),
            ConvBlock1dGN(32, 64, k=5, stride=2, gn_groups=gn_groups),
            ConvBlock1dGN(64, 64, k=3, stride=2, gn_groups=gn_groups),
        )
        self.acorr_pool = GeM1d()

        in_dim = 224 + 128 + 64
        self.proj = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, d_proto),
        )

    def forward(self, views: Dict[str, torch.Tensor]) -> torch.Tensor:
        h_spec = self.spec_pool(self.spec_net(views["proto_spec"]))
        h_psd = self.psd_pool(self.psd_net(views["proto_psd"]))
        h_ac = self.acorr_pool(self.acorr_net(views["proto_acorr"]))
        h = torch.cat([h_spec, h_psd, h_ac], dim=1)
        return F.normalize(self.proj(h), dim=1)


class HardwareEncoder(nn.Module):
    """Micro hardware encoder E_hw: wide-RF 2D CNN on pq_rc + 1D transient branch (zero BN)."""

    def __init__(self, d_hw: int = 128, gn_groups: int = 8) -> None:
        super().__init__()
        self.d_hw = int(d_hw)
        # Multi-scale stem for pq_rc [B, 2, 96, T]
        self.pq_stem_local = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1, bias=False),
            nn.GroupNorm(gn_groups, 32),
            nn.SiLU(inplace=True),
        )
        self.pq_stem_wide = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(gn_groups, 32),
            nn.SiLU(inplace=True),
        )
        self.pq_net = nn.Sequential(
            ResBlock2dGN(64, 64, stride=1, gn_groups=gn_groups),
            nn.MaxPool2d(2),
            ResBlock2dGN(64, 128, stride=1, gn_groups=gn_groups),
            nn.MaxPool2d(2),
            ResBlock2dGN(128, 192, stride=1, gn_groups=gn_groups),
            nn.MaxPool2d(2),
            ResBlock2dGN(192, 256, stride=1, gn_groups=gn_groups),
        )
        self.pq_pool = GeM2d()

        # Lightweight 1D post-onset transient encoder [B, 5, 2048]
        self.tr_net = nn.Sequential(
            ConvBlock1dGN(5, 32, k=7, stride=2, gn_groups=gn_groups),
            ConvBlock1dGN(32, 64, k=7, stride=2, gn_groups=gn_groups),
            ConvBlock1dGN(64, 128, k=7, stride=2, gn_groups=gn_groups),
            ConvBlock1dGN(128, 128, k=5, stride=2, gn_groups=gn_groups),
            ConvBlock1dGN(128, 128, k=5, stride=2, gn_groups=gn_groups),
        )
        self.tr_pool = GeM1d()

        # Residual gated fusion of steady pq_rc + transient dynamics
        self.gate = nn.Sequential(
            nn.Linear(256 + 128, 256 + 128),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Linear(256 + 128, 256),
            nn.LayerNorm(256),
            nn.SiLU(inplace=True),
            nn.Linear(256, d_hw),
        )

    def forward(self, views: Dict[str, torch.Tensor]) -> torch.Tensor:
        pq = views["hw_pq"]
        s = torch.cat([self.pq_stem_local(pq), self.pq_stem_wide(pq)], dim=1)
        h_pq = self.pq_pool(self.pq_net(s))
        h_tr = self.tr_pool(self.tr_net(views["hw_transient"]))
        h_cat = torch.cat([h_pq, h_tr], dim=1)
        h_fused = h_cat * self.gate(h_cat) + h_cat
        return F.normalize(self.proj(h_fused), dim=1)
