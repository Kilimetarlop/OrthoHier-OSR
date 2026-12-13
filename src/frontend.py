"""Asymmetric Protocol-Hardware Physical Frontend & Safe Physical Augmentations (v2).

Implements:
  - Hopping-Invariant Macro Protocol View V_proto(x) (v2):
      First tracks the active hopping channel center via max-energy band localization
      (eliminating cross-day hopping-channel overfitting discovered in Round 1!), then extracts:
      1) Band-centered Relative Log-PSD (256 bins = 25 MHz around active band)
      2) Band-centered Phase-Free STFT Log-Magnitude (96 bins x 31 frames)
      3) Active-Band Complex Autocorrelation Magnitude |R_xx(tau)| over tau in [0, 64 us]
         (directly exposes model-specific OFDM symbol period 33.3/40.5/53.8 us, 100% invariant
          to CFO, hopping channel, and transmitter hardware I/Q imbalance!)
    + De-hardware augmentation (train-only, preserves original model label, NEVER creates
      synthetic classes per L-P17-24): wide CFO (+/-40 kHz), mild IQ gain/phase jitter
      (+/-0.5 dB, +/-3 deg), mild 3-tap in-band ripple.

  - Micro Hardware Dual-View V_hw(x):
      1) Channel-Adaptive Phase Quotient `pq_rc` (L-P17-11): 512-pt Hann STFT, adaptive
         max-energy 96 contiguous bins, adjacent-frame conjugate-product (cos, sin) phase
         strictly on post-onset burst [512:].
      2) Burst-Onset Transient View (L-P07-09): strictly drops pre-onset [0, 512), uses
         [512, 2560) normalized (I, Q), local instantaneous phase quotient (cos, sin),
         and 1st-order amplitude envelope difference.
    + Safe hardware augmentation (strictly bounded +/-20 kHz CFO per L-P17-06 + mild AWGN).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class APHFrontend(nn.Module):
    """Differentiable GPU/CPU physical signal frontend running in float32 precision."""

    def __init__(
        self,
        sample_rate_hz: float = 100_000_000.0,
        onset_offset: int = 512,
        proto_psd_nfft: int = 1024,
        proto_psd_crop_bins: int = 256,
        proto_stft_nfft: int = 512,
        proto_stft_hop: int = 512,
        proto_stft_freq_bins: int = 96,
        proto_acorr_lags: int = 256,
        proto_cfo_max_hz: float = 40_000.0,
        proto_iq_gain_db: float = 0.5,
        proto_iq_phase_deg: float = 3.0,
        proto_ripple_taps: int = 3,
        proto_ripple_strength: float = 0.04,
        hw_stft_nfft: int = 512,
        hw_stft_hop: int = 512,
        hw_pq_bins: int = 96,
        hw_transient_start: int = 512,
        hw_transient_len: int = 2048,
        hw_cfo_max_hz: float = 20_000.0,
        hw_noise_snr_min_db: float = 15.0,
        hw_noise_snr_max_db: float = 35.0,
        use_asym_aug: bool = True,
    ) -> None:
        super().__init__()
        # Hard guard against L-P17-06: hardware CFO augmentation must NOT exceed +/-20 kHz!
        assert hw_cfo_max_hz <= 20_000.0 + 1e-6, (
            f"L-P17-06 violation: hw_cfo_max_hz={hw_cfo_max_hz} > 20000 Hz destroys unit identity!"
        )
        self.sample_rate_hz = float(sample_rate_hz)
        self.onset_offset = int(onset_offset)
        self.proto_psd_nfft = int(proto_psd_nfft)
        self.proto_psd_crop_bins = int(proto_psd_crop_bins)
        self.proto_stft_nfft = int(proto_stft_nfft)
        self.proto_stft_hop = int(proto_stft_hop)
        self.proto_stft_freq_bins = int(proto_stft_freq_bins)
        self.proto_acorr_lags = int(proto_acorr_lags)
        self.proto_cfo_max_hz = float(proto_cfo_max_hz)
        self.proto_iq_gain_db = float(proto_iq_gain_db)
        self.proto_iq_phase_deg = float(proto_iq_phase_deg)
        self.proto_ripple_taps = int(proto_ripple_taps)
        self.proto_ripple_strength = float(proto_ripple_strength)

        self.hw_stft_nfft = int(hw_stft_nfft)
        self.hw_stft_hop = int(hw_stft_hop)
        self.hw_pq_bins = int(hw_pq_bins)
        self.hw_transient_start = int(hw_transient_start)
        self.hw_transient_len = int(hw_transient_len)
        self.hw_cfo_max_hz = float(hw_cfo_max_hz)
        self.hw_noise_snr_min_db = float(hw_noise_snr_min_db)
        self.hw_noise_snr_max_db = float(hw_noise_snr_max_db)
        self.use_asym_aug = bool(use_asym_aug)

        self.register_buffer("hann_psd", torch.hann_window(self.proto_psd_nfft), persistent=False)
        self.register_buffer("hann_proto", torch.hann_window(self.proto_stft_nfft), persistent=False)
        self.register_buffer("hann_hw", torch.hann_window(self.hw_stft_nfft), persistent=False)

    @staticmethod
    def _to_complex(x: torch.Tensor) -> torch.Tensor:
        if torch.is_complex(x):
            return x.to(torch.complex64)
        if x.ndim == 3 and x.shape[-1] == 2:
            xf = x.float()
            return torch.complex(xf[..., 0], xf[..., 1])
        if x.ndim == 3 and x.shape[1] == 2:
            xf = x.float()
            return torch.complex(xf[:, 0], xf[:, 1])
        raise ValueError(f"Expected complex [B, L] or real [B, L, 2]/[B, 2, L], got {tuple(x.shape)}")

    @staticmethod
    def _locate_active_band(S_shifted: torch.Tensor, n_bins: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Locate max-energy contiguous `n_bins` band in fftshifted STFT [B, nfft, T]."""
        nfft = S_shifted.shape[1]
        P_freq = S_shifted.abs().pow(2).mean(dim=2, keepdim=True).transpose(1, 2)  # [B, 1, nfft]
        E = F.avg_pool1d(
            P_freq,
            kernel_size=n_bins + 1,
            stride=1,
            padding=n_bins // 2,
            count_include_pad=False,
        )[:, 0]
        center = E.argmax(dim=1)
        lo = (center - n_bins // 2).clamp(0, nfft - n_bins)
        return lo, center

    def augment_protocol(self, x: torch.Tensor) -> torch.Tensor:
        """De-hardware augmentation for protocol branch ONLY (preserves true model label)."""
        B, L = x.shape
        dev = x.device
        # 1. Wide random CFO in [-proto_cfo_max_hz, +proto_cfo_max_hz]
        df = (torch.rand(B, 1, device=dev) * 2.0 - 1.0) * (self.proto_cfo_max_hz / self.sample_rate_hz)
        t_idx = torch.arange(L, device=dev, dtype=torch.float32)[None, :]
        phase = 2.0 * math.pi * df * t_idx
        x = x * torch.complex(torch.cos(phase), torch.sin(phase))

        # 2. Mild random I/Q gain & phase jitter (canonical RF model y = alpha*x + beta*x^*)
        g_db = (torch.rand(B, 1, device=dev) * 2.0 - 1.0) * self.proto_iq_gain_db
        g_lin = torch.pow(10.0, g_db / 20.0)
        eps_g = (g_lin - 1.0) / (g_lin + 1.0)
        phi = (torch.rand(B, 1, device=dev) * 2.0 - 1.0) * (self.proto_iq_phase_deg * math.pi / 180.0)
        c_half, s_half = torch.cos(0.5 * phi), torch.sin(0.5 * phi)
        alpha = torch.complex(c_half, eps_g * s_half)
        beta = torch.complex(eps_g * c_half, -s_half)
        x = alpha * x + beta * x.conj()

        # 3. Mild random 3-tap linear in-band channel ripple
        if self.proto_ripple_taps >= 2 and self.proto_ripple_strength > 0:
            h = torch.zeros(B, L, dtype=torch.complex64, device=dev)
            h[:, 0] = 1.0 + 0.0j
            for k in range(1, self.proto_ripple_taps):
                amp = torch.rand(B, device=dev) * (self.proto_ripple_strength / k)
                ang = torch.rand(B, device=dev) * (2.0 * math.pi)
                h[:, k] = torch.complex(amp * torch.cos(ang), amp * torch.sin(ang))
            x = torch.fft.ifft(torch.fft.fft(x, dim=1) * torch.fft.fft(h, dim=1), dim=1)
        return x

    def augment_hardware(self, x: torch.Tensor) -> torch.Tensor:
        """Safe hardware augmentation: strictly <= +/-20 kHz CFO + mild complex AWGN."""
        B, L = x.shape
        dev = x.device
        df = (torch.rand(B, 1, device=dev) * 2.0 - 1.0) * (self.hw_cfo_max_hz / self.sample_rate_hz)
        t_idx = torch.arange(L, device=dev, dtype=torch.float32)[None, :]
        phase = 2.0 * math.pi * df * t_idx
        x = x * torch.complex(torch.cos(phase), torch.sin(phase))

        snr_db = torch.rand(B, 1, device=dev) * (self.hw_noise_snr_max_db - self.hw_noise_snr_min_db) + self.hw_noise_snr_min_db
        snr_lin = torch.pow(10.0, snr_db / 10.0)
        sig_pow = x.abs().pow(2).mean(dim=1, keepdim=True) + 1e-12
        noise_std = torch.sqrt(sig_pow / (2.0 * snr_lin))
        noise = torch.complex(torch.randn(B, L, device=dev), torch.randn(B, L, device=dev)) * noise_std
        apply_mask = (torch.rand(B, 1, device=dev) < 0.5).to(x.real.dtype)
        x = x + apply_mask * noise
        return x

    def extract_protocol_views(self, x_iq: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute Hopping-Invariant Macro Protocol Views V_proto(x):
        1) Band-centered relative Log-PSD [B, 1, 256]
        2) Band-centered phase-free STFT Log-Mag [B, 1, 96, T]
        3) Active-band complex autocorrelation magnitude |R_xx(tau)| [B, 1, 256] (0..64 us)
        """
        x = x_iq[:, self.onset_offset :] if x_iq.shape[1] > self.onset_offset + self.proto_psd_nfft else x_iq
        x = x - x.mean(dim=1, keepdim=True)
        x = x / (x.abs().pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-8)
        B, L = x.shape
        dev = x.device

        # 1. Band-centered STFT Log-Magnitude (hopping-invariant, phase-free!)
        S_p = torch.stft(
            x,
            n_fft=self.proto_stft_nfft,
            hop_length=self.proto_stft_hop,
            window=self.hann_proto.to(dev),
            center=False,
            return_complex=True,
        )
        S_p = torch.fft.fftshift(S_p, dim=1)  # [B, 512, T]
        lo_p, center_p = self._locate_active_band(S_p, self.proto_stft_freq_bins)
        idx_p = lo_p[:, None] + torch.arange(self.proto_stft_freq_bins, device=dev)[None, :]
        S_band = torch.gather(S_p, 1, idx_p[:, :, None].expand(-1, -1, S_p.shape[2]))
        P_band = torch.log(S_band.abs().pow(2) + 1e-10)
        P_band = (P_band - P_band.mean(dim=(1, 2), keepdim=True)) / (P_band.std(dim=(1, 2), keepdim=True) + 1e-6)
        proto_spec = P_band.unsqueeze(1)  # [B, 1, 96, T]

        # 2. Band-centered Relative Welch Log-PSD (256 bins = 25 MHz around active band center)
        S_w = torch.stft(
            x,
            n_fft=self.proto_psd_nfft,
            hop_length=self.proto_psd_nfft // 2,
            window=self.hann_psd.to(dev),
            center=False,
            return_complex=True,
        )
        psd_full = torch.log(torch.fft.fftshift(S_w, dim=1).abs().pow(2).mean(dim=2) + 1e-10)  # [B, 1024]
        center_w = (center_p * (self.proto_psd_nfft // self.proto_stft_nfft)).clamp(0, self.proto_psd_nfft - 1)
        lo_w = (center_w - self.proto_psd_crop_bins // 2).clamp(0, self.proto_psd_nfft - self.proto_psd_crop_bins)
        idx_w = lo_w[:, None] + torch.arange(self.proto_psd_crop_bins, device=dev)[None, :]
        psd_rel = torch.gather(psd_full, 1, idx_w)
        psd_rel = (psd_rel - psd_rel.mean(dim=1, keepdim=True)) / (psd_rel.std(dim=1, keepdim=True) + 1e-6)
        proto_psd = psd_rel.unsqueeze(1)  # [B, 1, 256]

        # 3. Active-Band Complex Autocorrelation Magnitude |R_xx(tau)| over 0..64 us (OFDM symbol-length fingerprint!)
        #    Band-pass filter in FFT domain strictly around the active hopping band -> CFO & hopping invariant!
        n_fft_ac = 1 << int(math.ceil(math.log2(2 * L)))
        X_f = torch.fft.fftshift(torch.fft.fft(x, n=n_fft_ac, dim=1), dim=1)
        f_idx = torch.arange(n_fft_ac, device=dev)[None, :]
        scale_f = n_fft_ac / float(self.proto_stft_nfft)
        lo_f = (lo_p.float() * scale_f).unsqueeze(1)
        hi_f = ((lo_p + self.proto_stft_freq_bins).float() * scale_f).unsqueeze(1)
        bp_mask = ((f_idx >= lo_f) & (f_idx < hi_f)).float()
        X_bp = torch.fft.ifftshift(X_f * bp_mask, dim=1)
        ac_full = torch.fft.ifft(X_bp.abs().pow(2), dim=1).abs()  # |R_xx(tau)|
        # Normalize by R_xx(0) and pool 0..6400 samples (0..64 us @ 100 MS/s) into 256 bins (0.25 us resolution)
        max_lag = min(6400, ac_full.shape[1])
        stride_lag = max(1, max_lag // self.proto_acorr_lags)
        usable = stride_lag * self.proto_acorr_lags
        ac_norm = ac_full[:, :usable] / (ac_full[:, :1] + 1e-8)
        # Max-pool over 0.25 us bins preserves sharp OFDM CP correlation peaks at 33.3 / 40.5 / 53.8 us!
        ac_pooled = ac_norm.view(B, self.proto_acorr_lags, stride_lag).max(dim=2).values
        ac_log = torch.log1p(10.0 * ac_pooled)
        ac_log = (ac_log - ac_log.mean(dim=1, keepdim=True)) / (ac_log.std(dim=1, keepdim=True) + 1e-6)
        proto_acorr = ac_log.unsqueeze(1)  # [B, 1, 256]

        return {
            "proto_psd": proto_psd,
            "proto_spec": proto_spec,
            "proto_acorr": proto_acorr,
        }

    def extract_hardware_views(self, x_iq: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute Micro Hardware Dual-Views V_hw(x): adaptive pq_rc (96-bin) + post-onset transient."""
        x_act = x_iq[:, self.onset_offset :] if x_iq.shape[1] > self.onset_offset + self.hw_stft_nfft * 2 else x_iq
        x_act = x_act - x_act.mean(dim=1, keepdim=True)
        x_act = x_act / (x_act.abs().pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-8)

        S = torch.stft(
            x_act,
            n_fft=self.hw_stft_nfft,
            hop_length=self.hw_stft_hop,
            window=self.hann_hw.to(x_act.device),
            center=False,
            return_complex=True,
        )
        S = torch.fft.fftshift(S, dim=1)
        lo, _ = self._locate_active_band(S, self.hw_pq_bins)
        freq_idx = lo[:, None] + torch.arange(self.hw_pq_bins, device=x_act.device)[None, :]
        S_band = torch.gather(S, 1, freq_idx[:, :, None].expand(-1, -1, S.shape[2]))

        q = S_band[:, :, 1:] * S_band[:, :, :-1].conj()
        ph = torch.angle(q)
        hw_pq = torch.stack([torch.cos(ph), torch.sin(ph)], dim=1)  # [B, 2, 96, T-1]

        s0 = self.hw_transient_start if x_iq.shape[1] >= self.hw_transient_start + self.hw_transient_len else 0
        x_tr = x_iq[:, s0 : s0 + self.hw_transient_len]
        x_tr = x_tr - x_tr.mean(dim=1, keepdim=True)
        x_tr = x_tr / (x_tr.abs().pow(2).mean(dim=1, keepdim=True).sqrt() + 1e-8)

        tr_q = x_tr[:, 1:] * x_tr[:, :-1].conj()
        tr_ph = torch.angle(tr_q)
        tr_cos = F.pad(torch.cos(tr_ph), (1, 0))
        tr_sin = F.pad(torch.sin(tr_ph), (1, 0))
        tr_amp = x_tr.abs()
        tr_damp = F.pad(tr_amp[:, 1:] - tr_amp[:, :-1], (1, 0))
        tr_damp = tr_damp / (tr_damp.std(dim=1, keepdim=True) + 1e-6)
        hw_transient = torch.stack([x_tr.real, x_tr.imag, tr_cos, tr_sin, tr_damp], dim=1)  # [B, 5, 2048]

        return {
            "hw_pq": hw_pq,
            "hw_transient": hw_transient,
        }

    def forward(
        self,
        x_iq: torch.Tensor,
        apply_aug: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute all protocol and hardware physical views in exact float32 precision."""
        do_aug = self.training if apply_aug is None else bool(apply_aug)
        with torch.amp.autocast(device_type=x_iq.device.type, enabled=False):
            x_c = self._to_complex(x_iq)
            if do_aug:
                if self.use_asym_aug:
                    x_proto = self.augment_protocol(x_c)
                    x_hw = self.augment_hardware(x_c)
                else:
                    x_shared = self.augment_hardware(x_c)
                    x_proto = x_shared
                    x_hw = x_shared
            else:
                x_proto = x_c
                x_hw = x_c

            out = self.extract_protocol_views(x_proto)
            out.update(self.extract_hardware_views(x_hw))
        return out
