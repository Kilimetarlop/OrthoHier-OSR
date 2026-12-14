# OrthoHier-OSR: Open-Set Drone Radio-Frequency Identification via Orthogonal Protocol-Hardware Decoupling

Official PyTorch implementation of **OrthoHier-OSR** (*Open-Set Drone Radio-Frequency Identification via Orthogonal Protocol-Hardware Decoupling*).

## Overview

In open low-altitude airspace, passive radio-frequency fingerprint identification (RFFI) confronts two physically distinct unknown threats simultaneously:
1. **Unseen Drone Models** transmitting unfamiliar modulation formats, spectral envelopes, or OFDM symbol periodicities;
2. **Same-Model Rogue Airframes** transmitting the exact communication protocol of an authorized fleet while differing solely in microscopic analog hardware impairments.

**OrthoHier-OSR** resolves authorized unit recognition, same-model rogue rejection, and unseen-model rejection in a single forward pass via:
- **Asymmetric Dual-View Physical Front-End (`src/frontend.py`)**: extracts hopping-invariant macro-protocol views (Welch log-PSD, phase-free STFT magnitude, active-band autocorrelation) and phase-sensitive micro-hardware views (channel-adaptive inter-frame phase quotient `Q[f, t]` and post-onset transients).
- **Identifiability-Guarded Asym-MOSD (`src/models/mosd.py`)**: learns an exact QR-parameterized Stiefel protocol basis with adaptive rank upper bound $r = \min(r_{\max}, \max(M, U_{\mathrm{multi}}))$ and full single-unit ($N_m = 1$) gradient and linear-HSIC masking, coupled with a stop-gradient cross-branch geometric bridge.
- **Dual-Stage Scoring & 2D Empirical-Bayes Calibration (`src/models/sn_hro.py`, `src/models/orthohier_osr.py`)**: fuses bounded row-normalized protocol free energy with bridge consistency for stage-one unseen-model scoring, applies dual-margin Sub-Center ArcFace with top-two soft posterior routing for stage-two rogue scoring, and calibrates thresholds strictly via zero-leakage inner cross-validation.

## Repository Structure

```text
configs/
  default.yaml                  # Canonical hyperparameters (v4.1)
  p2_e1_gate.yaml               # Multi-granularity benchmark overrides
  paths.example.yaml            # Dataset path template (copy to paths.yaml)
src/
  frontend.py                   # Dual-view physical front-end & asymmetric augmentations
  losses.py                     # Dual-margin Sub-Center ArcFace, intra-model SupCon, linear HSIC
  metrics.py                    # Multi-granularity metrics, Strict 3-Way H, unit-cluster bootstrap
  readers.py                    # Five-corpus signal readers with Air 2S fallback & AirID zip stream
  sealed_guard.py               # Read-receipt guard enforcing zero reserved-set leakage
  splits.py                     # Physical-unit and parent-capture grouped 5-fold splits
  engine.py                     # Training, branch-independent gradient clipping, and 2D calibration
  models/
    aph_encoder.py              # GroupNorm + GeM dual-branch encoders
    mosd.py                     # Identifiability-guarded Asym-MOSD & geometric bridge
    sn_hro.py                   # Row-normalized cosine-energy head & Sub-Center ArcFace router
    orthohier_osr.py            # Complete single-forward OrthoHier-OSR architecture
    baselines.py                # 14 comparison baselines (Flat, Model-level, and Cascade families)
scripts/
  p2_e0_build_cache.py          # Build burst-RMS normalized compact I/Q caches with read receipts
  p2_train_eval.py              # Unified 5-fold training and zero-leakage evaluation entrypoint
  p2_eval_cross_and_ds4.py      # Frozen-weight dual-frequency, DRFF-R2->DRFF-R1, and Tampere evaluation
  p2_e6_disentangle_audit.py    # Cross-day HSIC, linear probes, and controlled I/Q injection audit
  p2_e6_airid_disentangle.py    # AirID GENESYS linear I/Q invariance probe
  p2_e10_r3_frozen_audits.py    # Paired HSIC tests, unsaturated brother geometry & unseen-rogue bridge audit
  p2_e11_v43_master_stats.py    # Paired bootstrap, exact 2^12 DIR permutations & cross-corpus minimax rank regret
tests/
  test_invariants.py            # Unit tests for sealed guard, split isolation, and Stiefel orthogonality
```

## Quick Start

```bash
pip install -r requirements.txt
pytest -q
```

1. Copy `configs/paths.example.yaml` to `configs/paths.yaml` and configure local paths to the five public corpora (DRFF-R2, DRFF-R1, DroneRFb-DIR, Tampere UAV RF, and AirID GENESYS).
2. Build onset-aligned compact I/Q caches:
   ```bash
   python scripts/p2_e0_build_cache.py --paths configs/paths.yaml --datasets drff_r2 drff_r1 dronerfb_dir tampere airid
   ```
3. Train and evaluate OrthoHier-OSR (or any of the 14 baselines) on DRFF-R2 across seeds `42, 102, 202`:
   ```bash
   python scripts/p2_train_eval.py --config configs/default.yaml --paths configs/paths.yaml --dataset drff_r2 --method orthohier_osr --seed 42
   ```

## Headline Results (DRFF-R2 Cross-Day 5-Fold × 3 Seeds)

| Method | KnownAcc ↑ | XModErr ↓ | RogueAUC ↑ | UnseenAUC ↑ | RvU ↑ | Strict 3-Way H ↑ | 3-Way F1 ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| CSSR (Flat) | 0.9902 | **0.0000** | 0.8359 | 0.7281 | 0.5621 | 0.0982 | 0.4787 |
| LOSDR (Model) | 0.8693 | 0.0131 | 0.6786 | 0.7527 | 0.6794 | 0.2627 | 0.4827 |
| Naive-Cascade | 0.9608 | 0.0294 | 0.8745 | 0.7214 | 0.6422 | 0.4792 | 0.5588 |
| Matched-Cascade | 0.9673 | 0.0261 | 0.8868 | 0.7652 | 0.6979 | 0.4922 | 0.5923 |
| MC-LateFusion | 0.9641 | 0.0261 | 0.8793 | 0.7731 | 0.6760 | 0.4474 | 0.5840 |
| MC-JointRoute | 0.9902 | 0.0033 | **0.8916** | 0.7652 | 0.6979 | 0.5001 | 0.5857 |
| **OrthoHier-OSR (proposed)** | 0.9902 | 0.0033 | 0.8741 | **0.7821** | **0.7257** | **0.5247** | **0.6035** |

## Citation

```bibtex
@article{yang2026orthohier,
  author  = {Yang, Zijiang and Zhang, Xinbin and Tang, Tiantian and Gui, Guan},
  title   = {Open-Set Drone Radio-Frequency Identification via Orthogonal Protocol-Hardware Decoupling},
  journal = {IEEE Trans. Inf. Forensics Security},
  year    = {2026},
  note    = {Submitted}
}
```
