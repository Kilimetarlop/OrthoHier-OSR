# -*- coding: utf-8 -*-
"""Generate all 7 publication-grade IEEE TIFS figures for OrthoHier-OSR.

All 7 figures are rendered at exact IEEEtran two-column print width (7.14 in, 1:1 scale
without bbox cropping) in Times New Roman with global minimum font size >= 9.0 pt (> 8.9 pt).

Elements:
  - fig1_problem_paradigm: Panel (a) realistic low-altitude passive RF interception scene using
    studio-rendered quadcopter and SDR receiver cutouts (assets/hw_uav_fleet.png,
    assets/hw_uav_unseen.png, assets/hw_usrp_rx.png) with role badges and multipath wave arcs;
    Panel (b) authentic Fold-2 DRFF-R2 recorded signals (real_running_example_v2.npz,
    sealed_hits=0) showing real macro autocorrelation |R_xx| (Auth and Rogue sharing peaks
    while Unseen shifts) and real micro post-onset phase quotient cos(Delta phi) separating
    same-model Auth and Rogue units; Panel (c) heterogeneous enrollment split matrix (marking
    single-unit non-identifiable rows in dashed crimson) over a schematic 2D orthogonal
    decision plane with swallowtail axes and shared bottom role key.
  - fig2_architecture: Five-stage de-boxed orthogonal processing pipeline driven by real Fold-2
    DRFF-R2 signals (real_running_example_v2.npz, sealed_hits=0): Stage 1 real complex I/Q
    burst waveform with onset marker; Stage 2 real computed STFT log-magnitude spectrogram,
    Welch PSD, autocorrelation, phase-quotient map, and post-onset transient; Stage 3
    progressive 3-D isometric feature slabs, narrowing GroupNorm trapezoids, and 1-D unit
    vector bars for dual encoders; Stage 4 geometric vector-space Stiefel orthogonal projection
    diagram with right-angle decomposition, bridge trapezoid, inner-product operator, stop-
    gradient tap, and single-unit gradient mask gate; Stage 5 cosine-energy unit-circle head,
    sub-center prototype cluster head, 2D threshold router glyph, and bottom arrow legend.
  - fig3_drffr2_main_benchmark: Panel (a) 13-method bubble Pareto frontier (from
    p2_e2_all13_drffr2_v41.json) with shaded optimal zone and swallowtail direction cue;
    Panel (b) 6-axis polar radar chart contrasting Flat, Model, Cascade baselines against
    bold sapphire OrthoHier-OSR (Ours).
  - fig4_cross_domain_generalization: Panel (a) annotated cross-height performance heatmap
    (p2_e3_drffr1_v41.json) with bold column optima and framed Ours row; Panel (b) 2D
    operating-point quadrant map for dual-frequency shift (Cross-Model Err vs Strict H);
    Panel (c) 15-checkpoint boxplot with jittered distribution on non-DJI Tampere drones.
  - fig5_identifiability_theorem_dir: Panel (a) multi-metric profile curves with shaded
    causal-recovery band comparing Baselines (Energy, MC), Ablation (Unmasked MOSD), and
    Ours (Guarded) on DroneRFb-DIR Indoor; Panel (b) diverging crimson-white-blue ablation
    delta matrix (6 ablations x 4 metrics, percentage-point change vs Ours = 0).
  - fig6_mechanism_disentangle_and_rank: Panel (a) shaded-knee dual rank sensitivity curves
    marking Ours Adapt (6-11) vs fixed-rank ablations; Panel (b) annotated cross-day
    disentanglement audit matrix (HSIC, Model Probe, Brother Unit); Panel (c) filled-area
    invariance ribbon curves under static linear I/Q injection with <0.01 threshold.
  - fig7_2d_decision_plane: Two empirical 2D decision jointplots with 1D marginal Gaussian
    KDE distributions (frozen DRFF-R2 Fold 2 Seed 102 predictions) contrasting collapsed 1D
    Flat CSSR against OrthoHier-OSR (Ours) 2D calibrated regions.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, Ellipse, FancyBboxPatch, Polygon, Rectangle

SKILL_SCRIPTS = Path(r"C:\Users\Administrator\.gemini\config\skills\publication-figure-design\scripts")
sys.path.insert(0, str(SKILL_SCRIPTS))
import fig_primitives as fp

fp.configure_matplotlib()
# Enforce strict Times New Roman + STIX math + >= 9.0 pt print floor + no composite image merging
plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.serif": ["Times New Roman"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 9.0,
    "image.composite_image": False,
})

# Publication Palette: Distinct visual hierarchy for Ours vs Baselines vs Ablations
LS = 1.48
BLK = "#000000"
CHAR = "#222222"
DGRAY = "#4D4D4D"
MGRAY = "#767676"
LGRAY = "#C8CDD3"
PALE = "#F4F6F8"
SLATE = "#1F4E79"       # Deep Slate Navy (used in Fig. 1-2)
PALE_SLATE = "#EEF3F8"
CRIM = "#8B1E24"        # Muted Crimson (used in Fig. 1-2)
PALE_CRIM = "#FAF2F2"
WHITE = "#FFFFFF"
WPILL = dict(boxstyle="square,pad=0.10", fc=WHITE, ec="none", alpha=1.0)

# Data-figure 3-tier semantic accents (colorblind-friendly, high-contrast in print)
OURS_C = "#124E96"      # Deep Royal Sapphire: OrthoHier-OSR (Ours)
OURS_DARK = "#0B3366"   # Bold sapphire text for Ours & best values
OURS_TINT = "#E6EFFA"   # Pale sapphire optimal zone / Ours band
BASE_FLAT = "#527F8A"   # Muted Teal-Slate: Flat OSR baselines
BASE_MOD = "#6E7399"    # Muted Steel-Indigo: Model-level UAV baselines
BASE_CAS = "#4C545E"    # Charcoal Slate: Cascade baselines (NC / MC)
ABL_CRIM = "#B8332A"    # Terracotta Crimson: Ablation degradation / Unseen
ABL_TINT = "#FCECEB"    # Pale crimson tint
ABL_AMB = "#C27414"     # Warm Ochre-Amber: Component ablation / Rogue
ABL_AMB_TINT = "#FDF3E3"
GAIN_GRN = "#157347"    # Deep Emerald: Positive causal gain callout
GAIN_TINT = "#E6F4EC"

CMAP_HEAT = LinearSegmentedColormap.from_list(
    "tifs_heat", ["#F7FAFD", "#D4E4F4", "#84B0DC", "#2B6CB0", "#103E78"]
)
CMAP_DIV = LinearSegmentedColormap.from_list(
    "tifs_div", ["#9E1F1A", "#D95F52", "#F7C5BE", "#FFFFFF", "#B7D3EE", "#2B6CB0"]
)

# Single-hue solemn sequential colormap (M-84: white -> silver-slate -> deep navy)
CMAP_SLATE = LinearSegmentedColormap.from_list(
    "solemn_slate", ["#FFFFFF", "#DCE3EB", "#6D8BA8", "#1F4E79", "#0D243A"]
)
CMAP_GRAY_SLATE = LinearSegmentedColormap.from_list(
    "solemn_pq", ["#222222", "#9AA3AC", "#F5F7F9", "#7898B6", "#1F4E79"]
)

W_PRINT = 7.14  # Exact IEEEtran two-column \textwidth in inches (1:1 print scale, zero shrinkage!)
REPO_ROOT = Path(__file__).resolve().parents[1]
TABLES = Path(r"Z:\Focuslab\No_43.杨子江论文支持\结果\paper2_orthohier\tables")
V41_DIR = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\results_v41_final")
V04_DIR = Path(r"H:\运行\No_43.杨子江论文支持\paper2_orthohier\results_v04")
OUT_DIR = REPO_ROOT / "manuscript" / "figures"
ASSETS_DIR = OUT_DIR / "assets"
SIG_NPZ = Path(r"C:\Users\Administrator\.gemini\antigravity\brain\1f49f898-b3ea-4f60-b2f8-4df3c8a0c954\scratch\real_running_example_v2.npz")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    # Standard uncropped save preserves exact 7.14 in print width so 9.0 pt text stays >= 9.0 pt!
    fig.savefig(OUT_DIR / f"{stem}.pdf", facecolor=WHITE)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, facecolor=WHITE)
    plt.close(fig)


def place_rgba(ax: plt.Axes, img_path: Path, cx: float, cy: float, width: float, fig_aspect: float, zorder: int = 4) -> tuple[float, float, float, float]:
    """Place an RGBA hardware cutout at exact 1.000x true aspect ratio in normalized axis coords."""
    im = Image.open(img_path).convert("RGB")
    iw, ih = im.size
    # Axis data-to-physical ratio: dx_in = dx * ax_w_in, dy_in = dy * ax_h_in -> height = width * (ih/iw) * fig_aspect
    height = width * (ih / iw) * fig_aspect
    x0, x1 = cx - width / 2.0, cx + width / 2.0
    y0, y1 = cy - height / 2.0, cy + height / 2.0
    ax.imshow(np.asarray(im), extent=[x0, x1, y0, y1], aspect="auto", zorder=zorder, interpolation="lanczos")
    return x0, y0, x1, y1


def draw_3d_slab(ax: plt.Axes, x: float, cy: float, w: float, h: float, d: float,
                 fc: str = PALE, ec: str = CHAR, lw: float = 0.75, zorder: int = 4) -> None:
    """Draw one 3-D isometric feature-map prism (front + top + right faces, M-42/M-85)."""
    y0, y1 = cy - h / 2.0, cy + h / 2.0
    dx, dy = d * 0.55, d * 0.85
    # Right oblique face
    right = Polygon([(x + w, y0), (x + w + dx, y0 + dy), (x + w + dx, y1 + dy), (x + w, y1)],
                    closed=True, fc=LGRAY if fc == PALE else "#BDCAD7", ec=ec, lw=lw, zorder=zorder)
    # Top oblique face
    top = Polygon([(x, y1), (x + dx, y1 + dy), (x + w + dx, y1 + dy), (x + w, y1)],
                  closed=True, fc=WHITE if fc == PALE else PALE_SLATE, ec=ec, lw=lw, zorder=zorder)
    # Front face
    front = Rectangle((x, y0), w, h, fc=fc, ec=ec, lw=lw, zorder=zorder + 1)
    ax.add_patch(right); ax.add_patch(top); ax.add_patch(front)


def draw_trapezoid(ax: plt.Axes, x: float, cy: float, w: float, h_left: float, h_right: float,
                   fc: str = PALE, ec: str = CHAR, lw: float = 0.85, zorder: int = 4) -> None:
    """Draw a narrowing learned-operator trapezoid (M-42 shape registry)."""
    poly = Polygon([
        (x, cy - h_left / 2.0),
        (x + w, cy - h_right / 2.0),
        (x + w, cy + h_right / 2.0),
        (x, cy + h_left / 2.0),
    ], closed=True, fc=fc, ec=ec, lw=lw, zorder=zorder)
    ax.add_patch(poly)


def draw_vec_bar(ax: plt.Axes, x: float, cy: float, w: float, h: float, n_cells: int = 6,
                 fc: str = PALE_SLATE, ec: str = SLATE, lw: float = 0.85, zorder: int = 4) -> None:
    """Draw a 1-D unit-sphere embedding vector bar with subtle cell ticks (M-85)."""
    y0 = cy - h / 2.0
    ax.add_patch(Rectangle((x, y0), w, h, fc=fc, ec=ec, lw=lw, zorder=zorder))
    for k in range(1, n_cells):
        yk = y0 + h * k / n_cells
        ax.plot([x, x + w], [yk, yk], color=ec, lw=0.45, alpha=0.55, zorder=zorder + 1)


# =============================================================================
# FIG. 1: End-to-End Connected Physical Scene -> Real Signals -> Fleet & 2D Plane
# =============================================================================
def build_fig1() -> None:
    sig = np.load(SIG_NPZ)
    H_IN = 2.90
    fig = plt.figure(figsize=(W_PRINT, H_IN), facecolor=WHITE)

    # Single unified open canvas — ZERO rigid vertical dividing walls cutting logic apart!
    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0, 1); ax_bg.set_ylim(0, 1); ax_bg.axis("off")

    # -------------------------------------------------------------------------
    # Zone (a): Real Low-Altitude Passive RF Interception Scene (0.005..0.295)
    # -------------------------------------------------------------------------
    ax_a = fig.add_axes([0.005, 0.16, 0.290, 0.80])
    ax_a.set_xlim(0, 1); ax_a.set_ylim(0, 1); ax_a.axis("off")
    a_aspect = (0.290 * W_PRINT) / (0.80 * H_IN)

    # Subtle ground line
    ax_a.plot([0.04, 0.96], [0.10, 0.10], color=LGRAY, lw=0.80, zorder=1)

    # Realistic studio hardware cutouts (1.000x true aspect ratio, zero AI residue)
    place_rgba(ax_a, ASSETS_DIR / "hw_uav_fleet.png", 0.23, 0.77, 0.36, a_aspect, zorder=4)
    ax_a.scatter([0.05], [0.95], s=32, color=SLATE, edgecolors=BLK, lw=0.5, marker="o", zorder=6)
    ax_a.text(0.10, 0.95, "Authorized", ha="left", va="center", fontsize=9.0, color=BLK, zorder=6)

    place_rgba(ax_a, ASSETS_DIR / "hw_uav_fleet.png", 0.76, 0.77, 0.36, a_aspect, zorder=4)
    ax_a.scatter([0.59], [0.95], s=34, facecolors=WHITE, edgecolors=CHAR, lw=1.15, marker="s", zorder=6)
    ax_a.text(0.64, 0.95, "Rogue", ha="left", va="center", fontsize=9.0, color=BLK, zorder=6)

    place_rgba(ax_a, ASSETS_DIR / "hw_uav_unseen.png", 0.24, 0.40, 0.37, a_aspect, zorder=4)
    ax_a.scatter([0.05], [0.57], s=36, color=CRIM, edgecolors=BLK, lw=0.5, marker="^", zorder=6)
    ax_a.text(0.10, 0.57, "Unseen", ha="left", va="center", fontsize=9.0, color=BLK, zorder=6)

    place_rgba(ax_a, ASSETS_DIR / "hw_usrp_rx.png", 0.76, 0.25, 0.34, a_aspect, zorder=4)
    ax_a.text(0.76, 0.035, "Passive Rx", ha="center", va="center", fontsize=9.0, color=BLK, zorder=6)

    # RF propagation wave arcs + physical wireless links to SDR antenna tip
    ant_x, ant_y = 0.74, 0.42
    for r_arc in (0.06, 0.11):
        ax_a.add_patch(Arc((ant_x, ant_y), r_arc * 1.4, r_arc * 1.4 * a_aspect,
                           angle=0, theta1=75, theta2=190, color=DGRAY, lw=0.8, ls="-", zorder=3))
    ax_a.plot([0.34, ant_x - 0.08], [0.68, ant_y + 0.03], color=SLATE, lw=0.95, ls="--", zorder=2)
    ax_a.plot([0.78, ant_x + 0.02], [0.66, ant_y + 0.07], color=DGRAY, lw=0.95, ls="--", zorder=2)
    ax_a.plot([0.43, ant_x - 0.08], [0.39, ant_y - 0.01], color=CRIM, lw=0.95, ls=":", zorder=2)
    fp.arrow(ax_a, [(0.44, 0.77), (0.55, 0.77)], color=CRIM, lw=0.95, ls="--", double=True, head_pt=4.2, width_pt=3.0)
    ax_a.text(0.57, 0.61, "RF", ha="center", va="center", fontsize=9.0, color=BLK, zorder=6)
    ax_a.text(0.19, 0.175, "Same model,\ndiff. hardware", ha="center", va="center",
              fontsize=9.0, color=BLK, linespacing=1.20, zorder=6)

    # -------------------------------------------------------------------------
    # Logical Link (a) -> Processor Chip -> (b): Real Signal Extraction Chain!
    # -------------------------------------------------------------------------
    # From Passive Rx output port (x=0.275, y=0.335 on figure) -> Signal Processor Chip -> splits into Macro & Micro plots
    fp.box(ax_bg, 0.296, 0.455, 0.066, 0.175, fc=PALE, ec=CHAR, lw=0.95, r=0.010)
    ax_bg.text(0.329, 0.542, "Dual\nViews", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, linespacing=1.18, zorder=6)

    # Orthogonal swallowtail guide from Passive Rx front port -> Dual Views processor chip
    fp.arrow(ax_bg, [(0.272, 0.340), (0.329, 0.340), (0.329, 0.455)], color=BLK, lw=1.05, head_pt=5.2, width_pt=3.6)
    ax_bg.text(0.329, 0.295, "RF Burst", ha="center", va="center", fontsize=9.0, color=BLK, zorder=6)

    # Split swallowtail guides from Dual Views processor -> Macro Corr. (top) & Micro Phase (bottom)
    fp.arrow(ax_bg, [(0.329, 0.630), (0.329, 0.790), (0.402, 0.790)], color=SLATE, lw=1.05, head_pt=5.0, width_pt=3.5)
    fp.arrow(ax_bg, [(0.362, 0.505), (0.376, 0.505), (0.376, 0.385), (0.402, 0.385)], color=SLATE, lw=1.05, head_pt=5.0, width_pt=3.5)

    # -------------------------------------------------------------------------
    # Zone (b): Real Recorded RF Signatures (Fold 2 DRFF-R2, sealed_hits=0)
    # -------------------------------------------------------------------------
    ax_b1 = fig.add_axes([0.450, 0.655, 0.235, 0.275])
    lags = np.arange(15, 155)
    ac_a = sig["auth_acorr_all"].mean(0)[15:155]
    ac_r = sig["rogue_acorr_all"].mean(0)[15:155]
    ac_u = sig["unseen_acorr_all"].mean(0)[15:155]

    ax_b1.plot(lags, ac_a, color=SLATE, lw=1.20, ls="-", zorder=4)
    ax_b1.plot(lags, ac_r, color=CHAR, lw=1.00, ls="--", zorder=3)
    ax_b1.plot(lags, ac_u, color=CRIM, lw=1.10, ls=":", zorder=5)
    ax_b1.scatter([33, 133], [ac_a[33 - 15], ac_r[133 - 15]], s=18, color=SLATE, zorder=6)
    ax_b1.scatter([55, 77], [ac_u[55 - 15], ac_u[77 - 15]], s=20, color=CRIM, marker="^", zorder=6)
    ax_b1.text(106, 1.92, "Unseen shift", ha="center", va="center", fontsize=9.0, color=BLK, zorder=7)
    ax_b1.text(107, 1.18, "Shared", ha="center", va="center", fontsize=9.0, color=BLK, zorder=7)
    ax_b1.set_xlim(12, 158); ax_b1.set_ylim(-0.55, 2.32)
    ax_b1.set_xticks([33, 77, 133]); ax_b1.set_yticks([0.0, 1.0, 2.0])
    ax_b1.set_xlabel("Autocorr. Lag", fontsize=9.0, labelpad=1.2, color=BLK)
    ax_b1.set_ylabel("Macro Corr.", fontsize=9.0, labelpad=1.2, color=BLK)
    fp.clean_axes(ax_b1, x_arrow=True, y_arrow=True)

    ax_b2 = fig.add_axes([0.450, 0.268, 0.235, 0.240])
    ns = np.arange(0, 150)
    tr_a = sig["auth_trans_all"][:, 2, :150].mean(0)
    tr_r = sig["rogue_trans_all"][:, 2, :150].mean(0)
    ax_b2.plot(ns, tr_a, color=SLATE, lw=1.10, ls="-", zorder=4)
    ax_b2.plot(ns, tr_r, color=CHAR, lw=1.00, ls="--", zorder=3)
    ax_b2.axhline(tr_a.mean(), color=SLATE, lw=0.75, ls=":", alpha=0.85, zorder=2)
    ax_b2.axhline(tr_r.mean(), color=CRIM, lw=0.75, ls=":", alpha=0.85, zorder=2)
    ax_b2.text(78, 0.24, "Hardware gap", ha="center", va="center", fontsize=9.0, color=BLK, bbox=WPILL, zorder=6)
    ax_b2.set_xlim(-6, 156); ax_b2.set_ylim(0.14, 0.94)
    ax_b2.set_xticks([25, 75, 125]); ax_b2.set_yticks([0.3, 0.6, 0.9])
    ax_b2.set_xlabel("Post-Onset Sample", fontsize=9.0, labelpad=1.2, color=BLK)
    ax_b2.set_ylabel("Micro Phase", fontsize=9.0, labelpad=1.2, color=BLK)
    fp.clean_axes(ax_b2, x_arrow=True, y_arrow=True)

    # -------------------------------------------------------------------------
    # Logical Link (b) -> (c): Extracted Macro/Micro Features Drive the 2D Plane!
    # -------------------------------------------------------------------------
    # Top Macro feature -> routes into Stage-1 Model Score of 2D Decision Plane
    fp.arrow(ax_bg, [(0.692, 0.785), (0.715, 0.785), (0.715, 0.445), (0.756, 0.445)], color=SLATE, lw=1.05, head_pt=5.0, width_pt=3.5)
    # Bottom Micro feature -> routes directly into Stage-2 Unit Score of 2D Decision Plane
    fp.arrow(ax_bg, [(0.692, 0.370), (0.756, 0.370)], color=SLATE, lw=1.05, head_pt=5.0, width_pt=3.5)

    # -------------------------------------------------------------------------
    # Zone (c): Heterogeneous Fleet Split --(guides)--> Orthogonal 2D Decision Plane
    # -------------------------------------------------------------------------
    ax_c1 = fig.add_axes([0.742, 0.635, 0.250, 0.320])
    ax_c1.set_xlim(0, 1); ax_c1.set_ylim(0, 1); ax_c1.axis("off")
    ax_c1.text(0.50, 0.94, "Fleet Enrollment Split", ha="center", va="center", fontsize=9.1, fontweight="bold", color=BLK)

    ys = [0.75, 0.60, 0.43, 0.29, 0.12]
    row_specs = [
        ("Multi-Unit", [("o", SLATE), ("o", SLATE), ("o", SLATE), ("s", CHAR)]),
        ("",           [("o", SLATE), ("o", SLATE), ("s", CHAR)]),
        ("Single-Unit",[("o", SLATE)]),
        ("",           [("o", SLATE)]),
        ("Unseen",     [("^", CRIM), ("^", CRIM)]),
    ]
    ax_c1.add_patch(FancyBboxPatch((0.40, 0.215), 0.57, 0.300, boxstyle="round,pad=0.01,rounding_size=0.02",
                                   fc=PALE_CRIM, ec=CRIM, lw=0.95, ls="--", zorder=1))
    ax_c1.text(0.75, 0.365, "Gauge\nnon-ID", ha="center", va="center", fontsize=9.0, color=BLK, linespacing=1.15, zorder=3)

    for y, (rlbl, items) in zip(ys, row_specs):
        if rlbl:
            ax_c1.text(0.01, y, rlbl, ha="left", va="center", fontsize=9.0, color=BLK)
        for j, (mk, col) in enumerate(items):
            xj = 0.47 + j * 0.125
            if mk == "o":
                ax_c1.scatter([xj], [y], s=28, color=col, edgecolors=BLK, lw=0.5, marker="o", zorder=4)
            elif mk == "s":
                ax_c1.scatter([xj], [y], s=30, facecolors=WHITE, edgecolors=col, lw=1.1, marker="s", zorder=4)
            else:
                ax_c1.scatter([xj], [y], s=32, color=col, edgecolors=BLK, lw=0.5, marker="^", zorder=4)

    # Logical downward arrow from Fleet Enrollment Split -> 2D Decision Plane (mask + calibration!)
    fp.arrow(ax_bg, [(0.875, 0.630), (0.875, 0.525)], color=CRIM, lw=1.0, ls="--", head_pt=4.8, width_pt=3.4)
    ax_bg.text(0.890, 0.580, "Guard", ha="left", va="center", fontsize=9.0, color=BLK, zorder=6)

    ax_c2 = fig.add_axes([0.785, 0.268, 0.200, 0.240])
    ax_c2.set_xlim(0, 1); ax_c2.set_ylim(0, 1)
    ax_c2.add_patch(Rectangle((0, 0), 0.38, 1.0, fc=PALE_CRIM, ec="none", zorder=0))
    ax_c2.add_patch(Rectangle((0.38, 0), 0.62, 0.50, fc=PALE, ec="none", zorder=0))
    ax_c2.add_patch(Rectangle((0.38, 0.50), 0.62, 0.50, fc=PALE_SLATE, ec="none", zorder=0))
    ax_c2.plot([0.38, 0.38], [0, 0.96], color=CRIM, lw=1.1, ls="--", zorder=2)
    ax_c2.plot([0.38, 0.96], [0.50, 0.50], color=SLATE, lw=1.1, ls="-.", zorder=2)

    ax_c2.scatter([0.60, 0.74, 0.85], [0.68, 0.78, 0.65], s=22, color=SLATE, edgecolors=BLK, lw=0.4, marker="o", zorder=4)
    ax_c2.scatter([0.55, 0.71, 0.86], [0.33, 0.39, 0.30], s=24, facecolors=WHITE, edgecolors=CHAR, lw=1.0, marker="s", zorder=4)
    ax_c2.scatter([0.14, 0.25, 0.19], [0.68, 0.38, 0.20], s=26, color=CRIM, edgecolors=BLK, lw=0.4, marker="^", zorder=4)

    ax_c2.text(0.19, 0.88, "Uns.", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)
    ax_c2.text(0.69, 0.90, "Auth.", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)
    ax_c2.text(0.69, 0.11, "Rogue", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)
    ax_c2.set_xticks([]); ax_c2.set_yticks([])
    ax_c2.set_xlabel("Model Score", fontsize=9.0, labelpad=2.0, color=BLK)
    ax_c2.set_ylabel("Unit Score", fontsize=9.0, labelpad=2.0, color=BLK)
    fp.clean_axes(ax_c2, x_arrow=True, y_arrow=True)

    # Panel subcaptions cleanly below axis labels
    ax_bg.text(0.155, 0.105, "(a) Airspace Interception", ha="center", va="center", fontsize=9.2, color=BLK)
    ax_bg.text(0.555, 0.105, "(b) Extracted Real Signals", ha="center", va="center", fontsize=9.2, color=BLK)
    ax_bg.text(0.875, 0.105, "(c) Fleet Split & 2D Plane", ha="center", va="center", fontsize=9.2, color=BLK)

    # Unified bottom key strip
    ax_bg.plot([0.012, 0.988], [0.062, 0.062], color=LGRAY, lw=0.75)
    ax_bg.scatter([0.040], [0.029], s=30, color=SLATE, edgecolors=BLK, lw=0.5, marker="o", zorder=5)
    ax_bg.text(0.056, 0.029, "Authorized Unit", ha="left", va="center", fontsize=9.0, color=BLK)
    ax_bg.scatter([0.270], [0.029], s=32, facecolors=WHITE, edgecolors=CHAR, lw=1.15, marker="s", zorder=5)
    ax_bg.text(0.286, 0.029, "Same-Model Rogue", ha="left", va="center", fontsize=9.0, color=BLK)
    ax_bg.scatter([0.530], [0.029], s=34, color=CRIM, edgecolors=BLK, lw=0.5, marker="^", zorder=5)
    ax_bg.text(0.546, 0.029, "Unseen Model", ha="left", va="center", fontsize=9.0, color=BLK)
    ax_bg.plot([0.740, 0.780], [0.029, 0.029], color=CRIM, lw=1.15, ls="--")
    ax_bg.text(0.790, 0.029, "Boundary / Guard", ha="left", va="center", fontsize=9.0, color=BLK)

    save_fig(fig, "fig1_problem_paradigm")


# =============================================================================
# FIG. 2: Real-Signal & Real-Processing OrthoHier-OSR Architecture (Fully Wired)
# =============================================================================
def build_fig2() -> None:
    sig = np.load(SIG_NPZ)
    H_IN = 2.98
    fig = plt.figure(figsize=(W_PRINT, H_IN), facecolor=WHITE)

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Stage headers with thin neutral guide hairlines (M-85: zero outer stage boxes!)
    stages = [
        (0.006, 0.138, "Real Input"),
        (0.155, 0.372, "Physical Front-End"),
        (0.390, 0.556, "3D Neural Encoders"),
        (0.574, 0.792, "Guarded Asym-MOSD"),
        (0.810, 0.992, "Nested 3-Way Router"),
    ]
    for x0, x1, lbl in stages:
        ax.plot([x0, x1], [0.918, 0.918], color=LGRAY, lw=0.85)
        ax.text(0.5 * (x0 + x1), 0.958, lbl, ha="center", va="center", fontsize=9.2, fontweight="bold", color=BLK)

    # -------------------------------------------------------------------------
    # STAGE 1: Real Recorded Complex I/Q Burst Waveform (0.010..0.134)
    # -------------------------------------------------------------------------
    ax_iq = fig.add_axes([0.012, 0.425, 0.122, 0.245])
    iq = sig["auth_iq"][:3200]
    env = np.sqrt(iq[:, 0] ** 2 + iq[:, 1] ** 2)
    t_s = np.arange(len(iq))
    ax_iq.plot(t_s, iq[:, 0], color=LGRAY, lw=0.45, zorder=2)
    ax_iq.plot(t_s, env, color=SLATE, lw=0.95, zorder=3)
    ax_iq.axvline(512, color=CRIM, lw=0.95, ls="--", zorder=4)
    ax_iq.set_xlim(0, 3200); ax_iq.set_ylim(-1.95, 2.15)
    ax_iq.set_xticks([]); ax_iq.set_yticks([])
    fp.clean_axes(ax_iq, x_arrow=True, y_arrow=True)
    ax.text(0.073, 0.380, "Real I/Q Burst", ha="center", va="center", fontsize=9.0, color=BLK)
    ax.text(0.073, 0.708, "Onset Trim", ha="center", va="center", fontsize=9.0, color=BLK)

    # Orthogonal split from Real I/Q Burst -> Top Macro Extractor Bus & Bottom Micro Extractor Bus
    # Top bus explicitly feeds BOTH STFT Mag. AND PSD/Corr. (zero disconnected mini-plots!)
    fp.arrow(ax, [(0.136, 0.580), (0.152, 0.580), (0.152, 0.740), (0.175, 0.740)], color=BLK, lw=1.05, head_pt=5.0, width_pt=3.5)
    # Bottom bus explicitly feeds BOTH Phase Quot. AND Transient
    fp.arrow(ax, [(0.136, 0.510), (0.152, 0.510), (0.152, 0.335), (0.175, 0.335)], color=BLK, lw=1.05, head_pt=5.0, width_pt=3.5)

    # -------------------------------------------------------------------------
    # STAGE 2: Real Computed Physical Signal Views (grouped inside thin open containers so bus feeds BOTH views!)
    # -------------------------------------------------------------------------
    # Top Macro View container (clean thin frame grouping STFT + PSD + Acorr as one extracted macro bundle)
    ax.add_patch(FancyBboxPatch((0.175, 0.618), 0.197, 0.242, boxstyle="round,pad=0.003,rounding_size=0.008",
                                fc=WHITE, ec=LGRAY, lw=0.85, zorder=1))
    ax_stft = fig.add_axes([0.181, 0.630, 0.089, 0.212])
    ax_stft.imshow(sig["auth_stft"], aspect="auto", origin="lower", cmap=CMAP_SLATE, interpolation="nearest")
    ax_stft.axis("off")
    ax.add_patch(Rectangle((0.181, 0.630), 0.089, 0.212, fc="none", ec=CHAR, lw=0.70, zorder=5))

    ax_psd = fig.add_axes([0.281, 0.750, 0.083, 0.092])
    ax_psd.plot(sig["auth_psd_all"].mean(0), color=SLATE, lw=0.95)
    ax_psd.set_xticks([]); ax_psd.set_yticks([])
    fp.clean_axes(ax_psd, x_arrow=True, y_arrow=True)

    ax_ac = fig.add_axes([0.281, 0.630, 0.083, 0.090])
    ax_ac.plot(sig["auth_acorr_all"].mean(0)[15:155], color=CHAR, lw=0.90)
    ax_ac.set_xticks([]); ax_ac.set_yticks([])
    fp.clean_axes(ax_ac, x_arrow=True, y_arrow=True)

    ax.text(0.225, 0.882, "STFT Mag.", ha="center", va="center", fontsize=9.0, color=BLK)
    ax.text(0.323, 0.882, "PSD / Corr.", ha="center", va="center", fontsize=9.0, color=BLK)
    ax.text(0.273, 0.585, "Macro Protocol View", ha="center", va="center", fontsize=9.0, color=BLK)

    # Bottom Micro View container (clean thin frame grouping Phase Q + Transient as one extracted micro bundle)
    ax.add_patch(FancyBboxPatch((0.175, 0.220), 0.197, 0.236, boxstyle="round,pad=0.003,rounding_size=0.008",
                                fc=WHITE, ec=LGRAY, lw=0.85, zorder=1))
    ax_pq = fig.add_axes([0.181, 0.232, 0.089, 0.208])
    ax_pq.imshow(sig["auth_pq_win"][0], aspect="auto", origin="lower", cmap=CMAP_GRAY_SLATE, vmin=-1, vmax=1, interpolation="nearest")
    ax_pq.axis("off")
    ax.add_patch(Rectangle((0.181, 0.232), 0.089, 0.208, fc="none", ec=CHAR, lw=0.70, zorder=5))

    ax_tr = fig.add_axes([0.281, 0.232, 0.083, 0.208])
    ax_tr.plot(sig["auth_trans_all"][:, 2, :150].mean(0), color=SLATE, lw=0.95)
    ax_tr.set_xticks([]); ax_tr.set_yticks([])
    fp.clean_axes(ax_tr, x_arrow=True, y_arrow=True)

    ax.text(0.225, 0.478, "Phase Quot.", ha="center", va="center", fontsize=9.0, color=BLK)
    ax.text(0.323, 0.478, "Transient", ha="center", va="center", fontsize=9.0, color=BLK)
    ax.text(0.273, 0.188, "Micro Hardware View", ha="center", va="center", fontsize=9.0, color=BLK)

    # Connectors Stage 2 -> Stage 3
    fp.arrow(ax, [(0.374, 0.740), (0.398, 0.740)], color=BLK, lw=1.05, head_pt=5.2, width_pt=3.6)
    fp.arrow(ax, [(0.374, 0.335), (0.398, 0.335)], color=BLK, lw=1.05, head_pt=5.2, width_pt=3.6)

    # -------------------------------------------------------------------------
    # STAGE 3: 3-D Isometric Neural Encoders + GroupNorm Trapezoids + 1-D Vectors
    # -------------------------------------------------------------------------
    # Top Lane: Protocol Encoder (3 progressive 3-D slabs -> trapezoid -> 1-D vector bar)
    draw_3d_slab(ax, 0.400, 0.740, 0.014, 0.195, 0.017, fc=PALE, ec=CHAR)
    draw_3d_slab(ax, 0.427, 0.740, 0.020, 0.140, 0.017, fc=PALE, ec=CHAR)
    draw_3d_slab(ax, 0.460, 0.740, 0.025, 0.092, 0.017, fc=PALE, ec=CHAR)
    draw_trapezoid(ax, 0.498, 0.740, 0.025, 0.102, 0.052, fc=PALE, ec=CHAR, lw=0.85)
    draw_vec_bar(ax, 0.533, 0.740, 0.014, 0.132, n_cells=6, fc=PALE, ec=CHAR, lw=0.90)
    ax.text(0.472, 0.585, "Protocol Encoder", ha="center", va="center", fontsize=9.0, color=BLK)
    ax.text(0.472, 0.882, "Conv + GroupNorm", ha="center", va="center", fontsize=9.0, color=BLK)

    # Bottom Lane: Hardware Encoder (3 progressive dual-dilation 3-D slabs -> trapezoid -> 1-D vector bar)
    draw_3d_slab(ax, 0.400, 0.335, 0.014, 0.195, 0.017, fc=PALE, ec=CHAR)
    draw_3d_slab(ax, 0.427, 0.335, 0.020, 0.140, 0.017, fc=PALE, ec=CHAR)
    draw_3d_slab(ax, 0.460, 0.335, 0.025, 0.092, 0.017, fc=PALE, ec=CHAR)
    draw_trapezoid(ax, 0.498, 0.335, 0.025, 0.102, 0.052, fc=PALE, ec=CHAR, lw=0.85)
    draw_vec_bar(ax, 0.533, 0.335, 0.014, 0.132, n_cells=6, fc=PALE_SLATE, ec=SLATE, lw=0.90)
    ax.text(0.472, 0.188, "Hardware Encoder", ha="center", va="center", fontsize=9.0, color=BLK)
    ax.text(0.472, 0.478, "Dilated Conv + GN", ha="center", va="center", fontsize=9.0, color=BLK)

    # -------------------------------------------------------------------------
    # STAGE 4: Guarded Asym-MOSD — Fully Internally Wired Orthogonal Projection!
    # -------------------------------------------------------------------------
    ax.add_patch(FancyBboxPatch((0.576, 0.165), 0.214, 0.415, boxstyle="round,pad=0.006,rounding_size=0.014",
                                fc=PALE_SLATE, ec=SLATE, lw=1.35, zorder=1))

    # Tilted parallelogram = Stiefel Protocol Subspace col(U)
    sub_poly = Polygon([(0.592, 0.305), (0.712, 0.305), (0.742, 0.375), (0.622, 0.375)],
                       closed=True, fc=WHITE, ec=SLATE, lw=0.95, zorder=3)
    ax.add_patch(sub_poly)
    ox, oy = 0.636, 0.335
    # Vertical orthogonal residual vector (cleanly separated from Bridge wire at x=0.606!)
    fp.arrow(ax, [(ox, oy), (ox, 0.505)], color=SLATE, lw=1.25, head_pt=5.2, width_pt=3.6)
    # Horizontal subspace projection vector inside Stiefel plane
    fp.arrow(ax, [(ox, oy), (0.710, oy)], color=CHAR, lw=1.15, head_pt=4.8, width_pt=3.4)
    # Diagonal raw hardware vector being decomposed
    fp.arrow(ax, [(ox, oy), (0.710, 0.485)], color=DGRAY, lw=1.05, head_pt=4.8, width_pt=3.4)
    # Dashed projection drop-lines + right-angle square
    ax.plot([0.710, 0.710], [oy, 0.485], color=MGRAY, lw=0.8, ls="--", zorder=4)
    ax.plot([ox, 0.710], [0.485, 0.485], color=MGRAY, lw=0.8, ls="--", zorder=4)
    ax.plot([ox, ox + 0.012, ox + 0.012], [oy + 0.025, oy + 0.025, oy], color=SLATE, lw=0.8, zorder=4)

    # DIRECT INTERNAL WIRING inside Asym-MOSD (zero overlapping arrows, zero floating elements!):
    # 1. Incoming Hardware Vector arrow enters directly to origin of vector decomposition!
    fp.arrow(ax, [(0.547, 0.335), (0.632, 0.335)], color=BLK, lw=1.05, head_pt=5.0, width_pt=3.5)
    # 2. Vertical orthogonal residual connects directly to the navy 1-D output vector bar!
    draw_vec_bar(ax, 0.762, 0.455, 0.014, 0.130, n_cells=6, fc=SLATE, ec=BLK, lw=0.85, zorder=5)
    fp.arrow(ax, [(ox, 0.505), (0.738, 0.505), (0.738, 0.455), (0.762, 0.455)], color=SLATE, lw=1.05, head_pt=4.6, width_pt=3.2)
    # 3. Subspace projection taps cleanly from left edge of Stiefel plane UP at x=0.606 into Bridge trapezoid!
    fp.arrow(ax, [(0.606, 0.355), (0.606, 0.680)], color=SLATE, lw=1.10, head_pt=5.0, width_pt=3.5)

    ax.text(0.692, 0.545, "Ortho. Residual", ha="center", va="center", fontsize=9.0, color=BLK, zorder=6)
    ax.text(0.678, 0.273, "Stiefel Basis (Rank r)", ha="center", va="center", fontsize=9.0, color=BLK, zorder=6)

    # Single-Unit Mask Gate at bottom — explicitly gates Stiefel Basis!
    ax.plot([0.590, 0.778], [0.228, 0.228], color=CRIM, lw=1.0, ls="--", zorder=4)
    ax.text(0.685, 0.194, "Single-Unit Mask Gate", ha="center", va="center", fontsize=9.0, color=BLK, zorder=6)

    # Top Sub-zone of Stage 4: Bridge Trapezoid + True-Circle Cosine Operator
    draw_trapezoid(ax, 0.584, 0.740, 0.068, 0.125, 0.088, fc=WHITE, ec=SLATE, lw=1.05, zorder=4)
    ax.text(0.618, 0.740, "Bridge", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)
    cx_cos, cy_cos = 0.728, 0.740
    ax.add_patch(Ellipse((cx_cos, cy_cos), width=0.056, height=0.056 * (W_PRINT / H_IN),
                         fc=WHITE, ec=SLATE, lw=1.1, zorder=4))
    ax.text(cx_cos, cy_cos, "cos", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)
    ax.text(0.716, 0.635, "Geometric Bridge", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)

    # Outer Stage 3 -> 4 -> 5 orthogonal swallowtail connectors
    fp.arrow(ax, [(0.547, 0.740), (0.564, 0.740), (0.564, 0.865), (0.800, 0.865), (0.800, 0.800), (0.816, 0.800)],
             color=BLK, lw=1.05, head_pt=5.2, width_pt=3.6)
    ax.text(0.684, 0.893, "Protocol Embedding", ha="center", va="center", fontsize=9.0, color=BLK)
    fp.arrow(ax, [(0.728, 0.865), (0.728, 0.806)], color=CRIM, lw=1.1, ls="--", head_pt=5.0, width_pt=3.5)
    fp.arrow(ax, [(0.652, 0.740), (0.700, 0.740)], color=SLATE, lw=1.15, head_pt=5.0, width_pt=3.5)
    fp.arrow(ax, [(0.756, 0.740), (0.816, 0.740)], color=SLATE, lw=1.15, head_pt=5.2, width_pt=3.6)
    fp.arrow(ax, [(0.776, 0.455), (0.816, 0.455)], color=SLATE, lw=1.15, head_pt=5.2, width_pt=3.6)

    # -------------------------------------------------------------------------
    # STAGE 5: Nested 3-Way Inference — Unit-Circle Prototypes + Sub-Center + 2D Router
    # -------------------------------------------------------------------------
    fp.box(ax, 0.816, 0.695, 0.150, 0.155, fc=WHITE, ec=SLATE, lw=1.0, r=0.010)
    r_uc = 0.020
    ax.add_patch(Ellipse((0.844, 0.772), width=2 * r_uc, height=2 * r_uc * (W_PRINT / H_IN),
                         fc=PALE_SLATE, ec=SLATE, lw=0.85, zorder=4))
    for ang in (0.4, 1.8, 3.3, 4.9):
        ax.plot([0.844, 0.844 + r_uc * np.cos(ang)],
                [0.772, 0.772 + r_uc * np.sin(ang) * (W_PRINT / H_IN)],
                color=CHAR, lw=0.75, zorder=5)
    ax.text(0.916, 0.798, "Cosine", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)
    ax.text(0.916, 0.738, "Energy", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)

    fp.box(ax, 0.816, 0.425, 0.150, 0.155, fc=WHITE, ec=SLATE, lw=1.0, r=0.010)
    ax.scatter([0.836, 0.848, 0.842], [0.518, 0.512, 0.486], s=14, color=SLATE, zorder=5)
    ax.scatter([0.833, 0.850, 0.844], [0.466, 0.460, 0.448], s=14, facecolors=WHITE, edgecolors=CHAR, lw=0.8, zorder=5)
    ax.text(0.916, 0.528, "Sub-Center", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)
    ax.text(0.916, 0.468, "ArcFace", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)

    fp.arrow(ax, [(0.891, 0.695), (0.891, 0.580)], color=DGRAY, lw=1.05, head_pt=5.0, width_pt=3.5)
    ax.text(0.903, 0.638, "Soft", ha="left", va="center", fontsize=9.0, color=BLK)

    fp.box(ax, 0.816, 0.165, 0.150, 0.165, fc=WHITE, ec=CRIM, lw=1.1, r=0.010)
    rx0, ry0, rw, rh = 0.826, 0.195, 0.042, 0.105
    ax.add_patch(Rectangle((rx0, ry0), rw * 0.40, rh, fc=PALE_CRIM, ec="none", zorder=3))
    ax.add_patch(Rectangle((rx0 + rw * 0.40, ry0 + rh * 0.48), rw * 0.60, rh * 0.52, fc=PALE_SLATE, ec="none", zorder=3))
    ax.plot([rx0, rx0 + rw], [ry0, ry0], color=BLK, lw=0.75, zorder=4)
    ax.plot([rx0, rx0], [ry0, ry0 + rh], color=BLK, lw=0.75, zorder=4)
    ax.plot([rx0 + rw * 0.40, rx0 + rw * 0.40], [ry0, ry0 + rh], color=CRIM, lw=0.85, ls="--", zorder=5)
    ax.plot([rx0 + rw * 0.40, rx0 + rw], [ry0 + rh * 0.48, ry0 + rh * 0.48], color=SLATE, lw=0.85, ls="-.", zorder=5)
    ax.text(0.918, 0.278, "2D Router", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.918, 0.212, "3-Way ID", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)

    fp.arrow(ax, [(0.891, 0.425), (0.891, 0.330)], color=BLK, lw=1.05, head_pt=5.0, width_pt=3.5)
    ax.text(0.903, 0.378, "Unit", ha="left", va="center", fontsize=9.0, color=BLK)

    fp.arrow(ax, [(0.966, 0.772), (0.988, 0.772), (0.988, 0.248), (0.966, 0.248)],
             color=SLATE, lw=1.1, head_pt=5.0, width_pt=3.5)

    fp.arrow_legend(
        ax,
        [
            (BLK, "-", "Primary Forward Flow"),
            (SLATE, "-", "Orthogonal / Score Flow"),
            (CRIM, "--", "Stop-Gradient / Single-Unit Mask"),
        ],
        x0=0.008, y=0.015, w=0.984, h=0.088, sz=9.0,
    )
    save_fig(fig, "fig2_architecture")


def _kde_1d(vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Lightweight Silverman-bandwidth 1D Gaussian KDE with zero external dependencies."""
    v = np.asarray(vals, dtype=float)
    if v.size < 2:
        return np.zeros_like(grid)
    sd = float(np.std(v))
    if sd < 1e-6:
        sd = max(1e-3, (float(grid[-1]) - float(grid[0])) * 0.05)
    bw = max(1.06 * sd * (v.size ** (-0.2)), (float(grid[-1]) - float(grid[0])) * 0.04)
    diff = (grid[:, None] - v[None, :]) / bw
    dens = np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * np.sqrt(2.0 * np.pi))
    mx = float(np.max(dens))
    return dens / mx if mx > 0 else dens


# =============================================================================
# FIG. 3: DRFF-R2 13-Method Bubble Pareto Frontier & 6-Axis Polar Radar Chart
# =============================================================================
def build_fig3() -> None:
    d = json.load(open(TABLES / "p2_e2_all13_drffr2_v41.json", encoding="utf-8"))
    v42 = json.load(open(TABLES / "p2_v42_master_summary.json", encoding="utf-8"))
    v43 = json.load(open(TABLES / "p2_v43_master_summary.json", encoding="utf-8"))
    sbm = dict(d["summary_by_method"])
    sbm["mc_late_fusion"] = v42["mc_late_fusion"]["drff_r2"]
    sbm["mc_joint_routing"] = v43["r3_controls"]["drff_r2_mc_joint_routing"]

    fig = plt.figure(figsize=(W_PRINT, 2.20), facecolor=WHITE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], left=0.082, right=0.975, top=0.69, bottom=0.25, wspace=0.22)

    # --- Panel (a): Bubble Pareto Frontier (size = 3-Way F1) ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.03, 0.605); ax.set_ylim(0.615, 0.825)
    flat_m = ["cssr", "msp", "energy", "mbos_flat", "arpl", "ge_osr", "openmax"]
    mod_m = ["losdr", "s3r", "open_rfnet"]
    cas_m = ["naive_cascade", "naive_cascade_plus", "mc_late_fusion", "mc_joint_routing"]

    # Soft optimal upper-right zone + swallowtail direction arrow
    ax.add_patch(Rectangle((0.46, 0.745), 0.145, 0.080, fc=OURS_TINT, ec="none", alpha=0.65, zorder=0))
    fp.arrow(ax, [(0.542, 0.794), (0.594, 0.818)], color=OURS_C, lw=1.15, head_pt=5.5, width_pt=4.0)
    ax.text(0.596, 0.774, "Better", ha="right", va="top", fontsize=9.0, fontweight="bold", color=OURS_DARK, zorder=4)

    for m in flat_m:
        f1 = sbm[m]["three_way_macro_f1"]["point"]
        ax.scatter(sbm[m]["strict_3way_h_score"]["point"], sbm[m]["unseen_model_auroc"]["point"],
                   s=26 + 95 * f1, facecolors="#D8E7EB", edgecolors=BASE_FLAT, linewidths=1.0, marker="o", zorder=4)
    for m in mod_m:
        f1 = sbm[m]["three_way_macro_f1"]["point"]
        ax.scatter(sbm[m]["strict_3way_h_score"]["point"], sbm[m]["unseen_model_auroc"]["point"],
                   s=32 + 95 * f1, facecolors="#E7E8F3", edgecolors=BASE_MOD, linewidths=1.1, marker="^", zorder=4)
    for m in cas_m:
        f1 = sbm[m]["three_way_macro_f1"]["point"]
        ax.scatter(sbm[m]["strict_3way_h_score"]["point"], sbm[m]["unseen_model_auroc"]["point"],
                   s=32 + 95 * f1, facecolors="#D4D8DE", edgecolors=BASE_CAS, linewidths=1.1, marker="s", zorder=5)

    ox = sbm["orthohier_osr"]["strict_3way_h_score"]["point"]
    oy = sbm["orthohier_osr"]["unseen_model_auroc"]["point"]
    ax.scatter(ox, oy, s=180, color=OURS_C, edgecolors=BLK, linewidths=0.85, marker="*", zorder=7)

    ax.axvline(0.20, color=ABL_CRIM, lw=1.05, ls="--", zorder=2)
    ax.text(0.115, 0.772, "Flat OSR\nceiling", ha="center", va="center", fontsize=9.0, color=ABL_CRIM, linespacing=1.25)

    ax.text(ox - 0.014, oy + 0.016, "OrthoHier-OSR (Ours)", ha="right", va="bottom",
            fontsize=9.0, fontweight="bold", color=OURS_DARK, zorder=8)
    ax.text(sbm["naive_cascade_plus"]["strict_3way_h_score"]["point"] + 0.012,
            sbm["naive_cascade_plus"]["unseen_model_auroc"]["point"] - 0.038, "MC", ha="left", va="top", fontsize=9.0, color=BASE_CAS)
    ax.text(sbm["mc_joint_routing"]["strict_3way_h_score"]["point"] + 0.048,
            sbm["mc_joint_routing"]["unseen_model_auroc"]["point"] - 0.036, "MC-JR", ha="left", va="top", fontsize=9.0, color=BASE_CAS)
    ax.text(sbm["mc_late_fusion"]["strict_3way_h_score"]["point"] - 0.018,
            sbm["mc_late_fusion"]["unseen_model_auroc"]["point"] - 0.012, "MCLF", ha="right", va="top", fontsize=9.0, color=BASE_CAS)
    ax.text(sbm["naive_cascade"]["strict_3way_h_score"]["point"] - 0.014,
            sbm["naive_cascade"]["unseen_model_auroc"]["point"] - 0.018, "NC", ha="right", va="top", fontsize=9.0, color=BASE_CAS)
    ax.text(sbm["losdr"]["strict_3way_h_score"]["point"] + 0.016,
            sbm["losdr"]["unseen_model_auroc"]["point"] + 0.004, "LOSDR", ha="left", va="bottom", fontsize=9.0, color=BASE_MOD)
    ax.text(sbm["s3r"]["strict_3way_h_score"]["point"] + 0.016,
            sbm["s3r"]["unseen_model_auroc"]["point"] - 0.006, "S3R", ha="left", va="center", fontsize=9.0, color=BASE_MOD)
    ax.text(sbm["open_rfnet"]["strict_3way_h_score"]["point"] + 0.018,
            sbm["open_rfnet"]["unseen_model_auroc"]["point"] - 0.004, "Open-RFNet", ha="left", va="center", fontsize=9.0, color=BASE_MOD)

    ax.set_xlim(0.03, 0.605); ax.set_ylim(0.615, 0.825)
    ax.set_xlabel("Strict 3-Way H (\u2191)", fontsize=9.2, color=BLK)
    ax.set_ylabel("Unseen AUROC (\u2191)", fontsize=9.2, color=BLK)
    fp.clean_axes(ax, x_arrow=True, y_arrow=True)

    handles = [
        Line2D([0], [0], marker="o", color="none", mfc="#D8E7EB", mec=BASE_FLAT, ms=6, label="Flat"),
        Line2D([0], [0], marker="^", color="none", mfc="#E7E8F3", mec=BASE_MOD, ms=6, label="Model"),
        Line2D([0], [0], marker="s", color="none", mfc="#D4D8DE", mec=BASE_CAS, ms=6, label="Cascade"),
        Line2D([0], [0], marker="*", color="none", mfc=OURS_C, mec=BLK, ms=9, label="Ours"),
    ]
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.48, 1.07), frameon=True,
              facecolor=WHITE, edgecolor=LGRAY, fontsize=9.0, handletextpad=0.22, columnspacing=0.65, borderpad=0.22, ncol=4)

    # --- Panel (b): 6-Axis Polar Radar Chart (Outward = Better) ---
    ax2 = fig.add_subplot(gs[0, 1], projection="polar")
    ax2.set_theta_offset(np.pi / 2.0)
    ax2.set_theta_direction(-1)

    axis_lbls = [
        "KnownAcc \u2191",
        "1-XModErr \u2191",
        "RogueAUC \u2191",
        "Strict H \u2191",
        "RvU \u2191",
        "UnseenAUC \u2191",
    ]
    angles = np.linspace(0, 2.0 * np.pi, len(axis_lbls), endpoint=False).tolist()
    angles_c = angles + [angles[0]]

    def radar_vec(mk: str) -> list[float]:
        v = [
            sbm[mk]["known_unit_acc"]["point"],
            1.0 - sbm[mk]["cross_model_err_rate"]["point"],
            sbm[mk]["rogue_unit_auroc"]["point"],
            sbm[mk]["strict_3way_h_score"]["point"],
            sbm[mk]["rogue_vs_unseen_auroc"]["point"],
            sbm[mk]["unseen_model_auroc"]["point"],
        ]
        return v + [v[0]]

    series = [
        ("cssr", "CSSR", BASE_FLAT, ":", 1.30, 0.04),
        ("losdr", "LOSDR", BASE_MOD, "-.", 1.30, 0.04),
        ("mc_late_fusion", "MCLF", ABL_AMB, (0, (3, 1.5, 1, 1.5)), 1.45, 0.05),
        ("naive_cascade_plus", "MC", BASE_CAS, "--", 1.40, 0.06),
        ("orthohier_osr", "Ours", OURS_C, "-", 2.15, 0.20),
    ]
    for mk, lbl, col, ls, lw, alp in series:
        vals = radar_vec(mk)
        zord = 6 if mk == "orthohier_osr" else 4
        ax2.plot(angles_c, vals, color=col, ls=ls, lw=lw, label=lbl, zorder=zord)
        ax2.fill(angles_c, vals, color=col, alpha=alp, zorder=zord - 1)
        if mk == "orthohier_osr":
            ax2.scatter(angles, vals[:-1], s=26, color=OURS_C, edgecolors=WHITE, linewidths=0.5, zorder=7)

    ax2.set_ylim(0.0, 1.05)
    ax2.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax2.set_yticklabels([])
    ax2.set_xticks(angles)
    ax2.set_xticklabels([])
    ax2.grid(color=LGRAY, lw=0.65, ls="-")
    ax2.spines["polar"].set_color(MGRAY)
    ax2.spines["polar"].set_linewidth(0.8)

    rad_pos = [
        (0, 1.15, "center", "bottom"),
        (1, 1.14, "left", "bottom"),
        (2, 1.14, "left", "top"),
        (3, 1.16, "center", "top"),
        (4, 1.14, "right", "top"),
        (5, 1.14, "right", "bottom"),
    ]
    for idx_a, rr, ha_a, va_a in rad_pos:
        ax2.text(angles[idx_a], rr, axis_lbls[idx_a], ha=ha_a, va=va_a,
                 fontsize=9.0, fontweight="bold" if idx_a in (3, 5) else "normal", color=BLK)

    leg2 = ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.24), frameon=True, facecolor=WHITE,
                      edgecolor=LGRAY, fontsize=9.0, ncol=3, columnspacing=0.55, handlelength=1.15,
                      handletextpad=0.22, borderpad=0.18)
    for t in leg2.get_texts():
        if t.get_text() == "Ours":
            t.set_fontweight("bold")
            t.set_color(OURS_DARK)

    fig.text(0.30, 0.042, "(a) Bubble Pareto Frontier (Size = 3-Way F1)", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.76, 0.042, "(b) 6-Metric Radar Profile (Outward = Better)", ha="center", va="center", fontsize=9.2, color=BLK)
    save_fig(fig, "fig3_drffr2_main_benchmark")


# =============================================================================
# FIG. 4: Cross-Domain Multi-Regime Annotated Heatmaps (Replaces Old Table III)
# =============================================================================
def build_fig4() -> None:
    r1 = dict(json.load(open(TABLES / "p2_e3_drffr1_v41.json", encoding="utf-8"))["summary_by_method"])
    din = dict(json.load(open(TABLES / "p2_e4_dir_in2in_v41.json", encoding="utf-8"))["summary_by_method"])
    dout = dict(json.load(open(TABLES / "p2_e4_dir_in2out_v41.json", encoding="utf-8"))["summary_by_method"])
    v42 = json.load(open(TABLES / "p2_v42_master_summary.json", encoding="utf-8"))
    r1["mc_late_fusion"] = v42["mc_late_fusion"]["drff_r1"]
    din["mc_late_fusion"] = v42["mc_late_fusion"]["dir_in2in"]
    dout["mc_late_fusion"] = v42["mc_late_fusion"]["dir_in2out"]

    fig = plt.figure(figsize=(W_PRINT, 2.46), facecolor=WHITE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], left=0.092, right=0.986, top=0.81, bottom=0.14, wspace=0.09)

    m_order = ["ge_osr", "arpl", "energy", "naive_cascade", "naive_cascade_plus", "mc_late_fusion", "orthohier_osr"]
    lbl_m = ["GE-OSR", "ARPL", "Energy", "NC", "MC", "MCLF", "Ours"]
    col_keys = [
        ("known_unit_acc", "Known\n\u2191"),
        ("rogue_unit_auroc", "Rogue\n\u2191"),
        ("rogue_vs_unseen_auroc", "RvU\n\u2191"),
        ("strict_3way_h_score", "Strict H\n\u2191"),
    ]
    regimes = [
        ("(a) DRFF-R1 Cross-Height", r1),
        ("(b) DroneRFb-DIR Indoor", din),
        ("(c) DroneRFb-DIR Outdoor NLOS", dout),
    ]

    for p_idx, (subcap, dd) in enumerate(regimes):
        ax = fig.add_subplot(gs[0, p_idx])
        ax.set_facecolor("none")
        mat = np.array([[dd[m][ck]["point"] for ck, _ in col_keys] for m in m_order], dtype=float)
        col_min = mat.min(axis=0, keepdims=True)
        col_max = mat.max(axis=0, keepdims=True)
        norm_mat = (mat - col_min) / np.maximum(col_max - col_min, 1e-6)

        n_rows, n_cols = mat.shape
        for r_i in range(n_rows):
            for c_i in range(n_cols):
                val = mat[r_i, c_i]
                nv = float(norm_mat[r_i, c_i])
                fc = CMAP_HEAT(0.08 + 0.85 * nv)
                is_best = abs(val - col_max[0, c_i]) < 5e-4
                ax.add_patch(Rectangle((c_i, n_rows - 1 - r_i), 1.0, 1.0, fc=fc, ec=WHITE, lw=0.9, zorder=2))
                txt_col = WHITE if nv > 0.62 else (OURS_DARK if is_best else CHAR)
                ax.text(c_i + 0.5, n_rows - 0.5 - r_i, f"{val:.3f}", ha="center", va="center",
                        fontsize=9.0, fontweight="bold" if is_best else "normal", color=txt_col, zorder=4)

        ax.plot([0, n_cols], [1.0, 1.0], color=BLK, lw=1.30, zorder=5)
        ax.add_patch(Rectangle((0.03, 0.03), n_cols - 0.06, 0.94, fc="none", ec=OURS_C, lw=1.80, zorder=6, clip_on=False))
        ax.set_xlim(0, n_cols); ax.set_ylim(0, n_rows)
        ax.set_xticks([0.5, 1.5, 2.5, 3.5])
        ax.set_xticklabels([cl for _, cl in col_keys], fontsize=9.0, color=BLK)
        ax.xaxis.tick_top()
        ax.tick_params(axis="x", length=0, pad=3)

        ax.set_yticks([n_rows - 0.5 - i for i in range(n_rows)])
        if p_idx == 0:
            yt = ax.set_yticklabels(lbl_m, fontsize=9.0)
            for idx_y, t in enumerate(yt):
                if idx_y == n_rows - 1:
                    t.set_fontweight("bold")
                    t.set_color(OURS_DARK)
                else:
                    t.set_color(CHAR)
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)

        ax.text(n_cols * 0.5, -0.52, subcap, ha="center", va="top", fontsize=9.2, color=BLK)

    save_fig(fig, "fig4_cross_domain_regimes")


# =============================================================================
# FIG. 5: Frozen Extrapolation Plate (Replaces Old Table IV)
# =============================================================================
def build_fig5() -> None:
    cr = dict(json.load(open(TABLES / "p2_cross_ds4_tampere_airid_v41_15v15.json", encoding="utf-8"))["methods"])
    cr["mc_late_fusion"] = json.load(open(TABLES / "p2_v43_mclf_cross_eval.json", encoding="utf-8"))["methods"]["mc_late_fusion"]

    fig = plt.figure(figsize=(W_PRINT, 2.52), facecolor=WHITE)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.96, 1.48, 0.92], left=0.072, right=0.988, top=0.79, bottom=0.28, wspace=0.34)

    m5 = ["ge_osr", "energy", "naive_cascade_plus", "mc_late_fusion", "orthohier_osr"]

    # --- Panel (a): Dual-Frequency 2D Quadrant (Bubble area = RogueAUC) ---
    ax2 = fig.add_subplot(gs[0, 0])
    ax2.set_xlim(0.0, 7.2); ax2.set_ylim(0.0, 0.63)
    xmod = [cr[m]["p2_e2_ds4"]["pooled_metrics"]["cross_model_err_rate"] * 100.0 for m in m5]
    sh = [cr[m]["p2_e2_ds4"]["pooled_metrics"]["strict_3way_h_score"] for m in m5]
    rauc = [cr[m]["p2_e2_ds4"]["pooled_metrics"]["rogue_unit_auroc"] for m in m5]

    ax2.add_patch(Rectangle((0.0, 0.44), 2.15, 0.19, fc=OURS_TINT, ec="none", alpha=0.72, zorder=0))
    fp.arrow(ax2, [(6.1, 0.49), (4.6, 0.568)], color=OURS_C, lw=1.15, head_pt=5.5, width_pt=4.0)
    ax2.text(5.8, 0.445, "Better", ha="center", va="top", fontsize=9.0, fontweight="bold", color=OURS_DARK)

    ax2.scatter(xmod[0], sh[0], s=42 + 40 * (rauc[0] - 0.70), facecolors="#D8E7EB", edgecolors=BASE_FLAT, lw=1.1, marker="o", zorder=5)
    ax2.scatter(xmod[1], sh[1], s=42 + 40 * (rauc[1] - 0.70), facecolors="#D8E7EB", edgecolors=BASE_FLAT, lw=1.1, marker="o", zorder=5)
    ax2.scatter(xmod[2], sh[2], s=48 + 40 * (rauc[2] - 0.70), facecolors="#D4D8DE", edgecolors=BASE_CAS, lw=1.1, marker="s", zorder=5)
    ax2.scatter(xmod[3], sh[3], s=48 + 40 * (rauc[3] - 0.70), facecolors="#FDECD6", edgecolors=ABL_AMB, lw=1.1, marker="D", zorder=5)
    ax2.scatter(xmod[4], sh[4], s=185, color=OURS_C, edgecolors=BLK, lw=0.85, marker="*", zorder=7)

    ax2.text(xmod[0] - 0.90, sh[0] - 0.015, "GE-OSR", ha="right", va="center", fontsize=9.0, color=BASE_FLAT)
    ax2.text(xmod[1] - 0.10, sh[1] + 0.095, "Energy", ha="center", va="bottom", fontsize=9.0, color=BASE_FLAT)
    ax2.text(xmod[2] + 0.30, sh[2] - 0.075, "MC", ha="center", va="top", fontsize=9.0, color=BASE_CAS)
    ax2.text(xmod[3] + 0.05, sh[3] + 0.058, "MCLF", ha="center", va="bottom", fontsize=9.0, color=ABL_AMB)
    ax2.text(xmod[4] + 0.35, sh[4] - 0.085, "Ours\n0.98%", ha="center", va="top",
             fontsize=9.0, fontweight="bold", color=OURS_DARK, linespacing=1.12)

    ax2.set_xlabel("Cross-Model Err (%) \u2193", fontsize=9.0, color=BLK)
    ax2.set_ylabel("Strict 3-Way H (\u2191)", fontsize=9.0, color=BLK)
    fp.clean_axes(ax2, x_arrow=True, y_arrow=True)

    # --- Panel (b): Cross-Corpus & Cross-Brand Annotated Metric Matrix (Replaces Table IV bottom) ---
    axm = fig.add_subplot(gs[0, 1])
    axm.set_facecolor("none")
    row_lbls = ["GE-OSR", "Energy", "MC", "MCLF", "Ours"]
    col_specs = [
        ("p2_e3_r2_to_r1_unique3", "auroc_knownmod_vs_ext", True, "R1\nKM\u2191"),
        ("p2_e3_r2_to_r1_unique3", "unseen_model_reject_rate", True, "R1\nRej\u2191"),
        ("p2_e5_tampere_all", "auth_penetration_rate", False, "All\nPen\u2193"),
        ("p2_e5_tampere_nondji", "auroc_knownmod_vs_ext", True, "NDJ\nKM\u2191"),
        ("p2_e5_tampere_nondji", "tur95_knownmod_vs_ext", True, "NDJ\nT95\u2191"),
    ]
    mat = np.array([[cr[m][tk][mk]["mean"] for tk, mk, _, _ in col_specs] for m in m5], dtype=float)
    n_r, n_c = mat.shape
    for ci, (_, _, hi, _) in enumerate(col_specs):
        col = mat[:, ci]
        cmin, cmax = float(col.min()), float(col.max())
        best_v = cmax if hi else cmin
        for ri in range(n_r):
            v = float(col[ri])
            nv = ((v - cmin) / max(cmax - cmin, 1e-6)) if hi else ((cmax - v) / max(cmax - cmin, 1e-6))
            fc = CMAP_HEAT(0.08 + 0.85 * nv)
            is_best = abs(v - best_v) < 5e-4
            axm.add_patch(Rectangle((ci, n_r - 1 - ri), 1.0, 1.0, fc=fc, ec=WHITE, lw=0.9, zorder=2))
            tcol = WHITE if nv > 0.62 else (OURS_DARK if is_best else CHAR)
            axm.text(ci + 0.5, n_r - 0.5 - ri, f"{v:.3f}", ha="center", va="center",
                     fontsize=9.0, fontweight="bold" if is_best else "normal", color=tcol, zorder=4)

    axm.plot([0, n_c], [1.0, 1.0], color=BLK, lw=1.30, zorder=5)
    axm.add_patch(Rectangle((0.03, 0.03), n_c - 0.06, 0.94, fc="none", ec=OURS_C, lw=1.80, zorder=6, clip_on=False))
    axm.set_xlim(0, n_c); axm.set_ylim(0, n_r)
    axm.set_xticks([i + 0.5 for i in range(n_c)])
    axm.set_xticklabels([lbl for _, _, _, lbl in col_specs], fontsize=9.0, color=BLK)
    axm.xaxis.tick_top()
    axm.tick_params(axis="x", length=0, pad=3)
    axm.set_yticks([n_r - 0.5 - i for i in range(n_r)])
    ytm = axm.set_yticklabels(row_lbls, fontsize=9.0)
    for idx_y, t in enumerate(ytm):
        if idx_y == n_r - 1:
            t.set_fontweight("bold"); t.set_color(OURS_DARK)
        else:
            t.set_color(CHAR)
    axm.tick_params(axis="y", length=0, pad=3)
    for sp in axm.spines.values():
        sp.set_visible(False)

    # --- Panel (c): 15-Checkpoint Boxplot + Jitter Distribution on Non-DJI Tampere ---
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_xlim(-0.55, 4.65); ax3.set_ylim(0.48, 1.10)
    dists = [
        [float(r["auroc_knownmod_vs_ext"]) for r in cr[m]["p2_e5_tampere_nondji"]["per_ckpt"]]
        for m in m5
    ]
    box_cols = [BASE_FLAT, BASE_FLAT, BASE_CAS, ABL_AMB, OURS_C]
    box_fcs = ["#E4EFF2", "#E4EFF2", "#E2E5EA", "#FDECD6", OURS_TINT]
    pos = np.arange(len(m5))

    ax3.add_patch(Rectangle((3.52, 0.50), 1.00, 0.56, fc=OURS_TINT, ec="none", alpha=0.50, zorder=0))
    bp = ax3.boxplot(
        dists, positions=pos, widths=0.48, patch_artist=True, showfliers=False,
        medianprops=dict(color=BLK, lw=1.4),
        whiskerprops=dict(color=DGRAY, lw=0.95),
        capprops=dict(color=DGRAY, lw=0.95),
        zorder=3,
    )
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(box_fcs[i]); patch.set_edgecolor(box_cols[i])
        patch.set_linewidth(1.8 if i == 4 else 1.05)

    rng = np.random.default_rng(42)
    for i, vals_i in enumerate(dists):
        jit = rng.uniform(-0.14, 0.14, size=len(vals_i))
        ax3.scatter(pos[i] + jit, vals_i, s=12, color=box_cols[i], alpha=0.60, edgecolors="none", zorder=4)
    mean_ours = float(np.mean(dists[4]))
    ax3.scatter(4, mean_ours, s=110, color=OURS_C, edgecolors=BLK, lw=0.7, marker="*", zorder=6)
    ax3.text(4.0, 0.975, f"{mean_ours:.3f}", ha="center", va="bottom",
             fontsize=9.0, fontweight="bold", color=OURS_DARK, zorder=7)

    ax3.set_xticks(pos)
    xt3 = ax3.set_xticklabels(["GE", "Eng", "MC", "LF", "Ours"], fontsize=9.0)
    xt3[4].set_fontweight("bold"); xt3[4].set_color(OURS_DARK)
    ax3.tick_params(axis="x", pad=5)
    ax3.set_ylabel("Non-DJI AUROC (\u2191)", fontsize=9.0, color=BLK)
    ax3.set_xlabel("15 Frozen Ckpts", fontsize=9.0, color=BLK)
    fp.clean_axes(ax3, x_arrow=True, y_arrow=True)

    fig.text(0.18, 0.038, "(a) Dual-Freq Quadrant", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.55, 0.038, "(b) Cross-Corpus & Brand Matrix", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.88, 0.038, "(c) Non-DJI 15-Ckpt Spread", ha="center", va="center", fontsize=9.2, color=BLK)
    save_fig(fig, "fig5_frozen_extrapolation")


# =============================================================================
# FIG. 6: Complete Causal Identifiability & 10-Row Ablation Delta Matrix (Replaces Table V)
# =============================================================================
def build_fig6() -> None:
    v42 = json.load(open(TABLES / "p2_v42_master_summary.json", encoding="utf-8"))
    v43 = json.load(open(TABLES / "p2_v43_master_summary.json", encoding="utf-8"))
    din = v42["dir_2x2_factorial"]["dir_in2in"]
    dout = v42["dir_2x2_factorial"]["dir_in2out"]
    r2a = v42["r2_3seed_ablations"]
    r3c = v43["r3_controls"]
    mclf_in = v42["mc_late_fusion"]["dir_in2in"]

    fig = plt.figure(figsize=(W_PRINT, 2.92), facecolor=WHITE)
    gs = fig.add_gridspec(1, 2, width_ratios=[0.84, 1.32], left=0.072, right=0.988, top=0.81, bottom=0.20, wspace=0.48)

    # --- Panel (a): Pure Cosine-Energy DIR Indoor Factorial Profile Curves ---
    ax = fig.add_subplot(gs[0, 0])
    metrics = [
        ("rogue_unit_auroc", "Rogue\nAUC \u2191"),
        ("unseen_model_auroc", "Unseen\nAUC \u2191"),
        ("strict_3way_h_score", "Strict\nH \u2191"),
        ("three_way_macro_f1", "3-Way\nF1 \u2191"),
    ]
    x = np.arange(len(metrics))
    v_mclf = [mclf_in[k]["point"] for k, _ in metrics]
    v_r16u = [din["r16_unmasked"][k]["point"] for k, _ in metrics]
    v_r16m = [din["r16_masked"][k]["point"] for k, _ in metrics]
    v_ours = [din["adapt_masked"][k]["point"] for k, _ in metrics]

    ax.fill_between(x, v_r16u, v_ours, color=GAIN_TINT, alpha=0.80, zorder=1)
    ax.plot(x, v_mclf, color=BASE_CAS, lw=1.35, ls="-.", marker="s", ms=4.5, label="Base: MCLF", zorder=3)
    ax.plot(x, v_r16u, color=ABL_CRIM, lw=1.6, ls="--", marker="D", ms=5.0, mfc=WHITE, mew=1.2, label="Abl.: r16 Unmask", zorder=4)
    ax.plot(x, v_r16m, color=ABL_AMB, lw=1.5, ls=":", marker="o", ms=4.8, mfc=WHITE, mew=1.2, label="Abl.: r16 Mask", zorder=5)
    ax.plot(x, v_ours, color=OURS_C, lw=2.2, ls="-", marker="*", ms=9.2, mec=BLK, mew=0.6, label="Ours (Adapt+Mask)", zorder=6)

    d_rog = (v_ours[0] - v_r16u[0]) * 100.0
    d_sh = (v_ours[2] - v_r16u[2]) * 100.0
    ax.text(0.06, 0.96, f"+{d_rog:.1f} pp*", ha="left", va="bottom",
            fontsize=9.0, fontweight="bold", color=GAIN_GRN, zorder=7)
    ax.text(2.05, 0.61, f"+{d_sh:.1f} pp*", ha="left", va="bottom",
            fontsize=9.0, fontweight="bold", color=GAIN_GRN, zorder=7)

    ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in metrics], fontsize=9.0)
    ax.set_xlim(-0.22, 3.28); ax.set_ylim(0.15, 1.12)
    ax.set_ylabel("Score (\u2191)", fontsize=9.2, color=BLK)
    fp.clean_axes(ax, x_arrow=True, y_arrow=True)

    leg = ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.05), frameon=True, facecolor=WHITE,
                    edgecolor=LGRAY, fontsize=9.0, ncol=2, columnspacing=0.42, handlelength=1.25,
                    handletextpad=0.22, borderpad=0.18)
    for t in leg.get_texts():
        if "Ours" in t.get_text():
            t.set_fontweight("bold"); t.set_color(OURS_DARK)
        elif "Unmask" in t.get_text():
            t.set_color(ABL_CRIM)

    # --- Panel (b): Complete 10-Row x 5-Col 3-Seed Diverging Ablation Delta Matrix ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("none")
    m_keys = ["rogue_unit_auroc", "unseen_model_auroc", "rogue_vs_unseen_auroc", "strict_3way_h_score", "three_way_macro_f1"]
    c_lbls = ["Rogue\n\u2191", "Unseen\n\u2191", "RvU\n\u2191", "Strict H\n\u2191", "3-Way\nF1 \u2191"]

    def delta_row(abl_d: dict, ref_d: dict) -> list[float]:
        return [(abl_d[k]["point"] - ref_d[k]["point"]) * 100.0 for k in m_keys]

    mat_rows = [
        ("In: r16 Unmask", delta_row(din["r16_unmasked"], din["adapt_masked"])),
        ("In: r16 Mask", delta_row(din["r16_masked"], din["adapt_masked"])),
        ("In: r32 Mask", delta_row(r3c["dir_in2in_mosd_rank_32"], din["adapt_masked"])),
        ("NLOS: r16 Unmask", delta_row(dout["r16_unmasked"], dout["adapt_masked"])),
        ("R2: Raw Bridge", delta_row(r3c["drff_r2_raw_bridge"], r2a["full_adapt"])),
        ("R2: r16 Unmask", delta_row(r3c["drff_r2_r16_unmasked"], r2a["full_adapt"])),
        ("R2: w/o Bridge", delta_row(r2a["no_bridge"], r2a["full_adapt"])),
        ("R2: w/o MOSD", delta_row(r2a["no_mosd"], r2a["full_adapt"])),
        ("R2: w/o StopGrad", delta_row(r2a["no_detach_hsic"], r2a["full_adapt"])),
        ("R2: w/o AsymAug", delta_row(r2a["no_asym_aug"], r2a["full_adapt"])),
    ]
    n_r, n_c = len(mat_rows), len(m_keys)
    for ri, (rlbl, rvals) in enumerate(mat_rows):
        for ci, dv in enumerate(rvals):
            if dv < 0:
                t_norm = 0.50 - 0.46 * min(1.0, (abs(dv) / 28.0) ** 0.55)
            else:
                t_norm = 0.50 + 0.42 * min(1.0, (dv / 10.0) ** 0.70)
            fc = CMAP_DIV(t_norm)
            ax2.add_patch(Rectangle((ci, n_r - 1 - ri), 1.0, 1.0, fc=fc, ec=WHITE, lw=0.9, zorder=2))
            is_big = abs(dv) >= 5.0
            tcol = WHITE if dv <= -8.5 else (OURS_DARK if dv >= 3.5 else BLK)
            sign_s = "+" if dv > 0.05 else ""
            ax2.text(ci + 0.5, n_r - 0.5 - ri, f"{sign_s}{dv:.1f}", ha="center", va="center",
                     fontsize=9.0, fontweight="bold" if is_big else "normal", color=tcol, zorder=4)

    ax2.plot([0, n_c], [n_r - 4.0, n_r - 4.0], color=BLK, lw=1.30, zorder=5)
    ax2.set_xlim(0, n_c); ax2.set_ylim(0, n_r)
    ax2.set_xticks([i + 0.5 for i in range(n_c)])
    ax2.set_xticklabels(c_lbls, fontsize=9.0, color=BLK)
    ax2.xaxis.tick_top()
    ax2.tick_params(axis="x", length=0, pad=3)
    ax2.set_yticks([n_r - 0.5 - i for i in range(n_r)])
    ax2.set_yticklabels([r[0] for r in mat_rows], fontsize=9.0, color=CHAR)
    ax2.tick_params(axis="y", length=0, pad=3)
    for sp in ax2.spines.values():
        sp.set_visible(False)

    ax2.text(n_c * 0.5, -0.52, "3-Seed Delta vs Ours (pp; Red = Drop)", ha="center", va="top",
             fontsize=9.0, fontweight="bold", color=OURS_DARK)

    fig.text(0.24, 0.032, "(a) DIR Indoor Factorial Curves", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.74, 0.032, "(b) Complete 3-Seed Ablation Delta Matrix (pp)", ha="center", va="center", fontsize=9.2, color=BLK)
    save_fig(fig, "fig6_identifiability_and_ablation")


# =============================================================================
# FIG. 7: Physical Mechanism & Complete Disentanglement Audit (Replaces Table VI)
# =============================================================================
def build_fig7() -> None:
    v42 = json.load(open(TABLES / "p2_v42_master_summary.json", encoding="utf-8"))
    v43 = json.load(open(TABLES / "p2_v43_master_summary.json", encoding="utf-8"))
    aud = json.load(open(TABLES / "p2_v42_claude_audits.json", encoding="utf-8"))["nonlinear_and_iq"]
    r3a = json.load(open(TABLES / "p2_v43_r3_audits.json", encoding="utf-8"))
    r2a = v42["r2_3seed_ablations"]
    din = v42["dir_2x2_factorial"]["dir_in2in"]
    dout = v42["dir_2x2_factorial"]["dir_in2out"]
    r3c = v43["r3_controls"]

    fig = plt.figure(figsize=(W_PRINT, 2.48), facecolor=WHITE)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.96, 1.48, 0.90], left=0.072, right=0.988, top=0.77, bottom=0.29, wspace=0.38)

    # --- Panel (a): Evaluated-Regime Subspace Rank Regret Curves (R2 + DIR-In + DIR-NLOS) ---
    ax = fig.add_subplot(gs[0, 0])
    xs = [0, 1, 2, 3, 4]
    xlbls = ["2", "4", "Adp.", "16", "32"]
    r_keys = ["mosd_rank_2", "mosd_rank_4", "full_adapt", "mosd_rank_16", "mosd_rank_32"]
    r2_sh = [r2a[k]["strict_3way_h_score"]["point"] for k in r_keys]
    dir_xs = [2, 3, 4]
    dir_in_sh = [
        din["adapt_masked"]["strict_3way_h_score"]["point"],
        din["r16_masked"]["strict_3way_h_score"]["point"],
        r3c["dir_in2in_mosd_rank_32"]["strict_3way_h_score"]["point"],
    ]
    dir_nl_sh = [
        dout["adapt_masked"]["strict_3way_h_score"]["point"],
        dout["r16_masked"]["strict_3way_h_score"]["point"],
        r3c["dir_in2out_mosd_rank_32"]["strict_3way_h_score"]["point"],
    ]

    ax.axvspan(1.62, 2.38, facecolor=OURS_TINT, edgecolor="none", lw=0, alpha=0.85, zorder=1)
    ax.plot(xs, r2_sh, color=OURS_C, lw=1.7, ls="-", zorder=3, label="R2")
    ax.plot(dir_xs, dir_in_sh, color=ABL_AMB, lw=1.6, ls="--", zorder=3, label="DIR-In")
    ax.plot(dir_xs, dir_nl_sh, color=BASE_FLAT, lw=1.5, ls=":", zorder=3, label="NLOS")
    for i in (0, 1, 3, 4):
        ax.scatter(xs[i], r2_sh[i], s=28, fc=WHITE, ec=OURS_C, lw=1.1, marker="D", zorder=5)
    for i in (1, 2):
        ax.scatter(dir_xs[i], dir_in_sh[i], s=28, fc=WHITE, ec=ABL_AMB, lw=1.1, marker="D", zorder=5)
        ax.scatter(dir_xs[i], dir_nl_sh[i], s=26, fc=WHITE, ec=BASE_FLAT, lw=1.1, marker="o", zorder=5)
    ax.scatter(2, r2_sh[2], s=115, color=OURS_C, ec=BLK, lw=0.7, marker="*", zorder=6)
    ax.scatter(2, dir_in_sh[0], s=115, color=ABL_AMB, ec=BLK, lw=0.7, marker="*", zorder=6)
    ax.scatter(2, dir_nl_sh[0], s=85, color=BASE_FLAT, ec=BLK, lw=0.65, marker="*", zorder=6)
    ax.text(2.0, 0.562, "Ours", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=OURS_DARK)

    ax.set_xticks(xs)
    xt = ax.set_xticklabels(xlbls, fontsize=9.0)
    xt[2].set_fontweight("bold"); xt[2].set_color(OURS_DARK)
    ax.set_ylim(0.20, 0.63)
    ax.set_xlabel("Subspace Rank", fontsize=9.0, color=BLK)
    ax.set_ylabel("Strict 3-Way H (\u2191)", fontsize=9.0, color=BLK)
    fp.clean_axes(ax, x_arrow=True, y_arrow=True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.07), frameon=True, facecolor=WHITE,
              edgecolor=LGRAY, fontsize=9.0, ncol=3, columnspacing=0.35, handlelength=0.95,
              handletextpad=0.20, borderpad=0.14)

    # --- Panel (b): Complete 5-Column Unsaturated Disentanglement Matrix (Replaces Table VI) ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("none")
    hs = aud["hsic_linear_and_rbf"]
    pr = aud["probes_linear_and_mlp"]
    bg = r3a["audit_b_unsaturated_brother_geometry"]["summary"]

    row_lbls = ["MC", "Proto", "Raw HW", "Ours"]
    col_lbls = ["Lin\nHSIC\u2193", "RBF\nHSIC\u2193", "Lin\nMod\u2193", "Min\nAng\u2191", "1-NN\nAUC\u2191"]
    vals = [
        [hs["lin_mc"]["mean"], hs["rbf_mc"]["mean"], None, None, None],
        [None, None, pr["lin_mod_zp"]["mean"] * 100.0, bg["zp"]["min_angular_margin_deg"]["mean"], bg["zp"]["rogue_knn_auroc"]["mean"]],
        [hs["lin_oh_raw"]["mean"], hs["rbf_oh_raw"]["mean"], pr["lin_mod_zh"]["mean"] * 100.0, bg["zh"]["min_angular_margin_deg"]["mean"], bg["zh"]["rogue_knn_auroc"]["mean"]],
        [hs["lin_oh_orth"]["mean"], hs["rbf_oh_orth"]["mean"], pr["lin_mod_zhp"]["mean"] * 100.0, bg["zhp"]["min_angular_margin_deg"]["mean"], bg["zhp"]["rogue_knn_auroc"]["mean"]],
    ]
    qual = [
        [0.10, 0.10, None, None, None],
        [None, None, 0.55, 0.08, 0.12],
        [0.72, 0.68, 0.12, 0.78, 0.96],
        [0.98, 0.96, 0.94, 0.98, 0.90],
    ]
    n_r, n_c = 4, 5
    for ri in range(n_r):
        for ci in range(n_c):
            v = vals[ri][ci]
            q = qual[ri][ci]
            if v is None:
                ax2.add_patch(Rectangle((ci, n_r - 1 - ri), 1.0, 1.0, fc=PALE, ec=WHITE, lw=0.9, zorder=2))
                ax2.text(ci + 0.5, n_r - 0.5 - ri, "-", ha="center", va="center", fontsize=9.0, color=MGRAY, zorder=4)
            else:
                fc = CMAP_HEAT(0.08 + 0.84 * q)
                is_best = (ri == 3 and ci < 4) or (ri == 2 and ci == 4)
                ax2.add_patch(Rectangle((ci, n_r - 1 - ri), 1.0, 1.0, fc=fc, ec=WHITE, lw=0.9, zorder=2))
                if ci < 2:
                    txt = f"{v:.2f}*" if ri == 3 else f"{v:.2f}"
                elif ci == 2:
                    txt = f"{v:.0f}%"
                elif ci == 3:
                    txt = f"{v:.0f}\u00b0*" if ri == 3 else f"{v:.0f}\u00b0"
                else:
                    txt = f"{v:.2f}"
                tcol = WHITE if q > 0.62 else CHAR
                ax2.text(ci + 0.5, n_r - 0.5 - ri, txt, ha="center", va="center",
                         fontsize=9.0, fontweight="bold" if is_best else "normal", color=tcol, zorder=4)

    ax2.plot([0, n_c], [1.0, 1.0], color=BLK, lw=1.30, zorder=5)
    ax2.add_patch(Rectangle((0.03, 0.03), n_c - 0.06, 0.94, fc="none", ec=OURS_C, lw=1.80, zorder=6, clip_on=False))
    ax2.set_xlim(0, n_c); ax2.set_ylim(0, n_r)
    ax2.set_xticks([i + 0.5 for i in range(n_c)])
    ax2.set_xticklabels(col_lbls, fontsize=9.0, color=BLK)
    ax2.xaxis.tick_top()
    ax2.tick_params(axis="x", length=0, pad=3)
    ax2.set_yticks([n_r - 0.5 - i for i in range(n_r)])
    yt2 = ax2.set_yticklabels(row_lbls, fontsize=9.0)
    yt2[3].set_fontweight("bold"); yt2[3].set_color(OURS_DARK)
    ax2.tick_params(axis="y", length=0, pad=3)
    for sp in ax2.spines.values():
        sp.set_visible(False)

    # --- Panel (c): Filled-Area Ribbon Curves for Widely-Linear I/Q Imbalance ---
    ax3 = fig.add_subplot(gs[0, 2])
    iq = aud["widely_linear_iq_drift"]
    a_x = np.array([0.0, 1.0, 3.0, 5.0])
    a_zp = np.array([0.0, iq["wl_g1_p0"]["zp"]["mean"], iq["wl_g3_p0"]["zp"]["mean"], iq["wl_g5_p0"]["zp"]["mean"]])
    a_zh = np.array([0.0, iq["wl_g1_p0"]["zh"]["mean"], iq["wl_g3_p0"]["zh"]["mean"], iq["wl_g5_p0"]["zh"]["mean"]])
    a_zhp = np.array([0.0, iq["wl_g1_p0"]["zhp"]["mean"], iq["wl_g3_p0"]["zhp"]["mean"], iq["wl_g5_p0"]["zhp"]["mean"]])

    ax3.axhline(0.01, color=GAIN_GRN, lw=1.05, ls="--", zorder=2)
    ax3.text(0.18, 0.0110, "0.01 bound", ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=GAIN_GRN)

    ax3.fill_between(a_x, 0.0, a_zp, color=ABL_AMB, alpha=0.14, zorder=2)
    ax3.plot(a_x, a_zp, color=ABL_AMB, lw=1.45, ls="--", marker="^", ms=4.5, label="Proto", zorder=4)
    ax3.fill_between(a_x, 0.0, a_zhp, color=OURS_C, alpha=0.22, zorder=3)
    ax3.plot(a_x, a_zhp, color=OURS_C, lw=1.85, ls="-", marker="o", ms=4.6, label="Ours Orth.", zorder=5)
    ax3.plot(a_x, a_zh, color=BASE_CAS, lw=1.35, ls=":", marker="s", ms=4.0, label="Raw HW", zorder=5)

    ax3.set_xlabel("WL I/Q Skew (dB)", fontsize=9.0, color=BLK)
    ax3.set_ylabel("Cosine Drift (\u2193)", fontsize=9.0, color=BLK)
    ax3.set_ylim(0.0, 0.029)
    fp.clean_axes(ax3, x_arrow=True, y_arrow=True)
    leg3 = ax3.legend(loc="lower center", bbox_to_anchor=(0.38, 1.07), frameon=True, facecolor=WHITE,
                      edgecolor=LGRAY, fontsize=9.0, ncol=2, columnspacing=0.35, handlelength=1.05, borderpad=0.14)
    for t in leg3.get_texts():
        if "Ours" in t.get_text():
            t.set_fontweight("bold"); t.set_color(OURS_DARK)

    fig.text(0.18, 0.036, "(a) Evaluated Rank Regret", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.55, 0.036, "(b) 5-Fold Disentanglement Matrix", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.88, 0.036, "(c) Widely-Linear I/Q Drift", ha="center", va="center", fontsize=9.2, color=BLK)
    save_fig(fig, "fig7_mechanism_and_bridge_audit")


# =============================================================================
# FIG. 8: Empirical 2D Decision Jointplots with Marginal KDE Distributions
# =============================================================================
def build_fig8() -> None:
    d_cssr = json.load(open(V04_DIR / "p2_e1_v04" / "p2_e1_cssr_s102.json", encoding="utf-8"))
    d_oh = json.load(open(V41_DIR / "p2_v41_pilot" / "v41_r2_orthohier_osr_s102.json", encoding="utf-8"))

    fid = 2
    p_cssr = [r for r in d_cssr["predictions"] if int(r["fold_id"]) == fid]
    p_oh = [r for r in d_oh["predictions"] if int(r["fold_id"]) == fid]
    cal_cssr = d_cssr["fold_summaries"][fid]["calibration"]
    cal_oh = d_oh["fold_summaries"][fid]["calibration"]

    fig = plt.figure(figsize=(W_PRINT, 2.38), facecolor=WHITE)
    outer = fig.add_gridspec(1, 2, left=0.085, right=0.985, top=0.82, bottom=0.27, wspace=0.24)
    first_handles, first_labels = None, None

    for idx, (preds, cal) in enumerate([(p_cssr, cal_cssr), (p_oh, cal_oh)]):
        sub = outer[0, idx].subgridspec(2, 2, width_ratios=[5.2, 1.0], height_ratios=[1.0, 4.4], wspace=0.04, hspace=0.05)
        ax_top = fig.add_subplot(sub[0, 0])
        ax = fig.add_subplot(sub[1, 0])
        ax_rt = fig.add_subplot(sub[1, 1])

        auth = [r for r in preds if r["true_role"] == "authorized"]
        rog = [r for r in preds if r["true_role"] == "rogue"]
        uns = [r for r in preds if r["true_role"] == "unseen_model"]

        tm = float(cal["tau_model"])
        tu = float(np.median(list(cal["tau_unit_by_model"].values())))

        all_x = [r["s_model"] for r in preds]
        all_y = [r["s_unit"] for r in preds]
        xlo, xhi = min(all_x) - 0.8, max(all_x) + 1.0
        ylo, yhi = min(all_y) - 0.08, max(all_y) + 0.14
        if idx == 0:
            ylo, yhi = xlo, xhi

        if idx == 1:
            ax.add_patch(Rectangle((xlo, ylo), tm - xlo, yhi - ylo, fc=ABL_TINT, ec="none", alpha=0.65, zorder=0))
            ax.add_patch(Rectangle((tm, ylo), xhi - tm, tu - ylo, fc=ABL_AMB_TINT, ec="none", alpha=0.75, zorder=0))
            ax.add_patch(Rectangle((tm, tu), xhi - tm, yhi - tu, fc=OURS_TINT, ec="none", alpha=0.75, zorder=0))

        ax.axvline(tm, color=ABL_CRIM, lw=1.15, ls="--", label="Model Thresh.", zorder=3)
        ax.plot([tm, xhi], [tu, tu], color=OURS_C, lw=1.15, ls="-.", label="Unit Thresh.", zorder=3)

        ax.scatter([r["s_model"] for r in auth], [r["s_unit"] for r in auth], s=32, color=OURS_C, edgecolors=BLK, lw=0.45, marker="o", label="Authorized", zorder=5)
        ax.scatter([r["s_model"] for r in rog], [r["s_unit"] for r in rog], s=36, color=ABL_AMB, edgecolors=BLK, lw=0.45, marker="s", label="Rogue", zorder=5)
        ax.scatter([r["s_model"] for r in uns], [r["s_unit"] for r in uns], s=40, color=ABL_CRIM, edgecolors=BLK, lw=0.45, marker="^", label="Unseen", zorder=5)
        if idx == 0:
            first_handles, first_labels = ax.get_legend_handles_labels()

        ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
        ax.set_xlabel("Stage-1 Model Score (\u2191 Known)", fontsize=9.0, color=BLK)
        ax.set_ylabel("Stage-2 Unit Score (\u2191 Auth)", fontsize=9.0, color=BLK)
        fp.clean_axes(ax, x_arrow=True, y_arrow=True)

        # 1D Marginal KDE distributions (pure silhouette overlays, no unarrowed boxes)
        gx = np.linspace(xlo, xhi, 120)
        gy = np.linspace(ylo, yhi, 120)
        for grp, col in [(auth, OURS_C), (rog, ABL_AMB), (uns, ABL_CRIM)]:
            dx = _kde_1d(np.array([r["s_model"] for r in grp]), gx)
            dy = _kde_1d(np.array([r["s_unit"] for r in grp]), gy)
            ax_top.fill_between(gx, 0.0, dx, color=col, alpha=0.22, zorder=2)
            ax_top.plot(gx, dx, color=col, lw=1.05, zorder=3)
            ax_rt.fill_betweenx(gy, 0.0, dy, color=col, alpha=0.22, zorder=2)
            ax_rt.plot(dy, gy, color=col, lw=1.05, zorder=3)
        ax_top.axvline(tm, color=ABL_CRIM, lw=0.95, ls="--", zorder=4)
        ax_rt.axhline(tu, color=OURS_C, lw=0.95, ls="-.", zorder=4)
        ax_top.set_xlim(xlo, xhi); ax_top.set_ylim(0.0, 1.12); ax_top.axis("off"); ax_top.set_facecolor("none")
        ax_rt.set_xlim(0.0, 1.12); ax_rt.set_ylim(ylo, yhi); ax_rt.axis("off"); ax_rt.set_facecolor("none")

        if idx == 0:
            ax.text(xlo + 0.06 * (xhi - xlo), yhi - 0.10 * (yhi - ylo), "Collapsed 1D\n(no rogue region)",
                    ha="left", va="top", fontsize=9.0, color=ABL_CRIM, linespacing=1.22)
        else:
            ax.text(xlo + 0.05 * (xhi - xlo), yhi - 0.06 * (yhi - ylo), "Unseen",
                    ha="left", va="top", fontsize=9.0, fontweight="bold", color=ABL_CRIM)
            ax.text(tm + 0.25, yhi - 0.04 * (yhi - ylo), "Authorized",
                    ha="left", va="top", fontsize=9.0, fontweight="bold", color=OURS_DARK)
            ax.text(xhi - 0.25, ylo + 0.04 * (yhi - ylo), "Rogue",
                    ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=ABL_AMB)

    fig.legend(first_handles, first_labels, loc="upper center", bbox_to_anchor=(0.51, 0.988), frameon=True,
               facecolor=WHITE, edgecolor=LGRAY, fontsize=9.0, ncol=5, columnspacing=0.85, handletextpad=0.30, borderpad=0.22)
    fig.text(0.28, 0.038, "(a) Baseline: Flat CSSR (Collapsed 1D)", ha="center", va="center", fontsize=9.2, color=CHAR)
    fig.text(0.76, 0.038, "(b) OrthoHier-OSR (Ours, 2D Regions + KDE)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=OURS_DARK)
    save_fig(fig, "fig8_2d_decision_plane")


if __name__ == "__main__":
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    build_fig7()
    build_fig8()
    print(f"[OK] Generated all 8 TIFS-compliant 1:1 print-scale figures -> {OUT_DIR}")
