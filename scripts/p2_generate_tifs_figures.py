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
# FIG. 1: Symmetric 3-Column Physical Scene -> Real Signals -> Fleet & 2D Plane
# =============================================================================
def build_fig1() -> None:
    sig = np.load(SIG_NPZ)
    H_IN = 2.94
    fig = plt.figure(figsize=(W_PRINT, H_IN), facecolor=WHITE)

    ax_bg = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_bg.set_xlim(0, 1); ax_bg.set_ylim(0, 1); ax_bg.axis("off")

    # Shared global horizontal symmetry rails across ALL 3 columns:
    #   Top band:    y in [0.605, 0.900] (mid = 0.752)
    #   Bottom band: y in [0.220, 0.505] (mid = 0.362)
    #   Subcaptions: y = 0.112
    #   Legend bar:  y = 0.032 (divider at 0.068)

    # -------------------------------------------------------------------------
    # Column (a): Symmetric 2x2 Quadrant Airspace Interception (x in [0.008, 0.288])
    # -------------------------------------------------------------------------
    ax_a = fig.add_axes([0.008, 0.205, 0.280, 0.715])
    ax_a.set_xlim(0, 1); ax_a.set_ylim(0, 1); ax_a.axis("off")
    a_aspect = (0.280 * W_PRINT) / (0.715 * H_IN)

    # Subtle symmetric outer card framing the 2x2 physical interception scene
    ax_a.add_patch(FancyBboxPatch((0.015, 0.015), 0.970, 0.970, boxstyle="round,pad=0.005,rounding_size=0.025",
                                  fc=WHITE, ec="#DCE2EA", lw=0.85, zorder=0))

    # Top-Left (Authorized) & Top-Right (Same-Model Rogue) — strictly symmetric x=0.25 vs 0.75, y=0.72
    place_rgba(ax_a, ASSETS_DIR / "hw_uav_fleet.png", 0.25, 0.72, 0.28, a_aspect, zorder=4)
    ax_a.scatter([0.07], [0.945], s=28, color=SLATE, edgecolors=BLK, lw=0.5, marker="o", zorder=6)
    ax_a.text(0.12, 0.945, "Authorized", ha="left", va="center", fontsize=9.0, color=BLK, zorder=6)

    place_rgba(ax_a, ASSETS_DIR / "hw_uav_fleet.png", 0.75, 0.72, 0.28, a_aspect, zorder=4)
    ax_a.scatter([0.60], [0.945], s=30, facecolors=WHITE, edgecolors=CHAR, lw=1.15, marker="s", zorder=6)
    ax_a.text(0.65, 0.945, "Rogue", ha="left", va="center", fontsize=9.0, color=BLK, zorder=6)

    # Centered symmetric link between Authorized and Rogue (wide-open clearance above drone PNG boxes!)
    fp.arrow(ax_a, [(0.44, 0.72), (0.56, 0.72)], color=CRIM, lw=0.95, ls="--", double=True, head_pt=4.0, width_pt=2.8)
    ax_a.text(0.50, 0.875, "Same model", ha="center", va="center", fontsize=9.0, color=CRIM, zorder=6)

    # Bottom-Left (Unseen Model) & Bottom-Right (Passive Rx) — strictly symmetric x=0.25 vs 0.75, y=0.28
    place_rgba(ax_a, ASSETS_DIR / "hw_uav_unseen.png", 0.25, 0.30, 0.34, a_aspect, zorder=4)
    ax_a.scatter([0.07], [0.475], s=32, color=CRIM, edgecolors=BLK, lw=0.5, marker="^", zorder=6)
    ax_a.text(0.12, 0.475, "Unseen", ha="left", va="center", fontsize=9.0, color=BLK, zorder=6)
    ax_a.text(0.25, 0.085, "New protocol", ha="center", va="center", fontsize=9.0, color=CRIM, zorder=6)

    place_rgba(ax_a, ASSETS_DIR / "hw_usrp_rx.png", 0.75, 0.29, 0.32, a_aspect, zorder=4)
    ax_a.text(0.75, 0.085, "Passive Rx", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, zorder=6)

    # Converging RF propagation arcs & rays to USRP antenna tip
    ant_x, ant_y = 0.73, 0.465
    for r_arc in (0.055, 0.10):
        ax_a.add_patch(Arc((ant_x, ant_y), r_arc * 1.35, r_arc * 1.35 * a_aspect,
                           angle=0, theta1=78, theta2=195, color=DGRAY, lw=0.80, ls="-", zorder=3))
    ax_a.plot([0.36, ant_x - 0.07], [0.68, ant_y + 0.03], color=SLATE, lw=0.90, ls="--", zorder=2)
    ax_a.plot([0.75, ant_x + 0.01], [0.65, ant_y + 0.06], color=DGRAY, lw=0.90, ls="--", zorder=2)
    ax_a.plot([0.43, ant_x - 0.07], [0.32, ant_y - 0.01], color=CRIM, lw=0.90, ls=":", zorder=2)

    # -------------------------------------------------------------------------
    # Symmetric Center Connector (a) -> Dual Views Processor -> (b)
    # -------------------------------------------------------------------------
    fp.box(ax_bg, 0.303, 0.500, 0.062, 0.155, fc=PALE, ec=CHAR, lw=0.95, r=0.010)
    ax_bg.text(0.334, 0.578, "Dual\nViews", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, linespacing=1.15, zorder=6)

    fp.arrow(ax_bg, [(0.288, 0.388), (0.334, 0.388), (0.334, 0.500)], color=BLK, lw=1.05, head_pt=5.0, width_pt=3.4)
    ax_bg.text(0.334, 0.340, "RF Burst", ha="center", va="center", fontsize=9.0, color=BLK, zorder=6)

    # Symmetric upper & lower forks from Dual Views -> Macro Corr. (mid 0.778) & Micro Phase (mid 0.388)
    fp.arrow(ax_bg, [(0.334, 0.655), (0.334, 0.778), (0.396, 0.778)], color=SLATE, lw=1.05, head_pt=5.0, width_pt=3.4)
    fp.arrow(ax_bg, [(0.365, 0.540), (0.380, 0.540), (0.380, 0.388), (0.396, 0.388)], color=SLATE, lw=1.05, head_pt=5.0, width_pt=3.4)

    # -------------------------------------------------------------------------
    # Column (b): Real Recorded RF Signatures — Exact Symmetric Top/Bottom Bands
    # -------------------------------------------------------------------------
    ax_b1 = fig.add_axes([0.440, 0.640, 0.236, 0.275])
    lags = np.arange(15, 155)
    ac_a = sig["auth_acorr_all"].mean(0)[15:155]
    ac_r = sig["rogue_acorr_all"].mean(0)[15:155]
    ac_u = sig["unseen_acorr_all"].mean(0)[15:155]

    ax_b1.plot(lags, ac_a, color=SLATE, lw=1.20, ls="-", zorder=4)
    ax_b1.plot(lags, ac_r, color=CHAR, lw=1.00, ls="--", zorder=3)
    ax_b1.plot(lags, ac_u, color=CRIM, lw=1.10, ls=":", zorder=5)
    ax_b1.scatter([33, 133], [ac_a[33 - 15], ac_r[133 - 15]], s=18, color=SLATE, zorder=6)
    ax_b1.scatter([55, 77], [ac_u[55 - 15], ac_u[77 - 15]], s=20, color=CRIM, marker="^", zorder=6)
    ax_b1.text(108, 1.92, "Unseen shift", ha="center", va="center", fontsize=9.0, color=CRIM, zorder=7)
    ax_b1.text(108, 1.18, "Shared", ha="center", va="center", fontsize=9.0, color=OURS_DARK, zorder=7)
    ax_b1.set_xlim(12, 158); ax_b1.set_ylim(-0.55, 2.32)
    ax_b1.set_xticks([33, 77, 133]); ax_b1.set_yticks([0.0, 1.0, 2.0])
    ax_b1.set_xlabel("Autocorr. Lag", fontsize=9.0, labelpad=1.2, color=BLK)
    ax_b1.set_ylabel("Macro Corr.", fontsize=9.0, labelpad=1.2, color=BLK)
    fp.clean_axes(ax_b1, x_arrow=True, y_arrow=True)

    ax_b2 = fig.add_axes([0.440, 0.268, 0.236, 0.245])
    ns = np.arange(0, 150)
    tr_a = sig["auth_trans_all"][:, 2, :150].mean(0)
    tr_r = sig["rogue_trans_all"][:, 2, :150].mean(0)
    ax_b2.plot(ns, tr_a, color=SLATE, lw=1.10, ls="-", zorder=4)
    ax_b2.plot(ns, tr_r, color=CHAR, lw=1.00, ls="--", zorder=3)
    ax_b2.axhline(tr_a.mean(), color=SLATE, lw=0.75, ls=":", alpha=0.85, zorder=2)
    ax_b2.axhline(tr_r.mean(), color=CRIM, lw=0.75, ls=":", alpha=0.85, zorder=2)
    ax_b2.text(78, 0.23, "Hardware gap", ha="center", va="center", fontsize=9.0, color=BLK, bbox=WPILL, zorder=6)
    ax_b2.set_xlim(-6, 156); ax_b2.set_ylim(0.14, 0.94)
    ax_b2.set_xticks([25, 75, 125]); ax_b2.set_yticks([0.3, 0.6, 0.9])
    ax_b2.set_xlabel("Post-Onset Sample", fontsize=9.0, labelpad=1.2, color=BLK)
    ax_b2.set_ylabel("Micro Phase", fontsize=9.0, labelpad=1.2, color=BLK)
    fp.clean_axes(ax_b2, x_arrow=True, y_arrow=True)

    # Symmetric routing arrows (b) -> (c)
    fp.arrow(ax_bg, [(0.684, 0.778), (0.706, 0.778), (0.706, 0.440), (0.742, 0.440)], color=SLATE, lw=1.05, head_pt=4.8, width_pt=3.4)
    fp.arrow(ax_bg, [(0.684, 0.365), (0.742, 0.365)], color=SLATE, lw=1.05, head_pt=4.8, width_pt=3.4)

    # -------------------------------------------------------------------------
    # Column (c): Symmetrically Aligned Fleet Split Card + 2D Decision Plane
    # -------------------------------------------------------------------------
    ax_c1 = fig.add_axes([0.742, 0.640, 0.248, 0.280])
    ax_c1.set_xlim(0, 1); ax_c1.set_ylim(0, 1); ax_c1.axis("off")
    ax_c1.add_patch(FancyBboxPatch((0.015, 0.015), 0.970, 0.970, boxstyle="round,pad=0.005,rounding_size=0.025",
                                   fc=WHITE, ec="#DCE2EA", lw=0.85, zorder=0))
    ax_c1.text(0.50, 0.90, "Fleet Enrollment Split", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK)

    ys = [0.74, 0.60, 0.43, 0.28, 0.11]
    row_specs = [
        ("Multi-Unit", [("o", SLATE), ("o", SLATE), ("o", SLATE), ("s", CHAR)]),
        ("",           [("o", SLATE), ("o", SLATE), ("s", CHAR)]),
        ("Single-Unit",[("o", SLATE)]),
        ("",           [("o", SLATE)]),
        ("Unseen",     [("^", CRIM), ("^", CRIM)]),
    ]
    ax_c1.add_patch(FancyBboxPatch((0.42, 0.195), 0.535, 0.320, boxstyle="round,pad=0.01,rounding_size=0.02",
                                   fc=PALE_CRIM, ec=CRIM, lw=0.90, ls="--", zorder=1))
    ax_c1.text(0.745, 0.355, "Gauge\nnon-ID", ha="center", va="center", fontsize=9.0, color=CRIM, linespacing=1.06, zorder=3)

    for y, (rlbl, items) in zip(ys, row_specs):
        if rlbl:
            ax_c1.text(0.04, y, rlbl, ha="left", va="center", fontsize=9.0, color=BLK)
        for j, (mk, col) in enumerate(items):
            xj = 0.48 + j * 0.12
            if mk == "o":
                ax_c1.scatter([xj], [y], s=26, color=col, edgecolors=BLK, lw=0.5, marker="o", zorder=4)
            elif mk == "s":
                ax_c1.scatter([xj], [y], s=28, facecolors=WHITE, edgecolors=col, lw=1.1, marker="s", zorder=4)
            else:
                ax_c1.scatter([xj], [y], s=30, color=col, edgecolors=BLK, lw=0.5, marker="^", zorder=4)

    # Centered downward Guard arrow directly linking Fleet Split -> 2D Decision Plane
    fp.arrow(ax_bg, [(0.866, 0.635), (0.866, 0.525)], color=CRIM, lw=1.05, ls="--", head_pt=4.8, width_pt=3.4)
    ax_bg.text(0.880, 0.580, "Guard", ha="left", va="center", fontsize=9.0, fontweight="bold", color=CRIM, zorder=6)

    ax_c2 = fig.add_axes([0.774, 0.268, 0.214, 0.245])
    ax_c2.set_xlim(0, 1); ax_c2.set_ylim(0, 1)
    ax_c2.add_patch(Rectangle((0, 0), 0.38, 1.0, fc=PALE_CRIM, ec="none", zorder=0))
    ax_c2.add_patch(Rectangle((0.38, 0), 0.62, 0.50, fc=PALE, ec="none", zorder=0))
    ax_c2.add_patch(Rectangle((0.38, 0.50), 0.62, 0.50, fc=PALE_SLATE, ec="none", zorder=0))
    ax_c2.plot([0.38, 0.38], [0, 0.96], color=CRIM, lw=1.1, ls="--", zorder=2)
    ax_c2.plot([0.38, 0.96], [0.50, 0.50], color=SLATE, lw=1.1, ls="-.", zorder=2)

    ax_c2.scatter([0.60, 0.74, 0.85], [0.68, 0.78, 0.65], s=22, color=SLATE, edgecolors=BLK, lw=0.4, marker="o", zorder=4)
    ax_c2.scatter([0.55, 0.71, 0.86], [0.33, 0.39, 0.30], s=24, facecolors=WHITE, edgecolors=CHAR, lw=1.0, marker="s", zorder=4)
    ax_c2.scatter([0.14, 0.25, 0.19], [0.68, 0.38, 0.20], s=26, color=CRIM, edgecolors=BLK, lw=0.4, marker="^", zorder=4)

    ax_c2.text(0.19, 0.88, "Uns.", ha="center", va="center", fontsize=9.0, fontweight="bold", color=CRIM, zorder=5)
    ax_c2.text(0.69, 0.89, "Auth.", ha="center", va="center", fontsize=9.0, fontweight="bold", color=OURS_DARK, zorder=5)
    ax_c2.text(0.69, 0.12, "Rogue", ha="center", va="center", fontsize=9.0, fontweight="bold", color=CHAR, zorder=5)
    ax_c2.set_xticks([]); ax_c2.set_yticks([])
    ax_c2.set_xlabel("Model Score", fontsize=9.0, labelpad=2.0, color=BLK)
    ax_c2.set_ylabel("Unit Score", fontsize=9.0, labelpad=2.0, color=BLK)
    fp.clean_axes(ax_c2, x_arrow=True, y_arrow=True)

    # Strictly centered subcaptions at exact column midpoints
    ax_bg.text(0.148, 0.106, "(a) Airspace Interception", ha="center", va="center", fontsize=9.2, color=BLK)
    ax_bg.text(0.552, 0.106, "(b) Extracted Real Signals", ha="center", va="center", fontsize=9.2, color=BLK)
    ax_bg.text(0.866, 0.106, "(c) Fleet Split & 2D Plane", ha="center", va="center", fontsize=9.2, color=BLK)

    # Symmetrically distributed unified bottom key strip
    ax_bg.plot([0.012, 0.988], [0.065, 0.065], color=LGRAY, lw=0.75)
    ax_bg.scatter([0.065], [0.030], s=30, color=SLATE, edgecolors=BLK, lw=0.5, marker="o", zorder=5)
    ax_bg.text(0.081, 0.030, "Authorized Unit", ha="left", va="center", fontsize=9.0, color=BLK)
    ax_bg.scatter([0.295], [0.030], s=32, facecolors=WHITE, edgecolors=CHAR, lw=1.15, marker="s", zorder=5)
    ax_bg.text(0.311, 0.030, "Same-Model Rogue", ha="left", va="center", fontsize=9.0, color=BLK)
    ax_bg.scatter([0.555], [0.030], s=34, color=CRIM, edgecolors=BLK, lw=0.5, marker="^", zorder=5)
    ax_bg.text(0.571, 0.030, "Unseen Model", ha="left", va="center", fontsize=9.0, color=BLK)
    ax_bg.plot([0.755, 0.795], [0.030, 0.030], color=CRIM, lw=1.15, ls="--")
    ax_bg.text(0.805, 0.030, "Boundary / Guard", ha="left", va="center", fontsize=9.0, color=BLK)

    save_fig(fig, "fig1_problem_paradigm")


# =============================================================================
# FIG. 2: Modular Block-Coded OrthoHier-OSR Network Architecture
# =============================================================================
def build_fig2() -> None:
    sig = np.load(SIG_NPZ)
    H_IN = 3.34
    fig = plt.figure(figsize=(W_PRINT, H_IN), facecolor=WHITE)

    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    # Standardized modular block palette (colorblind-safe, pure-white IEEE TIFS tone)
    C_RES_FC, C_RES_EC = "#DCE9F8", "#1D5A96"      # Steel-Blue: Res2d (3x3)
    C_C1D_FC, C_C1D_EC = "#FDECD4", "#B4621A"      # Warm Amber: Conv1d (s=2)
    C_DIL_FC, C_DIL_EC = "#D6EFEF", "#146C78"      # Teal: Dil. Stem (d=1,2)
    C_GEM_FC, C_GEM_EC = "#D8EFE2", "#2E7D52"      # Sage-Green: GeM Pool
    C_MLP_FC, C_MLP_EC = "#EBE4F6", "#5B438A"      # Lavender: MLP-LN (256->128)
    C_GAT_FC, C_GAT_EC = "#FCE4E4", CRIM           # Soft Coral: Residual sigma-Gate

    def draw_mod_block(x0: float, y0: float, w: float, h: float,
                       fc: str, ec: str, stacked: bool = False, lw: float = 0.95, r: float = 0.007) -> None:
        """Draw a standardized modular layer rectangle (with optional stacked-depth layer cue)."""
        if stacked:
            ax.add_patch(FancyBboxPatch(
                (x0 + 0.0038, y0 + 0.0075), w, h,
                boxstyle=f"round,pad=0.0,rounding_size={r}",
                fc=WHITE, ec=ec, lw=0.65, alpha=0.65, zorder=2,
            ))
        ax.add_patch(FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            fc=fc, ec=ec, lw=lw, zorder=3,
        ))

    def draw_sharp_layer_stack(xc: float, y_mid: float, w: float, h: float,
                               fc: str, ec: str, n_sheets: int = 1,
                               lw: float = 0.88) -> tuple[float, float, float]:
        """Draw crisp right-angle (zero-radius) multi-sheet stack where sheet count conveys channel depth."""
        dx_s, dy_s = 0.0028, 0.0044
        tot_dx = (n_sheets - 1) * dx_s
        tot_dy = (n_sheets - 1) * dy_s
        x0 = xc - 0.5 * (w + tot_dx)
        y0 = y_mid - 0.5 * (h + tot_dy)
        # Subtle back-to-front right-angle stacked feature-map sheets
        for s_i in range(n_sheets - 1, 0, -1):
            ax.add_patch(Rectangle(
                (x0 + s_i * dx_s, y0 + s_i * dy_s), w, h,
                fc=WHITE, ec=ec, lw=0.68, zorder=2 + (n_sheets - s_i) * 0.1,
            ))
        ax.add_patch(Rectangle(
            (x0, y0), w, h,
            fc=fc, ec=ec, lw=lw, zorder=3.5,
        ))
        return x0, x0 + w + tot_dx, y0

    def draw_layer_chain(y_mid: float, y_lbl: float, specs: list, fc: str, ec: str,
                         x_gem: float = 0.458, w_gem: float = 0.010,
                         h_gem: float = 0.056) -> None:
        """Draw sharp right-angle stacked layers (count encodes channels) with labels cleanly BELOW."""
        prev_right = None
        for xc, w, h, n_sh, ch_lbl in specs:
            x_left, x_right, _ = draw_sharp_layer_stack(xc, y_mid, w, h, fc, ec, n_sheets=n_sh)
            if prev_right is not None:
                ax.plot([prev_right, x_left], [y_mid, y_mid], color=CHAR, lw=0.90, zorder=2)
            ax.text(xc, y_lbl, ch_lbl, ha="center", va="center",
                    fontsize=9.0, fontweight="bold", color=ec, zorder=5)
            prev_right = x_right
        # Connect cleanly into sharp right-angle Green GeM Pool bar
        ax.plot([prev_right, x_gem], [y_mid, y_mid], color=CHAR, lw=0.90, zorder=2)
        ax.add_patch(Rectangle(
            (x_gem, y_mid - 0.5 * h_gem), w_gem, h_gem,
            fc=C_GEM_FC, ec=C_GEM_EC, lw=0.90, zorder=3.5,
        ))

    # 4 clean balanced architectural stage headers (GN8+SiLU stated once for Stage 2)
    stages = [
        (0.006, 0.236, "1. Input & Dual Views"),
        (0.250, 0.594, "2. Dual Encoders (GN8+SiLU)"),
        (0.604, 0.802, "3. Guarded Asym-MOSD"),
        (0.818, 0.990, "4. Dual Heads & Router"),
    ]
    for x0, x1, lbl in stages:
        ax.plot([x0, x1], [0.934, 0.934], color=LGRAY, lw=0.85)
        ax.text(0.5 * (x0 + x1), 0.968, lbl, ha="center", va="center", fontsize=9.1, fontweight="bold", color=BLK)

    # -------------------------------------------------------------------------
    # STAGE 1: Real Recorded I/Q Burst -> Macro Protocol & Micro Hardware Views
    # -------------------------------------------------------------------------
    ax_iq = fig.add_axes([0.010, 0.432, 0.080, 0.214])
    iq = sig["auth_iq"][:3200]
    env = np.sqrt(iq[:, 0] ** 2 + iq[:, 1] ** 2)
    t_s = np.arange(len(iq))
    ax_iq.plot(t_s, iq[:, 0], color=LGRAY, lw=0.40, zorder=2)
    ax_iq.plot(t_s, env, color=SLATE, lw=0.90, zorder=3)
    ax_iq.axvline(512, color=CRIM, lw=0.90, ls="--", zorder=4)
    ax_iq.set_xlim(0, 3200); ax_iq.set_ylim(-1.95, 2.15)
    ax_iq.set_xticks([]); ax_iq.set_yticks([])
    fp.clean_axes(ax_iq, x_arrow=True, y_arrow=True)
    ax.text(0.050, 0.684, "Onset 512", ha="center", va="center", fontsize=9.0, color=CRIM)
    ax.text(0.050, 0.388, "I/Q Burst", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK)
    ax.text(0.050, 0.340, "16,384 pts", ha="center", va="center", fontsize=9.0, color=CHAR)

    # Split arrows I/Q -> Top Macro View & Bottom Micro View
    fp.arrow(ax, [(0.092, 0.568), (0.102, 0.568), (0.102, 0.742), (0.112, 0.742)], color=BLK, lw=1.0, head_pt=4.6, width_pt=3.2)
    fp.arrow(ax, [(0.092, 0.506), (0.102, 0.506), (0.102, 0.336), (0.112, 0.336)], color=BLK, lw=1.0, head_pt=4.6, width_pt=3.2)

    # Top Macro View bundle
    ax.add_patch(FancyBboxPatch((0.112, 0.602), 0.122, 0.278, boxstyle="round,pad=0.003,rounding_size=0.008",
                                fc=WHITE, ec=LGRAY, lw=0.85, zorder=1))
    ax_stft = fig.add_axes([0.117, 0.748, 0.053, 0.116])
    ax_stft.imshow(sig["auth_stft"], aspect="auto", origin="lower", cmap=CMAP_SLATE, interpolation="nearest")
    ax_stft.axis("off")
    ax.add_patch(Rectangle((0.117, 0.748), 0.053, 0.116, fc="none", ec=CHAR, lw=0.65, zorder=5))

    ax_psd = fig.add_axes([0.177, 0.748, 0.052, 0.116])
    ax_psd.plot(sig["auth_psd_all"].mean(0), color=SLATE, lw=0.90)
    ax_psd.set_xticks([]); ax_psd.set_yticks([])
    fp.clean_axes(ax_psd, x_arrow=True, y_arrow=True)

    ax.text(0.173, 0.902, "Macro View Vp", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK)
    ax.text(0.173, 0.700, "STFT [1,96,T]", ha="center", va="center", fontsize=9.0, color=CHAR)
    ax.text(0.173, 0.638, "PSD+ACorr [256]", ha="center", va="center", fontsize=9.0, color=CHAR)

    # Bottom Micro View bundle
    ax.add_patch(FancyBboxPatch((0.112, 0.194), 0.122, 0.278, boxstyle="round,pad=0.003,rounding_size=0.008",
                                fc=WHITE, ec=LGRAY, lw=0.85, zorder=1))
    ax_pq = fig.add_axes([0.117, 0.340, 0.053, 0.116])
    ax_pq.imshow(sig["auth_pq_win"][0], aspect="auto", origin="lower", cmap=CMAP_GRAY_SLATE, vmin=-1, vmax=1, interpolation="nearest")
    ax_pq.axis("off")
    ax.add_patch(Rectangle((0.117, 0.340), 0.053, 0.116, fc="none", ec=CHAR, lw=0.65, zorder=5))

    ax_tr = fig.add_axes([0.177, 0.340, 0.052, 0.116])
    ax_tr.plot(sig["auth_trans_all"][:, 2, :150].mean(0), color=SLATE, lw=0.90)
    ax_tr.set_xticks([]); ax_tr.set_yticks([])
    fp.clean_axes(ax_tr, x_arrow=True, y_arrow=True)

    ax.text(0.173, 0.494, "Micro View Vh", ha="center", va="center", fontsize=9.0, fontweight="bold", color=OURS_DARK)
    ax.text(0.173, 0.292, "Phase Q [2,96,T]", ha="center", va="center", fontsize=9.0, color=CHAR)
    ax.text(0.173, 0.230, "Trans. [5,2048]", ha="center", va="center", fontsize=9.0, color=CHAR)

    # Stage 1 -> Stage 2 arrows into sharp multi-layer branches
    fp.arrow(ax, [(0.234, 0.834), (0.264, 0.834)], color=BLK, lw=0.95, head_pt=4.0, width_pt=2.6)
    ax.plot([0.234, 0.243], [0.656, 0.656], color=BLK, lw=0.95, zorder=4)
    ax.plot([0.243, 0.243], [0.598, 0.716], color=BLK, lw=0.95, zorder=4)
    fp.arrow(ax, [(0.243, 0.716), (0.264, 0.716)], color=BLK, lw=0.95, head_pt=4.0, width_pt=2.6)
    fp.arrow(ax, [(0.243, 0.598), (0.264, 0.598)], color=BLK, lw=0.95, head_pt=4.0, width_pt=2.6)
    fp.arrow(ax, [(0.234, 0.410), (0.254, 0.410)], color=BLK, lw=0.95, head_pt=4.0, width_pt=2.6)
    fp.arrow(ax, [(0.234, 0.258), (0.260, 0.258)], color=BLK, lw=0.95, head_pt=4.0, width_pt=2.6)

    # -------------------------------------------------------------------------
    # STAGE 2: Sharp Right-Angle Layered Stacks (Sheet Count = Channel Depth, Labels Below!)
    # -------------------------------------------------------------------------
    # --- Top Container: Protocol Encoder E_p (3 branches, ample header clearance) ---
    ax.add_patch(Rectangle((0.250, 0.526), 0.344, 0.398,
                           fc="#F8FAFC", ec="#B8C4D4", lw=0.95, zorder=1))
    ax.text(0.422, 0.896, "Protocol Encoder Ep", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, zorder=5)

    # Branch 1 (STFT 2D): 4 sharp Blue Res2d stacks (2->3->4->5 sheets for 32->64->128->224) + GeM
    draw_layer_chain(
        y_mid=0.834, y_lbl=0.778,
        specs=[
            (0.274, 0.015, 0.042, 2, "32"),
            (0.320, 0.016, 0.042, 3, "64"),
            (0.369, 0.017, 0.042, 4, "128"),
            (0.422, 0.018, 0.042, 5, "224"),
        ],
        fc=C_RES_FC, ec=C_RES_EC, x_gem=0.458, w_gem=0.010, h_gem=0.056,
    )

    # Branch 2 (PSD 1D): 4 sharp Amber Conv1d stacks (2->3->4->4 sheets for 32->64->128->128) + GeM
    draw_layer_chain(
        y_mid=0.716, y_lbl=0.662,
        specs=[
            (0.274, 0.014, 0.038, 2, "32"),
            (0.320, 0.015, 0.038, 3, "64"),
            (0.369, 0.016, 0.038, 4, "128"),
            (0.422, 0.016, 0.038, 4, "128"),
        ],
        fc=C_C1D_FC, ec=C_C1D_EC, x_gem=0.458, w_gem=0.010, h_gem=0.050,
    )

    # Branch 3 (ACorr 1D): 3 sharp Amber Conv1d stacks (2->3->3 sheets for 32->64->64) + GeM
    draw_layer_chain(
        y_mid=0.598, y_lbl=0.548,
        specs=[
            (0.274, 0.014, 0.038, 2, "32"),
            (0.320, 0.015, 0.038, 3, "64"),
            (0.369, 0.015, 0.038, 3, "64"),
        ],
        fc=C_C1D_FC, ec=C_C1D_EC, x_gem=0.458, w_gem=0.010, h_gem=0.046,
    )

    # Merge collector bus (Ep, 416) -> 2 side-by-side sharp Purple FC-LN stacks (256 -> 128)
    for y_b in (0.834, 0.716, 0.598):
        ax.plot([0.468, 0.483], [y_b, y_b], color=BLK, lw=0.90, zorder=4)
    ax.plot([0.483, 0.483], [0.598, 0.834], color=BLK, lw=0.90, zorder=4)
    fp.arrow(ax, [(0.483, 0.716), (0.511, 0.716)], color=BLK, lw=0.95, head_pt=4.0, width_pt=2.6)

    # Ep sharp right-angle FC-LN stacks (3 sheets for 256 -> 2 sheets for 128) with labels cleanly BELOW
    _, r_p1, _ = draw_sharp_layer_stack(0.523, 0.716, 0.016, 0.110, C_MLP_FC, C_MLP_EC, n_sheets=3)
    l_p2, r_p2, _ = draw_sharp_layer_stack(0.564, 0.716, 0.015, 0.084, C_MLP_FC, C_MLP_EC, n_sheets=2)
    ax.plot([r_p1, l_p2], [0.716, 0.716], color=C_MLP_EC, lw=0.95, zorder=2)
    ax.text(0.523, 0.630, "256", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_MLP_EC, zorder=5)
    ax.text(0.564, 0.630, "128", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_MLP_EC, zorder=5)
    ax.text(0.544, 0.574, "zp (L2)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, zorder=5)

    # --- Bottom Container: Hardware Encoder E_h (2 branches, ample header clearance) ---
    ax.add_patch(Rectangle((0.250, 0.166), 0.344, 0.346,
                           fc="#F3F7FC", ec=OURS_C, lw=1.00, zorder=1))
    ax.text(0.422, 0.484, "Hardware Encoder Eh", ha="center", va="center", fontsize=9.0, fontweight="bold", color=OURS_DARK, zorder=5)

    # Branch 1 (Phase Q 2D): Parallel sharp Teal Dil.(1,2) + 4 sharp Blue Res2d stacks (3->4->5->6 sheets for 64->128->192->256) + GeM
    ax.plot([0.254, 0.254], [0.389, 0.431], color=CHAR, lw=0.85, zorder=2)
    ax.plot([0.254, 0.258], [0.431, 0.431], color=CHAR, lw=0.85, zorder=2)
    ax.plot([0.254, 0.258], [0.389, 0.389], color=CHAR, lw=0.85, zorder=2)
    ax.add_patch(Rectangle((0.258, 0.415), 0.012, 0.032, fc=C_DIL_FC, ec=C_DIL_EC, lw=0.90, zorder=3.5))
    ax.add_patch(Rectangle((0.258, 0.373), 0.012, 0.032, fc=C_DIL_FC, ec=C_DIL_EC, lw=0.90, zorder=3.5))
    ax.plot([0.270, 0.275], [0.431, 0.431], color=CHAR, lw=0.85, zorder=2)
    ax.plot([0.270, 0.275], [0.389, 0.389], color=CHAR, lw=0.85, zorder=2)
    ax.plot([0.275, 0.275], [0.389, 0.431], color=CHAR, lw=0.85, zorder=2)
    ax.plot([0.275, 0.283], [0.410, 0.410], color=CHAR, lw=0.90, zorder=2)

    draw_layer_chain(
        y_mid=0.410, y_lbl=0.346,
        specs=[
            (0.293, 0.015, 0.044, 3, "64"),
            (0.335, 0.016, 0.044, 4, "128"),
            (0.380, 0.017, 0.044, 5, "192"),
            (0.427, 0.018, 0.044, 6, "256"),
        ],
        fc=C_RES_FC, ec=C_RES_EC, x_gem=0.458, w_gem=0.010, h_gem=0.064,
    )

    # Branch 2 (Transient 1D): 5 sharp Amber Conv1d stacks (2->3->4->4->4 sheets for 32->64->128->128->128) + GeM
    draw_layer_chain(
        y_mid=0.258, y_lbl=0.202,
        specs=[
            (0.268, 0.012, 0.038, 2, "32"),
            (0.302, 0.013, 0.038, 3, "64"),
            (0.342, 0.015, 0.038, 4, "128"),
            (0.384, 0.015, 0.038, 4, "128"),
            (0.426, 0.015, 0.038, 4, "128"),
        ],
        fc=C_C1D_FC, ec=C_C1D_EC, x_gem=0.458, w_gem=0.010, h_gem=0.050,
    )

    # Merge collector bus (Eh, 384) -> Coral sigma-Gate -> 2 side-by-side sharp Purple FC-LN stacks (256 -> 128)
    ax.plot([0.468, 0.483], [0.410, 0.410], color=BLK, lw=0.90, zorder=4)
    ax.plot([0.468, 0.483], [0.258, 0.258], color=BLK, lw=0.90, zorder=4)
    ax.plot([0.483, 0.483], [0.258, 0.410], color=BLK, lw=0.90, zorder=4)
    gx, gy = 0.483, 0.334
    rx_g = 0.0125
    ax.add_patch(Ellipse((gx, gy), width=2 * rx_g, height=2 * rx_g * (W_PRINT / H_IN),
                         fc=C_GAT_FC, ec=C_GAT_EC, lw=1.05, zorder=5))
    ax.text(gx, gy, "\u03c3", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_GAT_EC, zorder=6)
    fp.arrow(ax, [(gx + rx_g, gy), (0.511, gy)], color=BLK, lw=0.95, head_pt=4.0, width_pt=2.6)

    # Eh sharp right-angle FC-LN stacks (3 sheets for 256 -> 2 sheets for 128) with labels cleanly BELOW
    _, r_h1, _ = draw_sharp_layer_stack(0.523, 0.334, 0.016, 0.110, C_MLP_FC, C_MLP_EC, n_sheets=3)
    l_h2, r_h2, _ = draw_sharp_layer_stack(0.564, 0.334, 0.015, 0.084, C_MLP_FC, C_MLP_EC, n_sheets=2)
    ax.plot([r_h1, l_h2], [0.334, 0.334], color=C_MLP_EC, lw=0.95, zorder=2)
    ax.text(0.523, 0.246, "256", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_MLP_EC, zorder=5)
    ax.text(0.564, 0.246, "128", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_MLP_EC, zorder=5)
    ax.text(0.544, 0.190, "zh (L2)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=OURS_DARK, zorder=5)

    # -------------------------------------------------------------------------
    # STAGE 3: Guarded Asym-MOSD — Stiefel Basis U, Bridge B, and N_m=1 Mask Gate
    # -------------------------------------------------------------------------
    ax.add_patch(FancyBboxPatch((0.610, 0.172), 0.198, 0.390, boxstyle="round,pad=0.004,rounding_size=0.012",
                                fc=PALE_SLATE, ec=OURS_C, lw=1.30, zorder=1))

    sub_poly = Polygon([(0.624, 0.308), (0.734, 0.308), (0.762, 0.370), (0.652, 0.370)],
                       closed=True, fc=WHITE, ec=SLATE, lw=0.95, zorder=3)
    ax.add_patch(sub_poly)
    ox, oy = 0.666, 0.334
    fp.arrow(ax, [(ox, oy), (ox, 0.486)], color=OURS_C, lw=1.25, head_pt=5.0, width_pt=3.4)
    fp.arrow(ax, [(ox, oy), (0.730, oy)], color=CHAR, lw=1.10, head_pt=4.6, width_pt=3.2)
    fp.arrow(ax, [(ox, oy), (0.730, 0.470)], color=DGRAY, lw=1.00, head_pt=4.6, width_pt=3.2)
    ax.plot([0.730, 0.730], [oy, 0.470], color=MGRAY, lw=0.75, ls="--", zorder=4)
    ax.plot([ox, 0.730], [0.470, 0.470], color=MGRAY, lw=0.75, ls="--", zorder=4)
    ax.plot([ox, ox + 0.011, ox + 0.011], [oy + 0.022, oy + 0.022, oy], color=OURS_C, lw=0.80, zorder=4)

    fp.arrow(ax, [(r_h2, 0.334), (0.662, 0.334)], color=BLK, lw=1.05, head_pt=4.8, width_pt=3.4)
    draw_vec_bar(ax, 0.784, 0.448, 0.013, 0.118, n_cells=6, fc=OURS_C, ec=BLK, lw=0.85, zorder=5)
    fp.arrow(ax, [(ox, 0.486), (0.760, 0.486), (0.760, 0.448), (0.784, 0.448)], color=OURS_C, lw=1.05, head_pt=4.4, width_pt=3.0)
    fp.arrow(ax, [(0.636, 0.358), (0.636, 0.684)], color=OURS_C, lw=1.10, head_pt=4.8, width_pt=3.4)

    ax.text(0.710, 0.528, "Ortho. Residual (128)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=OURS_DARK, zorder=6)
    ax.text(0.709, 0.270, "QR Stiefel U (128\u00d7r)", ha="center", va="center", fontsize=9.0, color=BLK, zorder=6)

    ax.plot([0.622, 0.796], [0.232, 0.232], color=CRIM, lw=1.00, ls="--", zorder=4)
    ax.text(0.709, 0.198, "Single-Unit Mask (r\u226416)", ha="center", va="center", fontsize=9.0, fontweight="bold", color=CRIM, zorder=6)

    draw_trapezoid(ax, 0.608, 0.742, 0.082, 0.120, 0.084, fc=WHITE, ec=OURS_C, lw=1.05, zorder=4)
    ax.text(0.648, 0.762, "Bridge", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.648, 0.716, "r\u2192128", ha="center", va="center", fontsize=9.0, color=CHAR, zorder=5)

    cx_cos, cy_cos = 0.758, 0.742
    ax.add_patch(Ellipse((cx_cos, cy_cos), width=0.052, height=0.052 * (W_PRINT / H_IN),
                         fc=WHITE, ec=OURS_C, lw=1.10, zorder=4))
    ax.text(cx_cos, cy_cos, "cos", ha="center", va="center", fontsize=9.0, fontweight="bold", color=OURS_DARK, zorder=5)
    ax.text(0.728, 0.634, "Bridge Score sbr", ha="center", va="center", fontsize=9.0, color=OURS_DARK, zorder=5)

    fp.arrow(ax, [(r_p2, 0.716), (0.598, 0.716), (0.598, 0.878), (0.818, 0.878), (0.818, 0.816), (0.832, 0.816)],
             color=BLK, lw=1.05, head_pt=4.8, width_pt=3.4)
    ax.text(0.708, 0.906, "Protocol Emb. zp (128, sg)", ha="center", va="center", fontsize=9.0, color=BLK)
    fp.arrow(ax, [(0.758, 0.878), (0.758, 0.800)], color=CRIM, lw=1.05, ls="--", head_pt=4.6, width_pt=3.2)
    fp.arrow(ax, [(0.690, 0.742), (0.732, 0.742)], color=OURS_C, lw=1.10, head_pt=4.6, width_pt=3.2)
    fp.arrow(ax, [(0.784, 0.742), (0.832, 0.742)], color=OURS_C, lw=1.10, head_pt=4.8, width_pt=3.4)
    fp.arrow(ax, [(0.797, 0.448), (0.832, 0.448)], color=OURS_C, lw=1.10, head_pt=4.8, width_pt=3.4)

    # -------------------------------------------------------------------------
    # STAGE 4: Dual-Stage Heads & 2D Empirical-Bayes Joint Router
    # -------------------------------------------------------------------------
    fp.box(ax, 0.832, 0.700, 0.144, 0.164, fc=WHITE, ec=OURS_C, lw=1.00, r=0.010)
    ax.text(0.904, 0.828, "Cosine Energy", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.904, 0.778, "Scale 16, T=0.15", ha="center", va="center", fontsize=9.0, color=CHAR, zorder=5)
    ax.text(0.904, 0.728, "Model Score sm", ha="center", va="center", fontsize=9.0, color=OURS_DARK, zorder=5)

    fp.box(ax, 0.832, 0.432, 0.144, 0.164, fc=WHITE, ec=OURS_C, lw=1.00, r=0.010)
    ax.text(0.904, 0.560, "Sub-Center", ha="center", va="center", fontsize=9.0, fontweight="bold", color=BLK, zorder=5)
    ax.text(0.904, 0.510, "ArcFace (K=3)", ha="center", va="center", fontsize=9.0, color=CHAR, zorder=5)
    ax.text(0.904, 0.460, "Unit Score su", ha="center", va="center", fontsize=9.0, color=OURS_DARK, zorder=5)

    fp.arrow(ax, [(0.904, 0.700), (0.904, 0.596)], color=DGRAY, lw=1.05, head_pt=4.8, width_pt=3.4)
    ax.text(0.914, 0.650, "Post.", ha="left", va="center", fontsize=9.0, color=BLK)

    fp.box(ax, 0.832, 0.172, 0.144, 0.170, fc=WHITE, ec=CRIM, lw=1.15, r=0.010)
    ax.text(0.904, 0.305, "2D EB Router", ha="center", va="center", fontsize=9.0, fontweight="bold", color=CRIM, zorder=5)
    ax.text(0.904, 0.252, "Joint Top-2 pj", ha="center", va="center", fontsize=9.0, color=BLK, zorder=5)
    ax.text(0.904, 0.200, "Auth/Rogue/Uns.", ha="center", va="center", fontsize=9.0, color=CHAR, zorder=5)

    fp.arrow(ax, [(0.904, 0.432), (0.904, 0.342)], color=BLK, lw=1.05, head_pt=4.8, width_pt=3.4)
    ax.text(0.914, 0.388, "Unit", ha="left", va="center", fontsize=9.0, color=BLK)

    fp.arrow(ax, [(0.976, 0.782), (0.992, 0.782), (0.992, 0.256), (0.976, 0.256)],
             color=OURS_C, lw=1.05, head_pt=4.6, width_pt=3.2)

    # -------------------------------------------------------------------------
    # UNIFIED TWO-ROW BOTTOM LEGEND: Row 1 = Modular Layer Blocks; Row 2 = Flow Arrows
    # -------------------------------------------------------------------------
    ax.add_patch(FancyBboxPatch((0.008, 0.008), 0.984, 0.130,
                                boxstyle="round,pad=0.0,rounding_size=0.008",
                                fc=WHITE, ec=LGRAY, lw=0.85, zorder=1))
    ax.plot([0.020, 0.980], [0.072, 0.072], color="#E2E6EC", lw=0.70, zorder=2)

    # Row 1: Sharp right-angle modular layer block symbols (1:1 match with Stage 2)
    y_r1 = 0.105
    sw_w, sw_h = 0.018, 0.034
    block_key = [
        (0.056, C_RES_FC, C_RES_EC, "stack2", "Res2d (3\u00d73)"),
        (0.228, C_C1D_FC, C_C1D_EC, "stack2", "Conv1d (s=2)"),
        (0.412, C_DIL_FC, C_DIL_EC, "dual",   "Dil. (1,2)"),
        (0.562, C_GEM_FC, C_GEM_EC, "bar",    "GeM Pool"),
        (0.716, C_MLP_FC, C_MLP_EC, "stack2", "FC-LN"),
        (0.856, C_GAT_FC, C_GAT_EC, "circ",   "\u03c3-Gate"),
    ]
    for bx, bfc, bec, kind, blbl in block_key:
        if kind == "stack2":
            ax.add_patch(Rectangle((bx + 0.0028, y_r1 - 0.5 * sw_h + 0.0050), sw_w, sw_h,
                                   fc=WHITE, ec=bec, lw=0.72, zorder=2))
            ax.add_patch(Rectangle((bx, y_r1 - 0.5 * sw_h), sw_w, sw_h,
                                   fc=bfc, ec=bec, lw=0.90, zorder=3))
            tx = bx + sw_w + 0.011
        elif kind == "rect":
            ax.add_patch(Rectangle((bx, y_r1 - 0.5 * sw_h), sw_w, sw_h,
                                   fc=bfc, ec=bec, lw=0.90, zorder=3))
            tx = bx + sw_w + 0.009
        elif kind == "dual":
            ax.add_patch(Rectangle((bx + 0.002, y_r1 + 0.003), 0.014, 0.016,
                                   fc=bfc, ec=bec, lw=0.90, zorder=3))
            ax.add_patch(Rectangle((bx + 0.002, y_r1 - 0.019), 0.014, 0.016,
                                   fc=bfc, ec=bec, lw=0.90, zorder=3))
            tx = bx + 0.018 + 0.009
        elif kind == "bar":
            ax.add_patch(Rectangle((bx + 0.004, y_r1 - 0.5 * sw_h), 0.010, sw_h,
                                   fc=bfc, ec=bec, lw=0.90, zorder=3))
            tx = bx + 0.014 + 0.009
        else:
            rx_k = 0.0105
            ax.add_patch(Ellipse((bx + rx_k, y_r1), width=2 * rx_k, height=2 * rx_k * (W_PRINT / H_IN),
                                 fc=bfc, ec=bec, lw=0.95, zorder=3))
            ax.text(bx + rx_k, y_r1, "\u03c3", ha="center", va="center", fontsize=9.0, fontweight="bold", color=bec, zorder=4)
            tx = bx + 2 * rx_k + 0.009
        ax.text(tx, y_r1, blbl, ha="left", va="center", fontsize=9.0, color=BLK, zorder=4)

    # Row 2: Flow arrow legend
    y_r2 = 0.039
    arrow_key = [
        (0.068, BLK, "-", "Primary Forward Flow"),
        (0.360, OURS_C, "-", "Orthogonal / Score Flow"),
        (0.654, CRIM, "--", "Stop-Gradient / Single-Unit Mask"),
    ]
    for ax0, acol, als, albl in arrow_key:
        fp.arrow(ax, [(ax0, y_r2), (ax0 + 0.044, y_r2)], color=acol, lw=1.15, ls=als, head_pt=4.6, width_pt=3.2)
        ax.text(ax0 + 0.054, y_r2, albl, ha="left", va="center", fontsize=9.0, color=BLK, zorder=4)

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

    fig = plt.figure(figsize=(W_PRINT, 2.58), facecolor=WHITE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.26, 1.0], left=0.082, right=0.975, top=0.63, bottom=0.22, wspace=0.22)

    # --- Panel (a): Bubble Pareto Frontier (size = 3-Way F1) + Local Zoomed Inset ---
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0.03, 0.595); ax.set_ylim(0.565, 0.835)
    flat_m = ["cssr", "msp", "energy", "mbos_flat", "arpl", "ge_osr", "openmax"]
    mod_m = ["losdr", "s3r", "open_rfnet"]
    cas_m = ["naive_cascade", "naive_cascade_plus", "mc_late_fusion", "mc_joint_routing"]

    # Crisp dashed ROI box marking dense Cascade + Ours Pareto zone magnified below
    roi_x0, roi_x1, roi_y0, roi_y1 = 0.435, 0.542, 0.710, 0.798
    ax.add_patch(Rectangle((roi_x0, roi_y0), roi_x1 - roi_x0, roi_y1 - roi_y0,
                           fc=OURS_TINT, ec=OURS_C, lw=0.90, ls="--", alpha=0.65, zorder=1))

    for m in flat_m:
        f1 = sbm[m]["three_way_macro_f1"]["point"]
        ax.scatter(sbm[m]["strict_3way_h_score"]["point"], sbm[m]["unseen_model_auroc"]["point"],
                   s=12 + 30 * f1, facecolors="#D8E7EB", edgecolors=BASE_FLAT, linewidths=0.95, marker="o", zorder=4)
    for m in mod_m:
        f1 = sbm[m]["three_way_macro_f1"]["point"]
        ax.scatter(sbm[m]["strict_3way_h_score"]["point"], sbm[m]["unseen_model_auroc"]["point"],
                   s=18 + 38 * f1, facecolors="#E7E8F3", edgecolors=BASE_MOD, linewidths=1.05, marker="^", zorder=4)
    for m in cas_m:
        f1 = sbm[m]["three_way_macro_f1"]["point"]
        ax.scatter(sbm[m]["strict_3way_h_score"]["point"], sbm[m]["unseen_model_auroc"]["point"],
                   s=18 + 34 * f1, facecolors="#D4D8DE", edgecolors=BASE_CAS, linewidths=0.95, marker="s", zorder=5)

    ox = sbm["orthohier_osr"]["strict_3way_h_score"]["point"]
    oy = sbm["orthohier_osr"]["unseen_model_auroc"]["point"]
    ax.scatter(ox, oy, s=110, color=OURS_C, edgecolors=BLK, linewidths=0.75, marker="*", zorder=7)

    ax.set_xticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_yticks([0.6, 0.7, 0.8])
    ax.grid(True, axis="y", color="#E6EBF2", lw=0.65, ls="--", zorder=0)
    ax.axvline(0.20, color=ABL_CRIM, lw=1.05, ls="--", zorder=2)
    ax.text(0.115, 0.790, "Flat OSR\nceiling\n(\u22640.18)", ha="center", va="center", fontsize=9.0, color=ABL_CRIM, linespacing=1.06)

    ax.text(sbm["losdr"]["strict_3way_h_score"]["point"] + 0.012,
            sbm["losdr"]["unseen_model_auroc"]["point"] + 0.012, "LOSDR\n0.26", ha="left", va="bottom",
            fontsize=9.0, color=BASE_MOD, linespacing=1.02)
    ax.text(sbm["s3r"]["strict_3way_h_score"]["point"] + 0.014,
            sbm["s3r"]["unseen_model_auroc"]["point"] - 0.004, "S3R", ha="left", va="center", fontsize=9.0, color=BASE_MOD)
    ax.text(sbm["open_rfnet"]["strict_3way_h_score"]["point"] - 0.012,
            sbm["open_rfnet"]["unseen_model_auroc"]["point"] - 0.032, "Open-RFNet", ha="center", va="top", fontsize=9.0, color=BASE_MOD)

    # Local Zoomed Inset for dense Cascade & Ours Pareto zone (eliminates MC/MC-JR/Ours crowding!)
    ins_b = [0.37, 0.04, 0.60, 0.49]
    axins = ax.inset_axes(ins_b, zorder=8)
    axins.set_facecolor("#F6FAFE")
    axins.set_xlim(0.425, 0.594); axins.set_ylim(0.690, 0.844)
    for sp in axins.spines.values():
        sp.set_color(OURS_C); sp.set_linewidth(0.95)
    axins.set_xticks([]); axins.set_yticks([])

    # Connector rays from dashed ROI bottom corners to inset top corners
    ins_x0 = 0.03 + ins_b[0] * (0.595 - 0.03)
    ins_x1 = 0.03 + (ins_b[0] + ins_b[2]) * (0.595 - 0.03)
    ins_y1 = 0.565 + (ins_b[1] + ins_b[3]) * (0.835 - 0.565)
    ax.plot([roi_x0, ins_x0], [roi_y0, ins_y1], color=OURS_C, lw=0.75, ls=":", zorder=6)
    ax.plot([roi_x1, ins_x1], [roi_y0, ins_y1], color=OURS_C, lw=0.75, ls=":", zorder=6)

    for m in cas_m:
        f1 = sbm[m]["three_way_macro_f1"]["point"]
        axins.scatter(sbm[m]["strict_3way_h_score"]["point"], sbm[m]["unseen_model_auroc"]["point"],
                      s=18 + 26 * f1, facecolors="#D4D8DE", edgecolors=BASE_CAS, linewidths=0.95, marker="s", zorder=5)
    axins.scatter(ox, oy, s=100, color=OURS_C, edgecolors=BLK, linewidths=0.70, marker="*", zorder=7)
    axins.text(0.585, 0.806, f"Ours {ox:.3f}", ha="right", va="bottom",
               fontsize=9.0, fontweight="bold", color=OURS_DARK, zorder=8)
    axins.text(0.491, 0.790, "MC .492", ha="right", va="bottom", fontsize=9.0, color=BASE_CAS, zorder=8)
    axins.text(0.429, 0.755, "MCLF\n.447", ha="left", va="top", fontsize=9.0, color=BASE_CAS, linespacing=0.96, zorder=8)
    axins.text(0.522, 0.743, "MC-JR .500", ha="left", va="center", fontsize=9.0, color=BASE_CAS, zorder=8)
    axins.text(0.489, 0.707, "NC .479", ha="left", va="center", fontsize=9.0, color=BASE_CAS, zorder=8)

    ax.set_xlim(0.03, 0.595); ax.set_ylim(0.565, 0.835)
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

    ours_vals = radar_vec("orthohier_osr")[:-1]
    rad_pos = [
        (0, 1.15, "center", "bottom"),
        (1, 1.20, "left", "bottom"),
        (2, 1.20, "left", "top"),
        (3, 1.16, "center", "top"),
        (4, 1.22, "right", "top"),
        (5, 1.22, "right", "bottom"),
    ]
    for idx_a, rr, ha_a, va_a in rad_pos:
        lbl_txt = f"{axis_lbls[idx_a]}\n{ours_vals[idx_a]:.3f}"
        ax2.text(angles[idx_a], rr, lbl_txt, ha=ha_a, va=va_a, linespacing=1.30,
                 fontsize=9.0, fontweight="bold" if idx_a in (3, 5) else "normal",
                 color=OURS_DARK if idx_a in (3, 5) else BLK)

    leg2 = ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.38), frameon=True, facecolor=WHITE,
                      edgecolor=LGRAY, fontsize=9.0, ncol=3, columnspacing=0.55, handlelength=1.15,
                      handletextpad=0.22, borderpad=0.18)
    for t in leg2.get_texts():
        if t.get_text() == "Ours":
            t.set_fontweight("bold")
            t.set_color(OURS_DARK)

    fig.text(0.30, 0.026, "(a) Bubble Pareto Frontier (Size = 3-Way F1)", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.76, 0.026, "(b) 6-Metric Radar Profile (Outward = Better)", ha="center", va="center", fontsize=9.2, color=BLK)
    save_fig(fig, "fig3_drffr2_main_benchmark")


# =============================================================================
# FIG. 4: Cross-Domain 3-Regime Multi-Axis Parallel Coordinates (Unique Type #3)
# =============================================================================
def build_fig4() -> None:
    r1 = dict(json.load(open(TABLES / "p2_e3_drffr1_v41.json", encoding="utf-8"))["summary_by_method"])
    din = dict(json.load(open(TABLES / "p2_e4_dir_in2in_v41.json", encoding="utf-8"))["summary_by_method"])
    dout = dict(json.load(open(TABLES / "p2_e4_dir_in2out_v41.json", encoding="utf-8"))["summary_by_method"])
    v42 = json.load(open(TABLES / "p2_v42_master_summary.json", encoding="utf-8"))
    r1["mc_late_fusion"] = v42["mc_late_fusion"]["drff_r1"]
    din["mc_late_fusion"] = v42["mc_late_fusion"]["dir_in2in"]
    dout["mc_late_fusion"] = v42["mc_late_fusion"]["dir_in2out"]

    fig = plt.figure(figsize=(W_PRINT, 2.54), facecolor=WHITE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.0], left=0.070, right=0.985, top=0.77, bottom=0.21, wspace=0.14)

    col_keys = [
        ("known_unit_acc", "Known"),
        ("rogue_unit_auroc", "Rogue"),
        ("rogue_vs_unseen_auroc", "RvU"),
        ("strict_3way_h_score", "Strict H"),
    ]
    x_pos = np.arange(len(col_keys))

    # Distinct visual hierarchy: Flat (cool muted dashed/dotted), Cascades (charcoal/amber), Ours (bold sapphire + stars)
    method_styles = [
        ("ge_osr", "GE-OSR", "#8CA3B0", ":", 1.05, "o", 3.2, 3),
        ("arpl", "ARPL", "#6E91A1", "--", 1.05, "^", 3.2, 3),
        ("energy", "Energy", BASE_FLAT, "-.", 1.10, "v", 3.2, 3),
        ("naive_cascade", "NC", "#7A828E", "--", 1.25, "s", 3.6, 4),
        ("naive_cascade_plus", "MC", BASE_CAS, "-", 1.35, "s", 3.8, 4),
        ("mc_late_fusion", "MCLF", ABL_AMB, "-.", 1.45, "D", 4.0, 5),
        ("orthohier_osr", "Ours", OURS_C, "-", 2.30, "*", 9.2, 7),
    ]
    regimes = [
        ("(a) DRFF-R1 Cross-Height", r1, (0.37, 0.51), [0.04, 0.04, 0.58, 0.40], [
            (0, 0.686, 0.11, "0.686", OURS_DARK, "bottom", "left"),
            (1, 0.654, 0.14, "0.654", OURS_DARK, "bottom", "center"),
            (2, 0.775, 0.10, "0.775", OURS_DARK, "bottom", "center"),
            (3, 0.414, 0.15, "0.414", OURS_DARK, "bottom", "center"),
            (2.80, 0.150, 0.0, "0.174", BASE_FLAT, "center", "right"),
        ]),
        ("(b) DroneRFb-DIR Indoor", din, (0.38, 0.52), [0.04, 0.04, 0.58, 0.40], [
            (0, 0.990, 0.05, "0.990", OURS_DARK, "bottom", "left"),
            (1, 0.877, 0.09, "0.877", OURS_DARK, "bottom", "center"),
            (2, 0.654, 0.09, "0.654", OURS_DARK, "bottom", "center"),
            (3, 0.478, 0.12, "0.478", OURS_DARK, "bottom", "center"),
            (2.74, 0.082, 0.0, "0.078", BASE_FLAT, "center", "right"),
        ]),
        ("(c) DroneRFb-DIR Outdoor NLOS", dout, (0.19, 0.32), [0.04, 0.04, 0.58, 0.40], [
            (0, 0.852, 0.06, "0.852", OURS_DARK, "bottom", "left"),
            (1, 0.625, 0.12, "0.625", OURS_DARK, "bottom", "center"),
            (2, 0.618, 0.09, "0.618", OURS_DARK, "bottom", "center"),
            (3, 0.269, 0.14, "0.269", OURS_DARK, "bottom", "center"),
            (2.74, 0.095, 0.0, "0.110", BASE_FLAT, "center", "right"),
        ]),
    ]

    zoom_hier = [
        ("naive_cascade", "NC", "#7A828E", "s", 4.5),
        ("naive_cascade_plus", "MC", BASE_CAS, "s", 4.8),
        ("mc_late_fusion", "LF", ABL_AMB, "D", 4.8),
        ("orthohier_osr", "Ours", OURS_C, "*", 9.0),
    ]

    first_handles, first_labels = None, None
    for p_idx, (subcap, dd, z_ylim, ins_rect, callouts) in enumerate(regimes):
        ax = fig.add_subplot(gs[0, p_idx])
        ax.set_facecolor(WHITE)
        ax.set_xlim(-0.22, 3.28)
        ax.set_ylim(-0.02, 1.15)

        # Horizontal numeric guide gridlines + vertical parallel coordinate rails
        for y_g in (0.25, 0.50, 0.75, 1.00):
            ax.axhline(y_g, color="#EDF1F7", lw=0.65, ls="--", zorder=0)
        for xi in x_pos:
            ax.plot([xi, xi], [0.02, 1.04], color="#D6DCE5", lw=1.05, zorder=1)
        ax.axvspan(2.74, 3.24, facecolor=OURS_TINT, edgecolor="none", alpha=0.55, zorder=0)

        for mk, mlbl, col, ls, lw, mkr, ms, zo in method_styles:
            ys = [float(dd[mk][ck]["point"]) for ck, _ in col_keys]
            if mk == "orthohier_osr":
                ax.plot(x_pos, ys, color=col, ls=ls, lw=lw, marker=mkr, ms=ms,
                        mec=BLK, mew=0.55, label=mlbl, zorder=zo)
            else:
                ax.plot(x_pos, ys, color=col, ls=ls, lw=lw, marker=mkr, ms=ms,
                        mfc=WHITE, mew=0.95, alpha=0.88 if zo >= 4 else 0.72, label=mlbl, zorder=zo)

        # Dashed ROI box on dense Strict H cluster + local zoomed inset in open bottom-left space!
        ax.add_patch(Rectangle((2.82, z_ylim[0]), 0.36, z_ylim[1] - z_ylim[0],
                               fc="none", ec=OURS_C, lw=0.85, ls="--", zorder=8))
        ins_xr = -0.22 + (ins_rect[0] + ins_rect[2]) * (3.28 - (-0.22))
        ins_yt = -0.02 + (ins_rect[1] + ins_rect[3]) * (1.15 - (-0.02))
        ax.plot([2.82, ins_xr], [0.5 * (z_ylim[0] + z_ylim[1]), ins_yt - 0.04], color=OURS_C, lw=0.70, ls=":", zorder=7)

        axins = ax.inset_axes(ins_rect, zorder=9)
        axins.set_facecolor("#F6FAFE")
        for sp in axins.spines.values():
            sp.set_color(OURS_C); sp.set_linewidth(0.85)
        axins.set_xlim(-0.58, 3.58)
        pad_y = (z_ylim[1] - z_ylim[0]) * 0.44
        axins.set_ylim(z_ylim[0] - pad_y, z_ylim[1] + pad_y)
        axins.set_xticks([]); axins.set_yticks([])
        for zi, (mk_z, lbl_z, col_z, mkr_z, ms_z) in enumerate(zoom_hier):
            yv = float(dd[mk_z]["strict_3way_h_score"]["point"])
            is_o = (mk_z == "orthohier_osr")
            if is_o:
                axins.scatter([zi], [yv], s=80, color=col_z, ec=BLK, lw=0.6, marker="*", zorder=6)
            else:
                axins.scatter([zi], [yv], s=22, fc=WHITE, ec=col_z, lw=1.0, marker=mkr_z, zorder=5)
            # Clear vertical separation above/below each marker so zero text touches diamond/square edges
            dy_z = (z_ylim[1] - z_ylim[0]) * (0.24 if zi % 2 == 1 else -0.26)
            va_z = "bottom" if zi % 2 == 1 else "top"
            axins.text(zi, yv + dy_z, f".{int(round(yv * 1000)):03d}", ha="center", va=va_z,
                       fontsize=9.0, fontweight="bold" if is_o else "normal",
                       color=OURS_DARK if is_o else (ABL_AMB if mk_z == "mc_late_fusion" else CHAR), zorder=7)

        for cx, cy, dy, ctxt, ccol, cva, cha in callouts:
            dx = 0.04 if cx == 0 else 0.0
            ax.text(cx + dx, cy + dy, ctxt, ha=cha, va=cva,
                    fontsize=9.0, fontweight="bold" if ccol == OURS_DARK else "normal",
                    color=ccol, zorder=9)

        ax.set_xticks(x_pos)
        ax.set_xticklabels([cl for _, cl in col_keys], fontsize=9.0, color=BLK)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        if p_idx == 0:
            ax.set_ylabel("Metric Score (\u2191)", fontsize=9.0, color=BLK)
            first_handles, first_labels = ax.get_legend_handles_labels()
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="x", length=0, pad=4)
        fp.clean_axes(ax, x_arrow=True, y_arrow=(p_idx == 0))
        if p_idx > 0:
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)

        ax.text(1.50, -0.20, subcap, ha="center", va="top", fontsize=9.2, color=BLK)

    leg = fig.legend(first_handles, first_labels, loc="upper center", bbox_to_anchor=(0.53, 0.985),
                     frameon=True, facecolor=WHITE, edgecolor=LGRAY, fontsize=9.0, ncol=7,
                     columnspacing=0.68, handlelength=1.45, handletextpad=0.25, borderpad=0.22)
    for t in leg.get_texts():
        if t.get_text() == "Ours":
            t.set_fontweight("bold")
            t.set_color(OURS_DARK)

    save_fig(fig, "fig4_cross_domain_regimes")


# =============================================================================
# FIG. 5: Frozen Extrapolation Plate — ECDF + Exact Forest Intervals + Boxplot
# =============================================================================
def build_fig5() -> None:
    cr = dict(json.load(open(TABLES / "p2_cross_ds4_tampere_airid_v41_15v15.json", encoding="utf-8"))["methods"])
    cr["mc_late_fusion"] = json.load(open(TABLES / "p2_v43_mclf_cross_eval.json", encoding="utf-8"))["methods"]["mc_late_fusion"]

    fig = plt.figure(figsize=(W_PRINT, 2.58), facecolor=WHITE)
    outer = fig.add_gridspec(1, 3, width_ratios=[0.96, 1.72, 0.92], left=0.066, right=0.988, top=0.76, bottom=0.25, wspace=0.27)
    gs_mid = outer[0, 1].subgridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.14)

    m5 = ["ge_osr", "energy", "naive_cascade_plus", "mc_late_fusion", "orthohier_osr"]
    m_lbls = ["GE-OSR", "Energy", "MC", "MCLF", "Ours"]
    m_short = ["GE", "Eng", "MC", "LF", "Ours"]
    m_cols = ["#8CA3B0", BASE_FLAT, BASE_CAS, ABL_AMB, OURS_C]
    m_ls = [":", "--", "-.", "-", "-"]
    m_lw = [1.15, 1.20, 1.35, 1.45, 2.25]
    m_mk = ["o", "v", "s", "D", "*"]

    # --- Panel (a): Step ECDF Curves on R2-to-R1 15 Frozen Checkpoints (Unique Type #4) ---
    ax1 = fig.add_subplot(outer[0, 0])
    ax1.set_xlim(0.46, 1.03); ax1.set_ylim(0.0, 1.08)
    for idx_m, m in enumerate(m5):
        vs = np.sort([float(r["auroc_knownmod_vs_ext"]) for r in cr[m]["p2_e3_r2_to_r1_unique3"]["per_ckpt"]])
        ys = np.arange(1, len(vs) + 1) / float(len(vs))
        xs_s = np.concatenate([[vs[0]], vs])
        ys_s = np.concatenate([[0.0], ys])
        zo = 6 if idx_m == 4 else 3 + idx_m * 0.2
        ax1.step(xs_s, ys_s, where="post", color=m_cols[idx_m], ls=m_ls[idx_m], lw=m_lw[idx_m],
                 label=m_lbls[idx_m], zorder=zo)
        if idx_m == 4:
            ax1.fill_between(xs_s, 0.0, ys_s, step="post", color=OURS_TINT, alpha=0.55, zorder=2)

    ax1.grid(True, axis="y", color="#EDF1F7", lw=0.65, ls="--", zorder=0)
    ax1.axvline(0.687, color=OURS_C, lw=0.95, ls=":", zorder=4)
    ax1.text(0.470, 0.90, "Ours min\n0.687", ha="left", va="center",
             fontsize=9.0, fontweight="bold", color=OURS_DARK, linespacing=1.04)
    fp.arrow(ax1, [(0.610, 0.835), (0.680, 0.835)], color=OURS_C, lw=1.05, head_pt=4.8, width_pt=3.4)
    ax1.text(0.470, 0.56, "Ours .812\nLF .792\nMC .752", ha="left", va="center",
             fontsize=9.0, color=CHAR, linespacing=1.06, zorder=7)
    ax1.set_xlabel("R2-to-R1 AUROC (\u2191)", fontsize=9.0, color=BLK)
    ax1.set_ylabel("Empirical CDF", fontsize=9.0, color=BLK)
    fp.clean_axes(ax1, x_arrow=True, y_arrow=True)

    # --- Panel (b): Exact-Value Dual Forest / Point-Interval Comparison (Unique Type #5) ---
    # Every single plotted method carries its exact value & proportional ±1 SE interval (zero unlabeled dots!)
    ax2a = fig.add_subplot(gs_mid[0, 0])
    ax2b = fig.add_subplot(gs_mid[0, 1])
    y_rows = np.arange(len(m5), dtype=float)  # 0=GE, 1=Eng, 2=MC, 3=LF, 4=Ours (top)

    import matplotlib.patheffects as pe
    halo = [pe.withStroke(linewidth=2.4, foreground=WHITE)]

    # Sub-panel (b1): Dual-Frequency Cross-Model Error (% ↓, mean ± bootstrap SE)
    df_pts = [100.0 * float(cr[m]["p2_e2_ds4"]["pooled_metrics"]["cross_model_err_rate"]) for m in m5]
    df_ses = [100.0 * float(cr[m]["p2_e2_ds4"]["bootstrap_95ci"]["cross_model_err_rate"]["std"]) for m in m5]
    ax2a.axhspan(3.52, 4.48, facecolor=OURS_TINT, edgecolor="none", alpha=0.68, zorder=0)
    for y_r in (0, 2):
        ax2a.axhspan(y_r - 0.48, y_r + 0.48, facecolor="#FAFBFD", edgecolor="none", zorder=0)
    ax2a.axvline(df_pts[4], ymin=0.04, ymax=0.95, color=OURS_C, lw=0.95, ls=":", alpha=0.80, zorder=1)
    for xg in (3, 6, 9):
        ax2a.axvline(xg, ymin=0.04, ymax=0.95, color="#EDF1F7", lw=0.65, ls="--", zorder=0)

    for idx_m in range(len(m5)):
        pt, se = df_pts[idx_m], df_ses[idx_m]
        lo_err = min(pt, se)
        hi_err = se
        is_ours = (idx_m == 4)
        col = m_cols[idx_m]
        ax2a.errorbar(
            pt, y_rows[idx_m], xerr=[[lo_err], [hi_err]], fmt="none",
            ecolor=col, elinewidth=1.80 if is_ours else 1.15, capsize=2.8, capthick=1.15, zorder=4,
        )
        if is_ours:
            ax2a.scatter([pt], [y_rows[idx_m]], s=115, color=OURS_C, ec=BLK, lw=0.65, marker="*", zorder=6)
        else:
            ax2a.scatter([pt], [y_rows[idx_m]], s=28, fc=WHITE, ec=col, lw=1.15, marker=m_mk[idx_m], zorder=5)
        ax2a.text(pt + hi_err + 0.42, y_rows[idx_m], f"{pt:.2f}%", ha="left", va="center",
                  fontsize=9.0, fontweight="bold" if is_ours else "normal",
                  color=OURS_DARK if is_ours else (ABL_AMB if idx_m == 3 else CHAR),
                  path_effects=halo, zorder=7)

    ax2a.set_xlim(-0.4, 13.6); ax2a.set_ylim(-0.55, 4.65)
    ax2a.set_xticks([0, 3, 6, 9])
    ax2a.set_yticks(y_rows)
    yt2a = ax2a.set_yticklabels(m_short, fontsize=9.0, color=CHAR)
    yt2a[4].set_fontweight("bold"); yt2a[4].set_color(OURS_DARK)
    ax2a.tick_params(axis="y", length=0, pad=3)
    ax2a.set_xlabel("DF XModErr (% \u2193)", fontsize=9.0, color=BLK)
    fp.clean_axes(ax2a, x_arrow=True, y_arrow=False)
    ax2a.spines["left"].set_visible(False)

    # Sub-panel (b2): Non-DJI Tampere TUR@95% (% ↑, 15-ckpt mean ± 1 SE)
    t95_pts = [100.0 * float(cr[m]["p2_e5_tampere_nondji"]["tur95_knownmod_vs_ext"]["mean"]) for m in m5]
    t95_ses = [100.0 * float(cr[m]["p2_e5_tampere_nondji"]["tur95_knownmod_vs_ext"]["std"]) / np.sqrt(15.0) for m in m5]
    ax2b.axhspan(3.52, 4.48, facecolor=OURS_TINT, edgecolor="none", alpha=0.68, zorder=0)
    for y_r in (0, 2):
        ax2b.axhspan(y_r - 0.48, y_r + 0.48, facecolor="#FAFBFD", edgecolor="none", zorder=0)
    ax2b.axvline(t95_pts[4], ymin=0.04, ymax=0.95, color=OURS_C, lw=0.95, ls=":", alpha=0.80, zorder=1)
    for xg in (20, 40, 60):
        ax2b.axvline(xg, ymin=0.04, ymax=0.95, color="#EDF1F7", lw=0.65, ls="--", zorder=0)

    for idx_m in range(len(m5)):
        pt, se = t95_pts[idx_m], t95_ses[idx_m]
        is_ours = (idx_m == 4)
        col = m_cols[idx_m]
        ax2b.errorbar(
            pt, y_rows[idx_m], xerr=se, fmt="none",
            ecolor=col, elinewidth=1.80 if is_ours else 1.15, capsize=2.8, capthick=1.15, zorder=4,
        )
        if is_ours:
            ax2b.scatter([pt], [y_rows[idx_m]], s=115, color=OURS_C, ec=BLK, lw=0.65, marker="*", zorder=6)
        else:
            ax2b.scatter([pt], [y_rows[idx_m]], s=28, fc=WHITE, ec=col, lw=1.15, marker=m_mk[idx_m], zorder=5)
        ax2b.text(pt + se + 2.2, y_rows[idx_m], f"{pt:.1f}%", ha="left", va="center",
                  fontsize=9.0, fontweight="bold" if is_ours else "normal",
                  color=OURS_DARK if is_ours else (ABL_AMB if idx_m == 3 else CHAR),
                  path_effects=halo, zorder=7)

    ax2b.set_xlim(15, 86); ax2b.set_ylim(-0.55, 4.65)
    ax2b.set_xticks([20, 40, 60])
    ax2b.set_yticks(y_rows)
    ax2b.set_yticklabels([])
    ax2b.tick_params(axis="y", length=0)
    ax2b.set_xlabel("Non-DJI TUR@95 (% \u2191)", fontsize=9.0, color=BLK)
    fp.clean_axes(ax2b, x_arrow=True, y_arrow=False)
    ax2b.spines["left"].set_visible(False)

    # --- Panel (c): 15-Checkpoint Boxplot + Jitter Swarm on Non-DJI Tampere (Unique Type #6) ---
    ax3 = fig.add_subplot(outer[0, 2])
    ax3.set_xlim(-0.55, 4.65); ax3.set_ylim(0.50, 1.15)
    ax3.grid(True, axis="y", color="#EDF1F7", lw=0.65, ls="--", zorder=0)
    dists = [
        [float(r["auroc_knownmod_vs_ext"]) for r in cr[m]["p2_e5_tampere_nondji"]["per_ckpt"]]
        for m in m5
    ]
    box_cols = [BASE_FLAT, BASE_FLAT, BASE_CAS, ABL_AMB, OURS_C]
    box_fcs = ["#E4EFF2", "#E4EFF2", "#E2E5EA", "#FDECD6", OURS_TINT]
    pos = np.arange(len(m5))

    ax3.add_patch(Rectangle((3.52, 0.52), 1.00, 0.58, fc=OURS_TINT, ec="none", alpha=0.50, zorder=0))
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

    # Deterministic collision-free beeswarm so zero checkpoint dots overlap inside any box!
    for i, vals_i in enumerate(dists):
        placed = []
        xs_bee, ys_bee = [], []
        for yv in sorted(vals_i):
            chosen_dx = 0.0
            for cand in (0.0, -0.075, 0.075, -0.145, 0.145, -0.21, 0.21):
                if all(abs(yv - py) > 0.026 or abs(cand - px) > 0.068 for px, py in placed):
                    chosen_dx = cand
                    break
            placed.append((chosen_dx, yv))
            xs_bee.append(pos[i] + chosen_dx)
            ys_bee.append(yv)
        ax3.scatter(xs_bee, ys_bee, s=11, color=box_cols[i], alpha=0.72, edgecolors=WHITE, lw=0.25, zorder=4)
    # Show exact mean cleanly above EVERY box (staggered slightly for zero overlap)
    y_lbl_pos = [0.955, 1.020, 0.945, 1.020, 0.960]
    for i, vals_i in enumerate(dists):
        mi = float(np.mean(vals_i))
        if i == 4:
            ax3.scatter(4, mi, s=110, color=OURS_C, edgecolors=BLK, lw=0.7, marker="*", zorder=6)
        ax3.text(pos[i], y_lbl_pos[i], f".{int(round(mi * 1000)):03d}" if i < 4 else f"{mi:.3f}",
                 ha="center", va="bottom", fontsize=9.0,
                 fontweight="bold" if i in (3, 4) else "normal",
                 color=OURS_DARK if i == 4 else (ABL_AMB if i == 3 else CHAR), zorder=7)

    ax3.set_xticks(pos)
    xt3 = ax3.set_xticklabels(m_short, fontsize=9.0)
    xt3[4].set_fontweight("bold"); xt3[4].set_color(OURS_DARK)
    ax3.tick_params(axis="x", pad=5)
    ax3.set_ylabel("Non-DJI AUROC (\u2191)", fontsize=9.0, color=BLK)
    ax3.set_xlabel("15 Frozen Ckpts", fontsize=9.0, color=BLK)
    fp.clean_axes(ax3, x_arrow=True, y_arrow=True)

    # Unified top legend showing matching line styles + markers across all 3 panels
    leg_handles = [
        Line2D([0], [0], color=m_cols[i], ls=m_ls[i], lw=m_lw[i], marker=m_mk[i],
               ms=8.5 if i == 4 else 5.0,
               mfc=OURS_C if i == 4 else WHITE,
               mec=BLK if i == 4 else m_cols[i], mew=0.65 if i == 4 else 1.05, label=m_lbls[i])
        for i in range(len(m5))
    ]
    leg5 = fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.52, 0.985),
                      frameon=True, facecolor=WHITE, edgecolor=LGRAY, fontsize=9.0, ncol=5,
                      columnspacing=0.90, handlelength=1.55, handletextpad=0.28, borderpad=0.20)
    for t in leg5.get_texts():
        if t.get_text() == "Ours":
            t.set_fontweight("bold"); t.set_color(OURS_DARK)

    fig.text(0.18, 0.038, "(a) R2-to-R1 Step ECDF", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.55, 0.038, "(b) Dual-Freq & Non-DJI Forest Intervals (\u00b11 SE)", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.88, 0.038, "(c) Non-DJI 15-Ckpt Boxplot", ha="center", va="center", fontsize=9.2, color=BLK)
    save_fig(fig, "fig5_frozen_extrapolation")


# =============================================================================
# FIG. 6: Directed 2D Causal Trajectory + Sole Diverging Matrix (Unique #7/#8)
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
    gs = fig.add_gridspec(1, 2, width_ratios=[0.88, 1.30], left=0.074, right=0.988, top=0.84, bottom=0.20, wspace=0.46)

    # --- Panel (a): Directed 2D Causal Recovery Trajectory on DIR Indoor (Unique Type #7) ---
    ax = fig.add_subplot(gs[0, 0])
    p_au = (din["adapt_unmasked"]["rogue_unit_auroc"]["point"], din["adapt_unmasked"]["strict_3way_h_score"]["point"])
    p_ru = (din["r16_unmasked"]["rogue_unit_auroc"]["point"], din["r16_unmasked"]["strict_3way_h_score"]["point"])
    p_rm = (din["r16_masked"]["rogue_unit_auroc"]["point"], din["r16_masked"]["strict_3way_h_score"]["point"])
    p_32 = (r3c["dir_in2in_mosd_rank_32"]["rogue_unit_auroc"]["point"], r3c["dir_in2in_mosd_rank_32"]["strict_3way_h_score"]["point"])
    p_ours = (din["adapt_masked"]["rogue_unit_auroc"]["point"], din["adapt_masked"]["strict_3way_h_score"]["point"])
    p_mclf = (mclf_in["rogue_unit_auroc"]["point"], mclf_in["strict_3way_h_score"]["point"])

    ax.set_xlim(0.68, 0.96); ax.set_ylim(0.18, 0.56)
    ax.grid(True, color="#EDF1F7", lw=0.65, ls="--", zorder=0)
    ax.add_patch(Rectangle((0.68, 0.18), 0.085, 0.135, fc=ABL_TINT, ec="none", alpha=0.72, zorder=0))
    ax.add_patch(Rectangle((0.835, 0.445), 0.120, 0.105, fc=OURS_TINT, ec="none", alpha=0.68, zorder=0))

    # Curved directed causal swallowtail arrows: Unmask -> Mask -> Adapt+Mask (Ours)
    def _quad_bez(p0, pc, p1, n=18):
        t = np.linspace(0.0, 1.0, n)
        xs_b = (1 - t) ** 2 * p0[0] + 2 * (1 - t) * t * pc[0] + t ** 2 * p1[0]
        ys_b = (1 - t) ** 2 * p0[1] + 2 * (1 - t) * t * pc[1] + t ** 2 * p1[1]
        return list(zip(xs_b, ys_b))

    bez1 = _quad_bez((p_ru[0] + 0.008, p_ru[1] + 0.004), (0.795, 0.342), (p_rm[0] - 0.011, p_rm[1] - 0.005))
    fp.arrow(ax, bez1, color=GAIN_GRN, lw=1.85, head_pt=6.2, width_pt=4.6)
    bez2 = _quad_bez((p_rm[0] + 0.003, p_rm[1] + 0.014), (p_rm[0] + 0.016, 0.418), (p_ours[0] + 0.004, p_ours[1] - 0.018))
    fp.arrow(ax, bez2, color=OURS_C, lw=1.95, head_pt=6.2, width_pt=4.6)

    # Anchor points
    ax.scatter(*p_au, s=42, fc=WHITE, ec=ABL_CRIM, lw=1.25, marker="v", zorder=5)
    ax.scatter(*p_ru, s=56, fc=WHITE, ec=ABL_CRIM, lw=1.45, marker="D", zorder=6)
    ax.scatter(*p_rm, s=58, fc=WHITE, ec=ABL_AMB, lw=1.45, marker="o", zorder=6)
    ax.scatter(*p_32, s=46, fc="#FDECD6", ec=ABL_AMB, lw=1.20, marker="^", zorder=5)
    ax.scatter(*p_mclf, s=50, fc="#E2E5EA", ec=BASE_CAS, lw=1.20, marker="s", zorder=5)
    ax.scatter(*p_ours, s=185, color=OURS_C, ec=BLK, lw=0.75, marker="*", zorder=8)

    # Clean non-overlapping callouts with EXACT Strict H values on every node!
    ax.text(p_au[0] + 0.012, p_au[1] - 0.004, f"Adapt Unmask ({p_au[1]:.3f})", ha="left", va="center", fontsize=9.0, color=ABL_CRIM)
    ax.text(p_ru[0] + 0.006, p_ru[1] + 0.042, f"r16 Unmask\n({p_ru[1]:.3f})", ha="center", va="bottom",
            fontsize=9.0, fontweight="bold", color=ABL_CRIM, linespacing=1.06)
    ax.text(0.816, 0.292, "+Mask\n+15.2 pp", ha="center", va="top", fontsize=9.0, fontweight="bold", color=GAIN_GRN, linespacing=1.06)
    ax.text(p_rm[0] + 0.012, p_rm[1] - 0.004, f"r16 Mask\n({p_rm[1]:.3f})", ha="left", va="center",
            fontsize=9.0, color=ABL_AMB, linespacing=1.06)
    ax.text(p_32[0] - 0.016, p_32[1] - 0.010, f"r32 ({p_32[1]:.3f})", ha="right", va="center", fontsize=9.0, color=ABL_AMB)
    ax.text(p_mclf[0] + 0.004, p_mclf[1] + 0.018, f"MCLF\n({p_mclf[1]:.3f})", ha="center", va="bottom",
            fontsize=9.0, color=BASE_CAS, linespacing=1.04)
    ax.text(0.800, 0.482, "+Adapt\n+12.3 pp", ha="right", va="center", fontsize=9.0, fontweight="bold", color=OURS_DARK, linespacing=1.06)
    ax.text(p_ours[0] + 0.014, p_ours[1] + 0.016, f"Ours\n{p_ours[1]:.3f}", ha="left", va="bottom",
            fontsize=9.0, fontweight="bold", color=OURS_DARK, linespacing=1.04)

    ax.set_xlabel("DIR Indoor Rogue AUC (\u2191)", fontsize=9.0, color=BLK)
    ax.set_ylabel("DIR Indoor Strict H (\u2191)", fontsize=9.0, color=BLK)
    fp.clean_axes(ax, x_arrow=True, y_arrow=True)

    # --- Panel (b): Complete 10-Row x 5-Col 3-Seed Diverging Ablation Matrix (Sole Matrix in Paper!) ---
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

    fig.text(0.24, 0.032, "(a) DIR Indoor Causal Recovery Path", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.74, 0.032, "(b) Complete 3-Seed Ablation Delta Matrix (pp)", ha="center", va="center", fontsize=9.2, color=BLK)
    save_fig(fig, "fig6_identifiability_and_ablation")


# =============================================================================
# FIG. 7: Rank Sensitivity + Dual Ridgeline (Joyplot) + I/Q Envelope (Unique #9/#10/#11)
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

    fig = plt.figure(figsize=(W_PRINT, 2.76), facecolor=WHITE)
    gs = fig.add_gridspec(1, 3, width_ratios=[0.94, 1.28, 0.92], left=0.070, right=0.988, top=0.80, bottom=0.22, wspace=0.45)

    # --- Panel (a): Evaluated-Regime Subspace Rank Regret Curves (Unique Type #9) ---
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

    ax.grid(True, axis="y", color="#EDF1F7", lw=0.65, ls="--", zorder=0)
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
    # Exact key rank values directly readable with zero overlap!
    ax.text(0.05, r2_sh[0] - 0.032, f"{r2_sh[0]:.2f}", ha="left", va="top", fontsize=9.0, color=OURS_DARK)
    ax.text(2.0, r2_sh[2] + 0.038, f"{r2_sh[2]:.3f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=OURS_DARK)
    ax.text(3.98, r2_sh[4] + 0.025, f"{r2_sh[4]:.2f}", ha="right", va="bottom", fontsize=9.0, color=OURS_DARK)
    ax.text(1.75, dir_in_sh[0] - 0.028, f"{dir_in_sh[0]:.2f}", ha="right", va="top", fontsize=9.0, fontweight="bold", color=ABL_AMB)
    ax.text(2.85, dir_in_sh[1] - 0.022, f"{dir_in_sh[1]:.2f}", ha="right", va="top", fontsize=9.0, color=ABL_AMB)
    ax.text(3.98, dir_in_sh[2] + 0.025, f"{dir_in_sh[2]:.2f}", ha="right", va="bottom", fontsize=9.0, color=ABL_AMB)
    ax.text(1.75, dir_nl_sh[0] - 0.010, f"{dir_nl_sh[0]:.2f}", ha="right", va="center", fontsize=9.0, fontweight="bold", color=BASE_FLAT)
    ax.text(3.15, dir_nl_sh[1] - 0.032, f"{dir_nl_sh[1]:.2f}", ha="left", va="top", fontsize=9.0, color=BASE_FLAT)

    ax.set_xticks(xs)
    xt = ax.set_xticklabels(xlbls, fontsize=9.0)
    xt[2].set_fontweight("bold"); xt[2].set_color(OURS_DARK)
    ax.set_ylim(0.19, 0.65)
    ax.set_xlabel("Subspace Rank", fontsize=9.0, color=BLK)
    ax.set_ylabel("Strict 3-Way H (\u2191)", fontsize=9.0, color=BLK)
    fp.clean_axes(ax, x_arrow=True, y_arrow=True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.07), frameon=True, facecolor=WHITE,
              edgecolor=LGRAY, fontsize=9.0, ncol=3, columnspacing=0.35, handlelength=0.95,
              handletextpad=0.20, borderpad=0.14)

    # --- Panel (b): Stacked Dual Ridgeline (Joyplot) Distributions (Unique Type #10) ---
    sub_b = gs[0, 1].subgridspec(2, 1, hspace=0.92)
    raw_a = r3a["audit_a_paired_hsic"]["raw_per_ckpt"]
    raw_b = r3a["audit_b_unsaturated_brother_geometry"]["raw_per_ckpt"]

    # Top Ridgeline: Linear HSIC (lower is better; MC -> Raw HW -> Ours Orth.)
    ax_r1 = fig.add_subplot(sub_b[0, 0])
    ax_r1.set_facecolor("none")
    gx1 = np.linspace(0.14, 0.62, 160)
    ridge_hsic = [
        ("MC", np.array(raw_a["lin_mc"], dtype=float), BASE_FLAT, "#DAE7EC", 2.0),
        ("Raw HW", np.array(raw_a["lin_oh_raw"], dtype=float), BASE_CAS, "#DCE0E6", 1.0),
        ("Ours", np.array(raw_a["lin_oh_orth"], dtype=float), OURS_C, OURS_TINT, 0.0),
    ]
    for r_lbl, arr, ec, fc, y0 in ridge_hsic:
        dens = _kde_1d(arr, gx1) * 0.88
        ax_r1.fill_between(gx1, y0, y0 + dens, color=fc, alpha=0.88, zorder=2 + (2 - y0))
        ax_r1.plot(gx1, y0 + dens, color=ec, lw=1.65 if r_lbl == "Ours" else 1.15, zorder=3 + (2 - y0))
        ax_r1.plot([gx1[0], gx1[-1]], [y0, y0], color="#D6DCE5", lw=0.7, zorder=1)
        mu = float(arr.mean())
        ax_r1.plot([mu, mu], [y0, y0 + 0.82], color=ec, lw=1.35, ls="--", zorder=6)
        ax_r1.text(0.135, y0 + 0.16, r_lbl, ha="right", va="bottom", fontsize=9.0,
                   fontweight="bold" if r_lbl == "Ours" else "normal",
                   color=OURS_DARK if r_lbl == "Ours" else CHAR)
    # Explicit exact mean readout on EVERY ridge!
    ax_r1.text(0.51, 2.48, "0.43", ha="left", va="bottom", fontsize=9.0, color=BASE_FLAT)
    ax_r1.text(0.44, 1.38, "0.33", ha="left", va="bottom", fontsize=9.0, color=BASE_CAS)
    ax_r1.text(0.455, 0.24, "0.30* (5/5 \u2193)", ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=OURS_DARK)
    ax_r1.set_xlim(0.14, 0.63); ax_r1.set_ylim(-0.08, 3.05)
    ax_r1.set_xticks([0.2, 0.3, 0.4, 0.5, 0.6])
    ax_r1.set_yticks([])
    ax_r1.set_xlabel("Linear HSIC (\u2193, p = 0.030)", fontsize=9.0, color=BLK, labelpad=2)
    fp.clean_axes(ax_r1, x_arrow=True, y_arrow=False)
    ax_r1.spines["left"].set_visible(False)

    # Bottom Ridgeline: Min Brother Angular Margin (higher is better; Proto -> Raw HW -> Ours Orth.)
    ax_r2 = fig.add_subplot(sub_b[1, 0])
    ax_r2.set_facecolor("none")
    gx2 = np.linspace(0.0, 128.0, 180)
    ridge_ang = [
        ("Proto", np.array(raw_b["zp"]["min_angular_margin_deg"], dtype=float), ABL_AMB, "#FDECD6", 2.0),
        ("Raw HW", np.array(raw_b["zh"]["min_angular_margin_deg"], dtype=float), BASE_CAS, "#DCE0E6", 1.0),
        ("Ours", np.array(raw_b["zhp"]["min_angular_margin_deg"], dtype=float), OURS_C, OURS_TINT, 0.0),
    ]
    for r_lbl, arr, ec, fc, y0 in ridge_ang:
        dens = _kde_1d(arr, gx2) * 0.88
        ax_r2.fill_between(gx2, y0, y0 + dens, color=fc, alpha=0.88, zorder=2 + (2 - y0))
        ax_r2.plot(gx2, y0 + dens, color=ec, lw=1.65 if r_lbl == "Ours" else 1.15, zorder=3 + (2 - y0))
        ax_r2.plot([gx2[0], gx2[-1]], [y0, y0], color="#D6DCE5", lw=0.7, zorder=1)
        mu = float(arr.mean())
        ax_r2.plot([mu, mu], [y0, y0 + 0.82], color=ec, lw=1.35, ls="--", zorder=6)
        ax_r2.text(-1.5, y0 + 0.16, r_lbl, ha="right", va="bottom", fontsize=9.0,
                   fontweight="bold" if r_lbl == "Ours" else "normal",
                   color=OURS_DARK if r_lbl == "Ours" else CHAR)
    # Explicit exact mean readout on EVERY angle ridge!
    ax_r2.text(25.0, 2.25, "10\u00b0", ha="left", va="bottom", fontsize=9.0, color=ABL_AMB)
    ax_r2.text(62.0, 1.25, "91\u00b0", ha="right", va="bottom", fontsize=9.0, color=BASE_CAS)
    ax_r2.text(24.0, 0.20, "104\u00b0* (+12.2\u00b0)", ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=OURS_DARK)
    ax_r2.set_xlim(0.0, 130.0); ax_r2.set_ylim(-0.08, 3.05)
    ax_r2.set_xticks([0, 30, 60, 90, 120])
    ax_r2.set_xticklabels(["0\u00b0", "30\u00b0", "60\u00b0", "90\u00b0", "120\u00b0"], fontsize=9.0)
    ax_r2.set_yticks([])
    ax_r2.set_xlabel("Brother Min Angle (\u2191, p = 0.008)", fontsize=9.0, color=BLK, labelpad=2)
    fp.clean_axes(ax_r2, x_arrow=True, y_arrow=False)
    ax_r2.spines["left"].set_visible(False)

    # --- Panel (c): Filled-Area Ribbon Envelope for Widely-Linear I/Q Imbalance (Unique Type #11) ---
    ax3 = fig.add_subplot(gs[0, 2])
    iq = aud["widely_linear_iq_drift"]
    a_x = np.array([0.0, 1.0, 3.0, 5.0])
    a_zp = np.array([0.0, iq["wl_g1_p0"]["zp"]["mean"], iq["wl_g3_p0"]["zp"]["mean"], iq["wl_g5_p0"]["zp"]["mean"]])
    a_zh = np.array([0.0, iq["wl_g1_p0"]["zh"]["mean"], iq["wl_g3_p0"]["zh"]["mean"], iq["wl_g5_p0"]["zh"]["mean"]])
    a_zhp = np.array([0.0, iq["wl_g1_p0"]["zhp"]["mean"], iq["wl_g3_p0"]["zhp"]["mean"], iq["wl_g5_p0"]["zhp"]["mean"]])

    ax3.grid(True, axis="y", color="#EDF1F7", lw=0.65, ls="--", zorder=0)
    ax3.axhline(0.01, color=GAIN_GRN, lw=1.05, ls="--", zorder=2)
    ax3.text(0.08, 0.0108, "0.01 bound", ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=GAIN_GRN)

    ax3.fill_between(a_x, 0.0, a_zp, color=ABL_AMB, alpha=0.14, zorder=2)
    ax3.plot(a_x, a_zp, color=ABL_AMB, lw=1.45, ls="--", marker="^", ms=4.5, label="Proto", zorder=4)
    ax3.fill_between(a_x, 0.0, a_zhp, color=OURS_C, alpha=0.22, zorder=3)
    ax3.plot(a_x, a_zhp, color=OURS_C, lw=1.85, ls="-", marker="o", ms=4.2, label="Ours Orth.", zorder=5)
    ax3.plot(a_x, a_zh, color=BASE_CAS, lw=1.35, ls=":", marker="s", ms=3.8, label="Raw HW", zorder=5)

    # Dashed ROI box + Local Zoomed Inset separating close Ours Orth. vs Raw HW trajectories at 1-3 dB!
    rx0, rx1, ry0, ry1 = 0.70, 3.30, 0.0005, 0.0054
    ax3.add_patch(Rectangle((rx0, ry0), rx1 - rx0, ry1 - ry0,
                            fc="none", ec=OURS_C, lw=0.80, ls="--", zorder=6))
    ib3 = [0.06, 0.58, 0.54, 0.38]
    ax3ins = ax3.inset_axes(ib3, zorder=8)
    ax3ins.set_facecolor("#F6FAFE")
    for sp in ax3ins.spines.values():
        sp.set_color(OURS_C); sp.set_linewidth(0.85)
    ax3ins.plot(a_x[1:3], a_zhp[1:3], color=OURS_C, lw=1.8, ls="-", marker="o", ms=4.0, zorder=5)
    ax3ins.plot(a_x[1:3], a_zh[1:3], color=BASE_CAS, lw=1.35, ls=":", marker="s", ms=3.6, zorder=5)
    ax3ins.text(2.95, a_zhp[2] + 0.0007, f"{a_zhp[2]:.4f}", ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=OURS_DARK)
    ax3ins.text(3.15, a_zh[2] - 0.0014, f"{a_zh[2]:.4f}", ha="right", va="top", fontsize=9.0, color=BASE_CAS)
    ax3ins.set_xlim(0.70, 3.35); ax3ins.set_ylim(-0.0003, 0.0072)
    ax3ins.set_xticks([]); ax3ins.set_yticks([])
    # Connect ROI top-right to inset bottom-right (keeps left "0.01 bound" area 100% clear!)
    ins3_xr = -0.15 + (ib3[0] + ib3[2]) * (5.30 - (-0.15))
    ins3_yb = 0.0 + ib3[1] * 0.029
    ax3.plot([rx1, ins3_xr], [ry1, ins3_yb], color=OURS_C, lw=0.70, ls=":", zorder=6)

    # Exact 5 dB endpoint drift values directly readable with clear vertical margin!
    ax3.text(4.85, a_zp[-1] + 0.0012, f"{a_zp[-1]:.3f}", ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=ABL_AMB)
    ax3.text(4.55, a_zhp[-1] + 0.0003, f"{a_zhp[-1]:.3f}", ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=OURS_DARK)
    ax3.text(4.80, a_zh[-1] - 0.0026, f"{a_zh[-1]:.3f}", ha="right", va="top", fontsize=9.0, color=BASE_CAS)

    ax3.set_xlabel("WL I/Q Skew (dB)", fontsize=9.0, color=BLK)
    ax3.set_ylabel("Cosine Drift (\u2193)", fontsize=9.0, color=BLK)
    ax3.set_xlim(-0.15, 5.30)
    ax3.set_ylim(0.0, 0.029)
    fp.clean_axes(ax3, x_arrow=True, y_arrow=True)
    leg3 = ax3.legend(loc="lower center", bbox_to_anchor=(0.38, 1.07), frameon=True, facecolor=WHITE,
                      edgecolor=LGRAY, fontsize=9.0, ncol=2, columnspacing=0.35, handlelength=1.05, borderpad=0.14)
    for t in leg3.get_texts():
        if "Ours" in t.get_text():
            t.set_fontweight("bold"); t.set_color(OURS_DARK)

    fig.text(0.18, 0.032, "(a) Evaluated Rank Regret", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.55, 0.032, "(b) 15-Ckpt Disentanglement Ridges", ha="center", va="center", fontsize=9.2, color=BLK)
    fig.text(0.88, 0.032, "(c) Widely-Linear I/Q Drift", ha="center", va="center", fontsize=9.2, color=BLK)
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

    fig = plt.figure(figsize=(W_PRINT, 2.42), facecolor=WHITE)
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
        ylo, yhi = min(all_y) - 0.28, max(all_y) + 0.16
        if idx == 0:
            ylo, yhi = xlo, xhi

        if idx == 1:
            ax.add_patch(Rectangle((xlo, ylo), tm - xlo, yhi - ylo, fc=ABL_TINT, ec="none", alpha=0.65, zorder=0))
            ax.add_patch(Rectangle((tm, ylo), xhi - tm, tu - ylo, fc=ABL_AMB_TINT, ec="none", alpha=0.75, zorder=0))
            ax.add_patch(Rectangle((tm, tu), xhi - tm, yhi - tu, fc=OURS_TINT, ec="none", alpha=0.75, zorder=0))

        ax.axvline(tm, color=ABL_CRIM, lw=1.15, ls="--", label="Model Thresh.", zorder=3)
        ax.plot([tm, xhi], [tu, tu], color=OURS_C, lw=1.15, ls="-.", label="Unit Thresh.", zorder=3)

        ax.scatter([r["s_model"] for r in auth], [r["s_unit"] for r in auth], s=22, color=OURS_C, edgecolors=BLK, lw=0.40, marker="o", label="Authorized", zorder=5)
        ax.scatter([r["s_model"] for r in rog], [r["s_unit"] for r in rog], s=24, color=ABL_AMB, edgecolors=BLK, lw=0.40, marker="s", label="Rogue", zorder=5)
        ax.scatter([r["s_model"] for r in uns], [r["s_unit"] for r in uns], s=26, color=ABL_CRIM, edgecolors=BLK, lw=0.40, marker="^", label="Unseen", zorder=5)
        if idx == 0:
            first_handles, first_labels = ax.get_legend_handles_labels()

        ax.set_xlim(xlo, xhi); ax.set_ylim(ylo, yhi)
        ax.set_xlabel("Stage-1 Model Score (\u2191 Known)", fontsize=9.0, color=BLK)
        ax.set_ylabel("Stage-2 Unit Score (\u2191 Auth)", fontsize=9.0, color=BLK)
        fp.clean_axes(ax, x_arrow=True, y_arrow=True)

        # Local Zoomed Insets magnifying dense decision-boundary scatter zones (strictly ROI-filtered points!)
        def _in_roi(grp, x0, x1, y0, y1):
            return [r for r in grp if x0 <= r["s_model"] <= x1 and y0 <= r["s_unit"] <= y1]

        if idx == 0:
            zx0, zx1, zy0, zy1 = -3.4, 1.3, -3.4, 1.3
            ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                                   fc="none", ec=ABL_CRIM, lw=0.85, ls="--", zorder=6))
            ib = [0.46, 0.06, 0.49, 0.45]
            axins = ax.inset_axes(ib, zorder=8)
            axins.set_facecolor("#FBF4F4")
            for sp in axins.spines.values():
                sp.set_color(ABL_CRIM); sp.set_linewidth(0.85)
            axins.axvline(tm, color=ABL_CRIM, lw=0.95, ls="--", zorder=3)
            axins.axhline(tu, color=OURS_C, lw=0.95, ls="-.", zorder=3)
            a_in = _in_roi(auth, zx0, zx1, zy0, zy1)
            r_in = _in_roi(rog, zx0, zx1, zy0, zy1)
            u_in = _in_roi(uns, zx0, zx1, zy0, zy1)
            axins.scatter([r["s_model"] for r in a_in], [r["s_unit"] for r in a_in], s=18, color=OURS_C, ec=BLK, lw=0.35, marker="o", zorder=5)
            axins.scatter([r["s_model"] for r in r_in], [r["s_unit"] for r in r_in], s=19, color=ABL_AMB, ec=BLK, lw=0.35, marker="s", zorder=5)
            axins.scatter([r["s_model"] for r in u_in], [r["s_unit"] for r in u_in], s=20, color=ABL_CRIM, ec=BLK, lw=0.35, marker="^", zorder=5)
            axins.set_xlim(zx0, zx1); axins.set_ylim(zy0, zy1)
            axins.set_xticks([]); axins.set_yticks([])
            ix0 = xlo + ib[0] * (xhi - xlo)
            ix1 = xlo + (ib[0] + ib[2]) * (xhi - xlo)
            iy1 = ylo + (ib[1] + ib[3]) * (yhi - ylo)
            ax.plot([zx0, ix0], [zy0, iy1], color=ABL_CRIM, lw=0.65, ls=":", zorder=6)
            ax.plot([zx1, ix1], [zy0, iy1], color=ABL_CRIM, lw=0.65, ls=":", zorder=6)
        else:
            zx0, zx1, zy0, zy1 = -0.95, 1.05, 0.34, 0.74
            ax.add_patch(Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0,
                                   fc="none", ec=OURS_C, lw=0.85, ls="--", zorder=6))
            ib = [0.03, 0.56, 0.43, 0.40]
            axins = ax.inset_axes(ib, zorder=8)
            axins.set_facecolor("#F6FAFE")
            for sp in axins.spines.values():
                sp.set_color(OURS_C); sp.set_linewidth(0.85)
            axins.add_patch(Rectangle((zx0, zy0), zx1 - zx0, tu - zy0, fc=ABL_AMB_TINT, ec="none", alpha=0.55, zorder=0))
            axins.add_patch(Rectangle((zx0, tu), zx1 - zx0, zy1 - tu, fc=OURS_TINT, ec="none", alpha=0.55, zorder=0))
            axins.axhline(tu, color=OURS_C, lw=0.95, ls="-.", zorder=3)
            a_in = _in_roi(auth, zx0, zx1, zy0, zy1)
            r_in = _in_roi(rog, zx0, zx1, zy0, zy1)
            u_in = _in_roi(uns, zx0, zx1, zy0, zy1)
            axins.scatter([r["s_model"] for r in a_in], [r["s_unit"] for r in a_in], s=20, color=OURS_C, ec=BLK, lw=0.35, marker="o", zorder=5)
            axins.scatter([r["s_model"] for r in r_in], [r["s_unit"] for r in r_in], s=21, color=ABL_AMB, ec=BLK, lw=0.35, marker="s", zorder=5)
            axins.scatter([r["s_model"] for r in u_in], [r["s_unit"] for r in u_in], s=22, color=ABL_CRIM, ec=BLK, lw=0.35, marker="^", zorder=5)
            axins.set_xlim(zx0, zx1); axins.set_ylim(zy0, zy1)
            axins.set_xticks([]); axins.set_yticks([])
            ix1 = xlo + (ib[0] + ib[2]) * (xhi - xlo)
            iy0 = ylo + ib[1] * (yhi - ylo)
            ax.plot([zx0, ix1], [zy1, iy0 + 0.14], color=OURS_C, lw=0.65, ls=":", zorder=6)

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
            ax.text(xlo + 0.06 * (xhi - xlo), yhi - 0.10 * (yhi - ylo),
                    f"Collapsed 1D\n(no rogue region)\n" + r"$\tau_{\mathrm{m}}$=" + f"{tm:.2f}",
                    ha="left", va="top", fontsize=9.0, color=ABL_CRIM, linespacing=1.18)
        else:
            ax.text(xlo + 0.02 * (xhi - xlo), ylo + 0.02 * (yhi - ylo),
                    f"Unseen (" + r"$\tau_{\mathrm{m}}$=" + f"{tm:.2f})",
                    ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=ABL_CRIM)
            ax.text(tm + 0.14, yhi - 0.02 * (yhi - ylo), "Authorized",
                    ha="left", va="top", fontsize=9.0, fontweight="bold", color=OURS_DARK)
            ax.text(-2.25, ylo + 0.02 * (yhi - ylo),
                    "Rogue (" + r"$\tau_{\mathrm{u}}$=" + f"{tu:.2f})",
                    ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=ABL_AMB)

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
