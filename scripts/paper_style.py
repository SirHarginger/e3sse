"""Shared look of the manuscript figures: sizes, fonts, colours and export."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import _mathtext

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/production/13cf34602c852a9070a7"
STUDY1 = ROOT / "outputs/study1_softening_atlas/5f9aa7117dbc08f4/analysis/b288a1b9f1c298c3"
POSTHOC = ROOT / "outputs/paper/posthoc_results.json"
NEB_DFT = ROOT / "data/raw/nebDFT2k"
PAPER = ROOT / "paper"

# Elsevier: single column 90 mm, double column 190 mm
SINGLE, DOUBLE = 90 / 25.4, 190 / 25.4

MODELS = {
    "CHGNet-0.3.0": ("CHGNet", "#E08214"),
    "M3GNet-MP-2021.2.8-PES": ("M3GNet-MP", "#2B5C9E"),
    "M3GNet-MatPES-PBE-v2025.1-PES": ("M3GNet-MatPES", "#7FB2E5"),
    "MACE-MP-0-small-2023-12-10": ("MACE-MP-0", "#1B7F5C"),
    "SevenNet-0-11July2024": ("SevenNet-0", "#8E5BA6"),
    "SevenNet-omat": ("SevenNet-OMat", "#C0395B"),
}
# One marker per potential, so that lines can be told apart without colour
MARKERS = dict(zip((name for name, _ in MODELS.values()), "osD^vP", strict=True))
# Darker versions of the two pale colours, for text
TEXT = {"#E08214": "#A85C00", "#7FB2E5": "#3B82C4"}
# Journal file names; Figure_1 is drawn from Figure_1.tex
FIGURES = {"softening": "Figure_2", "reference": "Figure_3", "barriers": "Figure_4", "transfer": "Figure_5",
           "potentials": "Figure_6", "screening": "Figure_7", "candidates": "Figure_8",
           "reliability": "Figure_S1",
           "selection": "Figure_S2", "weights": "Figure_S3"}
DFT, RAW, CORRECTED, GATED, NEUTRAL = "#1A1A1A", "#D1495B", "#1F77B4", "#2A9D6F", "#8A8F98"


def use_style() -> None:
    _mathtext.SHRINK_FACTOR = 0.86  # sub- and superscripts of at least 6 pt
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Nimbus Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans",
        "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.8, "lines.linewidth": 1.3, "patch.linewidth": 0.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=[c for _, c in MODELS.values()]),
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    })


def panel(ax, letter: str, dx: float = -0.02, dy: float = 1.03) -> None:
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold",
            ha="right", va="bottom")


def save(figure, name: str) -> Path:
    PAPER.mkdir(exist_ok=True)
    path = PAPER / f"{FIGURES[name]}.pdf"
    figure.savefig(path, metadata={"CreationDate": None})
    plt.close(figure)
    return path
