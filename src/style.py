"""Charte graphique unique pour toutes les figures du rapport (Phase 5).

Toutes les figures destinées au rapport importent ce module :
- Palette clusters (froid -> chaud) : #2C7BB6, #ABD9E9, #FDAE61, #D7191C ; bruit #9E9E9E
- Palette algorithmes : K-Means #0072B2, AGNES #E69F00, DBSCAN #009E73, AE-KMeans #CC79A7
- Police, tailles lisibles en A4, 300 dpi, grille légère, virgule décimale, cartes homogènes.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter

from . import config as C

DPI = 300

# Largeurs fixes adaptées à une page A4 (marges 2 cm -> ~17 cm ≈ 6,7 po ; pleine largeur ~7,2 po)
FIG_WIDTH_SINGLE = 5.6
FIG_WIDTH_WIDE = 7.4
FIG_WIDTH_GRID = 8.4

# Palettes imposées
CLUSTER_COLORS = ["#2C7BB6", "#ABD9E9", "#FDAE61", "#D7191C"]
CLUSTER_NAMES = ["Froid / Littoral", "Tempéré / Hauts Plateaux", "Chaud / Steppe", "Très chaud / Sahara"]
NOISE_COLOR = "#9E9E9E"

ALGO_COLORS = {
    "K-Means": "#0072B2",
    "AGNES": "#E69F00",
    "DBSCAN": "#009E73",
    "AE-KMeans": "#CC79A7",
    "kmeans": "#0072B2",
    "agnes": "#E69F00",
    "dbscan": "#009E73",
    "ae_kmeans": "#CC79A7",
}

ALGO_LABELS = {
    "kmeans": "K-Means",
    "agnes": "AGNES",
    "dbscan": "DBSCAN",
    "ae_kmeans": "AE-KMeans",
    "K-Means": "K-Means",
    "AGNES": "AGNES",
    "DBSCAN": "DBSCAN",
    "AE-KMeans": "AE-KMeans",
}

# Emprise fixe des cartes de l'Algérie
MAP_XLIM = (-9.0, 12.2)
MAP_YLIM = (18.8, 37.3)


def apply_style() -> None:
    """Applique la charte matplotlib globale."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 8.0,
        "legend.framealpha": 0.9,
        "figure.titlesize": 11.5,
        "figure.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": DPI,
        "figure.dpi": 150,
        "axes.unicode_minus": True,
    })


def fmt_fr(val: float, decimals: int = 2) -> str:
    """Formate un nombre avec virgule décimale."""
    return f"{val:.{decimals}f}".replace(".", ",")


def fr_decimal_formatter(decimals: int | None = None) -> FuncFormatter:
    """Retourne un FuncFormatter utilisant la virgule décimale."""
    def _fmt(x: float, _pos: int) -> str:
        if decimals is not None:
            return f"{x:.{decimals}f}".replace(".", ",")
        if abs(x - round(x)) < 1e-9:
            return f"{int(round(x))}"
        return f"{x:g}".replace(".", ",")
    return FuncFormatter(_fmt)


def apply_fr_decimals(ax: plt.Axes, x_dec: int | None = None, y_dec: int | None = None) -> None:
    """Applique la virgule décimale sur les axes demandés."""
    if x_dec is not None:
        ax.xaxis.set_major_formatter(fr_decimal_formatter(x_dec))
    if y_dec is not None:
        ax.yaxis.set_major_formatter(fr_decimal_formatter(y_dec))


@lru_cache(maxsize=1)
def _load_dz_segments() -> list[list[tuple[float, float]]]:
    """Charge les segments de frontières/wilayas depuis data/dz.json."""
    if not C.FILE_DZ_JSON.exists():
        return []
    data = json.loads(C.FILE_DZ_JSON.read_text(encoding="utf-8"))
    segments: list[list[tuple[float, float]]] = []
    for feat in data.get("features", []):
        geom = feat.get("geometry", {})
        gtype = geom.get("type")
        coords = geom.get("coordinates", [])
        if gtype == "Polygon":
            for ring in coords:
                segments.append([(pt[0], pt[1]) for pt in ring])
        elif gtype == "MultiPolygon":
            for poly in coords:
                for ring in poly:
                    segments.append([(pt[0], pt[1]) for pt in ring])
    return segments


def setup_algeria_map(
    ax: plt.Axes,
    title: str = "",
    xlabel: bool = True,
    ylabel: bool = True,
    border_color: str = "#333333",
    border_lw: float = 0.45,
) -> None:
    """Configure une carte avec emprise, proportions, contour de l'Algérie et libellés FR."""
    segs = _load_dz_segments()
    if segs:
        lc = LineCollection(segs, colors=border_color, linewidths=border_lw, alpha=0.65, zorder=3)
        ax.add_collection(lc)
    ax.set_xlim(*MAP_XLIM)
    ax.set_ylim(*MAP_YLIM)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.2, linestyle="--", linewidth=0.5)
    if title:
        ax.set_title(title)
    if xlabel:
        ax.set_xlabel("Longitude (°)")
    if ylabel:
        ax.set_ylabel("Latitude (°)")
    apply_fr_decimals(ax, x_dec=0, y_dec=0)


def save_fig(fig: plt.Figure, filename: str | Path, tight: bool = True) -> Path:
    """Enregistre la figure à 300 dpi dans reports/figures (ou chemin absolu) et ferme."""
    out = Path(filename) if Path(filename).is_absolute() else C.FIGURES / filename
    out.parent.mkdir(parents=True, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out
