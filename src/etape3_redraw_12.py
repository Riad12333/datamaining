"""Redessin des figures Étapes 1 et 2 destinées au rapport à partir des CSV existants (sans recalcul)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from . import config as C
from . import style as S


def redraw_step1_and_step2_report_figures() -> list[str]:
    """Redessine les figures Étapes 1 & 2 disponibles depuis reports/tables/*.csv avec src/style.py."""
    S.apply_style()
    redrawn: list[str] = []

    # 1. 01_correlations_spearman.png
    corr = pd.read_csv(C.TABLES / "01_correlations_spearman.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(S.FIG_WIDTH_SINGLE + 0.6, 4.8))
    im = ax.imshow(corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(corr.index)), corr.index, fontsize=8)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            v = float(corr.iloc[i, j])
            col = "white" if abs(v) > 0.6 else "#111111"
            ax.text(j, i, S.fmt_fr(v, 2), ha="center", va="center", fontsize=6.5, color=col)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Corrélation de Spearman (ρ)")
    ax.set_title("Étape 1 — Matrice des corrélations de Spearman")
    ax.grid(False)
    S.save_fig(fig, "01_correlations_spearman.png")
    redrawn.append("01_correlations_spearman.png")

    # 2. 01_asymetrie_avant_apres.png (skewness & % outliers IQR par variable)
    asym = pd.read_csv(C.TABLES / "01_variabilite_asymetrie.csv").sort_values("skewness", key=np.abs, ascending=True)
    fig, ax = plt.subplots(figsize=(S.FIG_WIDTH_SINGLE + 0.5, 4.0))
    y = np.arange(len(asym))
    cols = ["#D7191C" if "log" in str(d).lower() or abs(s) > 1.0 else "#0072B2"
            for d, s in zip(asym["decision"], asym["skewness"])]
    ax.barh(y, asym["skewness"], color=cols, height=0.65)
    ax.axvline(0, color="#333333", lw=0.8)
    ax.axvline(1.0, color="#D7191C", ls="--", lw=1.0, label="|Asymétrie| = 1")
    ax.axvline(-1.0, color="#D7191C", ls="--", lw=1.0)
    ax.set_yticks(y, asym["variable"], fontsize=8.5)
    ax.set_xlabel("Coefficient d'asymétrie (skewness)")
    ax.set_title("Étape 1 — Asymétrie des variables brutes")
    S.apply_fr_decimals(ax, x_dec=1)
    ax.legend(frameon=True)
    S.save_fig(fig, "01_asymetrie_avant_apres.png")
    redrawn.append("01_asymetrie_avant_apres.png")

    # 3. 02_resultats_finaux_barres.png (6 modèles : F1-macro et Balanced Accuracy)
    res6 = pd.read_csv(C.TABLES / "02_resultats_finaux_6modeles.csv").sort_values("f1_macro_mean", ascending=True)
    fig, ax = plt.subplots(figsize=(S.FIG_WIDTH_SINGLE + 0.6, 3.8))
    y = np.arange(len(res6))
    h = 0.36
    ax.barh(y - h / 2, res6["f1_macro_mean"], xerr=res6["f1_macro_std"], height=h,
            color="#0072B2", label="F1-macro", capsize=2.5)
    ax.barh(y + h / 2, res6["balanced_acc_mean"], xerr=res6["balanced_acc_std"], height=h,
            color="#009E73", label="Balanced Accuracy", capsize=2.5)
    ax.set_yticks(y, res6["modele"], fontsize=8.5)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Score moyen sur 6 blocs disjoints (± écart-type)")
    ax.set_title("Étape 2 — Comparaison finale des 6 modèles supervisés")
    S.apply_fr_decimals(ax, x_dec=2)
    ax.legend(frameon=True)
    S.save_fig(fig, "02_resultats_finaux_barres.png")
    redrawn.append("02_resultats_finaux_barres.png")

    # 4. 02_desequilibre_comparaison.png
    deseq = pd.read_csv(C.TABLES / "02_desequilibre_comparaison.csv")
    piv = deseq.pivot(index="strategie", columns="modele", values="f1_macro")
    fig, ax = plt.subplots(figsize=(S.FIG_WIDTH_SINGLE + 0.8, 3.8))
    piv.plot(kind="bar", ax=ax, width=0.75, color=["#0072B2", "#E69F00", "#009E73", "#CC79A7"][:len(piv.columns)])
    ax.set_ylabel("F1-macro")
    ax.set_xlabel("Stratégie de rééquilibrage")
    ax.set_title("Étape 2 — Impact des stratégies de rééquilibrage (F1-macro)")
    ax.tick_params(axis="x", rotation=25)
    ax.set_ylim(0.6, 1.0)
    S.apply_fr_decimals(ax, y_dec=2)
    ax.legend(title="Modèle", fontsize=7.5, frameon=True)
    S.save_fig(fig, "02_desequilibre_comparaison.png")
    redrawn.append("02_desequilibre_comparaison.png")

    return redrawn
