"""Figures de la Phase 1 (réglage des 4 algorithmes) — respecte src/style.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.neighbors import NearestNeighbors

from . import config as C
from . import etape3_tuning as t1
from . import style as S


def plot_tuning_kmeans(df: pd.DataFrame | None = None) -> None:
    S.apply_style()
    if df is None:
        df = pd.read_csv(C.TABLES / "03_01_reglage_kmeans.csv")

    fig, axes = plt.subplots(1, 3, figsize=(S.FIG_WIDTH_GRID, 3.2))
    sub = df[df["init"] == "k-means++"]

    # 1. Inertie (2015 vs 2021, n_init=10)
    ax = axes[0]
    for yr, ls in ((2015, "-"), (2021, "--")):
        d = sub[(sub["year"] == yr) & (sub["n_init"] == 10)].sort_values("k")
        ax.plot(d["k"], d["inertie"] / 1000.0, marker="o", ls=ls, color=S.ALGO_COLORS["K-Means"], label=f"{yr}")
    ax.axvline(4, color="#D7191C", ls=":", lw=1.4, label="k retenu = 4")
    ax.set_title("Inertie (coude)")
    ax.set_xlabel("Nombre de clusters k")
    ax.set_ylabel("Inertie (× 10³)")
    S.apply_fr_decimals(ax, x_dec=0, y_dec=0)
    ax.legend(frameon=True)

    # 2. Silhouette (2015 vs 2021, n_init=10)
    ax = axes[1]
    for yr, ls in ((2015, "-"), (2021, "--")):
        d = sub[(sub["year"] == yr) & (sub["n_init"] == 10)].sort_values("k")
        ax.plot(d["k"], d["silhouette"], marker="o", ls=ls, color=S.ALGO_COLORS["K-Means"], label=f"{yr}")
    ax.axvline(4, color="#D7191C", ls=":", lw=1.4)
    ax.set_title("Silhouette")
    ax.set_xlabel("Nombre de clusters k")
    ax.set_ylabel("Score de Silhouette")
    S.apply_fr_decimals(ax, x_dec=0, y_dec=2)
    ax.legend(frameon=True)

    # 3. Stabilité ARI selon init et n_init (moyenne 2015-2021)
    ax = axes[2]
    g = df.groupby(["init", "n_init", "k"], as_index=False)["ari_stabilite"].mean()
    styles = [
        ("k-means++", 1, "--", "#9E9E9E"),
        ("k-means++", 10, "-", S.ALGO_COLORS["K-Means"]),
        ("k-means++", 30, ":", "#004D7A"),
        ("random", 10, "-.", "#E69F00"),
    ]
    for init_v, ni, ls, col in styles:
        d = g[(g["init"] == init_v) & (g["n_init"] == ni)].sort_values("k")
        ax.plot(d["k"], d["ari_stabilite"], marker="s", ms=3.5, ls=ls, color=col, label=f"{init_v}, n_init={ni}")
    ax.axvline(4, color="#D7191C", ls=":", lw=1.4)
    ax.set_title("Stabilité (ARI 5 graines)")
    ax.set_xlabel("Nombre de clusters k")
    ax.set_ylabel("ARI moyen")
    ax.set_ylim(0.70, 1.02)
    S.apply_fr_decimals(ax, x_dec=0, y_dec=2)
    ax.legend(fontsize=7, frameon=True)

    fig.suptitle("Réglage K-Means (2015 et 2021)")
    S.save_fig(fig, "03_01_reglage_kmeans.png")


def plot_tuning_agnes(df: pd.DataFrame | None = None) -> None:
    S.apply_style()
    if df is None:
        df = pd.read_csv(C.TABLES / "03_01_reglage_agnes.csv")

    fig, axes = plt.subplots(1, 3, figsize=(S.FIG_WIDTH_GRID, 3.2))
    lnk_colors = {
        "ward": S.ALGO_COLORS["AGNES"],
        "complete": "#0072B2",
        "average": "#009E73",
        "single": "#9E9E9E",
    }

    # 1. Corrélation cophénétique par linkage
    ax = axes[0]
    coph = df.groupby(["linkage", "year"], as_index=False)["cophenet_r"].first()
    piv = coph.pivot(index="linkage", columns="year", values="cophenet_r").loc[["ward", "average", "complete", "single"]]
    x = np.arange(len(piv))
    w = 0.35
    ax.bar(x - w / 2, piv[2015], width=w, color=S.ALGO_COLORS["AGNES"], label="2015")
    ax.bar(x + w / 2, piv[2021], width=w, color="#A66A00", label="2021")
    ax.set_xticks(x, ["Ward", "Average", "Complete", "Single"])
    ax.set_ylim(0, 1.0)
    ax.set_title("Corrélation cophénétique")
    ax.set_ylabel("r cophénétique")
    S.apply_fr_decimals(ax, y_dec=2)
    ax.legend(frameon=True)

    # 2. Taille du plus petit cluster (%) — mise en évidence des solutions dégénérées
    ax = axes[1]
    g = df.groupby(["linkage", "k"], as_index=False)["plus_petit_cluster_part"].mean()
    for lnk in ("ward", "complete", "average", "single"):
        d = g[g["linkage"] == lnk].sort_values("k")
        ax.plot(d["k"], d["plus_petit_cluster_part"] * 100.0, marker="o", ms=4, color=lnk_colors[lnk], label=lnk)
    ax.axhline(2.0, color="#D7191C", ls="--", lw=1.2, label="Seuil dégénéré (2 %)")
    ax.axvline(4, color="#333333", ls=":", lw=1.2)
    ax.set_title("Plus petit cluster (% points)")
    ax.set_xlabel("Nombre de clusters k")
    ax.set_ylabel("Part minimale (%)")
    S.apply_fr_decimals(ax, x_dec=0, y_dec=0)
    ax.legend(fontsize=7, frameon=True)

    # 3. Dendrogramme Ward tronqué (2015)
    ax = axes[2]
    raw_df, X_all, _ = t1.load_standardized_abc()
    X15 = X_all[(raw_df["year"] == 2015).to_numpy()]
    Z = linkage(pdist(X15, metric="euclidean"), method="ward")
    dendrogram(Z, truncate_mode="lastp", p=16, show_leaf_counts=False, ax=ax, color_threshold=0, above_threshold_color=S.ALGO_COLORS["AGNES"])
    ax.set_title("Dendrogramme Ward (2015, p=16)")
    ax.set_xlabel("Sous-clusters")
    ax.set_ylabel("Distance de Ward")
    ax.tick_params(axis="x", labelbottom=False)
    S.apply_fr_decimals(ax, y_dec=0)

    fig.suptitle("Réglage AGNES : seul Ward évite la dégénérescence")
    S.save_fig(fig, "03_01_reglage_agnes.png")


def plot_tuning_dbscan(df: pd.DataFrame | None = None) -> None:
    S.apply_style()
    if df is None:
        df = pd.read_csv(C.TABLES / "03_01_reglage_dbscan.csv")

    fig, axes = plt.subplots(1, 3, figsize=(S.FIG_WIDTH_GRID, 3.2))
    ms_colors = {5: "#9E9E9E", 10: "#ABD9E9", 20: "#FDAE61", 40: S.ALGO_COLORS["DBSCAN"], 72: "#0072B2"}

    # 1. Courbes des k-distances (2015) pour min_samples
    ax = axes[0]
    raw_df, X_all, _ = t1.load_standardized_abc()
    X15 = X_all[(raw_df["year"] == 2015).to_numpy()]
    for ms in (5, 10, 20, 40, 72):
        nbrs = NearestNeighbors(n_neighbors=ms).fit(X15)
        dists, _ = nbrs.kneighbors(X15)
        kd = np.sort(dists[:, -1])
        ax.plot(np.linspace(0, 100, len(kd)), kd, color=ms_colors[ms], lw=1.4, label=f"min_samples={ms}")
    ax.set_title("k-distances (2015)")
    ax.set_xlabel("Centile des points (%)")
    ax.set_ylabel("Distance au k-ième voisin")
    S.apply_fr_decimals(ax, x_dec=0, y_dec=1)
    ax.legend(fontsize=7, frameon=True)

    # 2. Bruit (%) vs quantile eps (moyenne 2015-2021)
    ax = axes[1]
    g = df.groupby(["min_samples", "quantile_kdist"], as_index=False)[["bruit", "dbcv"]].mean()
    for ms in (5, 10, 20, 40, 72):
        d = g[g["min_samples"] == ms].sort_values("quantile_kdist")
        ax.plot(d["quantile_kdist"] * 100, d["bruit"] * 100, marker="o", ms=3, color=ms_colors[ms], label=f"ms={ms}")
    ax.axhline(20.0, color="#D7191C", ls="--", lw=1.2, label="Seuil bruit max (20 %)")
    ax.set_title("Taux de bruit selon eps")
    ax.set_xlabel("Quantile k-distance (%)")
    ax.set_ylabel("Bruit (%)")
    S.apply_fr_decimals(ax, x_dec=0, y_dec=0)
    ax.legend(fontsize=7, frameon=True)

    # 3. DBCV des configurations valides (2015 vs 2021)
    ax = axes[2]
    val = df[df["est_valide"]].copy()
    for yr, marker in ((2015, "o"), (2021, "s")):
        d = val[val["year"] == yr]
        ax.scatter(d["min_samples"], d["dbcv"], marker=marker, s=55,
                   color=S.ALGO_COLORS["DBSCAN"] if yr == 2015 else "#0072B2",
                   alpha=0.85, label=f"{yr} (valides)")
    ax.axhline(0, color="#666666", ls=":", lw=1.0)
    ax.set_xticks([20, 40, 72])
    ax.set_title("DBCV des configs valides")
    ax.set_xlabel("min_samples")
    ax.set_ylabel("Indice DBCV")
    S.apply_fr_decimals(ax, x_dec=0, y_dec=2)
    ax.legend(frameon=True)

    fig.suptitle("Réglage DBSCAN par DBCV (sans Silhouette)")
    S.save_fig(fig, "03_01_reglage_dbscan.png")


def plot_tuning_ae_kmeans(
    df: pd.DataFrame | None = None,
    curves: pd.DataFrame | None = None,
) -> None:
    S.apply_style()
    if df is None:
        df = pd.read_csv(C.TABLES / "03_01_reglage_ae_kmeans.csv")
    if curves is None:
        curves = pd.read_csv(C.TABLES / "03_01_reglage_ae_courbes.csv")

    fig, axes = plt.subplots(1, 3, figsize=(S.FIG_WIDTH_GRID, 3.2))

    # 1. Courbes de perte train/val (2015, goulot=8, (32) vs (64,32))
    ax = axes[0]
    for arch, col in (("32", S.ALGO_COLORS["AE-KMeans"]), ("64-32", "#0072B2")):
        c = curves[(curves["year"] == 2015) & (curves["arch"] == arch) & (curves["bottleneck"] == 8)]
        ax.plot(c["epoch"], c["train_loss"], ls="-", color=col, lw=1.4, label=f"({arch}) train")
        ax.plot(c["epoch"], c["val_loss"], ls="--", color=col, lw=1.4, label=f"({arch}) val")
    ax.set_yscale("log")
    ax.set_title("Perte train/val (goulot=8, 2015)")
    ax.set_xlabel("Époque")
    ax.set_ylabel("MSE (échelle log)")
    S.apply_fr_decimals(ax, x_dec=0)
    ax.legend(fontsize=7, frameon=True)

    # 2. MSE validation & ARI (5 graines) vs goulot (k=4, moyenne 2015-2021)
    ax = axes[1]
    sub = df[df["k"] == 4].groupby(["arch", "bottleneck"], as_index=False)[["mse_val_mean", "ari_5graines"]].mean()
    for arch, col in (("32", S.ALGO_COLORS["AE-KMeans"]), ("64-32", "#0072B2")):
        d = sub[sub["arch"] == arch].sort_values("bottleneck")
        ax.plot(d["bottleneck"], d["mse_val_mean"], marker="o", color=col, label=f"MSE val ({arch})")
    ax.set_title("MSE validation (k=4)")
    ax.set_xlabel("Dimension du goulot")
    ax.set_ylabel("MSE validation")
    ax.set_xticks([2, 4, 6, 8, 10])
    S.apply_fr_decimals(ax, x_dec=0, y_dec=2)
    ax.legend(frameon=True)

    # 3. Stabilité ARI (5 graines) et Silhouette-36 pour arch=(32) selon k
    ax = axes[2]
    s32 = df[df["arch"] == "32"].groupby(["bottleneck", "k"], as_index=False)[["ari_5graines", "silhouette_36_mean"]].mean()
    for bn, col in ((4, "#9E9E9E"), (6, "#FDAE61"), (8, "#0072B2"), (10, S.ALGO_COLORS["AE-KMeans"])):
        d = s32[s32["bottleneck"] == bn].sort_values("k")
        ax.plot(d["k"], d["ari_5graines"], marker="o", ms=3.5, color=col, label=f"goulot={bn}")
    ax.axvline(4, color="#D7191C", ls=":", lw=1.3)
    ax.set_title("Stabilité ARI (couche 32)")
    ax.set_xlabel("Nombre de clusters k")
    ax.set_ylabel("ARI moyen")
    S.apply_fr_decimals(ax, x_dec=0, y_dec=2)
    ax.legend(fontsize=7, frameon=True)

    fig.suptitle("Réglage AutoEncoder-KMeans (5 graines)")
    S.save_fig(fig, "03_01_reglage_ae_kmeans.png")


def generate_all_phase1_plots() -> None:
    plot_tuning_kmeans()
    plot_tuning_agnes()
    plot_tuning_dbscan()
    plot_tuning_ae_kmeans()
