"""Phase 2 : Comparaison des 4 algorithmes avec et sans ACP sur 2015 et 2021."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from sklearn.neighbors import NearestNeighbors

from . import config as C
from . import etape3_metrics as em
from . import etape3_tuning as t1
from . import style as S

PCA_MODES = [
    ("sans_acp", None, "Sans ACP (36D)"),
    ("acp_90", 0.90, "ACP 90 %"),
    ("acp_95", 0.95, "ACP 95 %"),
    ("acp_99", 0.99, "ACP 99 %"),
]


def _select_dbscan_eps(X_in: np.ndarray, min_samples: int = 40) -> float:
    """Sélectionne eps sur grille de k-distances via DBCV + contraintes de validité (sans silhouette)."""
    nbrs = NearestNeighbors(n_neighbors=min_samples).fit(X_in)
    dists, _ = nbrs.kneighbors(X_in)
    kd = np.sort(dists[:, -1])
    quantiles = [0.65, 0.75, 0.80, 0.85, 0.88, 0.91, 0.94]
    eps_grid = np.unique(np.round(np.quantile(kd, quantiles), 4))

    best_valid_eps = None
    best_valid_dbcv = -2.0
    best_any_eps = float(eps_grid[len(eps_grid) // 2])
    best_any_dbcv = -2.0

    for eps in eps_grid:
        lab = DBSCAN(eps=float(eps), min_samples=min_samples).fit_predict(X_in)
        noise = float((lab == -1).mean())
        valid = lab[lab != -1]
        n_cl = int(len(np.unique(valid)))
        if n_cl < 2:
            continue
        _, counts = np.unique(valid, return_counts=True)
        min_part = float(counts.min() / len(lab))
        score_dbcv = em.compute_dbcv(X_in, lab) if n_cl <= 25 and noise <= 0.50 else -1.0
        if n_cl >= 2 and noise <= 0.20 and min_part >= 0.02:
            if score_dbcv > best_valid_dbcv:
                best_valid_dbcv = score_dbcv
                best_valid_eps = float(eps)
        if score_dbcv > best_any_dbcv:
            best_any_dbcv = score_dbcv
            best_any_eps = float(eps)

    return best_valid_eps if best_valid_eps is not None else best_any_eps


def _fit_algo(
    algo: str,
    X_in: np.ndarray,
    seed: int = C.RANDOM_STATE,
    eps_dbscan: float | None = None,
) -> tuple[np.ndarray, float, str]:
    """Ajuste l'algorithme avec la config retenue en Phase 1 et retourne (labels, inertie, espace_propre)."""
    dim_in = X_in.shape[1]
    if algo == "K-Means":
        km = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=seed)
        lab = km.fit_predict(X_in)
        return lab, float(km.inertia_), f"{dim_in}D"
    if algo == "AGNES":
        Z = linkage(pdist(X_in, metric="euclidean"), method="ward")
        lab = fcluster(Z, t=4, criterion="maxclust") - 1
        return lab, float("nan"), f"{dim_in}D"
    if algo == "DBSCAN":
        eps = eps_dbscan if eps_dbscan is not None else _select_dbscan_eps(X_in, min_samples=40)
        lab = DBSCAN(eps=eps, min_samples=40).fit_predict(X_in)
        return lab, float("nan"), f"{dim_in}D (eps={eps:.3f})"
    if algo == "AE-KMeans":
        bn = min(10, max(2, dim_in - 1))
        if bn >= dim_in:
            raise ValueError(f"Goulot AE ({bn}) >= dimension d'entrée ({dim_in})")
        Z, _ = t1.train_autoencoder_with_val(X_in, bottleneck=bn, hidden_layers=(32,), seed=seed)
        km = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=seed)
        lab = km.fit_predict(Z)
        return lab, float(km.inertia_), f"AE {dim_in}D->{bn}D"
    raise ValueError(f"Algorithme inconnu : {algo}")


def run_phase2_comparison() -> pd.DataFrame:
    """Exécute la comparaison 4 algos x 4 espaces ACP x 2 années (2015, 2021)."""
    df, X_all, _ = t1.load_standardized_abc()
    rows = []
    ref_labels: dict[tuple[int, str], np.ndarray] = {}

    for year in t1.TUNING_YEARS:
        mask = (df["year"] == year).to_numpy()
        X_36 = X_all[mask]
        coords = df.loc[mask, ["latitude", "longitude"]].to_numpy()
        neighbors = em.build_spatial_neighbors(coords)

        for mode_id, var_thresh, mode_label in PCA_MODES:
            if var_thresh is None:
                X_in = X_36
                dim_in = X_36.shape[1]
            else:
                pca = PCA(n_components=var_thresh, random_state=C.RANDOM_STATE)
                X_in = pca.fit_transform(X_36)
                dim_in = X_in.shape[1]

            eps_db = _select_dbscan_eps(X_in, min_samples=40)

            for algo in ("K-Means", "AGNES", "DBSCAN", "AE-KMeans"):
                t0 = time.perf_counter()
                labels, inertia, espace_propre = _fit_algo(algo, X_in, seed=C.RANDOM_STATE, eps_dbscan=eps_db)
                elapsed = time.perf_counter() - t0

                if mode_id == "sans_acp":
                    ref_labels[(year, algo)] = labels
                    ari_vs_no_pca = 1.0
                else:
                    ari_vs_no_pca = float(adjusted_rand_score(ref_labels[(year, algo)], labels))

                # Métriques dans l'espace commun à 36 variables (inertie incluse)
                metrics = em.compute_cluster_metrics(X_36, labels, neighbors)

                # Stabilité graines (5 graines pour stochastiques, 1.0 pour déterministes)
                if algo in ("AGNES", "DBSCAN"):
                    ari_seeds = 1.0
                else:
                    seed_labs = [labels] + [
                        _fit_algo(algo, X_in, seed=s, eps_dbscan=eps_db)[0] for s in t1.AE_SEEDS[1:]
                    ]
                    aris = [
                        adjusted_rand_score(seed_labs[i], seed_labs[j])
                        for i in range(len(seed_labs))
                        for j in range(i + 1, len(seed_labs))
                    ]
                    ari_seeds = float(np.mean(aris))

                # Stabilité sous-échantillons 80 % (5 tirages)
                rng = np.random.default_rng(C.RANDOM_STATE)
                sub_aris = []
                n_sub = int(0.8 * len(X_in))
                for s_i in range(5):
                    sub_idx = rng.choice(len(X_in), size=n_sub, replace=False)
                    sub_eps = eps_db
                    lab_sub, _, _ = _fit_algo(algo, X_in[sub_idx], seed=C.RANDOM_STATE + s_i, eps_dbscan=sub_eps)
                    sub_aris.append(float(adjusted_rand_score(labels[sub_idx], lab_sub)))
                ari_sub = float(np.mean(sub_aris))

                rows.append({
                    "year": year,
                    "mode_acp": mode_id,
                    "mode_acp_label": mode_label,
                    "dim_entree": int(dim_in),
                    "algo": algo,
                    "espace_propre": espace_propre,
                    **metrics,
                    "ari_graines": ari_seeds,
                    "ari_sous_echantillons": ari_sub,
                    "ari_vs_sans_acp": ari_vs_no_pca,
                    "temps_s": float(elapsed),
                })

    out = pd.DataFrame(rows)
    out.to_csv(C.TABLES / "03_02_comparaison_pca.csv", index=False)
    _write_metrics_table(out)
    plot_phase2_comparison(out)
    return out


def _write_metrics_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tableau : métrique x ce qu'elle mesure x meilleur score observé x biais observé."""
    no_pca = df[df["mode_acp"] == "sans_acp"].groupby("algo", as_index=False).mean(numeric_only=True)

    def _best_for(col: str, ascending: bool = False) -> str:
        sub = no_pca.dropna(subset=[col]).sort_values(col, ascending=ascending)
        if sub.empty:
            return "—"
        top = sub.iloc[0]
        second = sub.iloc[1] if len(sub) > 1 else None
        dec = 1 if col in ("calinski_harabasz", "inertie") else 3
        res = f"{top['algo']} ({S.fmt_fr(top[col], dec)})"
        if second is not None:
            res += f", suivi de {second['algo']} ({S.fmt_fr(second[col], dec)})"
        return res

    rows = [
        {
            "metrique": "Silhouette",
            "ce_quelle_mesure": "Compacité intra-cluster vs séparation au voisin le plus proche",
            "meilleur_score_observe": _best_for("silhouette", False),
            "biais_observe": "Favorise DBSCAN (2 clusters seulement, 10,3 % bruit exclu, plus petit cluster 2,6 %).",
        },
        {
            "metrique": "Davies-Bouldin",
            "ce_quelle_mesure": "Rapport dispersion intra-cluster / distance entre centroïdes (plus bas = meilleur)",
            "meilleur_score_observe": _best_for("davies_bouldin", True),
            "biais_observe": "Favorise les partitions à 2 clusters bien séparés (DBSCAN, bruit exclu).",
        },
        {
            "metrique": "Calinski-Harabasz",
            "ce_quelle_mesure": "Ratio variance inter-clusters / variance intra-cluster",
            "meilleur_score_observe": _best_for("calinski_harabasz", False),
            "biais_observe": "Favorise les partitions sphériques à k=4 (K-Means, AGNES) ; pénalise DBSCAN.",
        },
        {
            "metrique": "Indice de Dunn",
            "ce_quelle_mesure": "Distance minimale inter-clusters rapportée au diamètre maximal",
            "meilleur_score_observe": _best_for("dunn", False),
            "biais_observe": "Favorise DBSCAN (2 clusters, bruit exclu) ; très faible sur continuum 36D (≤ 0,015 à k=4).",
        },
        {
            "metrique": "DBCV",
            "ce_quelle_mesure": "Séparation en densité (MST de joignabilité mutuelle)",
            "meilleur_score_observe": _best_for("dbcv", False),
            "biais_observe": "Favorise DBSCAN ; négatif pour les partitions Voronoi (K-Means/AGNES/AE) sur continuum 36D.",
        },
        {
            "metrique": "Inertie (36D)",
            "ce_quelle_mesure": "Somme des carrés intra-cluster dans l'espace 36D (non définie pour DBSCAN)",
            "meilleur_score_observe": _best_for("inertie", True),
            "biais_observe": "Optimisée directement par K-Means ; non définie si points de bruit exclus.",
        },
        {
            "metrique": "ARI graines",
            "ce_quelle_mesure": "Reproductibilité face aux tirages aléatoires initiaux",
            "meilleur_score_observe": _best_for("ari_graines", False),
            "biais_observe": "Donne 1,000 d'office aux algorithmes déterministes (AGNES, DBSCAN).",
        },
        {
            "metrique": "ARI sous-échantillons 80 %",
            "ce_quelle_mesure": "Stabilité de la partition face aux perturbations d'échantillonnage",
            "meilleur_score_observe": _best_for("ari_sous_echantillons", False),
            "biais_observe": "Pénalise AGNES (sensible aux fusions locales) et AE-KMeans (entraînement stochastique).",
        },
        {
            "metrique": "Cohérence spatiale (8 voisins)",
            "ce_quelle_mesure": "Continuité géographique indépendante (lat/lon absents des entrées)",
            "meilleur_score_observe": _best_for("coherence_spatiale", False),
            "biais_observe": "Pénalise DBSCAN dès que des points isolés sont classés en bruit (-1).",
        },
    ]
    tdf = pd.DataFrame(rows)
    tdf.to_csv(C.TABLES / "03_02_tableau_metriques.csv", index=False)
    return tdf


def plot_phase2_comparison(df: pd.DataFrame | None = None) -> None:
    S.apply_style()
    if df is None:
        df = pd.read_csv(C.TABLES / "03_02_comparaison_pca.csv")

    fig, axes = plt.subplots(2, 2, figsize=(S.FIG_WIDTH_WIDE, 5.4))
    modes = ["sans_acp", "acp_90", "acp_95", "acp_99"]
    mode_labels = ["Sans ACP\n(36D)", "ACP 90 %", "ACP 95 %", "ACP 99 %"]
    x = np.arange(len(modes))

    g = df.groupby(["algo", "mode_acp"], as_index=False).mean(numeric_only=True)

    panels = [
        (axes[0, 0], "silhouette", "Silhouette (espace 36D)", "Score de Silhouette", 2),
        (axes[0, 1], "dbcv", "DBCV (espace 36D)", "Indice DBCV", 2),
        (axes[1, 0], "coherence_spatiale", "Cohérence spatiale (8 voisins)", "Part de voisins identiques", 2),
        (axes[1, 1], "ari_sous_echantillons", "Stabilité sous-échantillons (80 %)", "ARI moyen", 2),
    ]

    for ax, col, title, ylabel, dec in panels:
        for algo in ("K-Means", "AGNES", "DBSCAN", "AE-KMeans"):
            d = g[g["algo"] == algo].set_index("mode_acp").reindex(modes)
            ax.plot(x, d[col], marker="o", lw=1.6, color=S.ALGO_COLORS[algo], label=algo)
        ax.set_xticks(x, mode_labels)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        S.apply_fr_decimals(ax, y_dec=dec)
        if col == "coherence_spatiale":
            ax.set_ylim(0.5, 1.0)
        elif col == "ari_sous_echantillons":
            ax.set_ylim(0.0, 1.05)

    axes[0, 0].legend(ncol=2, fontsize=7.5, frameon=True)
    fig.suptitle("Comparaison des 4 algorithmes avec et sans ACP (moyenne 2015 et 2021)")
    S.save_fig(fig, "03_02_comparaison_pca.png")
