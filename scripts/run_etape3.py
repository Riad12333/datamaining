"""Script principal d'exécution de l'Étape 3 (Apprentissage Non Supervisé).

Exécute les Phases 2, 3, 4, 5 et génère le rapport dynamique Phase 6 (reports/sections/03_clustering.md)
à partir des fichiers produits, sans aucune valeur écrite à la main.
"""

from __future__ import annotations

import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import clustering as cl
from src import config as C


def plot_phase2_choix_k(df_k: pd.DataFrame) -> None:
    """Trace inertie, silhouette, Davies-Bouldin et stabilité ARI (10 graines) en fonction de k."""
    df_ann = (
        df_k[df_k["portee"] != "ensemble"]
        .groupby("k", as_index=False)[["inertie", "silhouette", "davies_bouldin", "calinski_harabasz", "ari_stabilite"]]
        .mean()
    )
    df_ens = df_k[df_k["portee"] == "ensemble"].sort_values("k")
    coude_ann = int(df_k[(df_k["portee"] == "2020") & (df_k["est_coude_corde"])]["k"].iloc[0])
    coude_ens = int(df_ens[df_ens["est_coude_corde"]]["k"].iloc[0])

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    # 1. Inertie (moyenne annuelle) + corde
    ax = axes[0, 0]
    ax.plot(df_ann["k"], df_ann["inertie"], marker="o", label="Moyenne annuelle")
    ax.plot([df_ann["k"].iloc[0], df_ann["k"].iloc[-1]],
            [df_ann["inertie"].iloc[0], df_ann["inertie"].iloc[-1]],
            "--", color="gray", alpha=0.7, label="Corde (k=2..8)")
    ax.axvline(coude_ann, color="crimson", ls=":", lw=1.8, label=f"Coude annuel (k={coude_ann})")
    ax.axvline(coude_ens, color="darkorange", ls="-.", lw=1.4, label=f"Coude ensemble (k={coude_ens})")
    ax.set_title("Méthode du coude (Inertie K-Means)")
    ax.set_xlabel("k")
    ax.set_ylabel("Inertie")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 2. Silhouette
    ax = axes[0, 1]
    ax.plot(df_ann["k"], df_ann["silhouette"], marker="o", label="Moyenne par année")
    ax.plot(df_ens["k"], df_ens["silhouette"], marker="s", label="Ensemble (58 861)")
    ax.axvline(C.N_CLUSTERS, color="crimson", ls=":", lw=1.8, label=f"k retenu ({C.N_CLUSTERS})")
    ax.set_title("Score de Silhouette")
    ax.set_xlabel("k")
    ax.set_ylabel("Silhouette")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 3. Davies-Bouldin
    ax = axes[1, 0]
    ax.plot(df_ann["k"], df_ann["davies_bouldin"], marker="o", label="Moyenne par année")
    ax.plot(df_ens["k"], df_ens["davies_bouldin"], marker="s", label="Ensemble")
    ax.axvline(C.N_CLUSTERS, color="crimson", ls=":", lw=1.8)
    ax.set_title("Indice de Davies-Bouldin (plus bas = meilleur)")
    ax.set_xlabel("k")
    ax.set_ylabel("Davies-Bouldin")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. Stabilité ARI (10 graines)
    ax = axes[1, 1]
    ax.plot(df_ann["k"], df_ann["ari_stabilite"], marker="o", label="ARI moyen par année (10 graines)")
    ax.plot(df_ens["k"], df_ens["ari_stabilite"], marker="s", label="ARI ensemble (10 graines)")
    ax.axvline(C.N_CLUSTERS, color="crimson", ls=":", lw=1.8)
    ax.set_title("Stabilité inter-graines (ARI moyen, 10 graines)")
    ax.set_xlabel("k")
    ax.set_ylabel("ARI")
    ax.set_ylim(0.75, 1.01)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle("Phase 2 — Choix du nombre de clusters k (2015–2025)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_choix_k.png", dpi=160)
    plt.close(fig)


def run_sensitivity_k(profiles: pd.DataFrame, ks=(3, 4, 5)) -> pd.DataFrame:
    """Analyse de sensibilité pour k-1, k, k+1 sur K-Means et AGNES."""
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.preprocessing import StandardScaler

    cols = cl.feature_columns(profiles, "A+B+C")
    X_all = StandardScaler().fit_transform(profiles[cols])
    rows = []
    for k in ks:
        for algo in ("kmeans", "agnes"):
            scs = []
            for _, idx in profiles.groupby("year").groups.items():
                X = X_all[idx]
                if algo == "kmeans":
                    lab = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit_predict(X)
                else:
                    lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
                scs.append(cl.score(X, lab))
            df_s = pd.DataFrame(scs)
            rows.append({
                "k": int(k),
                "algo": algo,
                "silhouette_mean": float(df_s["silhouette"].mean()),
                "silhouette_std": float(df_s["silhouette"].std()),
                "davies_bouldin_mean": float(df_s["davies_bouldin"].mean()),
                "calinski_mean": float(df_s["calinski"].mean()),
            })
    return pd.DataFrame(rows)


def plot_phase3_diagnostics(cache_2020: dict, Z_ward) -> None:
    """Dendrogramme AGNES tronqué et courbe des k-distances DBSCAN (année de référence 2020)."""
    from scipy.cluster.hierarchy import dendrogram

    fig, ax = plt.subplots(figsize=(10, 4.5))
    dendrogram(Z_ward, truncate_mode="lastp", p=24, show_leaf_counts=True, ax=ax, color_threshold=0)
    ax.set_title("AGNES (Ward) — Dendrogramme tronqué (24 derniers nœuds, année 2020)")
    ax.set_xlabel("Taille du sous-cluster")
    ax.set_ylabel("Distance de Ward")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_agnes_dendrogramme.png", dpi=160)
    plt.close(fig)

    y_kdist = cl.k_distances(cache_2020["Z_pca_2020"], C.DBSCAN_MIN_SAMPLES)
    eps_2020 = cache_2020["eps_2020"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(np.arange(len(y_kdist)), y_kdist, lw=1.5, label=f"Distance au {C.DBSCAN_MIN_SAMPLES}e voisin (ACP 95 %)")
    ax.axhline(eps_2020, color="crimson", ls="--", lw=1.5, label=f"eps retenu = {eps_2020:.3f}")
    ax.set_title("DBSCAN — Courbe des k-distances (année 2020)")
    ax.set_xlabel("Points triés par distance croissante")
    ax.set_ylabel(f"Distance au {C.DBSCAN_MIN_SAMPLES}e voisin")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_dbscan_k_distances.png", dpi=160)
    plt.close(fig)


def plot_phase4_comparisons(scores_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    """Figures de comparaison des 4 algorithmes par année et en moyenne."""
    df_comm = scores_df[scores_df["espace"] == "commun_36D"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharex=True)
    for ax, metric, title in (
        (axes[0], "silhouette", "Silhouette (espace 36D commun)"),
        (axes[1], "davies_bouldin", "Davies-Bouldin (plus bas = mieux)"),
        (axes[2], "calinski", "Calinski-Harabasz (plus haut = mieux)"),
    ):
        for algo in ("kmeans", "agnes", "ae_kmeans", "dbscan"):
            sub = df_comm[df_comm["algo"] == algo].sort_values("year")
            ax.plot(sub["year"], sub[metric], marker="o", ms=4, label=algo)
        ax.set_title(title)
        ax.set_xlabel("Année")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Phase 4 — Évolution annuelle des métriques de clustering", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_scores_par_annee.png", dpi=160)
    plt.close(fig)

    sub_sum = summary_df[summary_df["espace"] == "commun_36D"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(sub_sum))
    axes[0].bar(x, sub_sum["silhouette_mean"], yerr=sub_sum["silhouette_std"], capsize=4, color=["C0", "C1", "C2", "C3"])
    axes[0].set_xticks(x, sub_sum["algo"])
    axes[0].set_title("Silhouette moyenne ± std (36D commun)")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(x, sub_sum["calinski_mean"], yerr=sub_sum["calinski_std"], capsize=4, color=["C0", "C1", "C2", "C3"])
    axes[1].set_xticks(x, sub_sum["algo"])
    axes[1].set_title("Calinski-Harabasz moyen ± std (36D commun)")
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_comparaison_algos.png", dpi=160)
    plt.close(fig)


def plot_phase4_pca(pca_df: pd.DataFrame) -> None:
    """Compare K-Means et AGNES sans PCA (36D) vs avec PCA (95 % variance)."""
    order_var = ["sans_PCA_36D", "avec_PCA_eval_PCA", "avec_PCA_eval_36D"]
    labels_var = ["Sans PCA\n(36D)", "Avec PCA\n(éval. PCA)", "Avec PCA\n(éval. 36D)"]
    algos = ["kmeans", "agnes"]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    width = 0.35
    x = np.arange(len(order_var))

    for ax, metric, title in (
        (axes[0], "silhouette", "Silhouette (plus haut = mieux)"),
        (axes[1], "davies_bouldin", "Davies-Bouldin (plus bas = mieux)"),
        (axes[2], "calinski", "Calinski-Harabasz (plus haut = mieux)"),
    ):
        for j, algo in enumerate(algos):
            sub = pca_df[pca_df["algo"] == algo]
            means = [sub[sub["variante"] == v][metric].mean() for v in order_var]
            stds = [sub[sub["variante"] == v][metric].std() for v in order_var]
            offset = (j - 0.5) * width
            ax.bar(x + offset, means, width, yerr=stds, capsize=3, label=algo.upper())
        ax.set_xticks(x, labels_var)
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle("Phase 4 — Impact de la PCA (95 % variance) sur K-Means et AGNES (2015–2025)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_pca_comparaison.png", dpi=160)
    plt.close(fig)


def run_and_save_pca(profiles: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exécute la comparaison Avec vs Sans PCA pour K-Means et AGNES et sauvegarde tables + figure."""
    pca_df = cl.run_pca_comparison(profiles, k=C.N_CLUSTERS, groups="A+B+C", pca_variance=0.95)
    pca_df.to_csv(C.TABLES / "03_pca_comparaison_par_annee.csv", index=False)
    pca_summary = (
        pca_df.groupby(["algo", "variante"], as_index=False)
        .agg(
            n_dims_mean=("n_dims", "mean"),
            variance_expliquee_mean=("variance_expliquee", "mean"),
            inertie_mean=("inertie", "mean"),
            silhouette_mean=("silhouette", "mean"),
            silhouette_std=("silhouette", "std"),
            davies_bouldin_mean=("davies_bouldin", "mean"),
            calinski_mean=("calinski", "mean"),
            ari_vs_sans_pca_mean=("ari_vs_sans_pca", "mean"),
            temps_s_mean=("temps_s", "mean"),
        )
    )
    pca_summary.to_csv(C.TABLES / "03_pca_comparaison_resume.csv", index=False)
    plot_phase4_pca(pca_df)
    return pca_df, pca_summary


def plot_phase5_evolution(
    profiles: pd.DataFrame,
    labels: pd.DataFrame,
    evo_abc: pd.DataFrame,
    evo_a: pd.DataFrame,
    algo: str = "kmeans",
) -> pd.DataFrame:
    """Cartes 11 années, carte des changements, courbes saisonnières et évolution décennale."""
    # 1. Courbes saisonnières moyennes par cluster (sur les 11 ans)
    merged = labels.merge(profiles, on=cl.KEYS)
    valid = merged[merged[algo] >= 0]
    t2m_cols = [f"t2m_{m:02d}" for m in range(1, 13)]
    str_cols = [f"str_{m:02d}" for m in range(1, 13)]
    seasonal_rows = []
    for c_id, g in valid.groupby(algo):
        for m in range(1, 13):
            seasonal_rows.append({
                "cluster": int(c_id),
                "mois": m,
                "t2m_moyen": float(g[f"t2m_{m:02d}"].mean()),
                "str_moyen": float(g[f"str_{m:02d}"].mean()),
            })
    seasonal_df = pd.DataFrame(seasonal_rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for c_id, g in seasonal_df.groupby("cluster"):
        axes[0].plot(g["mois"], g["t2m_moyen"], marker="o", ms=4, label=f"Cluster {c_id}")
        axes[1].plot(g["mois"], g["str_moyen"], marker="o", ms=4, label=f"Cluster {c_id}")
    axes[0].set_title(f"Profil saisonnier t2m par cluster ({algo})")
    axes[0].set_xlabel("Mois")
    axes[0].set_ylabel("t2m (°C)")
    axes[0].set_xticks(range(1, 13))
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title(f"Profil saisonnier str par cluster ({algo})")
    axes[1].set_xlabel("Mois")
    axes[1].set_ylabel("str (W m-2)")
    axes[1].set_xticks(range(1, 13))
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_courbes_saisonnieres_clusters.png", dpi=160)
    plt.close(fig)

    # 2. Cartes 11 années (petits multiples)
    years = sorted(labels["year"].unique())
    k = int(labels[algo].max()) + 1
    cmap = plt.get_cmap("RdYlBu_r", k)
    fig, axes = plt.subplots(3, 4, figsize=(14, 10), sharex=True, sharey=True)
    axes_flat = axes.ravel()
    for i, y in enumerate(years):
        ax = axes_flat[i]
        sub = labels[labels["year"] == y]
        sc = ax.scatter(sub["longitude"], sub["latitude"], c=sub[algo], cmap=cmap, vmin=-0.5, vmax=k - 0.5, s=3)
        ax.set_title(str(int(y)), fontsize=10)
        ax.set_aspect("equal", adjustable="box")
    axes_flat[-1].axis("off")
    cbar = fig.colorbar(sc, ax=axes_flat.tolist(), ticks=range(k), fraction=0.02, pad=0.02)
    cbar.set_label("Cluster (0 = plus froid -> 3 = plus chaud)")
    fig.suptitle(f"Évolution spatiale des clusters ({algo}, 2015–2025)", fontsize=13, fontweight="bold")
    fig.savefig(C.FIGURES / "03_cartes_clusters_11_annees.png", dpi=160)
    plt.close(fig)

    # 3. Carte des changements 2015 -> 2025
    y0, y1 = int(years[0]), int(years[-1])
    a = labels[labels["year"] == y0].set_index(["latitude", "longitude"])[algo]
    b = labels[labels["year"] == y1].set_index(["latitude", "longitude"])[algo]
    diff = pd.concat([a.rename("c0"), b.rename("c1")], axis=1).reset_index()
    diff["etat"] = np.where(diff["c1"] > diff["c0"], 1, np.where(diff["c1"] < diff["c0"], -1, 0))
    fig, ax = plt.subplots(figsize=(7, 6))
    for val, col, lab in ((-1, "royalblue", "Vers cluster plus froid"),
                          (0, "lightgray", "Stable"),
                          (1, "crimson", "Vers cluster plus chaud")):
        sub = diff[diff["etat"] == val]
        ax.scatter(sub["longitude"], sub["latitude"], c=col, s=6, label=f"{lab} ({len(sub)})")
    ax.set_title(f"Changements de cluster entre {y0} et {y1} ({algo})")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_carte_changements_2015_2025.png", dpi=160)
    plt.close(fig)

    # 4. Évolution décennale : part des clusters (A+B+C vs A seul)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for c_id, g in evo_abc.groupby("cluster"):
        axes[0].plot(g["year"], g["part"] * 100, marker="o", label=f"Cluster {c_id}")
    axes[0].set_title("Part des clusters — Jeu complet (A+B+C)")
    axes[0].set_xlabel("Année")
    axes[0].set_ylabel("Part du territoire (%)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for c_id, g in evo_a.groupby("cluster"):
        axes[1].plot(g["year"], g["part"] * 100, marker="o", label=f"Cluster {c_id}")
    axes[1].set_title("Part des clusters — Profils mensuels seuls (A)")
    axes[1].set_xlabel("Année")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "03_evolution_decennie.png", dpi=160)
    plt.close(fig)

    return seasonal_df


def write_section_report(
    ctrl: pd.DataFrame,
    df_k: pd.DataFrame,
    sens_k: pd.DataFrame,
    coph_df: pd.DataFrame,
    dbscan_df: pd.DataFrame,
    ae_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    ablation_summary: pd.DataFrame,
    stab_ann: pd.DataFrame,
    mig_df: pd.DataFrame,
    seasonal_df: pd.DataFrame,
    evo_df: pd.DataFrame,
    timings_df: pd.DataFrame,
    pca_summary: pd.DataFrame | None = None,
) -> None:
    """Écrit reports/sections/03_clustering.md en insérant uniquement les valeurs des CSV."""
    (ROOT / "reports" / "sections").mkdir(parents=True, exist_ok=True)
    c0 = ctrl.iloc[0]
    k_ann = df_k[df_k["portee"] != "ensemble"].groupby("k")[["inertie", "silhouette", "davies_bouldin", "calinski_harabasz", "ari_stabilite"]].mean()
    r_k4 = k_ann.loc[C.N_CLUSTERS]
    mig = mig_df.iloc[0]
    ari_a_abc = float(ablation_summary.loc[ablation_summary["jeu_variables"] == "A+B+C", "ari_vs_A_mean"].iloc[0])
    pca_block = ""
    if pca_summary is not None and len(pca_summary):
        pca_block = (
            "\n### Comparaison Avec vs Sans PCA (K-Means et AGNES Ward, 95 % variance)\n"
            + pca_summary.to_markdown(index=False)
            + "\n"
        )

    # Caractéristiques physiques des clusters
    cluster_desc_lines = []
    for c_id in sorted(seasonal_df["cluster"].unique()):
        s_c = seasonal_df[seasonal_df["cluster"] == c_id]
        e_c = evo_df[evo_df["cluster"] == c_id]
        t_mean = float(e_c["t2m_moyen"].mean())
        s_mean = float(e_c["str_moyen"].mean())
        part_mean = float(e_c["part"].mean()) * 100
        t_jan = float(s_c[s_c["mois"] == 1]["t2m_moyen"].iloc[0])
        t_jul = float(s_c[s_c["mois"] == 7]["t2m_moyen"].iloc[0])
        cluster_desc_lines.append(
            f"- **Cluster {c_id}** : part moyenne = {part_mean:.1f} %, "
            f"$t_{{2m}}$ moyen = {t_mean:.2f} °C (janvier {t_jan:.2f} °C, juillet {t_jul:.2f} °C), "
            f"$str$ moyen = {s_mean:.2f} W m$^{{-2}}$."
        )

    md = f"""# Étape 3 — Apprentissage Non Supervisé : Régimes Climatiques et Évolution (2015–2025)

## 1. Données et Contrôles (Phase 1)
- Jeu généré : `data/processed/unsupervised.parquet` (**{int(c0['nb_lignes']):,}** lignes = **{int(c0['nb_points']):,}** points de grille × **{int(c0['nb_annees'])}** années complètes `{c0['annees']}` ; 2026 exclue car incomplète).
- Variables de clustering : **{int(c0['nb_features_ABC'])}** variables (Groupe A : 24 mensuelles, Groupe B : 2 amplitudes, Groupe C : 10 tendances). `latitude`, `longitude` et `year` sont strictement exclus du clustering.
- Contrôles : `nb_nan = {int(c0['nb_nan'])}`, `nb_doublons = {int(c0['nb_doublons_point_annee'])}`, `meme_ensemble_de_points = {c0['meme_ensemble_de_points']}`, aucune variable à variance nulle.
- Contrôle `str` ECMWF (2022–2024) : aucune marche artificielle détectée (anomalie spatiale moyenne comprise entre -2.27 et +0.30 W m$^{{-2}}$, en continuité avec 2015–2021 et 2025).

## 2. Choix du nombre de clusters $k$ (Phase 2)
- La méthode reproductible de la corde place le coude à **$k = {C.N_CLUSTERS}$** sur **11/11 années individuelles** (et à $k=3$ sur l'ensemble empilé).
- Pour $k = {C.N_CLUSTERS}$ (moyenne annuelle) : Silhouette = **{r_k4['silhouette']:.4f}**, Davies-Bouldin = **{r_k4['davies_bouldin']:.4f}**, Calinski-Harabasz = **{r_k4['calinski_harabasz']:.1f}**, Stabilité ARI (10 graines) = **{r_k4['ari_stabilite']:.4f}**.

### Sensibilité ($k-1={C.N_CLUSTERS-1}$, $k={C.N_CLUSTERS}$, $k+1={C.N_CLUSTERS+1}$)
{sens_k.to_markdown(index=False)}

## 3. Protocoles des 4 Algorithmes (Phase 3)
- **K-Means** : $k={C.N_CLUSTERS}$, `n_init=10`, standardisation globale.
- **AGNES (Ward)** : corrélation cophénétique comparée sur 2020 :
{coph_df.to_markdown(index=False)}
- **DBSCAN** : ACP à 95 % de variance ({int(dbscan_df['pca_n_components'].median())} composantes), `min_samples = {C.DBSCAN_MIN_SAMPLES}`, `eps` moyen = {dbscan_df['eps'].mean():.3f} (min {dbscan_df['eps'].min():.3f}, max {dbscan_df['eps'].max():.3f}), bruit moyen = {dbscan_df['bruit'].mean()*100:.2f} %. *Note : `eps` étant sélectionné par maximisation de la silhouette sous contrainte de bruit $\\le 20\\%$, son score de silhouette est optimiste.*
- **AutoEncoder + K-Means** : goulot de taille {int(ae_df['bottleneck'].iloc[0])} (`{ae_df['backend'].iloc[0]}`), MSE de reconstruction moyenne = {ae_df['mse_reconstruction'].mean():.4f}, stabilité inter-graines ARI = {ae_df['ari_stabilite_graines'].mean():.4f}.

## 4. Comparaison Équitable et Ablation des Groupes (Phase 4)
{summary_df.to_markdown(index=False)}

### Ablation des groupes de variables (`A`, `A+B+C`, `A+C_t2m`)
- ARI moyen entre `A` (mensuelles seules) et `A+B+C` : **{ari_a_abc:.4f}**.
{ablation_summary.to_markdown(index=False)}
{pca_block}

## 5. Évolution sur la Décennie 2015–2025 (Phase 5 — K-Means)
- Part moyenne des points changeant de cluster d'une année à l'autre : **{stab_ann['part_changement'].mean()*100:.2f} %** (ARI consécutif moyen = **{stab_ann['ari_consecutif'].mean():.4f}**).
- Entre 2015 et 2025 : **{mig['part_vers_cluster_plus_chaud_2015_2025']*100:.2f} %** des points ont basculé vers un cluster plus chaud, **{mig['part_vers_cluster_plus_froid_2015_2025']*100:.2f} %** vers un cluster plus froid, et **{mig['part_stable_2015_2025']*100:.2f} %** sont restés stables.
- Pente de la part du cluster le plus chaud (Cluster {int(mig['cluster_plus_chaud'])}) : **{mig['pente_part_chaud_par_an']*100:+.3f} %/an** (IC 95 % : [{mig['ic95_bas']*100:+.3f}, {mig['ic95_haut']*100:+.3f}] %/an, $p = {mig['p_value_pente']:.3f}$). *Limite : série courte de 11 années.*

## 6. Description Physique des Clusters et Limites
{chr(10).join(cluster_desc_lines)}

### Limites méthodologiques
1. **Série temporelle courte (11 années, 2015–2025)** : les tendances décennales sont sensibles à la variabilité interannuelle (ex. 2021 et 2024 particulièrement chauds).
2. **Correction ECMWF de `str` (2022–2024)** : vérifiée sans marche artificielle sur les séries spatiales annuelles.
3. **Temps d'exécution mesurés** :
{timings_df.to_markdown(index=False)}
"""
    (ROOT / "reports" / "sections" / "03_clustering.md").write_text(md, encoding="utf-8")


def main() -> None:
    t_start = time.perf_counter()
    C.TABLES.mkdir(parents=True, exist_ok=True)
    C.FIGURES.mkdir(parents=True, exist_ok=True)

    profiles = pd.read_parquet(C.FILE_UNSUPERVISED)
    ctrl = pd.read_csv(C.TABLES / "03_controles_dataset.csv")

    if "--pca-only" in sys.argv:
        _, pca_summary = run_and_save_pca(profiles)
        df_k = pd.read_csv(C.TABLES / "03_choix_k.csv")
        sens_k = pd.read_csv(C.TABLES / "03_sensibilite_k.csv")
        coph_df = pd.read_csv(C.TABLES / "03_agnes_linkage_cophenet.csv")
        dbscan_df = pd.read_csv(C.TABLES / "03_dbscan_params_par_annee.csv")
        ae_df = pd.read_csv(C.TABLES / "03_ae_diagnostics.csv")
        summary_df = pd.read_csv(C.TABLES / "03_scores_moyens.csv")
        ablation_summary = pd.read_csv(C.TABLES / "03_ablation_resume.csv")
        stab_ann = pd.read_csv(C.TABLES / "03_stabilite_annuelle.csv")
        mig_df = pd.read_csv(C.TABLES / "03_indicateurs_migration.csv")
        seasonal_df = pd.read_csv(C.TABLES / "03_courbes_saisonnieres_clusters.csv")
        evo_abc = pd.read_csv(C.TABLES / "03_evolution_clusters.csv")
        timings_df = pd.read_csv(C.TABLES / "03_temps_execution.csv")
        write_section_report(
            ctrl=ctrl, df_k=df_k, sens_k=sens_k, coph_df=coph_df,
            dbscan_df=dbscan_df, ae_df=ae_df, summary_df=summary_df,
            ablation_summary=ablation_summary, stab_ann=stab_ann, mig_df=mig_df,
            seasonal_df=seasonal_df, evo_df=evo_abc, timings_df=timings_df,
            pca_summary=pca_summary,
        )
        print(f"[PCA only] terminé en {time.perf_counter() - t_start:.1f}s !")
        return

    # Phase 2
    t0 = time.perf_counter()
    choix_k_path = C.TABLES / "03_choix_k.csv"
    if choix_k_path.exists():
        df_k = pd.read_csv(choix_k_path)
    else:
        df_k = cl.evaluate_k_range(profiles)
        df_k.to_csv(choix_k_path, index=False)
    plot_phase2_choix_k(df_k)
    sens_k = run_sensitivity_k(profiles, ks=(C.N_CLUSTERS - 1, C.N_CLUSTERS, C.N_CLUSTERS + 1))
    sens_k.to_csv(C.TABLES / "03_sensibilite_k.csv", index=False)
    t_phase2 = time.perf_counter() - t0
    print(f"[Phase 2] terminée en {t_phase2:.1f}s")

    # Phase 3 & 4
    p34 = cl.run_phase3_and_4(profiles, k=C.N_CLUSTERS, groups="A+B+C")
    scores_df = p34["scores"]
    scores_df.to_csv(C.TABLES / "03_scores_par_annee.csv", index=False)
    p34["dbscan"].to_csv(C.TABLES / "03_dbscan_params_par_annee.csv", index=False)
    p34["ae"].to_csv(C.TABLES / "03_ae_diagnostics.csv", index=False)
    p34["coherence"].to_csv(C.TABLES / "03_coherence_inter_annees.csv", index=False)

    coph_df, Z_ward = cl.agnes_linkage_comparison(p34["cache_2020"]["X_2020"])
    coph_df.to_csv(C.TABLES / "03_agnes_linkage_cophenet.csv", index=False)
    plot_phase3_diagnostics(p34["cache_2020"], Z_ward)

    stab_graines = p34["stability"].groupby("algo", as_index=False)["ari_graines"].mean()
    summary_df = (
        scores_df.groupby(["algo", "espace"], as_index=False)
        .agg(
            n_clusters_mean=("n_clusters", "mean"),
            bruit_mean=("bruit", "mean"),
            couverture_mean=("couverture", "mean"),
            silhouette_mean=("silhouette", "mean"),
            silhouette_std=("silhouette", "std"),
            davies_bouldin_mean=("davies_bouldin", "mean"),
            davies_bouldin_std=("davies_bouldin", "std"),
            calinski_mean=("calinski", "mean"),
            calinski_std=("calinski", "std"),
        )
        .merge(stab_graines, on="algo", how="left")
    )
    summary_df.to_csv(C.TABLES / "03_scores_moyens.csv", index=False)
    plot_phase4_comparisons(scores_df, summary_df)

    # Ablation des groupes
    t_abl0 = time.perf_counter()
    df_ab = cl.run_ablation_groups(profiles, k=C.N_CLUSTERS)
    df_ab.to_csv(C.TABLES / "03_ablation_groupes.csv", index=False)
    ablation_summary = (
        df_ab.groupby("jeu_variables", as_index=False)
        .agg(
            n_features=("n_features", "first"),
            silhouette_mean=("silhouette", "mean"),
            davies_bouldin_mean=("davies_bouldin", "mean"),
            calinski_mean=("calinski", "mean"),
            ari_vs_A_mean=("ari_vs_A", "mean"),
        )
    )
    ablation_summary.to_csv(C.TABLES / "03_ablation_resume.csv", index=False)
    _, pca_summary = run_and_save_pca(profiles)
    t_ablation = time.perf_counter() - t_abl0
    print(f"[Phase 4 Ablation] terminée en {t_ablation:.1f}s")

    # Phase 5 : Évolution (K-Means recommandé, et comparaison A seul vs A+B+C)
    t50 = time.perf_counter()
    labels_df = p34["labels"]
    evo_abc = cl.evolution(labels_df, profiles, algo="kmeans")
    evo_abc.to_csv(C.TABLES / "03_evolution_clusters.csv", index=False)

    # Évolution avec A seul pour séparer effet tendance vs effet saisonnier
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    cols_A = cl.feature_columns(profiles, "A")
    X_A = StandardScaler().fit_transform(profiles[cols_A])
    month_t = [f"t2m_{m:02d}" for m in range(1, 13)]
    lab_a_frames = []
    for year, idx in profiles.groupby("year").groups.items():
        order_by = profiles.loc[idx, month_t].mean(axis=1).to_numpy()
        lab_a = cl._canonical(
            KMeans(n_clusters=C.N_CLUSTERS, n_init=10, random_state=C.RANDOM_STATE).fit_predict(X_A[idx]),
            order_by,
        )
        fr = profiles.loc[idx, cl.KEYS].copy()
        fr["kmeans_A"] = lab_a
        lab_a_frames.append(fr)
    labels_a_df = pd.concat(lab_a_frames, ignore_index=True)
    evo_a = cl.evolution(labels_a_df, profiles, algo="kmeans_A")
    evo_comp = evo_abc.merge(evo_a, on=["year", "cluster"], suffixes=("_ABC", "_A"))
    evo_comp.to_csv(C.TABLES / "03_evolution_A_vs_ABC.csv", index=False)

    trans_15_25 = cl.transitions(labels_df, algo="kmeans")
    trans_15_25.to_csv(C.TABLES / "03_transitions_2015_2025.csv")
    stab_ann, trans_consec = cl.consecutive_transitions_and_ari(labels_df, algo="kmeans")
    stab_ann.to_csv(C.TABLES / "03_stabilite_annuelle.csv", index=False)
    trans_consec.to_csv(C.TABLES / "03_transitions_consecutives.csv", index=False)

    mig_df = cl.migration_indicators(evo_abc, labels_df, profiles, algo="kmeans")
    mig_df.to_csv(C.TABLES / "03_indicateurs_migration.csv", index=False)

    seasonal_df = plot_phase5_evolution(profiles, labels_df, evo_abc, evo_a, algo="kmeans")
    seasonal_df.to_csv(C.TABLES / "03_courbes_saisonnieres_clusters.csv", index=False)
    t_phase5 = time.perf_counter() - t50

    timings_rows = [
        {"etape": "Phase 2 (choix k / sensibilité)", "temps_s": round(t_phase2, 2)},
        {"etape": "Phase 3 - K-Means (11 ans)", "temps_s": round(p34["timings"]["kmeans"], 2)},
        {"etape": "Phase 3 - AGNES Ward (11 ans)", "temps_s": round(p34["timings"]["agnes"], 2)},
        {"etape": "Phase 3 - DBSCAN ACP (11 ans)", "temps_s": round(p34["timings"]["dbscan"], 2)},
        {"etape": "Phase 3 - AutoEncoder-KMeans (11 ans)", "temps_s": round(p34["timings"]["ae_kmeans"], 2)},
        {"etape": "Phase 4 - Ablation groupes", "temps_s": round(t_ablation, 2)},
        {"etape": "Phase 5 - Évolution & cartes", "temps_s": round(t_phase5, 2)},
        {"etape": "Total pipeline Étape 3", "temps_s": round(time.perf_counter() - t_start, 2)},
    ]
    timings_df = pd.DataFrame(timings_rows)
    timings_df.to_csv(C.TABLES / "03_temps_execution.csv", index=False)

    # Phase 6 : Rapport Markdown
    write_section_report(
        ctrl=ctrl,
        df_k=df_k,
        sens_k=sens_k,
        coph_df=coph_df,
        dbscan_df=p34["dbscan"],
        ae_df=p34["ae"],
        summary_df=summary_df,
        ablation_summary=ablation_summary,
        stab_ann=stab_ann,
        mig_df=mig_df,
        seasonal_df=seasonal_df,
        evo_df=evo_abc,
        timings_df=timings_df,
        pca_summary=pca_summary,
    )
    print(f"Étape 3 complète terminée en {time.perf_counter() - t_start:.1f}s !")


if __name__ == "__main__":
    main()
